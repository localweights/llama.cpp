#include <errno.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static volatile pid_t g_child_pid = -1;
static volatile sig_atomic_t g_fwd_sig = 0;

static void forward_signal(int sig) {
    g_fwd_sig = sig;
    if (g_child_pid > 0) {
        kill(g_child_pid, sig);
    }
}

static long env_long(const char *name, long def_val) {
    const char *v = getenv(name);
    if (!v || !*v) return def_val;
    char *end = NULL;
    long val = strtol(v, &end, 10);
    if (end == v || *end != '\0') return def_val;
    return val;
}

static int read_sysctl_int(const char *name, int fallback) {
    int val = fallback;
    size_t len = sizeof(val);
    if (sysctlbyname(name, &val, &len, NULL, 0) != 0) {
        return fallback;
    }
    return val;
}

static int read_vm_swaps(uint64_t *swapins, uint64_t *swapouts) {
    vm_statistics64_data_t vmstat;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    kern_return_t kr = host_statistics64(mach_host_self(), HOST_VM_INFO64,
                                         (host_info64_t)&vmstat, &count);
    if (kr != KERN_SUCCESS) {
        return -1;
    }
    *swapins = vmstat.swapins;
    *swapouts = vmstat.swapouts;
    return 0;
}

static uint64_t monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static void log_both(FILE *logf, const char *msg) {
    fprintf(stderr, "%s\n", msg);
    if (logf) {
        fprintf(logf, "%s\n", msg);
        fflush(logf);
    }
}

int main(int argc, char **argv) {
    int cmd_idx = -1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--") == 0) {
            cmd_idx = i + 1;
            break;
        }
    }
    if (cmd_idx < 0 || cmd_idx >= argc) {
        fprintf(stderr, "Usage: %s -- <cmd> [args...]\n", argv[0]);
        return 2;
    }

    const long min_mem_level  = env_long("GUARD_MIN_MEM_LEVEL", 10);
    const long crit_streak_n  = env_long("GUARD_CRIT_STREAK", 5);
    const long max_stall_ms   = env_long("GUARD_MAX_STALL_MS", 750);
    const long max_swap_rate  = env_long("GUARD_MAX_SWAP_RATE", 32768);
    const long max_sec        = env_long("GUARD_MAX_SEC", 0);
    const char *log_path      = getenv("GUARD_LOG");
    if (!log_path || !*log_path) {
        log_path = "./guard.log";
    }

    FILE *logf = fopen(log_path, "a");

    /* Best-effort self-protection so guard isn't paged out or starved under pressure */
    (void)mlockall(MCL_CURRENT | MCL_FUTURE);
    (void)setpriority(PRIO_PROCESS, 0, -10);

    uint64_t base_swapin = 0, base_swapout = 0;
    (void)read_vm_swaps(&base_swapin, &base_swapout);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = forward_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    pid_t child = fork();
    if (child < 0) {
        fprintf(stderr, "[guard] fork failed: %s\n", strerror(errno));
        if (logf) fclose(logf);
        return 1;
    }

    if (child == 0) {
        /* Reset priority and signal masks in child */
        (void)setpriority(PRIO_PROCESS, 0, 0);
        signal(SIGINT, SIG_DFL);
        signal(SIGTERM, SIG_DFL);
        execvp(argv[cmd_idx], &argv[cmd_idx]);
        fprintf(stderr, "[guard] execvp(%s) failed: %s\n", argv[cmd_idx], strerror(errno));
        _exit(127);
    }

    g_child_pid = child;

    char start_msg[256];
    snprintf(start_msg, sizeof(start_msg),
             "[guard] watching pid=%d max_sec=%ld base_swapin=%llu base_swapout=%llu",
             (int)child, max_sec,
             (unsigned long long)base_swapin, (unsigned long long)base_swapout);
    log_both(logf, start_msg);

    const uint64_t start_ms = monotonic_ms();
    uint64_t prev_tick_ms = start_ms;
    uint64_t win_start_ms = start_ms;
    uint64_t win_swapin = base_swapin;
    uint64_t win_swapout = base_swapout;

    long max_dt = 0;
    int min_lvl = 100;
    int max_press = 1;
    long crit_streak = 0;
    long stall_warn_streak = 0;
    long swap_rate_streak = 0;

    int exit_code = 0;
    const struct timespec sleep_ts = { .tv_sec = 0, .tv_nsec = 100000000L }; /* 100ms */

    for (;;) {
        nanosleep(&sleep_ts, NULL);

        int status = 0;
        pid_t w = waitpid(child, &status, WNOHANG);
        if (w == child) {
            uint64_t cur_in = base_swapin, cur_out = base_swapout;
            (void)read_vm_swaps(&cur_in, &cur_out);
            char done_msg[320];
            if (WIFEXITED(status)) {
                exit_code = WEXITSTATUS(status);
                snprintf(done_msg, sizeof(done_msg),
                         "[guard] pid=%d exited code=%d | max_dt=%ldms min_lvl=%d max_press=%d swap_in_delta=%llu swap_out_delta=%llu",
                         (int)child, exit_code, max_dt, min_lvl, max_press,
                         (unsigned long long)(cur_in - base_swapin),
                         (unsigned long long)(cur_out - base_swapout));
            } else if (WIFSIGNALED(status)) {
                int sig = WTERMSIG(status);
                exit_code = 128 + sig;
                snprintf(done_msg, sizeof(done_msg),
                         "[guard] pid=%d killed by signal=%d | max_dt=%ldms min_lvl=%d max_press=%d swap_in_delta=%llu swap_out_delta=%llu",
                         (int)child, sig, max_dt, min_lvl, max_press,
                         (unsigned long long)(cur_in - base_swapin),
                         (unsigned long long)(cur_out - base_swapout));
            }
            log_both(logf, done_msg);
            if (logf) fclose(logf);
            return exit_code;
        }

        const uint64_t now_ms = monotonic_ms();
        const long dt_ms = (long)(now_ms - prev_tick_ms);
        prev_tick_ms = now_ms;
        const long overrun_ms = dt_ms - 100;
        if (dt_ms > max_dt) max_dt = dt_ms;

        const int lvl = read_sysctl_int("kern.memorystatus_level", 100);
        const int press = read_sysctl_int("kern.memorystatus_vm_pressure_level", 1);
        if (lvl < min_lvl) min_lvl = lvl;
        if (press > max_press) max_press = press;

        uint64_t cur_in = base_swapin, cur_out = base_swapout;
        (void)read_vm_swaps(&cur_in, &cur_out);

        if (press >= 4) {
            crit_streak++;
        } else {
            crit_streak = 0;
        }

        if (overrun_ms > 300 && (press >= 2 || lvl <= 20)) {
            stall_warn_streak++;
        } else {
            stall_warn_streak = 0;
        }

        if (now_ms - win_start_ms >= 1000) {
            uint64_t d_pages = (cur_in - win_swapin) + (cur_out - win_swapout);
            if (max_swap_rate > 0 && d_pages > (uint64_t)max_swap_rate && (press >= 2 || lvl <= 18)) {
                swap_rate_streak++;
            } else {
                swap_rate_streak = 0;
            }
            win_start_ms = now_ms;
            win_swapin = cur_in;
            win_swapout = cur_out;
        }

        const char *trip_reason = NULL;
        char reason_buf[160];

        if (lvl <= min_mem_level) {
            snprintf(reason_buf, sizeof(reason_buf),
                     "hard memory floor reached (memorystatus_level <= %ld)", min_mem_level);
            trip_reason = reason_buf;
        } else if (crit_streak >= crit_streak_n) {
            snprintf(reason_buf, sizeof(reason_buf),
                     "sustained critical VM pressure (level >= 4 for %ld ticks)", crit_streak);
            trip_reason = reason_buf;
        } else if (max_stall_ms > 0 && overrun_ms > max_stall_ms) {
            snprintf(reason_buf, sizeof(reason_buf),
                     "scheduler stall overrun %ldms > %ldms", overrun_ms, max_stall_ms);
            trip_reason = reason_buf;
        } else if (stall_warn_streak >= 3) {
            snprintf(reason_buf, sizeof(reason_buf),
                     "repeated scheduler stalls (%ld ticks >300ms) under memory pressure", stall_warn_streak);
            trip_reason = reason_buf;
        } else if (swap_rate_streak >= 3) {
            snprintf(reason_buf, sizeof(reason_buf),
                     "sustained swap thrashing (>%ld pages/s for 3s under pressure)", max_swap_rate);
            trip_reason = reason_buf;
        } else if (max_sec > 0 && (long)((now_ms - start_ms) / 1000ULL) >= max_sec) {
            snprintf(reason_buf, sizeof(reason_buf),
                     "wall-clock limit reached (%lds)", max_sec);
            trip_reason = reason_buf;
        }

        if (trip_reason != NULL) {
            kill(child, SIGKILL);
            (void)waitpid(child, &status, 0);
            (void)read_vm_swaps(&cur_in, &cur_out);
            char trip_msg[512];
            snprintf(trip_msg, sizeof(trip_msg),
                     "[guard] TRIPPED: %s -> sent SIGKILL to pid=%d | max_dt=%ldms min_lvl=%d max_press=%d swap_in_delta=%llu swap_out_delta=%llu",
                     trip_reason, (int)child, max_dt, min_lvl, max_press,
                     (unsigned long long)(cur_in - base_swapin),
                     (unsigned long long)(cur_out - base_swapout));
            log_both(logf, trip_msg);
            if (logf) fclose(logf);
            return 137;
        }
    }
}
