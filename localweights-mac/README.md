# Qwen4-35B-A3B Disk-Streamed PLE + Apple Silicon 24 GB Setup

This branch adds zero-UBC-bloat disk streaming for Qwen4's large Per-Layer Embedding (PLE) table (`per_layer_token_embd.weight`) and opt-out of startup `POSIX_MADV_WILLNEED` bulk prefetch, plus a lightweight macOS memory/stall watchdog (`mem-guard`).

## What the patch adds

- **`LLAMA_PLE_DISK_STREAM=1`**: Skips allocating and `mmap()`ing a PLE-only shard (0 MiB RAM / 0 MiB macOS page cache). Opens the shard with `O_RDONLY`, `F_NOCACHE`, and `F_RDAHEAD=0`, and gathers + dequantizes requested rows on demand via an 8-thread `pread()` pool directly into the `ple_embd` input tensor.
- **`LLAMA_PLE_CACHE_MB=256`** *(default `0`)*: Optional strictly bounded direct-mapped userspace cache for hot PLE rows without touching the OS page cache.
- **`LLAMA_MMAP_NO_PREFETCH=1`**: Skips the startup `POSIX_MADV_WILLNEED` prefetch across `mmap()`ed model shards, preventing an upfront page-in spike when `-ncmoe` keeps MoE experts off GPU and `llama-moe-cache` streams misses via `F_NOCACHE` direct I/O (`LLAMA_MOE_CACHE_DIRECT_IO=1`).

## Build

```sh
cmake -B build
cmake --build build --target llama-server -j
clang -O2 -Wall -Wextra -o localweights-mac/mem-guard localweights-mac/mem-guard.c
```

## Run (24 GB Apple Silicon target)

Ensure both shard 1 and shard 2 (e.g. `IQ4_NL` PLE shard) are in the same directory, then:

```sh
MODEL_PATH=/path/to/Qwen4-35B-A3B-MTP-IMAT-IQ3-Q8nextn-00001-of-00002.gguf \
  ./localweights-mac/start-qwen4-iq3.sh
```

### Memory & Observed Throughput (M4 Pro 24 GB, 100k context)

- **Footprint:** ~9.0 GiB `llama-server` RSS (`2.29 GiB` trunk + `6.5 GiB` Metal MoE ClassLRU cache + `~0.9 GiB` `Q8_0` 100k KV + `256 MiB` PLE row cache + `595 MiB` MTP `blk.40`), `0 MiB` page-cache bloat from PLE.
- **Measured on `Qwen4-35B-A3B-MTP-IMAT-IQ3` + `IQ4_NL` PLE:** ~305 tok/s prompt prefill (`30,675` tokens in `100.35 s`) and ~40.1 tok/s sustained decode (`50.9 tok/s` peak bursts with `--spec-draft-n-max 3`).

## Watchdog (`mem-guard`)

Wraps `llama-server`, polls every `100ms`, and sends `SIGKILL` if macOS system responsiveness is threatened:
- `GUARD_MIN_MEM_LEVEL` (default `10`): `kern.memorystatus_level <= 10`
- `GUARD_CRIT_STREAK` (default `5`): `kern.memorystatus_vm_pressure_level >= 4` for 5 ticks
- `GUARD_MAX_STALL_MS` (default `750`): scheduler stall overrun `> 750ms` (or 3× `> 300ms` under pressure)
- `GUARD_MAX_SWAP_RATE` (default `32768`): swap pages/s threshold for 3s under pressure
- `GUARD_LOG` (default `./guard.log`): log destination

## Standalone Patch

`localweights-mac/ple-disk-stream.patch` contains the `src/` diff against `master` if you want to reapply it to a newer upstream checkout (`git apply localweights-mac/ple-disk-stream.patch`).
