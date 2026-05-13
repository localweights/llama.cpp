#include "speculative.h"
#include "tree-spec.h"

#include "common.h"
#include "ggml.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <iomanip>
#include <map>
#include <cinttypes>

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

const std::vector<enum common_speculative_type> common_speculative_types = {
    COMMON_SPECULATIVE_TYPE_NONE,
    COMMON_SPECULATIVE_TYPE_DRAFT,
    COMMON_SPECULATIVE_TYPE_EAGLE3,
    COMMON_SPECULATIVE_TYPE_MTP,
    COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,
    COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE
};

const std::map<std::string, enum common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft",         COMMON_SPECULATIVE_TYPE_DRAFT},
    {"eagle3",        COMMON_SPECULATIVE_TYPE_EAGLE3},
    {"mtp",           COMMON_SPECULATIVE_TYPE_MTP},
    {"ngram_simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram_map_k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram_map_k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram_mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram_cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

static bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const bool vocab_type_tgt = llama_vocab_type(vocab_tgt);
    LOG_DBG("%s: vocab_type tgt: %d\n", __func__, vocab_type_tgt);

    const bool vocab_type_dft = llama_vocab_type(vocab_dft);
    LOG_DBG("%s: vocab_type dft: %d\n", __func__, vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        LOG_WRN("%s: draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", __func__, vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        LOG_WRN("%s: draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                __func__,
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        LOG_WRN("%s: draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                __func__,
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            LOG_DBG("%s: draft model vocab must closely match target model to use speculation but ", __func__);
            LOG_DBG("target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                LOG_DBG("%s: draft model vocab must match target model to use speculation but ", __func__);
                LOG_DBG("token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

// Internal struct used by non-MTP speculative impls and ngram_cache/ngram_mod draft_one helpers.
// Not part of the public API (callers use the old single-seq common_speculative_draft/begin/accept).
struct common_speculative_draft_params {
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    int32_t n_max = -1;

    llama_pos   n_past;
    llama_token id_last;

    // prompts and results (pointers, owned by caller)
    const llama_tokens * prompt = nullptr;
    llama_tokens       * result = nullptr;
};

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq) : type(type), n_seq(n_seq) {}

    virtual ~common_speculative_impl() = default;

    // last_row: row index in t_h_pre_norm for the last token of the prefill ubatch
    //           belonging to this slot (-1 = use last row, i.e. single-slot case)
    virtual void begin(const llama_tokens & prompt, int32_t last_row = -1) = 0;

    virtual bool process(const llama_batch & batch) = 0;

    // last_accepted_row: row in t_h_pre_norm for the last accepted token; -1 = auto (last row)
    virtual void accept(uint16_t n_accepted, int32_t last_accepted_row = -1) = 0;

    virtual int32_t n_max(const common_params_speculative & params) const = 0;
    virtual int32_t n_min(const common_params_speculative & params) const = 0;

    // Clear any internal KV-cache state (e.g. ctx_mtp KV) so that a fresh
    // generation can start from position 0.  Called on slot eviction/reset.
    virtual void reset_kv() {}
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT, n_seq)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers = {
                COMMON_SAMPLER_TYPE_TOP_K,
            };

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        LOG_DBG("%s: vocab_cmpt = %d\n", __func__, vocab_cmpt);

        if (!vocab_cmpt) {
            LOG_ERR("%s: the target and draft vocabs are not compatible\n", __func__);

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            LOG_ERR("%s: n_seq mismatch: %d != %d\n", __func__, n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    ~common_speculative_impl_draft_simple() override {
        llama_batch_free(batch);
    }

    void begin(const llama_tokens & /*prompt*/, int32_t /*last_row*/ = -1) override {
    }

    bool process(const llama_batch & batch) override {
        auto * ctx_dft = params.ctx_dft;

        const int ret = llama_decode(ctx_dft, batch);

        if (ret != 0) {
            LOG_ERR("%s: failed to decode draft batch, ret = %d\n", __func__, ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            LOG_WRN("%s: llama_decode returned %d\n", __func__, ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                LOG_WRN("%s: llama_decode[%d] returned %d\n", __func__, i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(uint16_t /*n_accepted*/, int32_t /*last_accepted_row*/ = -1) override {
        // noop
    }

    int32_t n_max(const common_params_speculative & params) const override {
        return params.draft.n_max;
    }
    int32_t n_min(const common_params_speculative & params) const override {
        return params.draft.n_min;
    }
};

struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    //common_params_speculative_eagle3 params;

    common_speculative_impl_draft_eagle3(const common_params_speculative & /*params*/, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_EAGLE3, n_seq) {}

    void begin(const llama_tokens & /*prompt*/, int32_t /*last_row*/ = -1) override {
        // noop
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(
            const common_params_speculative & /*params*/,
            const llama_tokens & /*prompt_tgt*/,
            llama_token /*id_last*/,
            llama_tokens & /*draft_tokens*/) {
        // TODO: implement
    }

    void accept(uint16_t /*n_accepted*/, int32_t /*last_accepted_row*/ = -1) override {
        // noop
    }

    int32_t n_max(const common_params_speculative & params) const override {
        return params.draft.n_max;
    }
    int32_t n_min(const common_params_speculative & params) const override {
        return params.draft.n_min;
    }
};

struct common_speculative_state_mtp : public common_speculative_impl {
    llama_context  * ctx_tgt = nullptr;
    llama_context  * ctx_mtp = nullptr;
    llama_seq_id     seq_id  = 0;   // which trunk seq_id this slot drives

    llama_batch       batch;        // MTP draft batch (embedded tokens)
    llama_batch       tgt_batch;    // trunk verification batch (Phase C tree verify)
    common_sampler  * smpl = nullptr;
    int32_t           n_embd = 0;

    uint16_t last_n_drafted        = 0;
    int32_t  last_n_accepted       = -1;
    int32_t  last_accepted_row     = -1;            // output row index; -1 = single-slot fallback
    std::vector<float> last_h_vec;                  // copied hidden state from t_h_pre_norm at accept/begin time
    bool     last_h_valid          = false;         // true iff last_h_vec is fresh for the current draft cycle

    // Phase C tree verify: cached nodes and n_past from last tree draft.
    // Used to pass tree state to verify step within draft().
    std::vector<mtp_tree_node> tree_nodes;          // built by mtp_tree_draft(), consumed by mtp_tree_verify()
    llama_pos                  tree_n_past  = 0;    // trunk n_past at the time tree was built
    llama_token                tree_id_last = 0;    // id_last at the time tree was built

    // Phase D.1: direct-commit state.
    // After mtp_tree_verify(commit_to_slot=true), these record the result so
    // the server can skip re-decoding the accepted tokens.
    //   tree_n_committed >= 0  → last draft() call did D.1 commit with n_accepted tokens
    //   tree_correction        → the correction token from the tree verify
    int32_t     tree_n_committed  = -1;             // -1 = no commit pending
    llama_token tree_correction   = -1;             // correction token from last tree verify
    // Phase E.1 counter accounting:
    //   tree_n_drafted = total number of non-root nodes produced by the last
    //   mtp_tree_draft (all branches × depth, e.g. branching=2 depth=2 fully
    //   expanded → 4 + 2 = 6 nodes; with budget=4 → 4 nodes).  This is the
    //   correct denominator for "draft tokens generated" in tree mode.
    //   spec_draft.size() only reflects the accepted (chosen) path length.
    //   Reset to -1 on every draft() call; set whenever mtp_tree_draft runs.
    int32_t     tree_n_drafted    = -1;             // -1 = last draft was linear

    common_speculative_state_mtp(enum common_speculative_type type,
                                 llama_context * ctx_tgt,
                                 llama_context * ctx_mtp,
                                 llama_seq_id    seq_id = 0)
        : common_speculative_impl(type, 1), ctx_tgt(ctx_tgt), ctx_mtp(ctx_mtp), seq_id(seq_id) {
        GGML_ASSERT(ctx_tgt && ctx_mtp);
        const llama_model * model_mtp = llama_get_model(ctx_mtp);
        n_embd = llama_model_n_embd(model_mtp);

        {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 1;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            smpl = common_sampler_init(model_mtp, sparams);
        }

        // ctx_mtp is n_seq_max >= 1 (bumped for tree mode).
        // The seq_id here identifies which trunk slot owns this ctx_mtp.
        // Allocate batch with TREE_SPEC_MAX_BATCH capacity so the same batch
        // object can be reused for both the linear path (n_tokens=1) and the
        // tree-draft parallel expansion path (n_tokens=K).
        // n_seq_max=1 in the batch because each token specifies its own seq_id.
        static constexpr int32_t TREE_SPEC_MAX_BATCH = 64;
        batch = llama_batch_init(/*n_tokens=*/ TREE_SPEC_MAX_BATCH, /*embd=*/ n_embd, /*n_seq_max=*/ 1);
        batch.token = (llama_token *) malloc(sizeof(llama_token) * TREE_SPEC_MAX_BATCH);
        batch.n_tokens     = 1;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = 0; // ctx_mtp internal seq; always 0
        batch.logits[0]    = 1;

        // Trunk verification batch (Phase E.1): capacity = TREE_SPEC_MAX_BATCH + 1
        // (1 root probe under slot_seq + up to TREE_SPEC_MAX_BATCH tree nodes).
        // n_seq_max=2: each tree node lists [node_seq, slot_seq] so it attends to
        // both its own KV and the prompt (no per-path seq_cp needed).
        tgt_batch = llama_batch_init(/*n_tokens=*/ TREE_SPEC_MAX_BATCH + 1,
                                     /*embd=*/ 0, /*n_seq_max=*/ 2);

        llama_set_mtp(ctx_tgt, seq_id, ctx_mtp);
    }

    ~common_speculative_state_mtp() override {
        llama_set_mtp(ctx_tgt, seq_id, nullptr);
        llama_batch_free(batch);
        llama_batch_free(tgt_batch);
        common_sampler_free(smpl);
        if (ctx_mtp) {
            llama_free(ctx_mtp);
        }
    }

    void begin(const llama_tokens & prompt, int32_t last_row = -1) override {
        last_n_accepted   = -1;
        last_n_drafted    = 0;
        last_accepted_row = last_row; // fallback for single-slot path

        // Copy the hidden state from t_h_pre_norm at begin() time so draft()
        // has a stable h-vector even after subsequent trunk decodes.
        // Only do this for multi-slot (last_row >= 0); single-slot reads at draft() time.
        if (last_row >= 0) {
            ggml_tensor * src = llama_context_get_t_h_pre_norm(ctx_tgt);
            const int32_t n_rows = src ? (int32_t)src->ne[1] : 0;
            if (src && last_row < n_rows) {
                const size_t row_bytes = (size_t) n_embd * sizeof(float);
                last_h_vec.resize(n_embd);
                llama_synchronize(ctx_tgt);
                ggml_backend_tensor_get(src, last_h_vec.data(),
                                        (size_t) last_row * row_bytes, row_bytes);
                last_h_valid = true;
            } else {
                last_h_valid = false;
                LOG_DBG("%s: seq_id=%d begin() last_row=%d out of range [0,%d) — last_h_valid=false\n",
                        __func__, (int)seq_id, last_row, n_rows);
            }
        } else {
            last_h_valid = false; // single-slot: read directly from t_h_pre_norm in draft()
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_mtp), 0);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_mtp pos_max=%d < N-1=%d — "
                    "streaming hook may not be registered or not all prefill rows "
                    "have logits=true. Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    // process(): no-op for our per-slot MTP path. server-context dispatches
    // via draft() directly through tree-spec/linear paths. Upstream's
    // common_speculative_process() flow does not drive this state.
    bool process(const llama_batch & /*batch*/) override {
        return true;
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & draft_tokens) {
        GGML_UNUSED(prompt_tgt);
        draft_tokens.clear();

        // accept with no-accepts (i.e. 0 accepts) returns early, but we still need to remove from the MTP kv-cache
        // TODO: check if bug in other spec states
        // Phase D: reset tree commit state at start of each draft cycle.
        tree_n_committed = -1;
        tree_correction  = -1;
        // E.1 counter fix: reset tree node count; set below when tree_draft runs.
        tree_n_drafted   = -1;

        if (last_n_drafted > 0) {
            const int32_t n_to_drop = (int32_t) last_n_drafted - 1;
            if (n_to_drop > 0) {
                const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_mtp), 0);
                if (pos_max >= 0) {
                    const llama_pos drop_from = pos_max - n_to_drop + 1;
                    llama_memory_seq_rm(llama_get_memory(ctx_mtp), 0, drop_from, -1);
                }
            }
            last_n_drafted  = 0;
            last_n_accepted = 0;
        }

        const int32_t n_max     = std::max(1, params.draft.n_max);
        const size_t  row_bytes = (size_t) n_embd * sizeof(float);

        llama_token cond_tok = id_last;
        llama_pos   pos      = llama_memory_seq_pos_max(llama_get_memory(ctx_mtp), 0) + 1;

        // EAGLE-2 tree drafting (Phase D): parallel MTP forward + trunk verification
        // with direct KV commit (D.1) and per-leaf MTP KV (D.2).
        //
        // Phase D.1: after verify, accepted path KV is committed to slot_seq.
        //   The caller (server) needs only to decode the correction token rather
        //   than re-decoding the full accepted prefix.  The draft_tokens returned
        //   are the accepted tokens; the caller uses tree_correction as sampled.
        //
        // Phase D.2: each MTP path uses its own seq_id in ctx_mtp for "warm" KV.
        if (params.mtp.tree_branching > 1) {
            // Resolve root hidden state (same logic as the AR loop below)
            std::vector<float> root_h(n_embd, 0.0f);
            if (last_h_valid) {
                GGML_ASSERT((int32_t) last_h_vec.size() == n_embd);
                root_h = last_h_vec;
                last_h_valid = false;
            } else {
                ggml_tensor * src = llama_context_get_t_h_pre_norm(ctx_tgt);
                if (!src) {
                    LOG_WRN("%s: [tree] missing t_h_pre_norm; aborting tree draft\n", __func__);
                    return;
                }
                const int32_t n_rows = (int32_t) src->ne[1];
                int32_t src_row = n_rows - 1; // default: last row
                if (last_n_accepted >= 0 && last_accepted_row < 0) {
                    src_row = std::min(last_n_accepted, n_rows - 1);
                } else if (last_accepted_row >= 0) {
                    src_row = std::min(last_accepted_row, n_rows - 1);
                }
                src_row = std::max(src_row, 0);
                last_n_accepted   = -1;
                last_accepted_row = -1;
                root_h.resize(n_embd);
                llama_synchronize(ctx_tgt);
                ggml_backend_tensor_get(src, root_h.data(),
                                        (size_t) src_row * row_bytes, row_bytes);
            }

            mtp_tree_config cfg;
            cfg.branching = params.mtp.tree_branching;
            cfg.max_depth = params.mtp.tree_max_depth;
            cfg.max_nodes = params.mtp.tree_max_nodes;
            cfg.p_min     = params.mtp.tree_p_min;

            mtp_h_vecs h_vecs;
            tree_nodes.clear();
            tree_id_last = cond_tok;
            tree_n_past  = pos;  // MTP pos == trunk n_past (synchronized)

            // Phase D.2: pass n_seq_max_mtp so draft can assign per-leaf seq_ids.
            const uint32_t n_seq_max_mtp = llama_n_seq_max(ctx_mtp);

            llama_tokens path0_tokens; // fallback if verify fails
            const bool ok = mtp_tree_draft(ctx_mtp, batch, cfg, root_h,
                                           n_embd, cond_tok, pos,
                                           n_seq_max_mtp,
                                           tree_nodes, h_vecs, path0_tokens);
            if (!ok || tree_nodes.size() <= 1) {
                LOG_WRN("%s: [tree] mtp_tree_draft failed or empty tree; "
                        "falling back to 0 drafts\n", __func__);
                draft_tokens.clear();
                last_n_drafted    = 0;
                tree_n_committed  = -1;
                tree_correction   = -1;
                tree_n_drafted    = 0;
                return;
            }

            // E.1 counter fix: record TOTAL drafted node count (all branches × depth,
            // excluding root sentinel).  Used by server as the correct denominator
            // for n_draft_total — distinct from spec_draft.size() which is just the
            // accepted path length.  Example: branching=2 depth=2 max-nodes=4 →
            // tree_n_drafted = 4 (vs. accepted-path which is at most 2).
            tree_n_drafted = (int32_t) tree_nodes.size() - 1;

            // Phase E.1: run trunk verification with direct KV commit.
            // commit_to_slot=true: accepted path KV is committed to slot_seq by
            // mtp_tree_verify via llama_memory_seq_cp.  The server only needs to
            // decode the correction token (1 token) instead of the full accepted
            // prefix, eliminating the double-decode cost.
            const llama_seq_id slot_seq  = (llama_seq_id)seq_id;
            const llama_seq_id base_seq  = (llama_seq_id)(seq_id + 1);
            const uint32_t     n_seq_max = llama_n_seq_max(ctx_tgt);

            llama_tokens accepted;
            llama_token  correction = -1;
            const int32_t n_acc = mtp_tree_verify(
                ctx_tgt, tgt_batch, tree_nodes,
                tree_n_past, tree_id_last,
                slot_seq, base_seq, n_seq_max,
                /*commit_to_slot=*/ true,
                accepted, correction);

            if (accepted.empty() && correction < 0) {
                // Verify failed entirely — fall back to path-0 linear result (Phase B).
                LOG_WRN("%s: [tree] mtp_tree_verify returned empty; "
                        "falling back to path-0 (%d tokens)\n",
                        __func__, (int)path0_tokens.size());
                draft_tokens      = path0_tokens;
                tree_n_committed  = -1;
                tree_correction   = -1;
            } else {
                // Phase E.1: KV for positions [n_past .. n_past+n_acc] is now in slot_seq
                // when n_acc > 0 (D.1 commit fires only for n_accepted > 0).
                // draft_tokens = accepted tokens.
                draft_tokens.assign(accepted.begin(), accepted.end());
                tree_correction = correction;
                if (n_acc > 0) {
                    // D.1 committed; server skips re-decode of accepted tokens.
                    tree_n_committed = n_acc;
                    LOG_INF("%s: [tree E.1] accepted=%d correction=%d "
                            "(commit_to_slot=true, KV committed to slot_seq=%d)\n",
                            __func__, n_acc, (int)correction, (int)slot_seq);

                    // E.1 ctx_mtp sync.
                    //
                    // Problem: ctx_mtp seq 0 only has root forward at pos (pos_start).
                    // After E.1 commit, handle_mtp fires for correction at pos+n_acc+1,
                    // but ctx_mtp max=pos (gap of n_acc). pending_pos is stale from the
                    // last pre-draft decode. Result: pending_continues=false → n_out=0
                    // → ctx_mtp NOT updated for correction → ctx_mtp stuck at pos.
                    //
                    // Fix:
                    // 1. Copy accepted nodes' MTP KV (pos+1..pos+n_acc) from their
                    //    per-leaf mtp_seq_id to ctx_mtp seq 0.
                    // 2. Call llama_context_mtp_set_pending(ctx_tgt, slot_seq, pos+n_acc,
                    //    h_vec_of_last_accepted) to advance the hook's pending_pos so
                    //    handle_mtp sees consecutive positions at correction pos+n_acc+1.
                    //
                    // h_vec: ctx_mtp output h-state of the last accepted node (from h_vecs).
                    // This is an approximation of ctx_tgt's pre-norm h-state at that pos,
                    // but close enough for the draft model (slightly lower accept rate
                    // at most, which is acceptable for a correction token).
                    {
                        llama_memory_t mem_mtp = llama_get_memory(ctx_mtp);
                        int32_t  cur_ni = 0; // root sentinel
                        int32_t  last_ni = 0;
                        bool     mtp_sync_ok = true;
                        for (int32_t d = 0; d < n_acc; ++d) {
                            bool found = false;
                            for (int32_t ci : tree_nodes[cur_ni].children) {
                                if (tree_nodes[ci].verified) {
                                    const llama_seq_id msid = (llama_seq_id)tree_nodes[ci].mtp_seq_id;
                                    const llama_pos    mpos = pos + 1 + d;
                                    llama_memory_seq_cp(mem_mtp, msid, 0, mpos, mpos + 1);
                                    LOG_DBG("%s: [E.1 mtp-sync] depth=%d mtp_seq=%d pos=%d → seq0\n",
                                            __func__, d, (int)msid, (int)mpos);
                                    last_ni = ci;
                                    cur_ni  = ci;
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) {
                                LOG_WRN("%s: [E.1 mtp-sync] no verified node at depth=%d\n",
                                        __func__, d);
                                mtp_sync_ok = false;
                                break;
                            }
                        }
                        if (mtp_sync_ok) {
                            // Advance hook pending_pos to pos+n_acc so correction at
                            // pos+n_acc+1 will fire pending_continues=true in handle_mtp.
                            // h_vec = ctx_mtp output h-state of last accepted node.
                            const float * h_pending = (last_ni > 0 && last_ni < (int32_t)h_vecs.size())
                                ? h_vecs[last_ni].data() : nullptr;
                            llama_context_mtp_set_pending(ctx_tgt, (llama_seq_id)seq_id,
                                                          pos + n_acc,
                                                          h_pending, n_embd);
                            LOG_INF("%s: [tree E.1] ctx_mtp seq0 synced to pos %d, pending=%d\n",
                                    __func__, (int)(pos + n_acc), (int)(pos + n_acc));
                        }
                    }
                } else {
                    // n_acc==0: D.1 commit did not fire; fall through to normal path in server.
                    tree_n_committed = -1;
                    LOG_INF("%s: [tree E.1] accepted=0 correction=%d "
                            "(no commit; server uses normal path)\n",
                            __func__, (int)correction);
                }
            }

            // Tree MTP: ctx_mtp seq 0 has exactly 1 new position (root forward at
            // pos_start).  Per-leaf seq_ids (1..N) hold deeper positions and are
            // cleaned by the seq_rm loop at the start of mtp_tree_draft().
            // accept() computes: n_to_drop = last_n_drafted - 1.
            // With last_n_drafted=1 → n_to_drop=0 → pos_start kept (correct:
            // pos_start = id_last which is always in the committed context).
            last_n_drafted = 1;
            LOG_INF("%s: [tree E.1] last_n_drafted=1 (root-only MTP seq0, n_acc=%d)\n",
                    __func__, n_acc);
            return;
        }

        // auto-regressive loop for MTP
        for (int32_t k = 0; k < n_max; ++k) {
            if (k == 0) {
                // Use the hidden state captured at begin() or accept() time (multi-slot path).
                // For single-slot, read directly from t_h_pre_norm to avoid stale state.
                if (last_h_valid) {
                    GGML_ASSERT((int32_t) last_h_vec.size() == n_embd);
                    std::memcpy(batch.embd, last_h_vec.data(), row_bytes);
                    last_h_valid = false; // consume once — next draft() will re-check
                } else {
                    // Fallback: last_h_valid is false.
                    // This happens when:
                    //   (a) First draft() after single-slot begin() (last_row=-1 → no copy).
                    //   (b) draft() after a non-spec decode with no preceding accept().
                    //   (c) Second draft() call: last_h_valid consumed, no new accept() yet.
                    //
                    // We use the current t_h_pre_norm directly:
                    //   - If last_n_accepted >= 0 (just came from accept() which sets it),
                    //     t_h_pre_norm is from the spec verify batch and last_n_accepted is
                    //     the correct row for the last accepted / corrected token.
                    //   - Otherwise (last_n_accepted < 0 means accept() hasn't run yet or
                    //     last_n_accepted was reset), use the last row (most recent token).
                    //
                    // After using last_n_accepted/last_accepted_row, reset them to -1
                    // so that a second call (after a non-spec decode) falls back to last row.
                    ggml_tensor * src = llama_context_get_t_h_pre_norm(ctx_tgt);
                    if (!src) {
                        LOG_WRN("%s: missing t_h_pre_norm at k=0; stopping chain\n", __func__);
                        return;
                    }
                    const int32_t n_rows = (int32_t) src->ne[1];
                    if (n_rows <= 0) {
                        LOG_WRN("%s: t_h_pre_norm has 0 rows at k=0; stopping chain\n", __func__);
                        return;
                    }

                    int32_t src_row;
                    if (last_n_accepted >= 0 && last_accepted_row < 0) {
                        // Single-slot path: spec verify batch, use last_n_accepted as row.
                        src_row = std::min(last_n_accepted, n_rows - 1);
                    } else if (last_accepted_row >= 0) {
                        // Multi-slot or explicit row: use last_accepted_row if still valid.
                        src_row = std::min(last_accepted_row, n_rows - 1);
                    } else {
                        // No valid row hint: use last row (most recently decoded token).
                        src_row = n_rows - 1;
                    }
                    src_row = std::max(src_row, 0);
                    // Reset so that if draft() is called again without an intervening accept(),
                    // we fall through to the "last row" path (safe for non-spec decode state).
                    last_n_accepted   = -1;
                    last_accepted_row = -1;

                    llama_synchronize(ctx_tgt);
                    ggml_backend_tensor_get(src, batch.embd,
                                            (size_t) src_row * row_bytes, row_bytes);
                }
            } else {
                // for the AR path get the mtp_out from the mtp ctx
                ggml_tensor * src = llama_context_get_t_mtp_out(ctx_mtp);
                if (!src) {
                    LOG_WRN("%s: missing t_mtp_out at k=%d; stopping chain\n", __func__, k);
                    return;
                }
                const int32_t src_row = (int32_t) src->ne[1] - 1;
                llama_synchronize(ctx_mtp);
                ggml_backend_tensor_get(src, batch.embd,
                                        (size_t) src_row * row_bytes, row_bytes);
            }

            batch.token[0] = cond_tok;
            batch.pos[0]   = pos;

            // CUDA fix (H_N): drain prior ctx_mtp compute on cuda_ctx->stream() before
            // llama_decode dispatches new set_tensor on cudaStreamPerThread. Two streams
            // have no implicit ordering. Required for correct multi-step draft chain.
            llama_synchronize(ctx_mtp);
            const int32_t dec_rc = llama_decode(ctx_mtp, batch);
            if (dec_rc != 0) {
                LOG_WRN("%s: llama_decode rc=%d at k=%d (seq_id=%d, pos=%d, ctx_mtp=%p); stopping chain\n",
                        __func__, dec_rc, k, (int)seq_id, (int)pos, (void*)ctx_mtp);
                return;
            }

            const llama_token best = common_sampler_sample(smpl, ctx_mtp, 0);
            common_sampler_accept(smpl, best, /*accept_grammar=*/ false);
            draft_tokens.push_back(best);
            cond_tok = best;
            ++pos;
        }

        last_n_drafted = (uint16_t) draft_tokens.size();
    }

    void accept(uint16_t n_accepted, int32_t accepted_row = -1) override {
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_mtp), 0);
        const int32_t n_drafted_last = (int32_t) last_n_drafted;
        const int32_t n_to_drop = std::max(0, n_drafted_last - (int32_t) n_accepted - 1);
        last_accepted_row = accepted_row; // fallback for single-slot path

        // Copy the hidden state at acceptance time so draft() has a stable h-vector
        // that remains valid even after subsequent trunk decodes change t_h_pre_norm.
        // Only for multi-slot (accepted_row >= 0); single-slot reads at draft() time.
        if (accepted_row >= 0) {
            ggml_tensor * src = llama_context_get_t_h_pre_norm(ctx_tgt);
            if (src && accepted_row < (int32_t) src->ne[1]) {
                const size_t row_bytes = (size_t) n_embd * sizeof(float);
                last_h_vec.resize(n_embd);
                llama_synchronize(ctx_tgt);
                ggml_backend_tensor_get(src, last_h_vec.data(),
                                        (size_t) accepted_row * row_bytes, row_bytes);
                last_h_valid = true;
            } else {
                last_h_valid = false;
            }
        } else {
            last_h_valid = false; // single-slot: read directly from t_h_pre_norm in draft()
        }

        if (pos_max < 0) {
            last_n_accepted = (int32_t) n_accepted;
            return;
        }
        if (n_to_drop > 0) {
            const llama_pos drop_from = pos_max - n_to_drop + 1;
            llama_memory_seq_rm(llama_get_memory(ctx_mtp), /*seq_id=*/ 0,
                                /*p0=*/ drop_from, /*p1=*/ -1);
        }
        last_n_drafted = 0;
        last_n_accepted = (int32_t) n_accepted;
    }

    int32_t n_max(const common_params_speculative & params) const override {
        return std::max(1, params.draft.n_max);
    }

    int32_t n_min(const common_params_speculative & params) const override {
        return std::max(1, params.draft.n_min);
    }

    void reset_kv() override {
        // Clear the entire MTP KV so the next request starts from position 0.
        // Called on slot eviction / prompt_clear to prevent the re-prefill guard
        // in handle_mtp_for_seq from silently skipping the new request's prefill.
        if (ctx_mtp) {
            llama_memory_seq_rm(llama_get_memory(ctx_mtp), /*seq_id=*/ 0, /*p0=*/ 0, /*p1=*/ -1);
            LOG_DBG("%s: cleared ctx_mtp KV (seq_id=%d)\n", __func__, (int)seq_id);
        }
        last_n_drafted    = 0;
        last_n_accepted   = -1;
        last_accepted_row = -1;
        last_h_valid      = false;
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq)
        , params(params.ngram_simple)
        , config(config) {}

    void begin(const llama_tokens & /*prompt*/, int32_t /*last_row*/ = -1) override {
        // noop
    }

    bool process(const llama_batch & /*batch*/) override {
        return true;
    }

    void draft(
            const common_params_speculative & /*params*/,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) {
        result = common_ngram_simple_draft(config, prompt_tgt, id_last);
    }

    void accept(uint16_t /*n_accepted*/, int32_t /*last_accepted_row*/ = -1) override {
        // noop
    }

    int32_t n_max(const common_params_speculative & params) const override {
        return (int32_t) params.ngram_simple.size_m;
    }
    int32_t n_min(const common_params_speculative & /*params*/) const override {
        return 0;
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_params_speculative & params,
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, n_seq)
        , params(params.ngram_map_k) {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }
    }

    void begin(const llama_tokens & prompt, int32_t /*last_row*/ = -1) override {
        if (!config.empty()) {
            common_ngram_map_begin(config[0], prompt);
        }
    }

    bool process(const llama_batch & /*batch*/) override {
        return true;
    }

    void draft(
            const common_params_speculative & /*params*/,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) {
        if (!config.empty()) {
            common_ngram_map_draft(config[0], prompt_tgt, id_last, result);
        }
    }

    void accept(uint16_t n_accepted, int32_t /*last_accepted_row*/ = -1) override {
        if (!config.empty()) {
            common_ngram_map_accept(config[0], n_accepted);
        }
    }

    int32_t n_max(const common_params_speculative & params) const override {
        return (int32_t) params.ngram_map_k.size_m;
    }
    int32_t n_min(const common_params_speculative & /*params*/) const override {
        return 0;
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n‑gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        LOG_INF("%s: initialized ngram_mod with n_match=%d, size=%zu (%.3f MB)\n", __func__,
                this->params.n_match, mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            LOG_WRN("%s: ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", __func__, this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(const llama_tokens & prompt, int32_t /*last_row*/ = -1) override {
        auto & sinfo = sinfos[0];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        LOG_INF("%s: ngram_mod occupancy = %zu/%zu (%.2f)\n", __func__, mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            LOG_WRN("%s: ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", __func__, f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n‑gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const llama_batch & /*batch*/) override {
        return true;
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) {
        // use seq_id=0 (single-slot); fill dparams compatible shim
        common_speculative_draft_params dp;
        dp.id_last = id_last;
        dp.n_past  = (llama_pos) prompt_tgt.size();
        dp.n_max   = params.ngram_mod.n_max;
        dp.prompt  = &prompt_tgt;
        dp.result  = &result;
        draft_one(0, dp);
    }

    void accept(uint16_t n_accepted, int32_t /*last_accepted_row*/ = -1) override {
        auto & sinfo = sinfos[0];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.5) {
                sinfo.n_low++;
                if (sinfo.n_low >= 3) {
                    if (verbose) {
                        LOG_WRN("%s: low acceptance streak (%d) – resetting ngram_mod\n", __func__, sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }

    int32_t n_max(const common_params_speculative & params) const override {
        return params.ngram_mod.n_max;
    }
    int32_t n_min(const common_params_speculative & params) const override {
        return params.ngram_mod.n_min;
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    bool save_dynamic;
    bool save_static;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft,
            const std::string & path_static,
            const std::string & path_dynamic,
            bool save_dynamic,
            bool save_static)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq)
        , params(params.ngram_cache)
        , n_draft(n_draft)
        , save_dynamic(save_dynamic)
        , save_static(save_static)
    {
        sinfos.resize(n_seq);

        if (!path_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(path_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (...) {
                LOG_ERR("failed to open static lookup cache: %s", path_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!path_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(path_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (...) {
                LOG_ERR("failed to open dynamic lookup cache: %s", path_dynamic.c_str());
                GGML_ABORT("Couldn't read dynamic lookup cache");
            }
        }
    }

    void begin(const llama_tokens & /*prompt*/, int32_t /*last_row*/ = -1) override {
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        if (sinfo.cache_size < prompt.size() + 1) {
            llama_tokens tokens_new;
            tokens_new.reserve(prompt.size() + 1 - sinfo.cache_size);
            for (size_t j = sinfo.cache_size; j < prompt.size(); ++j) {
                tokens_new.push_back(prompt[j]);
            }
            tokens_new.push_back(dparams.id_last); // add the last token

            // Update context ngram cache with new dparams.prompt:
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    tokens_new, tokens_new.size(), false);
            sinfo.cache_size = prompt.size() + 1;
        }

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const llama_batch & /*batch*/) override {
        return true;
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) {
        common_speculative_draft_params dp;
        dp.id_last = id_last;
        dp.n_past  = (llama_pos) prompt_tgt.size();
        dp.n_max   = params.draft.n_max;
        dp.prompt  = &prompt_tgt;
        dp.result  = &result;
        draft_one(0, dp);
    }

    void accept(uint16_t /*n_accepted*/, int32_t /*last_accepted_row*/ = -1) override {
        // noop
    }

    int32_t n_max(const common_params_speculative & params) const override {
        return params.draft.n_max;
    }
    int32_t n_min(const common_params_speculative & /*params*/) const override {
        return 0;
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static common_speculative_impl_ngram_cache create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq,
        const std::string & path_static,
        const std::string & path_dynamic) {
    uint16_t n_draft = 8; // TODO get from config?

    // TODO bool param in common/common.h to set save_static/save_dynamic?
    bool save_static = false;
    bool save_dynamic = false;

    common_speculative_impl_ngram_cache state(config.params, n_seq, n_draft, path_static, path_dynamic, save_static, save_dynamic);

    return state;
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT:         return "draft";
        case COMMON_SPECULATIVE_TYPE_EAGLE3:        return "eagle3";
        case COMMON_SPECULATIVE_TYPE_MTP:           return "mtp";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram_simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram_map_k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram_map_k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram_mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram_cache";
        default:                                    return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(
        common_params_speculative & params,
        llama_context             * ctx_tgt) {
    // NOTE: n_seq=1 per slot (server creates one spec per slot)
    const uint32_t n_seq = 1;

    llama_context * ctx_mtp = nullptr;
    if (params.types.size() == 1 && params.types[0] == COMMON_SPECULATIVE_TYPE_MTP) {
        ctx_mtp = llama_init_from_model(params.mtp.model, params.mtp.cparams);
        if (ctx_mtp == nullptr) {
            LOG_ERR("%s", "failed to create MTP context\n");
            return nullptr;
        }
    }
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        bool has_draft_model_path = !params.draft.mparams.path.empty();

        bool has_draft_simple = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT));
        // bool has_mtp = false; // TODO: add MTP here
        bool has_draft_eagle3 = false; // TODO PR-18039: if params.speculative.eagle3
        bool has_mtp = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_MTP));

        bool has_ngram_cache   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_CACHE));
        bool has_ngram_simple  = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE));
        bool has_ngram_map_k   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K));
        bool has_ngram_map_k4v = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V));
        bool has_ngram_mod     = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MOD));

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 9);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        if (has_ngram_simple) {
            // This implementation can guess a lot of tokens without any draft model.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, params));
        }
        if (has_ngram_map_k) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, params));
        }
        if (has_ngram_map_k4v) {
            // This implementation can guess tokens with high acceptance rate but is more expensive.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, params));
        }
        if (has_ngram_mod) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, params));
        }
        if (has_ngram_cache) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, params));
        }
        if (has_draft_simple) {
            if (!has_draft_model_path) {
                LOG_WRN("%s: draft model is not specified - cannot use 'draft' type\n", __func__);
                has_draft_simple = false;
            }
        } else if (has_draft_model_path) {
            LOG_WRN("%s: draft model is specified but 'draft' speculative type is not explicitly enabled - enabling it\n", __func__);
            has_draft_simple = true;
        }

        if (has_draft_simple) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT, params));
        }
        // TODO: add MTP here
        if (has_draft_eagle3) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_EAGLE3, params));
        }
        if (has_mtp) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_MTP, params));
        }
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(config.type).c_str());
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_MTP: {
                impls.push_back(std::make_unique<common_speculative_state_mtp>(
                    config.type, ctx_tgt, ctx_mtp, params.mtp.seq_id));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            config.params, get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                auto state = create_state_ngram_cache(
                        config, n_seq,
                        params.ngram_cache.lookup_cache_static,
                        params.ngram_cache.lookup_cache_dynamic);
                impls.push_back(std::make_unique<common_speculative_impl_ngram_cache>(state));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        LOG_WRN("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    auto * result = new common_speculative {
        /* .dparams   = */ common_speculative_draft_params_vec(n_seq),
        /* .impls     = */ std::move(impls),
        /* .impl_last = */ std::vector<common_speculative_impl *>(n_seq, nullptr)
    };

    return result;
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

void common_speculative_begin(common_speculative * spec, const llama_tokens & prompt, int32_t last_row) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(prompt, last_row);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const llama_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

void common_speculative_accept(common_speculative * spec, uint16_t n_accepted, int32_t last_accepted_row) {
    if (n_accepted == 0 && last_accepted_row < 0) {
        return;
    }

    // Find the last used impl. impl_last[0] covers single-seq (slot-scoped) usage.
    common_speculative_impl * impl = spec->impl_last.empty() ? nullptr : spec->impl_last[0];

    GGML_ASSERT(impl);

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);
        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(n_accepted, last_accepted_row);
        impl->n_call_accept++;
    }
}

int32_t common_speculative_n_max(const common_speculative * spec, const common_params_speculative & params) {
    if (spec == nullptr) {
        return 0;
    }

    int32_t n_max = 0;
    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, impl->n_max(params));
    }

    return n_max;
}

int32_t common_speculative_n_min(const common_speculative * spec, const common_params_speculative & params) {
    if (spec == nullptr) {
        return 0;
    }

    int32_t n_min = 0;
    for (const auto & impl : spec->impls) {
        n_min = std::max(n_min, impl->n_min(params));
    }

    return n_min;
}

void common_speculative_reset_kv(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->reset_kv();
    }
}

// Phase D.1: query tree-commit state from the active MTP impl.
static const common_speculative_state_mtp * get_active_mtp(const common_speculative * spec) {
    if (!spec) return nullptr;
    // find first mtp impl
    for (const auto & i : spec->impls) {
        if (i->type == COMMON_SPECULATIVE_TYPE_MTP) {
            return static_cast<const common_speculative_state_mtp *>(i.get());
        }
    }
    return nullptr;
}

int32_t common_speculative_tree_n_committed(const common_speculative * spec) {
    const auto * mtp = get_active_mtp(spec);
    return mtp ? mtp->tree_n_committed : -1;
}

llama_token common_speculative_tree_correction(const common_speculative * spec) {
    const auto * mtp = get_active_mtp(spec);
    return mtp ? mtp->tree_correction : (llama_token)-1;
}

int32_t common_speculative_tree_n_drafted(const common_speculative * spec) {
    const auto * mtp = get_active_mtp(spec);
    return mtp ? mtp->tree_n_drafted : -1;
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        LOG_INF("statistics %s: #calls(b,g,a) = %zu %zu %zu, #gen drafts = %zu, #acc drafts = %zu, #gen tokens = %zu, #acc tokens = %zu%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_perf.c_str());
    }
}
