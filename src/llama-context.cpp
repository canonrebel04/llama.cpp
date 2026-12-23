#include "llama-context.h"
#include "llama-staged-input.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-stream-config.h"
#include "llama-memory.h"
#include "llama-memory-recurrent.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-kv-cache-msa.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include "../ggml/src/ggml-backend-moe-cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <unordered_map>

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (moe_cache != nullptr) {
            for (const ggml_tensor * cached : moe_cache->get_experts_all(w)) {
                forward.emplace(cached, t);
            }
        }
    }
    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_DRAFT  : return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

static uint64_t graph_execution_next_owner_namespace() {
    static std::atomic<uint64_t> next_namespace { 1 };
    const uint64_t result = next_namespace.fetch_add(1, std::memory_order_relaxed);
    GGML_ASSERT(result != 0);
    return result;
}

static bool backend_supports_required_grouped_execution(ggml_backend_t backend) {
    if (backend == nullptr) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto * fn = reg != nullptr ? reinterpret_cast<ggml_backend_required_grouped_execution_supported_t>(
        ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_REQUIRED_GROUPED_EXECUTION_SUPPORTED_PROC_NAME)) : nullptr;
    return fn != nullptr && fn(backend);
}

static bool is_moe_cached_tensor(const ggml_tensor * tensor) {
    if (!tensor || !tensor->buffer) {
        return false;
    }
    auto * buft = ggml_backend_buffer_get_type(tensor->buffer);
    auto * dev  = ggml_backend_buft_get_device(buft);
    auto * reg  = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto * fn   = reg ? reinterpret_cast<ggml_backend_moe_cache_is_buffer_type_t>(
                            ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_MOE_CACHE_IS_BUFFER_TYPE_PROC_NAME)) :
                        nullptr;
    return fn && fn(buft);
}

static bool graph_supports_required_grouped_execution(ggml_backend_sched_t sched, ggml_cgraph * gf) {
    bool                               participating = false;
    std::unordered_set<ggml_backend_t> checked;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        auto * node = ggml_graph_node(gf, i);
        // Splitting can replace a cached bank with a transfer tensor. Check every MMID owner.
        if (node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        participating = true;
        auto * owner  = ggml_backend_sched_get_tensor_backend(sched, node);
        if (checked.insert(owner).second && !backend_supports_required_grouped_execution(owner)) {
            return false;
        }
    }
    return participating;
}

static uint32_t required_grouped_execution_flags(uint32_t cache_slots, bool backend_supported) {
    return cache_slots > 0 && backend_supported ?
        GGML_GRAPH_EXECUTION_CERTIFICATE_FLAG_REQUIRED_GROUPED : GGML_GRAPH_EXECUTION_CERTIFICATE_FLAG_NONE;
}

static bool ubatch_has_independent_rows(const llama_ubatch & ubatch) {
    if (ubatch.n_tokens == 0 || ubatch.n_seq_tokens != 1 ||
            ubatch.n_seqs != ubatch.n_tokens || ubatch.n_seqs_unq != ubatch.n_tokens ||
            ubatch.n_seq_id == nullptr || ubatch.seq_id == nullptr || ubatch.seq_id_unq == nullptr) {
        return false;
    }

    for (uint32_t row = 0; row < ubatch.n_tokens; ++row) {
        if (ubatch.n_seq_id[row] != 1 || ubatch.seq_id[row] == nullptr) {
            return false;
        }
        const llama_seq_id row_id = ubatch.seq_id[row][0];
        bool listed = false;
        for (uint32_t seq = 0; seq < ubatch.n_seqs_unq; ++seq) {
            listed = listed || ubatch.seq_id_unq[seq] == row_id;
        }
        if (!listed) {
            return false;
        }
        for (uint32_t previous = 0; previous < row; ++previous) {
            if (ubatch.seq_id[previous][0] == row_id) {
                return false;
            }
        }
    }

    return true;
}

struct llama_graph_execution_intent {
    uint32_t domain = GGML_GRAPH_EXECUTION_DOMAIN_INVALID;
    uint32_t row_semantics = GGML_GRAPH_EXECUTION_ROW_SEMANTICS_INVALID;
    uint32_t verification_span = 0;
};

static bool verification_position_matches(llama_pos first, uint32_t offset, llama_pos current) {
    if (offset > (uint64_t) std::numeric_limits<llama_pos>::max() ||
            first > std::numeric_limits<llama_pos>::max() - (llama_pos) offset) {
        return false;
    }
    return current == first + (llama_pos) offset;
}

static bool batch_has_independent_rows(const llama_batch & batch) {
    if (batch.n_tokens <= 0 || batch.pos == nullptr || batch.n_seq_id == nullptr || batch.seq_id == nullptr) {
        return false;
    }
    for (int32_t row = 0; row < batch.n_tokens; ++row) {
        if (batch.n_seq_id[row] != 1 || batch.seq_id[row] == nullptr || batch.seq_id[row][0] < 0 ||
                batch.seq_id[row][0] >= LLAMA_MAX_SEQ) {
            return false;
        }
        for (int32_t previous = 0; previous < row; ++previous) {
            if (batch.seq_id[previous][0] == batch.seq_id[row][0]) {
                return false;
            }
        }
    }
    return true;
}

static bool batch_has_sequential_spans(const llama_batch & batch) {
    if (batch.n_tokens <= 0 || batch.pos == nullptr || batch.n_seq_id == nullptr || batch.seq_id == nullptr) {
        return false;
    }
    std::array<uint8_t, LLAMA_MAX_SEQ> seen = {};
    llama_seq_id current_seq = -1;
    llama_pos current_pos = 0;
    for (int32_t row = 0; row < batch.n_tokens; ++row) {
        if (batch.n_seq_id[row] != 1 || batch.seq_id[row] == nullptr) {
            return false;
        }
        const llama_seq_id seq_id = batch.seq_id[row][0];
        if (seq_id < 0 || seq_id >= LLAMA_MAX_SEQ) {
            return false;
        }
        if (seq_id != current_seq) {
            if (seen[seq_id]) {
                return false;
            }
            seen[seq_id] = 1;
            current_seq = seq_id;
        } else if (!verification_position_matches(current_pos, 1, batch.pos[row])) {
            return false;
        }
        current_pos = batch.pos[row];
    }
    return true;
}

static uint32_t speculative_batch_row_semantics(const llama_batch & batch) {
    if (batch_has_independent_rows(batch)) {
        return GGML_GRAPH_EXECUTION_ROW_SEMANTICS_INDEPENDENT;
    }
    if (batch_has_sequential_spans(batch)) {
        return GGML_GRAPH_EXECUTION_ROW_SEMANTICS_SEQUENTIAL;
    }
    return GGML_GRAPH_EXECUTION_ROW_SEMANTICS_INVALID;
}

static uint32_t speculative_execution_domain(llama_context_type context_type) {
    switch (context_type) {
        case LLAMA_CONTEXT_TYPE_DRAFT: return GGML_GRAPH_EXECUTION_DOMAIN_DRAFT;
        case LLAMA_CONTEXT_TYPE_MTP:   return GGML_GRAPH_EXECUTION_DOMAIN_MTP;
        case LLAMA_CONTEXT_TYPE_DEFAULT: break;
    }
    return GGML_GRAPH_EXECUTION_DOMAIN_INVALID;
}

static llama_speculative_execution_policy speculative_execution_policy_for(
        llama_context_type context_type,
        const llama_batch & batch,
        uint32_t cache_slots,
        bool backend_supported) {
    llama_speculative_execution_policy result;
    result.domain = speculative_execution_domain(context_type);
    if (result.domain == GGML_GRAPH_EXECUTION_DOMAIN_INVALID) {
        return result;
    }
    result.flags = required_grouped_execution_flags(cache_slots, backend_supported);
    if (cache_slots == 0) {
        return result;
    }
    result.row_semantics = speculative_batch_row_semantics(batch);
    if (result.row_semantics == GGML_GRAPH_EXECUTION_ROW_SEMANTICS_INVALID) {
        result.fail_closed = result.flags == GGML_GRAPH_EXECUTION_CERTIFICATE_FLAG_REQUIRED_GROUPED;
        return result;
    }
    result.preserve_intent = true;
    return result;
}

static bool batch_init_with_speculative_execution_policy(
        llama_batch_allocr & balloc,
        llama_context_type context_type,
        const llama_batch_ext & batch,
        const llama_vocab & vocab,
        bool output_all,
        uint32_t cache_slots,
        bool backend_supported,
        llama_speculative_execution_policy * policy,
        uint32_t atomic_span = 0) {
    if (!balloc.init(batch, vocab, output_all, atomic_span)) {
        return false;
    }
    if (policy != nullptr) {
        *policy = speculative_execution_policy_for(
            context_type, balloc.get_batch(), cache_slots, backend_supported);
    }
    return true;
}

static bool target_verification_intent_valid(
        const llama_decode_execution_intent * intent,
        const llama_batch_ext & batch,
        llama_graph_execution_intent & execution) {
    if (intent == nullptr || intent->magic != LLAMA_DECODE_EXECUTION_INTENT_MAGIC ||
            intent->abi_version != LLAMA_DECODE_EXECUTION_INTENT_VERSION ||
            intent->struct_size != sizeof(*intent) || intent->type != LLAMA_DECODE_EXECUTION_INTENT_TARGET_VERIFICATION ||
            intent->flags != LLAMA_DECODE_EXECUTION_INTENT_FLAG_NONE || intent->verification_span <= 1 ||
            batch.tokens.empty() || batch.tokens.size() % intent->verification_span != 0) {
        return false;
    }
    for (uint64_t value : intent->reserved) {
        if (value != 0) {
            return false;
        }
    }

    std::array<uint8_t, LLAMA_MAX_SEQ> seen = {};
    for (size_t first = 0; first < batch.tokens.size(); first += intent->verification_span) {
        const auto & head = batch.tokens[first];
        if (head.seq_ids.size() != 1) {
            return false;
        }
        const llama_seq_id seq_id = *head.seq_ids.begin();
        if (seq_id < 0 || seq_id >= LLAMA_MAX_SEQ || seq_id >= batch.n_seq_max || seen[seq_id]) {
            return false;
        }
        seen[seq_id] = 1;
        for (uint32_t offset = 0; offset < intent->verification_span; ++offset) {
            const auto & row = batch.tokens[first + offset];
            if (row.id == LLAMA_TOKEN_NULL || row.has_embd || row.has_state ||
                    row.embd_row >= 0 || row.state_row >= 0 || row.span != 0 ||
                    row.seq_ids.size() != 1 || *row.seq_ids.begin() != seq_id ||
                    !verification_position_matches(head.pos[0], offset, row.pos[0]) || !row.output) {
                return false;
            }
        }
    }

    execution.domain = GGML_GRAPH_EXECUTION_DOMAIN_MAIN;
    execution.row_semantics = GGML_GRAPH_EXECUTION_ROW_SEMANTICS_SPECULATIVE;
    execution.verification_span = intent->verification_span;
    return true;
}

static bool ubatch_has_target_verification_spans(const llama_ubatch & ubatch, uint32_t span) {
    if (span <= 1 || ubatch.n_tokens == 0 || ubatch.n_tokens % span != 0 || ubatch.token == nullptr ||
            ubatch.embd != nullptr || ubatch.pos == nullptr || ubatch.output == nullptr || ubatch.n_seq_id == nullptr ||
            ubatch.seq_id == nullptr || ubatch.seq_id_unq == nullptr || ubatch.n_seqs_unq != ubatch.n_tokens / span) {
        return false;
    }
    // Unified KV caches use flat ubatches; recurrent caches use equal-sequence
    // ubatches. Certify the actual rows instead of assuming either packing layout.
    std::array<uint8_t, LLAMA_MAX_SEQ> listed = {};
    for (uint32_t sequence = 0; sequence < ubatch.n_seqs_unq; ++sequence) {
        const llama_seq_id seq_id = ubatch.seq_id_unq[sequence];
        if (seq_id < 0 || seq_id >= LLAMA_MAX_SEQ || listed[seq_id]) {
            return false;
        }
        listed[seq_id] = 1;
    }
    for (uint32_t first = 0; first < ubatch.n_tokens; first += span) {
        if (ubatch.n_seq_id[first] != 1 || ubatch.seq_id[first] == nullptr) {
            return false;
        }
        const llama_seq_id seq_id = ubatch.seq_id[first][0];
        if (seq_id < 0 || seq_id >= LLAMA_MAX_SEQ || !listed[seq_id]) {
            return false;
        }
        listed[seq_id] = 0;
        for (uint32_t offset = 0; offset < span; ++offset) {
            const uint32_t row = first + offset;
            if (ubatch.n_seq_id[row] != 1 || ubatch.seq_id[row] == nullptr || ubatch.seq_id[row][0] != seq_id ||
                    !verification_position_matches(ubatch.pos[first], offset, ubatch.pos[row]) || !ubatch.output[row]) {
                return false;
            }
        }
    }
    return true;
}

static bool ubatch_has_speculative_independent_rows(const llama_ubatch & ubatch) {
    return ubatch_has_independent_rows(ubatch) && ubatch.n_seqs == ubatch.n_tokens &&
        ubatch.n_seqs_unq == ubatch.n_tokens && ubatch.n_seq_tokens == 1;
}

static bool ubatch_has_speculative_sequential_spans(const llama_ubatch & ubatch) {
    if (ubatch.n_tokens == 0 || ubatch.pos == nullptr || ubatch.n_seq_id == nullptr || ubatch.seq_id == nullptr ||
            ubatch.seq_id_unq == nullptr || ubatch.n_seqs_unq == 0 || ubatch.n_seqs_unq > ubatch.n_tokens) {
        return false;
    }
    std::array<uint8_t, LLAMA_MAX_SEQ> listed = {};
    for (uint32_t sequence = 0; sequence < ubatch.n_seqs_unq; ++sequence) {
        const llama_seq_id seq_id = ubatch.seq_id_unq[sequence];
        if (seq_id < 0 || seq_id >= LLAMA_MAX_SEQ || listed[seq_id]) {
            return false;
        }
        listed[seq_id] = 1;
    }
    std::array<uint8_t, LLAMA_MAX_SEQ> seen = {};
    llama_seq_id current_seq = -1;
    llama_pos current_pos = 0;
    uint32_t n_spans = 0;
    for (uint32_t row = 0; row < ubatch.n_tokens; ++row) {
        if (ubatch.n_seq_id[row] != 1 || ubatch.seq_id[row] == nullptr) {
            return false;
        }
        const llama_seq_id seq_id = ubatch.seq_id[row][0];
        if (seq_id < 0 || seq_id >= LLAMA_MAX_SEQ || !listed[seq_id]) {
            return false;
        }
        if (seq_id != current_seq) {
            if (seen[seq_id]) {
                return false;
            }
            seen[seq_id] = 1;
            current_seq = seq_id;
            ++n_spans;
        } else if (!verification_position_matches(current_pos, 1, ubatch.pos[row])) {
            return false;
        }
        current_pos = ubatch.pos[row];
    }
    return n_spans == ubatch.n_seqs_unq;
}

static bool ubatch_matches_graph_execution_intent(
        llama_context_type context_type,
                  uint32_t cache_slots,
      const llama_ubatch & ubatch,
      const llama_graph_execution_intent & execution_intent) {
    if (execution_intent.domain == GGML_GRAPH_EXECUTION_DOMAIN_MAIN) {
        return context_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
            execution_intent.row_semantics == GGML_GRAPH_EXECUTION_ROW_SEMANTICS_SPECULATIVE &&
            ubatch_has_target_verification_spans(ubatch, execution_intent.verification_span);
    }
    if (execution_intent.domain == GGML_GRAPH_EXECUTION_DOMAIN_DRAFT ||
            execution_intent.domain == GGML_GRAPH_EXECUTION_DOMAIN_MTP) {
        return execution_intent.domain == speculative_execution_domain(context_type) && cache_slots > 0 &&
            ((execution_intent.row_semantics == GGML_GRAPH_EXECUTION_ROW_SEMANTICS_INDEPENDENT &&
                ubatch_has_speculative_independent_rows(ubatch)) ||
             (execution_intent.row_semantics == GGML_GRAPH_EXECUTION_ROW_SEMANTICS_SEQUENTIAL &&
                ubatch_has_speculative_sequential_spans(ubatch)));
    }
    return false;
}

uint32_t llama_speculative_grouped_intent_test_access::classify_batch(const llama_batch & batch) {
    return speculative_batch_row_semantics(batch);
}

bool llama_speculative_grouped_intent_test_access::matches_ubatch(
        const llama_ubatch & ubatch,
        uint32_t row_semantics) {
    return matches_ubatch(LLAMA_CONTEXT_TYPE_MTP, ubatch, row_semantics);
}

bool llama_speculative_grouped_intent_test_access::matches_ubatch(
        llama_context_type context_type,
        const llama_ubatch & ubatch,
        uint32_t row_semantics) {
    llama_graph_execution_intent execution_intent;
    execution_intent.domain = speculative_execution_domain(context_type);
    execution_intent.row_semantics = row_semantics;
    return ubatch_matches_graph_execution_intent(context_type, 1, ubatch, execution_intent);
}

bool llama_speculative_grouped_intent_test_access::backend_supported(ggml_backend_t backend) {
    return backend_supports_required_grouped_execution(backend);
}

bool llama_speculative_grouped_intent_test_access::graph_supported(ggml_backend_sched_t sched, ggml_cgraph * gf) {
    return graph_supports_required_grouped_execution(sched, gf);
}

uint32_t llama_speculative_grouped_intent_test_access::flags(uint32_t cache_slots, bool backend_supported) {
    return required_grouped_execution_flags(cache_slots, backend_supported);
}

llama_speculative_execution_policy llama_speculative_grouped_intent_test_access::policy(
        const llama_batch & batch,
        uint32_t cache_slots,
        bool backend_supported) {
    return policy(LLAMA_CONTEXT_TYPE_MTP, batch, cache_slots, backend_supported);
}

llama_speculative_execution_policy llama_speculative_grouped_intent_test_access::policy(
        llama_context_type context_type,
        const llama_batch & batch,
        uint32_t cache_slots,
        bool backend_supported) {
    return speculative_execution_policy_for(context_type, batch, cache_slots, backend_supported);
}

bool llama_speculative_grouped_intent_test_access::policy_after_batch_init(
        const llama_batch & batch,
        const llama_vocab & vocab,
        uint32_t cache_slots,
        bool backend_supported,
        llama_speculative_execution_policy & policy) {
    return policy_after_batch_init(
        LLAMA_CONTEXT_TYPE_MTP, batch, vocab, cache_slots, backend_supported, policy);
}

bool llama_speculative_grouped_intent_test_access::policy_after_batch_init(
        llama_context_type context_type,
        const llama_batch & batch,
        const llama_vocab & vocab,
        uint32_t cache_slots,
        bool backend_supported,
        llama_speculative_execution_policy & policy,
        bool output_all) {
    if (batch.n_tokens <= 0) {
        return false;
    }
    llama_batch_ext batch_ext(batch.n_tokens, 1, 1, 4, nullptr, vocab.n_tokens(), 1);
    llama_batch_compat::init(batch_ext, batch);
    llama_batch_allocr balloc(1);
    return batch_init_with_speculative_execution_policy(
        balloc, context_type, batch_ext, vocab, output_all, cache_slots, backend_supported, &policy);
}
struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

using backend_flash_attn_causal_prefix_supported_t = bool (*)(ggml_backend_dev_t);

static bool llama_sched_supports_flash_attn_causal_prefix(ggml_backend_sched_t sched) {
    const int n_backends = ggml_backend_sched_get_n_backends(sched);
    for (int i = 0; i < n_backends; ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }

        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto fn = reg ? reinterpret_cast<backend_flash_attn_causal_prefix_supported_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_flash_attn_causal_prefix_supported")) : nullptr;
        if (!fn || !fn(dev)) {
            return false;
        }
    }

    return true;
}

llama_moe_candidate_snapshot::llama_moe_candidate_snapshot(
        const llama_model & model,
        const llama_adapter_loras & loras) {
    snapshot.magic = GGML_BACKEND_MOE_CANDIDATE_SNAPSHOT_V2_MAGIC;
    snapshot.abi_version = GGML_BACKEND_MOE_CANDIDATE_SNAPSHOT_V2_VERSION;
    snapshot.struct_size = sizeof(snapshot);
    snapshot.n_slots = std::max(model.moe_expert_cache_slots(), 0);
    const bool tensor_overrides = model.has_tensor_overrides();

    auto has_lora = [&](ggml_tensor * tensor) {
        for (const auto & lora : loras) {
            if (lora.second != 0.0f && lora.first != nullptr && lora.first->get_weight(tensor) != nullptr) {
                return true;
            }
        }
        return false;
    };

    const auto is_cached = is_moe_cached_tensor;

    std::unordered_set<const ggml_tensor *> seen;
    groups.reserve(std::min<size_t>(model.layers.size() * 2, GGML_BACKEND_MOE_CANDIDATE_MAX_GROUPS));
    tensors.reserve(std::min<size_t>(model.layers.size() * 12, GGML_BACKEND_MOE_CANDIDATE_MAX_TENSORS_V2));

    auto mark_typed_alias = [&](const ggml_tensor * tensor) {
        snapshot.flags |= GGML_BACKEND_MOE_CANDIDATE_SNAPSHOT_V2_FLAG_INCOMPLETE;
        for (const auto & record : tensors) {
            if (record.tensor == tensor && record.group_index < groups.size()) {
                groups[record.group_index].flags |= GGML_BACKEND_MOE_CANDIDATE_GROUP_V2_FLAG_INCOMPLETE;
            }
        }
    };

    auto append_group = [&](const llama_moe_source_group & source) {
        if (groups.size() == GGML_BACKEND_MOE_CANDIDATE_MAX_GROUPS) {
            snapshot.flags |= GGML_BACKEND_MOE_CANDIDATE_SNAPSHOT_V2_FLAG_INCOMPLETE;
            return;
        }

        const uint32_t group_index = groups.size();
        uint32_t group_flags = 0;
        if (source.layout == GGML_BACKEND_MOE_CANDIDATE_LAYOUT_INVALID || !source.route_present) {
            group_flags |= GGML_BACKEND_MOE_CANDIDATE_GROUP_V2_FLAG_INCOMPLETE;
        }
        groups.push_back({source.layout, source.domain, group_flags, 0});

        auto append_tensor = [&](ggml_tensor * tensor, uint32_t role, uint32_t status) {
            if (tensor == nullptr) {
                return;
            }
            if (tensors.size() == GGML_BACKEND_MOE_CANDIDATE_MAX_TENSORS_V2) {
                groups[group_index].flags |= GGML_BACKEND_MOE_CANDIDATE_GROUP_V2_FLAG_INCOMPLETE;
                snapshot.flags |= GGML_BACKEND_MOE_CANDIDATE_SNAPSHOT_V2_FLAG_INCOMPLETE;
                return;
            }
            if (!seen.insert(tensor).second) {
                groups[group_index].flags |= GGML_BACKEND_MOE_CANDIDATE_GROUP_V2_FLAG_INCOMPLETE;
                mark_typed_alias(tensor);
                return;
            }
            const bool cached = is_cached(tensor);
            const bool overridden = tensor_overrides && !cached;
            uint32_t flags = overridden ? GGML_BACKEND_MOE_CANDIDATE_TENSOR_V2_FLAG_TENSOR_OVERRIDES : 0;
            if (overridden) {
                groups[group_index].flags |= GGML_BACKEND_MOE_CANDIDATE_GROUP_V2_FLAG_TENSOR_OVERRIDES;
            }
            if (cached) {
                flags |= GGML_BACKEND_MOE_CANDIDATE_TENSOR_V2_FLAG_CACHED_BUFFER;
            }
            if (has_lora(tensor)) {
                flags |= GGML_BACKEND_MOE_CANDIDATE_TENSOR_V2_FLAG_ACTIVE_LORA;
                if (status == GGML_BACKEND_MOE_CANDIDATE_STATUS_V2_ROUTED_BASE) {
                    groups[group_index].flags |= GGML_BACKEND_MOE_CANDIDATE_GROUP_V2_FLAG_ACTIVE_LORA;
                }
            }
            tensors.push_back({tensor, group_index, role, status, flags, 0});
        };

        for (const auto & bank : source.banks) {
            append_tensor(bank.tensor, bank.role, bank.status);
        }
    };

    for (const auto & source : model.moe_sources()) {
        append_group(source);
    }

    auto append_excluded = [&](ggml_tensor * tensor, uint32_t status) {
        if (tensor == nullptr) {
            return;
        }
        if (!seen.insert(tensor).second) {
            mark_typed_alias(tensor);
            return;
        }
        if (tensors.size() == GGML_BACKEND_MOE_CANDIDATE_MAX_TENSORS_V2) {
            snapshot.flags |= GGML_BACKEND_MOE_CANDIDATE_SNAPSHOT_V2_FLAG_INCOMPLETE;
            return;
        }
        const bool cached = is_cached(tensor);
        uint32_t flags = tensor_overrides && !cached ? GGML_BACKEND_MOE_CANDIDATE_TENSOR_V2_FLAG_TENSOR_OVERRIDES : 0;
        if (cached) {
            flags |= GGML_BACKEND_MOE_CANDIDATE_TENSOR_V2_FLAG_CACHED_BUFFER;
        }
        if (has_lora(tensor)) {
            flags |= GGML_BACKEND_MOE_CANDIDATE_TENSOR_V2_FLAG_ACTIVE_LORA;
        }
        tensors.push_back({tensor, UINT32_MAX, GGML_BACKEND_MOE_CANDIDATE_BANK_ROLE_INVALID, status, flags, 0});
    };

    for (const auto & layer : model.layers) {
        append_excluded(layer.ffn_gate_shexp, GGML_BACKEND_MOE_CANDIDATE_STATUS_V2_EXCLUDED_SHARED);
        append_excluded(layer.ffn_up_shexp, GGML_BACKEND_MOE_CANDIDATE_STATUS_V2_EXCLUDED_SHARED);
        append_excluded(layer.ffn_down_shexp, GGML_BACKEND_MOE_CANDIDATE_STATUS_V2_EXCLUDED_SHARED);
        append_excluded(layer.ffn_gate, GGML_BACKEND_MOE_CANDIDATE_STATUS_V2_EXCLUDED_DENSE);
        append_excluded(layer.ffn_up, GGML_BACKEND_MOE_CANDIDATE_STATUS_V2_EXCLUDED_DENSE);
        append_excluded(layer.ffn_down, GGML_BACKEND_MOE_CANDIDATE_STATUS_V2_EXCLUDED_DENSE);
    }

    for (const auto & named_tensor : model.tensors_by_name) {
        const ggml_tensor * tensor = named_tensor.second;
        if (!is_cached(tensor) || !seen.insert(tensor).second) {
            continue;
        }
        if (tensors.size() == GGML_BACKEND_MOE_CANDIDATE_MAX_TENSORS_V2) {
            snapshot.flags |= GGML_BACKEND_MOE_CANDIDATE_SNAPSHOT_V2_FLAG_INCOMPLETE;
            break;
        }
        uint32_t flags = GGML_BACKEND_MOE_CANDIDATE_TENSOR_V2_FLAG_CACHED_BUFFER;
        if (has_lora(const_cast<ggml_tensor *>(tensor))) {
            flags |= GGML_BACKEND_MOE_CANDIDATE_TENSOR_V2_FLAG_ACTIVE_LORA;
        }
        tensors.push_back({tensor, UINT32_MAX, GGML_BACKEND_MOE_CANDIDATE_BANK_ROLE_INVALID,
            GGML_BACKEND_MOE_CANDIDATE_STATUS_V2_UNCLASSIFIED, flags, 0});
    }

    snapshot.groups = groups.empty() ? nullptr : groups.data();
    snapshot.n_groups = static_cast<uint32_t>(groups.size());
    snapshot.tensors = tensors.empty() ? nullptr : tensors.data();
    snapshot.n_tensors = static_cast<uint32_t>(tensors.size());
}

const ggml_backend_moe_candidate_snapshot_v2 & llama_moe_candidate_snapshot::get() const {
    return snapshot;
}
static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_conv_2d_dw_probe = {
    /*.op               =*/ LLM_FUSED_OP_CONV_2D_DW,
    /*.name             =*/ "direct depthwise conv",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_out_prod_probe = {
    /*.op               =*/ LLM_FUSED_OP_OUT_PROD,
    /*.name             =*/ "outer product",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    graph_execution_owner_namespace = graph_execution_next_owner_namespace();

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    cparams.n_outputs_max = params.n_outputs_max;
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // TODO: consider a dedicated llm_arch_supports_rs_replay helper for the delta-net architecture list
    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE || model.arch == LLM_ARCH_NEMOCHONK ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.moe_cache_mode          = params.moe_cache_mode;
    cparams.moe_cache_budget_mib    = params.moe_cache_budget_mib;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_input_dev    = false;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.mtp_chain               = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.sched_async_cpu         = params.sched_async_cpu;
    cparams.kv_cpu_pinned           = params.kv_cpu_pinned;
    cparams.recurrent_state_offload = params.recurrent_state_offload;
    cparams.offload_attn_compute    = params.offload_kqv || (params.op_offload && params.kv_cpu_pinned);
    cparams.kv_gpu_layers           = params.kv_gpu_layers;
    cparams.phase_aware_workspace   = params.phase_aware_workspace;
    cparams.live_context_workspace  = params.live_context_workspace;
    cparams.decode_boundary_overlap = params.decode_boundary_overlap;
    cparams.kv_stream_arena_mib     = params.kv_stream_arena_mib;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev  = false;
    cparams.embeddings_layer_inp_attn = false;
    cparams.embeddings_nextn_dev      = false;
    cparams.ctx_state_src             = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // kept for every architecture, cparams.ctx_other only for the ones that read the parent's state
    ctx_parent = params.ctx_other;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }

        // draft reads the concatenated target layer features
        if (params.ctx_other) {
            const auto & hparams_tgt = llama_get_model(params.ctx_other)->hparams;

            for (const auto id : model.target_layer_ids) {
                if (id < 0 || (uint32_t) id > hparams_tgt.n_layer()) {
                    throw std::runtime_error(format("%s target layer id %d is out of range [0, %u]",
                                                    model.arch_name().c_str(), id, hparams_tgt.n_layer()));
                }
            }

            const uint64_t n_embd_inp_enc = (uint64_t) model.target_layer_ids.size() * hparams_tgt.n_embd;
            if (n_embd_inp_enc != hparams.n_embd_inp_enc()) {
                throw std::runtime_error(model.arch_name() + " encoder width mismatch: draft " +
                                         std::to_string(hparams.n_embd_inp_enc()) + " != target " + std::to_string(n_embd_inp_enc));
            }
        }
    }

    // older DFlash GGUFs for M-RoPE targets have no rope sections
    // NeoX rope == degenerate M-RoPE [n_rot/2, 0, 0, 0], so switch the draft to M-RoPE to follow the target positions
    if (model.arch == LLM_ARCH_DFLASH && params.ctx_other != nullptr &&
            params.ctx_other->get_model().hparams.n_pos_per_embd() > 1 &&
            hparams.rope_type == LLAMA_ROPE_TYPE_NEOX && model.layers[0].rope_freqs == nullptr) {
        LLAMA_LOG_WARN("%s: DFlash draft has no rope sections but the target uses M-RoPE, using [%u, 0, 0, 0]\n", __func__, hparams.n_rot_full / 2);
        auto & hparams_mut = const_cast<llama_model &>(model).hparams;
        hparams_mut.rope_sections = { (int) hparams.n_rot_full / 2, 0, 0, 0 };
        hparams_mut.rope_type     = llama_model_rope_type(&model);
        GGML_ASSERT(hparams.rope_type == LLAMA_ROPE_TYPE_MROPE);
        balloc = std::make_unique<llama_batch_allocr>(hparams.n_pos_per_embd(), llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT);
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn                         = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.flash_attn_causal_prefix_supported = false;
    cparams.auto_fa                            = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // only the PLE conv uses it, skip the probe for the other models
    cparams.fused_conv_2d_dw = true;
    cparams.auto_fcdw        = hparams.ple_conv_kernel > 0;

    // only the Inkling 2 depth mix uses it, skip the probe for the other models
    cparams.fused_out_prod = true;
    cparams.auto_fop       = model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    if (cparams.n_rs_seq > 0) {
        const uint32_t n_batch_min = cparams.n_rs_seq + 2;
        if (cparams.n_ctx < n_batch_min) {
            throw std::runtime_error(format("n_ctx (%u) must be at least n_rs_seq + 2 (%u)", cparams.n_ctx, n_batch_min));
        }
        if (cparams.n_batch < n_batch_min) {
            LLAMA_LOG_WARN("%s: n_batch (%u) is too small for n_rs_seq=%u; increasing to %u\n", __func__, cparams.n_batch, cparams.n_rs_seq, n_batch_min);
            cparams.n_batch = n_batch_min;
        }
        if (cparams.n_ubatch < n_batch_min) {
            LLAMA_LOG_WARN("%s: n_ubatch (%u) is too small for n_rs_seq=%u; increasing to %u\n", __func__, cparams.n_ubatch, cparams.n_rs_seq, n_batch_min);
            cparams.n_ubatch = n_batch_min;
        }
    }

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) || model.arch == LLM_ARCH_DREAM || model.arch == LLM_ARCH_LLADA ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);
    sched_decode_outputs = llama_model_has_encoder(&model) ? cparams.n_batch :
            params.n_outputs_max != 0 ? params.n_outputs_max :
            cparams.phase_aware_workspace ? cparams.n_seq_max : cparams.n_outputs_max;

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    if (params.kv_offload_dir != nullptr && params.kv_offload_dir[0] != '\0') {
#if !defined(__linux__) && !defined(__APPLE__)
        throw std::runtime_error("kv_offload_dir is only supported on Linux and macOS");
#endif
        // the memory of the model decides which layers go to the file, see the check after create_memory
        cparams.kv_offload_dir = params.kv_offload_dir;
    }

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            // a unified cache attends to the cells of each sequence only
            // the k-pool (QSA) selection attends through row lists whenever the cache has a single stream
            cparams.auto_fkvr = (cparams.kv_unified && model.arch != LLM_ARCH_NEMOCHONK) ||
                                (hparams.indexer_kpool > 0 && cparams.n_seq_max == 1);
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                if (cparams.decode_boundary_overlap) {
                    auto enable = reinterpret_cast<void (*)(ggml_backend_t, bool)>(
                        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_decode_boundary_overlap"));
                    if (enable) {
                        enable(backend.get(), true);
                        LLAMA_LOG_INFO("%s: decode boundary overlap enabled for %s\n", __func__, ggml_backend_name(backend.get()));
                    }
                }
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }

                auto moe_candidate_replace_fn = (ggml_backend_moe_candidate_replace_v2_t) ggml_backend_reg_get_proc_address(
                        reg, GGML_BACKEND_MOE_CANDIDATE_REPLACE_V2_PROC_NAME);
                if (moe_candidate_replace_fn) {
                    moe_candidate_replace_fns.emplace_back(backend.get(), moe_candidate_replace_fn);
                }
            }
        }

        refresh_moe_layer_owners();
        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        const uint64_t kv_stream_arena_bytes = uint64_t(cparams.kv_stream_arena_mib)*1024ULL*1024ULL;
        uint64_t kv_stream_stage_bytes = kv_stream_arena_bytes;
        uint64_t kv_stream_minimum_stage_bytes = 0;

        // TurboQuant: this fork's MLA/indexer caches (DSA/DSV4/MSA) and the
        // recurrent memory implementation compress or index the KV store in
        // ways block KV streaming's uniform-page-size pool does not model -
        // same exclusion set as this fork's now-removed PR #326 attempt.
        // DFLASH only needs the exclusion when its DSpark stages hold a
        // single MLA-style K per position (dsv4_hc_mult > 0); the plain
        // multi-head-K variant behaves like an ordinary unified cache.
        // TurboQuant: SWA (iSWA) architectures are no longer blanket-excluded
        // here - llama_kv_cache_iswa/llama_memory_hybrid_iswa now forward the
        // streaming params to their base cache (see llama-kv-cache-iswa.cpp),
        // and llama_context::kv_stream_switch_phase/process_ubatch resolve
        // targets via llama_memory_i::get_kv_stream_targets() rather than a
        // fixed set of dynamic_casts, so an un-wired memory type (e.g.
        // llama_memory_hybrid_idx) fails closed with a clean error instead
        // of the hard crash this exclusion used to prevent.
        //
        // LLM_ARCH_DEEPSEEK4 (llama_kv_cache_dsv4) stays excluded, along with
        // DEEPSEEK32/GLM_DSA (llama_kv_cache_dsa) and MINIMAX_M3
        // (llama_kv_cache_msa). kv_csa has streaming plumbing wired up (see
        // llama-kv-cache-dsv4.cpp), but real-model KL-divergence testing
        // against a real DeepSeek-V4 model found a genuine, large, and
        // arena-size-independent correctness regression (mean KLD 0.07, max
        // 4.3, vs ~0.000000 for every other architecture validated this
        // way) when streaming is enabled. The initial hypothesis - that the
        // shared page-geometry function in fattn.cu mis-sizes the V region
        // for kv_csa's K-only shape, since DSV4's compressed-cache attention
        // (models/deepseek4.cpp, build_attn_mha with k_all passed as both K
        // and V) always needs a real V-shaped region even though the
        // persistent cache doesn't store V - was tested and RULED OUT: the
        // KLD was bit-identical whether or not that geometry path reserved a
        // V region at all. The actual root cause is still unidentified;
        // likely candidates are DSV4's online-compression bookkeeping
        // (state_pos/state_persist_*/state_snapshot_* row addressing in
        // llama_kv_cache_dsv4_context::comp_plan) not surviving the
        // resident-cache/ring-buffer model correctly, but this needs
        // dedicated investigation into that machinery before re-enabling.
        // The same K-only cache shape is used by DSA's kv_mla and by plain
        // MLA, so - although neither has been empirically tested against a
        // real model - both should be treated as similarly unverified until
        // this is root-caused, not assumed safe by extension of Phase 4's
        // (inspection-only, never-tested) conclusion that MLA "just works"
        // via the generalized single-cache path.
        const bool kv_stream_unified_kv_cache =
            !llm_arch_is_recurrent(model.arch) &&
            model.arch != LLM_ARCH_MINIMAX_M3 &&
            model.arch != LLM_ARCH_GLM_DSA &&
            model.arch != LLM_ARCH_DEEPSEEK32 &&
            model.arch != LLM_ARCH_DEEPSEEK4 &&
            (model.arch != LLM_ARCH_DFLASH || hparams.dsv4_hc_mult == 0);

        const llama_kv_stream_config stream_config = {
            /*.arena_bytes         =*/ kv_stream_arena_bytes,
            /*.minimum_arena_bytes =*/ kv_stream_arena_bytes == 0 ? uint64_t(0) : uint64_t(1),
            /*.unified_kv_cache    =*/ kv_stream_unified_kv_cache,
            /*.context_default     =*/ cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT,
            /*.single_sequence     =*/ cparams.n_seq_max == 1,
            /*.flash_attention     =*/ cparams.flash_attn,
            /*.kv_offload          =*/ cparams.offload_kqv,
            /*.swa_full_conflict   =*/ params.swa_full && hparams.is_swa_any(),
        };
        const auto stream_validation = llama_kv_stream_config_validate(stream_config);
        if (!stream_validation.valid) {
            throw std::runtime_error(stream_validation.error);
        }
        // TurboQuant: a no_alloc context (e.g. common_get_device_memory_data's
        // no_alloc=true measurement pass, used to size the parent model for
        // MTP) never actually allocates backend buffers, so llama_kv_cache's
        // own streaming-attach loop skips it (see the matching no_alloc
        // guard in llama-kv-cache.cpp). Building the phase arena here anyway
        // would leave it with no cache ever attached, and kv_stream_switch_phase
        // would then fail closed with a confusing "requires a memory type with
        // a streamable KV cache" error on every no_alloc measurement pass.
        if (stream_validation.enabled && !model.no_alloc()) {
            using page_bytes_fn_t = bool (*)(
                ggml_type, ggml_type, uint32_t, uint32_t, uint32_t, uint32_t, size_t *);
            using arena_new_fn_t = void * (*)(ggml_backend_dev_t, size_t);
            using arena_free_fn_t = void (*)(void *);
            using arena_set_compute_fn_t = bool (*)(void *, size_t, size_t);
            using arena_buffer_type_fn_t = ggml_backend_buffer_type_t (*)(void *);
            using graph_reset_fn_t = bool (*)(ggml_backend_t);

            // llama_kv_cache's constructor may itself upgrade K away from the
            // requested type (turbo auto-asymmetric on high-GQA-ratio models -
            // see llama-kv-cache.cpp). Size this bootstrap pre-scan off the
            // same effective type it will actually construct with, or the
            // streaming runtime's internal page-count arithmetic can end up
            // inconsistent with what gets allocated.
            const ggml_type stream_type_k =
                llama_kv_cache_resolve_stream_type_k(model, hparams, params.type_k, params.type_v);

            // TURBO_LAYER_ADAPTIVE (see llama-kv-cache.cpp) can give individual
            // layers a different K/V precision than the rest of the cache -
            // including auto-enabling itself with no env var at all whenever
            // type_v is turbo2 on an >=8-layer model. The streamed page pool
            // has one page size and one buffer type for the whole arena, so a
            // model that would actually get non-uniform per-layer types must
            // be refused here, before ever touching the CUDA runtime, rather
            // than silently packing wrongly-shaped rows into shared pages.
            const int kv_stream_adaptive_mode =
                llama_kv_cache_turbo_layer_adaptive_mode(params.type_v, hparams.n_layer());
            if (kv_stream_adaptive_mode != 0) {
                for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                    if (!hparams.has_kv(il) || hparams.is_recr(il) ||
                            (hparams.is_swa(il) && !params.swa_full)) {
                        continue;
                    }
                    const ggml_type layer_type_k = llama_kv_cache_turbo_layer_adaptive_type_k(
                            kv_stream_adaptive_mode, stream_type_k, params.type_v, il, hparams.n_layer());
                    const ggml_type layer_type_v = llama_kv_cache_turbo_layer_adaptive_type_v(
                            kv_stream_adaptive_mode, stream_type_k, params.type_v, il, hparams.n_layer());
                    if (layer_type_k != stream_type_k || layer_type_v != params.type_v) {
                        throw std::runtime_error(
                            "block KV streaming does not support per-layer mixed KV precision "
                            "(TURBO_LAYER_ADAPTIVE=" + std::to_string(kv_stream_adaptive_mode) +
                            "); the streamed page pool assumes uniform per-layer geometry");
                    }
                }
            }

            ggml_backend_dev_t stream_device = nullptr;
            size_t page_bytes = 0;
            size_t conversion_bytes = 0;
            uint32_t layer_count = 0;
            uint32_t stream_head_count_q = 0;
            uint32_t stream_head_dim_v = 0;
            for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                // For iSWA-shaped models (llama_kv_cache_iswa), SWA layers
                // land in kv_swa, not kv_base - and kv_swa only gets a
                // streaming runtime attached when swa_full makes it
                // full-context-length too (see llama-kv-cache-iswa.cpp).
                // Some models (e.g. Gemma-family) have genuinely different
                // per-layer geometry between their SWA and full-attention
                // layers (separate key_length/key_length_swa in the GGUF),
                // so including SWA layers in this scan's uniform-geometry
                // check would wrongly reject models whose actually-streamed
                // layer set (kv_base's non-SWA layers) IS uniform.
                if (!hparams.has_kv(il) || hparams.is_recr(il) ||
                        (hparams.is_swa(il) && !params.swa_full)) {
                    continue;
                }
                auto * dev = model.dev_layer(il);
                if (stream_device != nullptr && stream_device != dev) {
                    throw std::runtime_error(
                        "block KV streaming requires every attention layer on one CUDA device");
                }
                stream_device = dev;
                ++layer_count;

                auto reg = ggml_backend_dev_backend_reg(dev);
                auto page_bytes_fn = (page_bytes_fn_t) ggml_backend_reg_get_proc_address(
                    reg, "ggml_backend_cuda_kv_stream_page_bytes");
                auto workspace_bytes_fn = (page_bytes_fn_t) ggml_backend_reg_get_proc_address(
                    reg, "ggml_backend_cuda_kv_stream_workspace_bytes");
                if (page_bytes_fn == nullptr || workspace_bytes_fn == nullptr) {
                    throw std::runtime_error("block KV streaming requires the CUDA backend");
                }
                size_t layer_page_bytes = 0;
                size_t layer_conversion_bytes = 0;
                if (!page_bytes_fn(
                        stream_type_k, params.type_v,
                        hparams.n_embd_head_k(il), hparams.n_embd_head_v(il),
                        hparams.n_head_kv(il), 256, &layer_page_bytes) ||
                    !workspace_bytes_fn(
                        stream_type_k, params.type_v,
                        hparams.n_embd_head_k(il), hparams.n_embd_head_v(il),
                        hparams.n_head_kv(il), 256, &layer_conversion_bytes)) {
                    throw std::runtime_error("invalid block KV streaming page geometry");
                }
                if ((page_bytes != 0 && page_bytes != layer_page_bytes) ||
                        (conversion_bytes != 0 &&
                         conversion_bytes != layer_conversion_bytes)) {
                    throw std::runtime_error(
                        "block KV streaming requires uniform attention-layer geometry");
                }
                page_bytes = layer_page_bytes;
                conversion_bytes = layer_conversion_bytes;
                stream_head_count_q = hparams.n_head(il);
                stream_head_dim_v = hparams.n_embd_head_v(il);
            }
            if (stream_device == nullptr || page_bytes == 0 || layer_count == 0) {
                throw std::runtime_error("block KV streaming found no attention layers");
            }

            const uint64_t bootstrap_pages =
                uint64_t(layer_count) + kv_stream_phase_arena.minimum_ring_slots;
            if (bootstrap_pages > std::numeric_limits<uint64_t>::max()/page_bytes ||
                    conversion_bytes > std::numeric_limits<uint64_t>::max() -
                        bootstrap_pages*page_bytes) {
                throw std::runtime_error("block KV streaming bootstrap size overflow");
            }
            const uint64_t bootstrap_raw =
                conversion_bytes + bootstrap_pages*page_bytes;
            kv_stream_minimum_stage_bytes = (bootstrap_raw + 127ULL) & ~127ULL;
            if (kv_stream_minimum_stage_bytes >= kv_stream_arena_bytes) {
                throw std::runtime_error(
                    "block KV streaming arena is too small for bootstrap KV and compute slices");
            }

            // The streamed attention kernel's chunked partial-attention
            // reduction (fattn.cu's ggml_cuda_flash_attn_ext_streamed) draws
            // its scratch buffers from the device's general CUDA memory
            // pool, not from this arena - an arena that fits by itself can
            // still leave too little free VRAM for that pool to grow into
            // during actual inference, which aborts the whole process
            // instead of failing cleanly (see docs/kv-stream.md's "Sizing
            // the arena"). Confirm enough headroom survives reserving the
            // arena for that pool's worst case before ever allocating it.
            // This uses free VRAM as measured right now; other allocations
            // later in context construction (e.g. the compute buffer) are
            // not yet accounted for, so this catches the clearly-too-tight
            // case, not every possible one - the empirical probing in
            // benchmarks/benchmark_kv_stream.py remains the reliable way to
            // size an arena for production.
            {
                using transient_workspace_fn_t = bool (*)(uint32_t, uint32_t, uint32_t, size_t *);
                auto transient_workspace_fn = (transient_workspace_fn_t) ggml_backend_reg_get_proc_address(
                    ggml_backend_dev_backend_reg(stream_device),
                    "ggml_backend_cuda_kv_stream_transient_workspace_bytes");
                if (transient_workspace_fn == nullptr) {
                    throw std::runtime_error("block KV streaming requires the CUDA backend");
                }
                size_t transient_workspace_bytes = 0;
                if (!transient_workspace_fn(
                        stream_head_count_q, stream_head_dim_v, cparams.n_ubatch,
                        &transient_workspace_bytes)) {
                    throw std::runtime_error("invalid block KV streaming transient workspace geometry");
                }
                size_t dev_free_bytes = 0;
                size_t dev_total_bytes = 0;
                ggml_backend_dev_memory(stream_device, &dev_free_bytes, &dev_total_bytes);
                if (kv_stream_arena_bytes > dev_free_bytes ||
                        transient_workspace_bytes > dev_free_bytes - kv_stream_arena_bytes) {
                    throw std::runtime_error(
                        "block KV streaming arena leaves insufficient free VRAM for the streamed "
                        "attention kernel's transient workspace (needs roughly " +
                        std::to_string((transient_workspace_bytes + 1024*1024 - 1)/(1024*1024)) +
                        " MiB of headroom beyond the arena) - reduce --kv-stream-arena-mib or "
                        "--ubatch-size, or free more device memory");
                }
            }

            auto reg = ggml_backend_dev_backend_reg(stream_device);
            auto arena_new_fn = (arena_new_fn_t) ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_cuda_phase_arena_new_for_device");
            auto arena_free_fn = (arena_free_fn_t) ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_cuda_phase_arena_free");
            auto arena_set_compute_fn = (arena_set_compute_fn_t) ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_cuda_phase_arena_set_compute");
            auto arena_buffer_type_fn = (arena_buffer_type_fn_t) ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_cuda_phase_arena_buffer_type");
            auto graph_reset_fn = (graph_reset_fn_t) ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_cuda_graph_reset");
            if (arena_new_fn == nullptr || arena_free_fn == nullptr ||
                    arena_set_compute_fn == nullptr || arena_buffer_type_fn == nullptr ||
                    graph_reset_fn == nullptr) {
                throw std::runtime_error("block KV streaming phase arena is unavailable");
            }

            kv_stream_phase_arena.arena = arena_new_fn(
                stream_device, kv_stream_arena_bytes);
            kv_stream_phase_arena.free_fn = arena_free_fn;
            kv_stream_phase_arena.set_compute_fn = arena_set_compute_fn;
            kv_stream_phase_arena.buffer_type_fn = arena_buffer_type_fn;
            kv_stream_phase_arena.graph_reset_fn = graph_reset_fn;
            kv_stream_phase_arena.device = stream_device;
            kv_stream_phase_arena.arena_bytes = kv_stream_arena_bytes;
            kv_stream_phase_arena.page_bytes = page_bytes;
            kv_stream_phase_arena.conversion_bytes = conversion_bytes;
            kv_stream_phase_arena.layer_count = layer_count;
            kv_stream_phase_arena.current_kv_bytes = kv_stream_minimum_stage_bytes;
            kv_stream_phase_arena.current_compute_offset =
                kv_stream_minimum_stage_bytes;
            kv_stream_phase_arena.current_compute_bytes =
                kv_stream_arena_bytes - kv_stream_minimum_stage_bytes;
            kv_stream_phase_arena.current_ring_slots =
                kv_stream_phase_arena.minimum_ring_slots;
            if (kv_stream_phase_arena.arena == nullptr ||
                    !arena_set_compute_fn(
                        kv_stream_phase_arena.arena,
                        kv_stream_minimum_stage_bytes,
                        kv_stream_arena_bytes - kv_stream_minimum_stage_bytes)) {
                throw std::runtime_error("failed to create CUDA block KV streaming phase arena");
            }
            kv_stream_phase_arena.buffer_type =
                arena_buffer_type_fn(kv_stream_phase_arena.arena);
            if (kv_stream_phase_arena.buffer_type == nullptr) {
                throw std::runtime_error("failed to obtain phase arena CUDA buffer type");
            }
            kv_stream_stage_bytes = kv_stream_minimum_stage_bytes;
            LLAMA_LOG_INFO(
                "%s: experimental block KV streaming enabled, arena = %.2f MiB, bootstrap KV = %.2f MiB\n",
                __func__, kv_stream_arena_bytes/1024.0/1024.0,
                kv_stream_stage_bytes/1024.0/1024.0);
        }

        llama_memory_params params_mem = {
            /*.type_k                =*/ params.type_k,
            /*.type_v                =*/ params.type_v,
            /*.kv_stream_stage_bytes =*/ kv_stream_stage_bytes,
            /*.kv_stream_phase_arena =*/ kv_stream_phase_arena.arena,
            /*.kv_stream_maximum_pool_bytes =*/ kv_stream_arena_bytes,
            /*.swa_full              =*/ params.swa_full,
            /*.ctx_type              =*/ cparams.ctx_type,
            /*.mem_other             =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc              =*/ model.no_alloc(),
        };

        memory.reset(model.create_memory(params_mem, cparams));

        if (cparams.live_context_workspace && hparams.no_alloc) {
            cparams.live_context_workspace = false;
        } else if (cparams.live_context_workspace && (!memory || memory->get_attn_reserve_capacity() == 0)) {
            LLAMA_LOG_WARN("%s: live-context workspace sizing unsupported; using full-context reserve\n", __func__);
            cparams.live_context_workspace = false;
        }

        if (!cparams.offload_kqv && cparams.kv_gpu_layers > 0) {
            if (memory && memory->get_supports_partial_kv()) {
                cparams.offload_attn_compute = cparams.offload_attn_compute || cparams.op_offload;
            } else {
                LLAMA_LOG_WARN("%s: partial GPU KV residency is not supported for this memory layout; ignoring kv_gpu_layers\n", __func__);
            }
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        } else if (llama_moe_cache::required(model)) {
            throw std::runtime_error("the experts that are not in host memory need a MoE cache (moe_cache_size > 0)");
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // registered last, so that a constructor that throws leaves no dangling child in the parent
    if (sched_child) {
        ctx_parent->ctx_children.push_back(this);
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // the MoE cache reads its counters from the devices
    moe_cache.reset();

    // the children allocate their graphs in the compute buffers of this context, they must be freed first
    GGML_ASSERT(ctx_children.empty());

    if (sched_child) {
        auto & children = ctx_parent->ctx_children;
        children.erase(std::remove(children.begin(), children.end(), this), children.end());
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (cparams.phase_aware_workspace || cparams.live_context_workspace) {
                LLAMA_LOG_DEBUG("%s: %10s resizable compute backing size is %8.4f MiB (last observed %8.4f MiB)\n",
                        __func__, ggml_backend_buft_name(buft),
                        size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else if ((sched_child || !ctx_children.empty()) && size_act > size_exp) {
                // shared compute buffers also fit the graphs of the parent or child contexts
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, shared with the parent or child contexts, expectation %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);

    if (sched_buffer_owner != nullptr && sched_buffer_owner->sched_buffer_borrower == this) {
        sched_buffer_owner->sched_buffer_borrower = nullptr;
    }
    if (sched_buffer_borrower != nullptr && sched_buffer_borrower->sched_buffer_owner == this) {
        sched_buffer_borrower->sched_buffer_owner = nullptr;
        sched_buffer_borrower->sched_buffers_shared = false;
    }
}

bool llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;

    const auto supports_sparse_gdn = [](ggml_backend_dev_t device, const ggml_tensor * op) {
        if (device == nullptr || op == nullptr || op->op != GGML_OP_GATED_DELTA_NET || op->src[2] == nullptr) {
            return false;
        }

        int32_t n_snapshots;
        memcpy(&n_snapshots, op->op_params, sizeof(n_snapshots));
        const int64_t n_tokens = op->src[2]->ne[2];
        if (n_snapshots <= 1 || n_tokens <= 0) {
            return false;
        }

        ggml_tensor probe = *op;
        ggml_gated_delta_net_set_snapshots(
                &probe, (int32_t) std::min<int64_t>(n_tokens, n_snapshots - 1), -1, true);
        if (!ggml_backend_dev_supports_op(device, &probe)) {
            return false;
        }

        ggml_gated_delta_net_set_snapshots(&probe, 0, 0, false);
        return ggml_backend_dev_supports_op(device, &probe);
    };
    GGML_UNUSED(supports_sparse_gdn);

    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled, bool * sparse_snapshot_backend_supported = nullptr) {
        if (!enabled) {
            if (sparse_snapshot_backend_supported) {
                *sparse_snapshot_backend_supported = false;
            }
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        if (sparse_snapshot_backend_supported) {
            bool found = false;
            bool supported = true;
            for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
                if (node.op != probe.op) {
                    continue;
                }

                found = true;
                ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
                ggml_backend_dev_t device = backend ? ggml_backend_get_device(backend) : nullptr;
                supported = supported && supports_sparse_gdn(device, node.tensor);
            }
            *sparse_snapshot_backend_supported = found && supported;
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            // ACCEL devices run ops of the CPU layers
            const bool is_cpu_accel = device_fused && device_layer &&
                ggml_backend_dev_type(device_fused) == GGML_BACKEND_DEVICE_TYPE_ACCEL &&
                ggml_backend_dev_type(device_layer) == GGML_BACKEND_DEVICE_TYPE_CPU;

            if (device_fused != device_layer && !is_cpu_accel) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    bool fa_auto_disabled = false;
    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
        fa_auto_disabled = !cparams.flash_attn;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        if (cparams.fused_kv_rows && cparams.kv_unified) {
            for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
                if (node.op == LLM_FUSED_OP_FLASH_ATTN) {
                    kv_rows_active = false;
                    break;
                }
                if (node.op == LLM_FUSED_OP_FLASH_ATTN_KV_ROWS) {
                    kv_rows_active = true;
                }
            }
        }
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }

    if (cparams.auto_fcdw) {
        resolve(llm_fused_op_conv_2d_dw_probe, cparams.fused_conv_2d_dw);
        cparams.auto_fcdw = false;
    }

    if (cparams.auto_fop) {
        resolve(llm_fused_op_out_prod_probe, cparams.fused_out_prod);
        cparams.auto_fop = false;
    }

    return fa_auto_disabled;
}

static bool llama_model_has_cacheable_moe_weights(
        const llama_model & model, llama_moe_cache_mode mode, size_t budget_mib,
        const std::vector<ggml_backend_t> & backends) {
    // Probe the provider that owns the model's backends; fall back to the
    // thread's active provider (first registered).
    ggml_moe_cache_api api = ggml_moe_cache_active();
    for (ggml_backend_t backend : backends) {
        if (!backend) {
            continue;
        }
        const ggml_moe_cache_api owned =
            ggml_moe_cache_get(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));
        if (owned.owner) {
            api = owned;
            break;
        }
    }
    if (mode == LLAMA_MOE_CACHE_MODE_OFF) {
        LLAMA_LOG_INFO("%s: MoE cache disabled (mode=off)\n", __func__);
        return false;
    }
    if (!api.query_config || !api.query_device || !api.query_shape) {
        LLAMA_LOG_INFO("%s: MoE cache disabled (no provider registered)\n", __func__);
        return false;
    }

    ggml_moe_cache_config config = {};
    const int automatic = mode == LLAMA_MOE_CACHE_MODE_UNSPECIFIED
        ? -1 : mode == LLAMA_MOE_CACHE_MODE_AUTO;
    if (!api.query_config(automatic, budget_mib, &config)) {
        LLAMA_LOG_INFO("%s: MoE cache disabled (provider query_config returned false)\n", __func__);
        return false;
    }

    std::vector<int32_t> physical_devices;
    size_t min_expert_bytes = 0;
    for (ggml_backend_t backend : backends) {
        if (!backend) {
            continue;
        }
        ggml_moe_cache_device_caps caps = {};
        if (!api.query_device(
                    ggml_backend_get_device(backend), &config, &caps) ||
            std::find(physical_devices.begin(), physical_devices.end(),
                    caps.physical_device) != physical_devices.end()) {
            continue;
        }
        physical_devices.push_back(caps.physical_device);
        min_expert_bytes = std::max(min_expert_bytes, caps.min_expert_bytes);
    }
    if ((int) physical_devices.size() < config.min_devices) {
        LLAMA_LOG_INFO("%s: MoE cache disabled (eligible devices=%d, need=%d, min_cc=%d)\n",
                __func__, (int) physical_devices.size(), config.min_devices,
                config.min_compute_capability);
        return false;
    }

    for (const auto & entry : model.tensors_by_name) {
        const std::string & name = entry.first;
        const ggml_tensor * tensor = entry.second;
        if (!tensor || (name.find("_exps") == std::string::npos &&
                        name.find("_chexps") == std::string::npos) ||
            ggml_n_dims(tensor) != 3 || tensor->ne[0] <= 0 ||
            tensor->ne[1] <= 0 || tensor->ne[2] <= 0 ||
            tensor->nb[2] < min_expert_bytes) {
            continue;
        }

        ggml_backend_buffer_t buffer = tensor->view_src
            ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !ggml_backend_buffer_is_host(buffer) ||
            ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }

        ggml_moe_cache_shape_caps shape = {};
        if (api.query_shape(
                    tensor->type, tensor->ne[0], tensor->ne[1], tensor->ne[2],
                    tensor->nb[2], &shape)) {
            const size_t slab_bytes = std::max(
                    shape.pool_bytes, config.minimum_slab_bytes);
            if (config.budget_bytes > 0 &&
                (shape.scratch_bytes > config.budget_bytes ||
                 slab_bytes > config.budget_bytes - shape.scratch_bytes)) {
                continue;
            }
            return true;
        }
    }
    LLAMA_LOG_INFO("%s: MoE cache disabled (no cacheable expert tensors found)\n", __func__);
    return false;
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

bool llama_context::kv_stream_switch_phase(
        bool decode, uint32_t active_tokens) {
    auto & arena = kv_stream_phase_arena;
    if (!arena.configured) {
        return true;
    }
    if (sched && arena.decode == decode) {
        return true;
    }
    if (arena.backend_index >= backend_ptrs.size()) {
        LLAMA_LOG_ERROR("%s: invalid phase-arena backend index\n", __func__);
        return false;
    }

    // TurboQuant: memory->get_kv_stream_targets() reports which sub-cache(s)
    // of this memory object (a plain llama_kv_cache, llama_memory_hybrid's
    // attention sub-cache, or - once wired up - one of iSWA/DSA/MSA/DSV4's
    // sub-caches) have a streaming runtime attached. Only one target is
    // ever produced today; a second concurrent target needs the CUDA phase
    // arena's single-lease design generalized first (not yet done - see the
    // multi-cache streaming plan), so more than one here is a hard error
    // rather than silently only switching the first.
    const auto stream_targets = memory->get_kv_stream_targets();
    if (stream_targets.empty()) {
        LLAMA_LOG_ERROR("%s: phase arena requires a memory type with a streamable KV cache\n", __func__);
        return false;
    }
    if (stream_targets.size() > 1) {
        LLAMA_LOG_ERROR("%s: phase arena does not yet support more than one concurrent streaming target\n", __func__);
        return false;
    }
    llama_kv_cache * kv = stream_targets[0].cache;
    if (kv == nullptr) {
        LLAMA_LOG_ERROR("%s: phase arena requires a memory type with a streamable KV cache\n", __func__);
        return false;
    }
    const auto & target = decode ? arena.token_generation : arena.prefill;

    synchronize();
    if (sched && !arena.graph_reset_fn(backend_ptrs[arena.backend_index])) {
        LLAMA_LOG_ERROR(
            "%s: failed to invalidate CUDA graphs before arena repartition\n",
            __func__);
        return false;
    }

    // Releasing the scheduler returns the only borrowed compute lease.
    sched.reset();
    for (auto & r : gf_res_prev) { if (r) { r->reset(); } }

    const size_t old_kv_bytes = arena.current_kv_bytes;
    const size_t old_compute_offset = arena.current_compute_offset;
    const size_t old_compute_bytes = arena.current_compute_bytes;
    const uint32_t old_ring_slots = arena.current_ring_slots;

    auto resize_kv = [&](size_t bytes, uint32_t ring_slots) {
        return kv->kv_stream_resize_pool(
            bytes, active_tokens, ring_slots);
    };
    auto restore_compute = [&] {
        return arena.set_compute_fn(
            arena.arena, old_compute_offset, old_compute_bytes);
    };

    if (target.kv_bytes > old_kv_bytes) {
        // Moving compute upward frees the bytes before KV claims them.
        if (!arena.set_compute_fn(
                arena.arena, target.compute_offset, target.compute_bytes)) {
            LLAMA_LOG_ERROR("%s: failed to move arena compute slice upward\n",
                __func__);
            return false;
        }
        if (!resize_kv(target.kv_bytes, target.ring_slots)) {
            (void) restore_compute();
            LLAMA_LOG_ERROR("%s: failed to grow arena KV slice\n", __func__);
            return false;
        }
    } else if (target.kv_bytes < old_kv_bytes) {
        // KV releases the bytes before compute expands downward.
        if (!resize_kv(target.kv_bytes, target.ring_slots)) {
            LLAMA_LOG_ERROR("%s: failed to shrink arena KV slice\n", __func__);
            return false;
        }
        if (!arena.set_compute_fn(
                arena.arena, target.compute_offset, target.compute_bytes)) {
            (void) resize_kv(old_kv_bytes, old_ring_slots);
            LLAMA_LOG_ERROR("%s: failed to move arena compute slice downward\n",
                __func__);
            return false;
        }
    } else {
        if (!arena.set_compute_fn(
                arena.arena, target.compute_offset, target.compute_bytes)) {
            LLAMA_LOG_ERROR("%s: failed to update arena compute slice\n",
                __func__);
            return false;
        }
        if (!resize_kv(target.kv_bytes, target.ring_slots)) {
            (void) restore_compute();
            LLAMA_LOG_ERROR("%s: failed to update arena KV layout\n",
                __func__);
            return false;
        }
    }

    arena.current_kv_bytes = target.kv_bytes;
    arena.current_compute_offset = target.compute_offset;
    arena.current_compute_bytes = target.compute_bytes;
    arena.current_ring_slots = target.ring_slots;

    sched.reset(ggml_backend_sched_new(
        backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
        arena.max_nodes, cparams.pipeline_parallel, cparams.op_offload));
    if (!sched) {
        LLAMA_LOG_ERROR("%s: failed to recreate scheduler\n", __func__);
        return false;
    }

    auto reserve_mctx = memory->init_full();
    if (!reserve_mctx) {
        LLAMA_LOG_ERROR(
            "%s: failed to initialize full memory for phase reserve\n",
            __func__);
        return false;
    }

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = decode ?
        n_seqs : std::min(cparams.n_ctx, cparams.n_ubatch);
    const uint32_t n_outputs = decode ?
        n_seqs : std::min(n_tokens, cparams.n_outputs_max);
    auto * gf = graph_reserve(
        n_tokens, n_seqs, n_outputs, reserve_mctx.get());
    if (gf == nullptr) {
        LLAMA_LOG_ERROR(
            "%s: failed to reserve %s compute graph in phase arena\n",
            __func__, decode ? "decode" : "prefill");
        return false;
    }

    backend_buf_exp_size = target.backend_sizes;
    arena.decode = decode;
    LLAMA_LOG_INFO(
        "%s: activated %s phase: KV %.2f MiB, compute %.2f MiB, active tokens %u\n",
        __func__, decode ? "decode" : "prefill",
        target.kv_bytes/1024.0/1024.0,
        target.compute_bytes/1024.0/1024.0,
        active_tokens);
    return true;
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    // a draft context becomes a child of its parent when its first scheduler is created
    llama_context * parent = sched == nullptr ? sched_shared_parent() : nullptr;

    // the children allocate their graphs in the compute buffers of this scheduler, and a child in the ones of its parent:
    // neither is replaced (only a pipeline parallelism fallback replaces a scheduler, and both run without it)
    GGML_ASSERT(!sched || (ctx_children.empty() && !sched_child));

    ggml_backend_sched_t sched_next = parent != nullptr
        ? ggml_backend_sched_new_child(parent->sched.get(),
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload)
        : ggml_backend_sched_new(
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload);

    sched.reset(sched_next);

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    if (parent != nullptr) {
        sched_child = true;

        LLAMA_LOG_INFO("%s: sharing the compute buffers of the parent context\n", __func__);

        // the first reservation can grow the shared compute buffers
        sched_sync_family();
    }

    sched_params_cur = params;
}

static uint32_t llama_workspace_kv_growth_bound(uint32_t required, uint32_t capacity) {
    GGML_ASSERT(capacity > 0);
    required = std::max(1u, std::min(required, capacity));

    uint32_t result = std::min(256u, capacity);
    while (result < required) {
        result = uint32_t(std::min<uint64_t>(capacity, uint64_t(result) * 2));
    }
    return result;
}

llama_context::sched_reserve_plan llama_context::make_sched_reserve_plan(
        uint32_t n_tokens_req,
        uint32_t n_kv_req) const {
    sched_reserve_plan plan;
    plan.n_tokens_max = std::min(cparams.n_ctx, cparams.n_ubatch);
    plan.n_tokens_decode = std::min(plan.n_tokens_max,
            std::max(cparams.n_seq_max, sched_decode_outputs));
    plan.n_tokens = plan.n_tokens_max;

    if (cparams.live_context_workspace) {
        GGML_ASSERT(memory);
        plan.n_kv_capacity = memory->get_attn_reserve_capacity();
        GGML_ASSERT(plan.n_kv_capacity > 0);
        plan.live_kv = true;
    }

    if (plan.live_kv) {
        uint32_t required = n_kv_req;
        if (required == 0) {
            required = sched_reserved_kv;
        }
        if (required == 0) {
            required = std::min(256u, plan.n_kv_capacity);
        }
        plan.n_kv = llama_workspace_kv_growth_bound(required, plan.n_kv_capacity);

        if (sched_reserved_kv > plan.n_kv && plan.n_kv >= sched_reserved_kv / 2) {
            plan.n_kv = sched_reserved_kv;
        }
    }

    if (cparams.phase_aware_workspace && !model.hparams.no_alloc) {
        plan.n_tokens = n_tokens_req > plan.n_tokens_decode ? plan.n_tokens_max : plan.n_tokens_decode;
        // Keep the prompt reservation for later prompt chunks that fit it.
        if (sched_reserved_tokens > plan.n_tokens_decode &&
                n_tokens_req > plan.n_tokens_decode && n_tokens_req <= sched_reserved_tokens) {
            plan.n_tokens = sched_reserved_tokens;
        }
    }

    return plan;
}

llama_context * llama_context::shared_workspace_peer() const {
    return sched_buffer_owner != nullptr ? sched_buffer_owner : sched_buffer_borrower;
}

void llama_context::reset_sched_workspace() {
    sched.reset();
    cparams.flash_attn_causal_prefix_supported = false;
    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_reserve.reset();
    sched_buffer_generation = 0;
    sched_shrink_generation = 0;
    sched_buffers_shared = false;
    workspace_in_flight = false;
    sched_reserved_tokens = 0;
    sched_reserved_kv = 0;
    sched_need_reserve = true;
}

void llama_context::acquire_shared_workspace() {
    llama_context * peer = shared_workspace_peer();
    if (peer != nullptr && peer->workspace_in_flight) {
        peer->synchronize();
    }
}

void llama_context::prepare_sched_reserve(const sched_reserve_plan & plan) {
    if (!sched || (!cparams.phase_aware_workspace && !plan.live_kv) || model.hparams.no_alloc) {
        return;
    }

    if (sched_reserved_tokens > plan.n_tokens ||
            (plan.live_kv && sched_reserved_kv > plan.n_kv)) {
        ggml_backend_sched_request_buffer_shrink(sched.get());
    }

    uint64_t generation = 0;
    uint64_t shrink_generation = 0;
    ggml_backend_sched_get_buffer_state(sched.get(), &generation, &shrink_generation);

    // A backing generation change invalidates cached graph addresses.
    if (generation != sched_buffer_generation) {
        synchronize();
        ggml_backend_sched_reset(sched.get());
        for (auto & res : gf_res_prev) {
            res.reset();
        }
        sched_buffer_generation = generation;
        sched_need_reserve = true;
    }

    if (shrink_generation != sched_shrink_generation) {
        sched_shrink_generation = shrink_generation;
        sched_need_reserve = true;
    }
}

void llama_context::sched_reserve(uint32_t n_tokens_req, uint32_t n_kv_req) {
    acquire_shared_workspace();

    const bool sched_resizable_requested = (cparams.phase_aware_workspace || cparams.live_context_workspace) &&
            !model.hparams.no_alloc;
    if (!sched_need_reserve && !sched_resizable_requested) {
        return;
    }

    const auto plan = make_sched_reserve_plan(n_tokens_req, n_kv_req);
    const bool sched_resizable = (cparams.phase_aware_workspace || plan.live_kv) && !model.hparams.no_alloc;
    if (!sched_need_reserve && !sched_resizable) {
        return;
    }

    prepare_sched_reserve(plan);

    if (!sched_need_reserve && sched_reserved_tokens == plan.n_tokens &&
            (!plan.live_kv || sched_reserved_kv == plan.n_kv)) {
        return;
    }

    sched_need_reserve = false;

    const uint32_t n_tokens_max = plan.n_tokens_max;
    const uint32_t n_tokens_tg  = plan.n_tokens_decode;
    const uint32_t n_tokens     = plan.n_tokens;
    const uint32_t n_kv_capacity = plan.n_kv_capacity;
    const uint32_t n_kv          = plan.n_kv;
    const bool live_kv            = plan.live_kv;

    if (live_kv) {
        LLAMA_LOG_INFO("%s: reserving %s workspace (tokens = %u, previous = %u, kv = %u, previous = %u) ...\n",
                __func__, n_tokens == n_tokens_tg ? "decode" : "prefill",
                n_tokens, sched_reserved_tokens, n_kv, sched_reserved_kv);
    } else if (sched_resizable) {
        LLAMA_LOG_INFO("%s: reserving %s workspace (tokens = %u, previous = %u) ...\n",
                __func__, n_tokens == n_tokens_tg ? "decode" : "prefill",
                n_tokens, sched_reserved_tokens);
    } else {
        LLAMA_LOG_INFO("%s: reserving ...\n", __func__);
    }

    synchronize();
    refresh_moe_candidates();
    if (kv_stream_phase_arena.configured && sched &&
            kv_stream_phase_arena.backend_index < backend_ptrs.size()) {
        if (!kv_stream_phase_arena.graph_reset_fn(
                backend_ptrs[kv_stream_phase_arena.backend_index])) {
            throw std::runtime_error(
                "failed to reset CUDA graphs before measuring phase arena");
        }
        sched.reset();
    }

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    const bool moe_cache_eligible = llama_model_has_cacheable_moe_weights(
            model, (llama_moe_cache_mode)cparams.moe_cache_mode,
            cparams.moe_cache_budget_mib, backend_ptrs);
    const ggml_moe_cache_mode moe_cache_mode = moe_cache_eligible
        ? (ggml_moe_cache_mode)cparams.moe_cache_mode : GGML_MOE_CACHE_MODE_OFF;
    const char * moe_cache_requested = "provider";
    switch (cparams.moe_cache_mode) {
        case LLAMA_MOE_CACHE_MODE_OFF:  moe_cache_requested = "off";  break;
        case LLAMA_MOE_CACHE_MODE_AUTO: moe_cache_requested = "auto"; break;
        case LLAMA_MOE_CACHE_MODE_ON:   moe_cache_requested = "on";   break;
        case LLAMA_MOE_CACHE_MODE_UNSPECIFIED: break;
    }
    LLAMA_LOG_INFO("%s: MoE cache requested=%s resolved=%s\n",
            __func__, moe_cache_requested,
            moe_cache_eligible ? moe_cache_requested : "off");

    auto create_sched = [&](bool pipeline_parallel) {
        sched_new({
            /*.max_nodes  =*/ max_nodes,
            /*.parallel   =*/ pipeline_parallel,
            /*.op_offload =*/ cparams.op_offload,
        });
        ggml_backend_sched_set_moe_cache(
                sched.get(), moe_cache_mode,
                cparams.moe_cache_budget_mib);
        ggml_backend_sched_set_async_cpu(sched.get(), cparams.sched_async_cpu);
        if (sched_resizable) {
            sched_buffers_shared = sched_buffer_owner != nullptr && sched_buffer_owner->get_sched() != nullptr &&
                    ggml_backend_sched_set_resizable(sched.get(), sched_buffer_owner->get_sched());
            if (!sched_buffers_shared) {
                GGML_ASSERT(ggml_backend_sched_set_resizable(sched.get(), nullptr));
            }
            ggml_backend_sched_get_buffer_state(
                    sched.get(), &sched_buffer_generation, &sched_shrink_generation);
            LLAMA_LOG_INFO("%s: %s %s compute backing\n", __func__,
                    sched_buffers_shared ? "borrowing target" : "created",
                    cparams.phase_aware_workspace ? "phase-aware" : "live-context");
        }
    };

    if (!sched_resizable || !sched) {
        create_sched(cparams.pipeline_parallel);
    }

    llama_memory_context_ptr mctx;
    if (memory) {
        if (live_kv) {
            LLAMA_LOG_DEBUG("%s: reserving bounded memory module (n_kv = %u, capacity = %u)\n",
                    __func__, n_kv, n_kv_capacity);
            mctx = memory->init_reserve(n_kv);
        } else {
            LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
            mctx = memory->init_full();
        }
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // auto flash attention is resolved only in the first reserve, before anything is stored in the memory
    const bool fa_auto_disabled = resolve_fused_ops(mctx.get(), n_seqs);

    // the memory was created before auto flash attention was resolved, with V laid out for flash attention;
    // without it that layout costs a full V transpose per layer and token, so recreate the (still empty) memory
    if (fa_auto_disabled && memory) {
        LLAMA_LOG_INFO("%s: flash attention disabled, recreating the memory with transposed V\n", __func__);
        mctx.reset();
        memory.reset();
        memory.reset(model.create_memory(params_mem, cparams));
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // only the recreate above uses the memory parameters
    params_mem.mem_other = nullptr;

    // the MoE cache borrows the part of the compute buffer that only the large ubatches use
    // only the main decoder uses the borrowed layers
    // without allocations nothing is borrowed, the cache only tells what it would borrow (see llama_get_moe_cache_borrow_size)
    std::vector<std::pair<ggml_backend_t, size_t>> borrow_need;
    if (sched_created && !sched_child && moe_cache && memory && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training) {
        borrow_need = moe_cache_borrow_reserve(mctx.get());
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", __func__);
        auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
            if (!enabled) {
                return;
            }

            const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

            auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx.get(), true);
            if (!gf) {
                throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
            }

            bool device_mismatch = false;
            for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
                if (node.op != probe.op) {
                    continue;
                }

                GGML_ASSERT(node.il >= 0);

                ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
                ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

                ggml_backend_dev_t device_layer = model.dev_layer(node.il);

                if (device_fused != device_layer) {
                    LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                            "is assigned to device %s (usually due to missing support)\n",
                            __func__, node.il,
                            device_layer ? ggml_backend_dev_name(device_layer) : "none",
                            probe.name,
                            device_fused ? ggml_backend_dev_name(device_fused) : "none");
                    device_mismatch = true;
                    break;
                }
            }

            if (device_mismatch) {
                enabled = false;
                LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", __func__, probe.name);
            } else {
                enabled = true;
                LLAMA_LOG_INFO("%s: %s enabled\n", __func__, probe.name);
            }
        };

        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (kv_stream_phase_arena.arena != nullptr) {
        size_t backend_index = SIZE_MAX;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            if (ggml_backend_get_device(backend_ptrs[i]) ==
                    kv_stream_phase_arena.device) {
                backend_index = i;
                break;
            }
        }
        if (backend_index == SIZE_MAX) {
            throw std::runtime_error(
                "failed to match phase arena to its CUDA scheduler backend");
        }

        const uint32_t n_outputs_pp =
            std::min(n_tokens, cparams.n_outputs_max);
        std::vector<size_t> sizes_pp(backend_ptrs.size(), 0);
        std::vector<size_t> sizes_tg(backend_ptrs.size(), 0);

        auto * gf_pp = graph_reserve(
            n_tokens, n_seqs, n_outputs_pp, mctx.get(), true, sizes_pp.data());
        if (gf_pp == nullptr) {
            throw std::runtime_error("failed to measure compute pp buffers");
        }
        const int n_splits_pp = ggml_backend_sched_get_n_splits(sched.get());
        const int n_nodes_pp = ggml_graph_n_nodes(gf_pp);

        auto * gf_tg = graph_reserve(
            n_seqs, n_seqs, n_seqs, mctx.get(), true, sizes_tg.data());
        if (gf_tg == nullptr) {
            throw std::runtime_error("failed to measure compute tg buffers");
        }
        const int n_splits_tg = ggml_backend_sched_get_n_splits(sched.get());
        const int n_nodes_tg = ggml_graph_n_nodes(gf_tg);

        const uint64_t compute_alignment =
            ggml_backend_buft_get_alignment(backend_buft[backend_index]);
        const auto plan_pp = llama_kv_stream_phase_plan_make({
            /*.arena_bytes        =*/ kv_stream_phase_arena.arena_bytes,
            /*.compute_bytes      =*/ sizes_pp[backend_index],
            /*.compute_alignment  =*/ compute_alignment,
            /*.page_bytes         =*/ kv_stream_phase_arena.page_bytes,
            /*.conversion_bytes   =*/ kv_stream_phase_arena.conversion_bytes,
            /*.layer_count        =*/ kv_stream_phase_arena.layer_count,
            /*.minimum_ring_pages =*/ kv_stream_phase_arena.minimum_ring_slots,
        });
        const auto plan_tg = llama_kv_stream_phase_plan_make({
            /*.arena_bytes        =*/ kv_stream_phase_arena.arena_bytes,
            /*.compute_bytes      =*/ sizes_tg[backend_index],
            /*.compute_alignment  =*/ compute_alignment,
            /*.page_bytes         =*/ kv_stream_phase_arena.page_bytes,
            /*.conversion_bytes   =*/ kv_stream_phase_arena.conversion_bytes,
            /*.layer_count        =*/ kv_stream_phase_arena.layer_count,
            /*.minimum_ring_pages =*/ kv_stream_phase_arena.minimum_ring_slots,
        });
        if (!plan_pp.valid) {
            throw std::runtime_error(
                std::string("prefill phase does not fit shared CUDA arena: ") +
                plan_pp.error);
        }
        if (!plan_tg.valid) {
            throw std::runtime_error(
                std::string("token-generation phase does not fit shared CUDA arena: ") +
                plan_tg.error);
        }

        auto make_layout = [](const llama_kv_stream_phase_plan & plan,
                              std::vector<size_t> sizes) {
            kv_stream_phase_arena_owner::layout result;
            result.kv_bytes = plan.kv_bytes;
            result.compute_offset = plan.compute_offset;
            result.compute_bytes = plan.compute_bytes;
            result.ring_slots = plan.ring_pages;
            result.resident_pages_per_layer =
                plan.resident_pages_per_layer;
            result.backend_sizes = std::move(sizes);
            return result;
        };

        kv_stream_phase_arena.prefill =
            make_layout(plan_pp, std::move(sizes_pp));
        kv_stream_phase_arena.token_generation =
            make_layout(plan_tg, std::move(sizes_tg));
        kv_stream_phase_arena.backend_index = backend_index;
        kv_stream_phase_arena.max_nodes = max_nodes;
        kv_stream_phase_arena.configured = true;

        sched.reset();
        backend_buft[backend_index] = kv_stream_phase_arena.buffer_type;
        if (!kv_stream_switch_phase(false, 0)) {
            throw std::runtime_error(
                "failed to activate shared CUDA arena prefill phase");
        }

        LLAMA_LOG_INFO(
            "%s: phase arena prefill: KV %.2f MiB, compute %.2f MiB, resident %u pages/layer, ring %u pages\n",
            __func__,
            kv_stream_phase_arena.prefill.kv_bytes/1024.0/1024.0,
            kv_stream_phase_arena.prefill.compute_bytes/1024.0/1024.0,
            kv_stream_phase_arena.prefill.resident_pages_per_layer,
            kv_stream_phase_arena.prefill.ring_slots);
        LLAMA_LOG_INFO(
            "%s: phase arena decode:  KV %.2f MiB, compute %.2f MiB, resident %u pages/layer, ring %u pages\n",
            __func__,
            kv_stream_phase_arena.token_generation.kv_bytes/1024.0/1024.0,
            kv_stream_phase_arena.token_generation.compute_bytes/1024.0/1024.0,
            kv_stream_phase_arena.token_generation.resident_pages_per_layer,
            kv_stream_phase_arena.token_generation.ring_slots);

        if (n_nodes_pp == n_nodes_tg) {
            LLAMA_LOG_INFO("%s: graph nodes  = %d\n", __func__, n_nodes_pp);
        } else {
            LLAMA_LOG_INFO(
                "%s: graph nodes  = %d (with bs=%d), %d (with bs=1)\n",
                __func__, n_nodes_pp, n_tokens, n_nodes_tg);
        }
        if (n_splits_pp == n_splits_tg) {
            LLAMA_LOG_INFO("%s: graph splits = %d\n", __func__, n_splits_pp);
        } else {
            LLAMA_LOG_INFO(
                "%s: graph splits = %d (with bs=%d), %d (with bs=1)\n",
                __func__, n_splits_pp, n_tokens, n_splits_tg);
        }

        const int64_t t_end_us = ggml_time_us();
        LLAMA_LOG_INFO(
            "%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0,
            ggml_backend_sched_get_n_copies(sched.get()));
        return;
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            const bool can_recreate = !sched_resizable ||
                    (sched_buffer_owner == nullptr && sched_buffer_borrower == nullptr);
            if (cparams.pipeline_parallel && can_recreate) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                create_sched(false);
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // the margin covers the small graphs that need more than the measured one, and the alignment and padding of the banks
    for (const auto & [backend, need] : borrow_need) {
        const size_t ib     = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t have   = model.no_alloc() ? backend_buf_exp_size[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        const size_t margin = need/4;
        LLAMA_LOG_INFO("%s: %s compute buffer = %.2f MiB, the small ubatches need %.2f MiB + %.2f MiB margin\n", __func__,
                ggml_backend_name(backend), have/1024.0/1024.0, need/1024.0/1024.0, margin/1024.0/1024.0);
        moe_cache->borrow(backend, have > need + margin ? have - need - margin : 0, model.no_alloc());
    }

    // fill the MoE cache after borrowing, before the first graph; no_alloc probes skip it
    if (sched_created && !sched_child && moe_cache && memory &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training && !model.no_alloc()) {
        moe_cache->warmup();
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(),
                model.no_alloc() || sched_resizable);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(),
                        model.no_alloc() || sched_resizable);
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                        model.no_alloc() || sched_resizable);
        };
        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    if (sched_resizable) {
        ggml_backend_sched_get_buffer_state(
                sched.get(), &sched_buffer_generation, &sched_shrink_generation);
    }
    sched_reserved_tokens = n_tokens;
    sched_reserved_kv = live_kv ? n_kv : 0;

    if (live_kv) {
        LLAMA_LOG_INFO("%s: %s workspace reserve took %.2f ms (kv = %u), sched copies = %d\n",
                __func__, n_tokens == n_tokens_tg ? "decode" : "prefill",
                (t_end_us - t_start_us)/1000.0, n_kv,
                ggml_backend_sched_get_n_copies(sched.get()));
    } else if (sched_resizable) {
        LLAMA_LOG_INFO("%s: %s workspace reserve took %.2f ms, sched copies = %d\n",
                __func__, n_tokens == n_tokens_tg ? "decode" : "prefill",
                (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
    } else {
        LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
                __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
    }
}

void llama_context::refresh_moe_candidates() {
    if (!moe_candidate_refresh_pending) {
        return;
    }

    moe_candidate_refresh_pending = false;
    if (moe_candidate_replace_fns.empty()) {
        return;
    }

    ggml_backend_moe_candidate_snapshot_v2 disabled = {};
    disabled.magic = GGML_BACKEND_MOE_CANDIDATE_SNAPSHOT_V2_MAGIC;
    disabled.abi_version = GGML_BACKEND_MOE_CANDIDATE_SNAPSHOT_V2_VERSION;
    disabled.struct_size = sizeof(disabled);
    disabled.n_slots = std::max(model.moe_expert_cache_slots(), 0);

    try {
        const llama_moe_candidate_snapshot candidates(model, *loras);
        for (const auto & endpoint : moe_candidate_replace_fns) {
            const int32_t result = endpoint.second(endpoint.first, &candidates.get());
            if (result != GGML_BACKEND_MOE_CANDIDATE_REPLACE_ACCEPTED &&
                    result != GGML_BACKEND_MOE_CANDIDATE_REPLACE_REJECTED) {
                endpoint.second(endpoint.first, &disabled);
            }
        }
    } catch (...) {
        for (const auto & endpoint : moe_candidate_replace_fns) {
            endpoint.second(endpoint.first, &disabled);
        }
    }
}

void llama_context::refresh_moe_layer_owners() {
    if (model.moe_expert_cache_slots() <= 0) {
        return;
    }
    std::vector<ggml_backend_t> owners(model.layers.size(), nullptr);
    bool                        participating = false;
    bool                        supported     = true;
    for (const auto & source : model.moe_sources()) {
        if (source.layer < 0 || size_t(source.layer) >= owners.size()) {
            continue;
        }
        bool cached = false;
        for (const auto & bank : source.banks) {
            cached = cached || is_moe_cached_tensor(bank.tensor);
        }
        if (!cached) {
            continue;
        }
        participating = true;
        for (const auto & backend : backends) {
            if (ggml_backend_get_device(backend.get()) == model.dev_layer(source.layer)) {
                owners[source.layer] = backend.get();
                break;
            }
        }
        supported = supported && backend_supports_required_grouped_execution(owners[source.layer]);
    }
    const bool capability_changed            = moe_required_grouped_execution_supported != (participating && supported);
    moe_required_grouped_execution_supported = participating && supported;
    if (owners == moe_layer_owners && !capability_changed) {
        return;
    }
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
        ggml_backend_sched_reset(sched.get());
        for (auto & res : gf_res_prev) {
            res.reset();
        }
        if (gf_res_reserve) {
            gf_res_reserve->reset();
        }
        ++graph_execution_owner_generation;
    }
    moe_layer_owners   = std::move(owners);
    sched_need_reserve = true;
}

void llama_context::place_moe_regions(llm_graph_result * res) {
    if (model.moe_expert_cache_slots() <= 0 || model.split_mode() != LLAMA_SPLIT_MODE_LAYER || !loras->empty()) {
        return;
    }
    const auto & sources = model.moe_sources();
    for (auto & region : res->get_moe_regions()) {
        if (region.layer < 0 || size_t(region.layer) >= moe_layer_owners.size() || !is_moe_cached_tensor(region.down)) {
            continue;
        }
        for (uint32_t index = 0; index < sources.size() && index < GGML_BACKEND_MOE_CANDIDATE_MAX_GROUPS; ++index) {
            const auto & source = sources[index];
            if (source.layer != region.layer || source.layout == GGML_BACKEND_MOE_CANDIDATE_LAYOUT_INVALID) {
                continue;
            }
            for (const auto & bank : source.banks) {
                if (bank.tensor == region.down && bank.role == GGML_BACKEND_MOE_CANDIDATE_BANK_ROLE_DOWN_WEIGHT) {
                    region.semantic_group = index;
                    region.domain         = source.domain;
                }
            }
        }
        auto * owner = moe_layer_owners[region.layer];
        if (region.semantic_group == UINT32_MAX || !backend_supports_required_grouped_execution(owner)) {
            continue;
        }
        const bool placed = region.place(sched.get(), owner);
        LLAMA_LOG_DEBUG("moe-placement: layer=%d semantic_group=%u domain=%u owner=%s placed=%d operations=%zu\n",
                        region.layer, region.semantic_group, region.domain, ggml_backend_name(owner), placed,
                        region.operations.size());
    }
}

bool llama_context::moe_graph_supports_required_grouped(ggml_cgraph * gf) const {
    return model.moe_expert_cache_slots() > 0 && graph_supports_required_grouped_execution(sched.get(), gf);
}

void llama_context::synchronize() {
    if (!sched) {
        workspace_in_flight = false;
        return;
    }

    ggml_backend_sched_synchronize(sched.get());
    workspace_in_flight = false;

    finish_compute(n_queued_tokens, ggml_time_us() - t_compute_start_us);
    n_queued_tokens = 0;
    t_compute_start_us = 0;
    ++compute_sync_generation;
}

void llama_context::finish_compute(int64_t n_tokens, int64_t elapsed_us) {
    if (n_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += elapsed_us;
        }
        n_eval++;
    } else if (n_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += elapsed_us;
        }
        n_p_eval += n_tokens;
    }

    if (n_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }
}

uint64_t llama_context::trim_transient_memory() {
    if (!cparams.live_context_workspace) {
        return 0;
    }

    synchronize();

    using trim_fn = uint64_t (*)(ggml_backend_t);
    uint64_t released = 0;
    for (ggml_backend_t backend : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * fn = reg != nullptr ? (trim_fn) ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_cuda_trim_transient_pools") : nullptr;
        if (fn != nullptr) {
            released += fn(backend);
        }
    }
    return released;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

bool llama_context::shares_workspace_with(const llama_context & other) const {
    return sched_buffer_owner == &other || sched_buffer_borrower == &other;
}

int llama_context::attach_shared_workspace(llama_context & owner) {
    if (this == &owner || cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP ||
            !cparams.phase_aware_workspace || !owner.cparams.phase_aware_workspace ||
            model.hparams.no_alloc || owner.model.hparams.no_alloc ||
            sched_buffer_owner != nullptr || sched_buffer_borrower != nullptr ||
            owner.sched_buffer_owner != nullptr || owner.sched_buffer_borrower != nullptr) {
        return 0;
    }

    const bool compatible = std::any_of(backend_buft.begin(), backend_buft.end(), [&](ggml_backend_buffer_type_t buft) {
        return std::find(owner.backend_buft.begin(), owner.backend_buft.end(), buft) != owner.backend_buft.end();
    });
    if (!compatible) {
        return 0;
    }

    synchronize();
    owner.synchronize();
    reset_sched_workspace();

    try {
        const auto owner_plan = owner.make_sched_reserve_plan(0);
        owner.sched_reserve(owner_plan.n_tokens_max);
        owner.sched_reserve(0);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to preflight the target workspace: %s\n", __func__, err.what());
        return -1;
    }

    sched_buffer_owner = &owner;
    sched_decode_outputs = std::max(sched_decode_outputs, owner.sched_decode_outputs);

    try {
        sched_reserve(0);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to attach the draft workspace: %s\n", __func__, err.what());
        reset_sched_workspace();
        sched_buffer_owner = nullptr;
        return -1;
    }

    if (!sched_buffers_shared) {
        sched_buffer_owner = nullptr;
        return 0;
    }

    owner.sched_buffer_borrower = this;
    return 1;
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

// Resolve the effective K/V cache type of a memory object.
//
// llama_memory_i has many concrete implementations (plain KV cache, iSWA,
// DSA, DSV4, MSA, recurrent, hybrid, hybrid-iSWA, ...) and none of them
// carry a common "type_k()/type_v()" accessor on the base interface, so we
// have to downcast to figure out which one we're holding. This mirrors how
// llama-model.cpp::create_memory() picks the concrete type in the first
// place - see the switch over `arch` there.
//
// `want_k` selects K (true) or V (false). Returns GGML_TYPE_COUNT when the
// memory object has no single representative K/V type (pure recurrent
// memory, or a composite cache like DSV4 whose sub-caches - raw token
// attention, CSA/HCA compressed blocks, lightning-indexer keys - are
// configured independently and need not share a single type. Note that
// auto-asymmetric is not the reason here: it skips MLA architectures, DSV4
// included, so it never rewrites these.
static enum ggml_type llama_memory_get_kv_type(const llama_memory_i * mem, bool want_k) {
    if (!mem) {
        return GGML_TYPE_COUNT;
    }

    // plain unified/non-SWA KV cache
    if (const auto * kv = dynamic_cast<const llama_kv_cache *>(mem)) {
        return want_k ? kv->type_k() : kv->type_v();
    }

    // interleaved-SWA cache: base and swa sub-caches are built with the same
    // requested type_k/type_v and the same hparams-derived GQA ratio, so any
    // auto-asymmetric rewrite is consistent between them - report the base.
    if (const auto * kv = dynamic_cast<const llama_kv_cache_iswa *>(mem)) {
        const llama_kv_cache * base = kv->get_base();
        return base ? (want_k ? base->type_k() : base->type_v()) : GGML_TYPE_COUNT;
    }

    // DeepSeek sparse-attention (DSA): the MLA cache is the real K/V cache
    // (MLA models are always symmetric and skip auto-asymmetric); the
    // lightning-indexer cache is a separate, unrelated key-only cache.
    if (const auto * kv = dynamic_cast<const llama_kv_cache_dsa *>(mem)) {
        const llama_kv_cache * mla = kv->get_mla();
        return mla ? (want_k ? mla->type_k() : mla->type_v()) : GGML_TYPE_COUNT;
    }

    // MiniMax-style sparse attention (MSA): report the base attention cache,
    // not the separate indexer key cache.
    if (const auto * kv = dynamic_cast<const llama_kv_cache_msa *>(mem)) {
        const llama_kv_cache * base = kv->get_base();
        return base ? (want_k ? base->type_k() : base->type_v()) : GGML_TYPE_COUNT;
    }

    // DSV4: raw token attention (iSWA), plus CSA/HCA compressed block caches
    // and a lightning-indexer key cache. These are independent llama_kv_cache
    // instances configured independently, so there is no single type that
    // represents "the" cache - be honest about it rather than picking one.
    if (dynamic_cast<const llama_kv_cache_dsv4 *>(mem)) {
        return GGML_TYPE_COUNT;
    }

    // hybrid (recurrent + attention): report the attention sub-cache; the
    // recurrent sub-cache has no K/V concept (type_r/type_s instead).
    if (const auto * hy = dynamic_cast<const llama_memory_hybrid *>(mem)) {
        const llama_kv_cache * attn = hy->get_mem_attn();
        return attn ? (want_k ? attn->type_k() : attn->type_v()) : GGML_TYPE_COUNT;
    }

    if (const auto * hy = dynamic_cast<const llama_memory_hybrid_iswa *>(mem)) {
        const llama_kv_cache_iswa * attn = hy->get_mem_attn();
        const llama_kv_cache * base = attn ? attn->get_base() : nullptr;
        return base ? (want_k ? base->type_k() : base->type_v()) : GGML_TYPE_COUNT;
    }

    // pure recurrent memory (Mamba/RWKV-style): no K/V cache at all.
    if (dynamic_cast<const llama_memory_recurrent *>(mem)) {
        return GGML_TYPE_COUNT;
    }

    // unknown memory implementation - don't guess.
    return GGML_TYPE_COUNT;
}

enum ggml_type llama_context::get_kv_type_k() const {
    return llama_memory_get_kv_type(memory.get(), /* want_k */ true);
}

enum ggml_type llama_context::get_kv_type_v() const {
    return llama_memory_get_kv_type(memory.get(), /* want_k */ false);
}

bool llama_context::recurrent_sparse_snapshots_supported() const {
    return memory && memory->recurrent_sparse_snapshots_supported() && recurrent_sparse_snapshot_ops_supported;
}

bool llama_context::memory_update(bool optimize, uint32_t n_tokens_req) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        if (n_tokens_req > 0) {
            sched_reserve(n_tokens_req);
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;

        // the memory update graphs use the compute buffer without the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const bool live_kv = cparams.live_context_workspace && sched_reserved_kv > 0;
        const auto mctx = live_kv ? memory->init_reserve(sched_reserved_kv) : memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = sched_reserved_tokens > 0 ? sched_reserved_tokens :
                std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        std::vector<size_t> sizes_prev;
        for (ggml_backend_t backend : backend_ptrs) {
            sizes_prev.push_back(ggml_backend_sched_get_buffer_size(sched.get(), backend));
        }

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }

        // the memory module can raise its worst case with an update
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const size_t size = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            if (size > sizes_prev[i]) {
                backend_buf_exp_size[i] = size;
                LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                        ggml_backend_buft_name(backend_buft[i]), size / 1024.0 / 1024.0);
            }
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_nextn();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (sampling.samplers.empty() || !sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (sampling.samplers.empty() || !sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (sampling.samplers.empty() || !sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (!sampling.samplers.empty() && sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (sampling.samplers.empty() || !sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (sampling.samplers.empty() || !sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (sampling.samplers.empty() || !sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_decode_phase(enum llama_decode_phase phase) {
    switch (phase) {
        case LLAMA_DECODE_PHASE_AUTOMATIC:
        case LLAMA_DECODE_PHASE_PROMPT:
        case LLAMA_DECODE_PHASE_GENERATION:
            decode_phase = phase;
            return;
    }
    decode_phase = LLAMA_DECODE_PHASE_AUTOMATIC;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

bool llama_context::set_embeddings_layer_inp_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // only the hyper-connection graphs have an attention input that differs from the layer input
    if (value && model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }

    if (cparams.embeddings_layer_inp_attn != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_attn = value;

    return true;
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // backends also includes devices added only for ctx_other. Using one of those can copy the entire target buffer before GET_ROWS.
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & dev : model.devices) {
        if (ggml_backend_dev_supports_buft(dev.dev, buft)) {
            return true;
        }
    }

    return backend_cpu && ggml_backend_supports_buft(backend_cpu, buft);
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_nextn(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

bool llama_context::set_ple_prefetch(bool enabled) {
    if (staged_inputs_checked) { return false; }
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
    auto set_callback = reinterpret_cast<ggml_backend_set_get_rows_callback_t>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_get_rows_callback"));
    if (!set_callback) { return false; }
    synchronize();
    set_callback(backend_cpu, enabled ? +[](const ggml_tensor * table, const ggml_tensor * indices, void * data) {
        static_cast<const llama_model *>(data)->prefetch_rows(table, indices);
    } : nullptr, enabled ? const_cast<llama_model *>(&model) : nullptr);
    ple_prefetch = enabled;
    LLAMA_LOG_INFO("%s: lazy row prefetch %s for CPU GET_ROWS\n", __func__, enabled ? "enabled" : "disabled");
    return true;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_mtp_chain(bool value) {
    cparams.mtp_chain = value;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    moe_candidate_refresh_pending = true;
    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

void llama_context::place_sampled_inputs(llm_graph_result * res) {
    if (!use_sampled_input) {
        return;
    }
    for (auto * tokens : res->get_inp_token_tensors()) {
        ggml_backend_sched_set_tensor_backend(sched.get(), tokens, sampled_input_backend);
    }
    if (!use_sampled_input_async) {
        return;
    }
    for (auto * tensor = ggml_get_first_tensor(res->get_ctx()); tensor; tensor = ggml_get_next_tensor(res->get_ctx(), tensor)) {
        if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
            ggml_backend_sched_set_tensor_backend(sched.get(), tensor, sampled_input_backend);
        }
    }
}

static size_t sampled_input_staging_size(size_t size, const ggml_tensor * tensor) {
    const size_t bytes = ggml_nbytes(tensor);
    if (bytes > SIZE_MAX - 63 || GGML_PAD(bytes, 64) > SIZE_MAX - size) {
        throw std::runtime_error("sampled input staging size overflow");
    }
    return size + GGML_PAD(bytes, 64);
}

void llama_context::set_sampled_inputs(llm_graph_result * res, const llama_ubatch & ubatch) {
    auto & stage = sampled_staging[sampled_staging_next];
    sampled_staging_next = (sampled_staging_next + 1) % 2;
    if (stage.in_flight) {
        ggml_backend_event_synchronize(stage.uploaded.get());
        stage.in_flight = false;
    }

    struct input_storage {
        ggml_tensor * tensor;
        ggml_backend_buffer_t buffer;
        void * data;
        size_t offset;
    };
    std::vector<input_storage> inputs;
    size_t size = 0;
    const auto & token_tensors = res->get_inp_token_tensors();
    for (auto * tensor = ggml_get_first_tensor(res->get_ctx()); tensor; tensor = ggml_get_next_tensor(res->get_ctx(), tensor)) {
        if (!(tensor->flags & GGML_TENSOR_FLAG_INPUT) || !tensor->buffer ||
                std::find(token_tensors.begin(), token_tensors.end(), tensor) != token_tensors.end()) {
            continue;
        }
        GGML_ASSERT(!tensor->view_src && tensor->buffer && tensor->data);
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), tensor) == sampled_input_backend);
        inputs.push_back({tensor, tensor->buffer, tensor->data, size});
        size = sampled_input_staging_size(size, tensor);
    }

    if (!stage.buffer || ggml_backend_buffer_get_size(stage.buffer.get()) < size) {
        auto * device = ggml_backend_get_device(sampled_input_backend);
        if (!cparams.decode_boundary_overlap) {
            stage.buffer.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(device), std::max<size_t>(size, 64)));
            if (!stage.buffer) {
                throw std::runtime_error("failed to allocate sampled input staging");
            }
        } else {
            const size_t previous_size = stage.buffer ? ggml_backend_buffer_get_size(stage.buffer.get()) : 64;
            const size_t capacity = std::max({size, sampled_staging_reserve, previous_size <= SIZE_MAX/2 ? 2*previous_size : previous_size});
            // Grow both slots together so the next token does not repeat the pinned allocation.
            for (auto & slot : sampled_staging) {
                if (slot.buffer && ggml_backend_buffer_get_size(slot.buffer.get()) >= capacity) {
                    continue;
                }
                if (slot.in_flight) {
                    ggml_backend_event_synchronize(slot.uploaded.get());
                    slot.in_flight = false;
                }
                auto buffer = ggml_backend_buffer_ptr(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(device), capacity));
                if (!buffer) {
                    throw std::runtime_error("failed to allocate sampled input staging");
                }
                slot.buffer = std::move(buffer);
            }
        }
    }
    if (!stage.uploaded) {
        stage.uploaded.reset(ggml_backend_event_new(ggml_backend_get_device(sampled_input_backend)));
        if (!stage.uploaded) {
            throw std::runtime_error("failed to allocate sampled input event");
        }
    }

    // Input setters write into pinned storage. Restore graph pointers before submitting any work.
    auto * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(stage.buffer.get()));
    for (auto & input : inputs) {
        input.tensor->buffer = stage.buffer.get();
        input.tensor->data = base + input.offset;
    }
    const auto restore = [&]() {
        for (auto & input : inputs) {
            input.tensor->buffer = input.buffer;
            input.tensor->data = input.data;
        }
    };
    try {
        res->set_inputs(&ubatch, true);
    } catch (...) {
        restore();
        throw;
    }
    restore();
    for (const auto & input : inputs) {
        ggml_backend_tensor_set_async(sampled_input_backend, input.tensor, base + input.offset, 0, ggml_nbytes(input.tensor));
    }
    ggml_backend_event_record(stage.uploaded.get(), sampled_input_backend);
    stage.in_flight = true;
}

llm_graph_result * llama_context::process_ubatch(
        const llama_ubatch & ubatch,
        llm_graph_type gtype,
        llama_memory_context_i * mctx,
        ggml_status & ret,
        const llama_graph_execution_intent * execution_intent) {
    refresh_moe_layer_owners();
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    // Consume feedback from the previous completed decode before building the
    // next graph. Repartition itself synchronizes only when hysteresis selects
    // a new boundary, so steady-state token generation stays asynchronous.
    //
    // TurboQuant: this used to be gated on dynamic_cast<llama_memory_hybrid*>
    // with no fallback, so for a PLAIN (non-hybrid) llama_kv_cache - what
    // every model validated on this fork so far actually uses - the phase
    // never switched past its initial construction-time prefill layout, and
    // kv_stream_adapt() never ran at all. mctx->get_kv_stream_active_targets()
    // covers both cases (and, once wired up, iSWA/DSA/MSA/DSV4's sub-caches)
    // uniformly.
    if (mctx != nullptr && mctx->has_kv_stream_targets()) {
        for (const auto & active_target : mctx->get_kv_stream_active_targets()) {
            if (active_target.cache == nullptr) {
                continue;
            }
            llama_kv_stream_phase phase =
                LLAMA_KV_STREAM_PHASE_AUTOMATIC;
            if (decode_phase == LLAMA_DECODE_PHASE_PROMPT) {
                phase = LLAMA_KV_STREAM_PHASE_PROMPT;
            } else if (decode_phase == LLAMA_DECODE_PHASE_GENERATION) {
                phase = LLAMA_KV_STREAM_PHASE_GENERATION;
            }
            const bool generation =
                llama_kv_stream_phase_is_generation(
                    phase, ubatch.n_tokens);
            if (kv_stream_phase_arena.configured && generation &&
                    ubatch.n_tokens != cparams.n_seq_max) {
                LLAMA_LOG_ERROR(
                    "%s: phase arena currently supports TG1 without speculative batches\n",
                    __func__);
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }
            if (!kv_stream_switch_phase(generation, active_target.n_kv)) {
                LLAMA_LOG_ERROR(
                    "%s: failed to switch shared CUDA arena phase\n",
                    __func__);
                ret = GGML_STATUS_ALLOC_FAILED;
                return nullptr;
            }
            (void) active_target.cache->kv_stream_adapt(active_target.n_kv, ubatch.n_tokens);
        }
    }

    auto * res = get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    if (!graph_reuse_disable && gf_res_prev_active == res &&
            sampled_inputs_device == use_sampled_input_async && res->can_reuse(gparams)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
    } else {
        bool rebuild_async = cparams.decode_boundary_overlap && use_sampled_input_async && sampled_inputs_device && !cparams.cb_eval && !cparams.pipeline_parallel;
        for (int i = 0; rebuild_async && i < ggml_graph_n_nodes(gf); ++i) {
            auto * node = ggml_graph_node(gf, i);
            if (node->op != GGML_OP_NONE && !ggml_is_view(node) &&
                    ggml_backend_sched_get_tensor_backend(sched.get(), node) != sampled_input_backend) {
                rebuild_async = false;
            }
        }
        // CUDA consumes graph metadata at submission. Reallocation still fences the backing buffers in the scheduler.
        if ((use_sampled_input_async || sampled_inputs_device) && !rebuild_async) {
            ggml_backend_sched_synchronize(sched.get());
            workspace_in_flight = false;
        }
        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        try {
            gf = model.build_graph(gparams);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: failed to build graph: %s\n", __func__, err.what());
            gf = nullptr;
        }

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        place_moe_regions(res);
        place_sampled_inputs(res);
        sampled_inputs_device = use_sampled_input_async;
        const bool allocated = rebuild_async ? ggml_backend_sched_alloc_graph_async(sched.get(), gf) :
                                               ggml_backend_sched_alloc_graph(sched.get(), gf);
        if (!allocated) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            // a failed allocation can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
            if (moe_cache) {
                moe_cache->borrow_invalidate();
            }
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        if (use_sampled_input && !res->can_decode_sampled()) {
            LLAMA_LOG_ERROR("%s: rebuilt graph requires host token inputs\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
        if (use_sampled_input_async) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                auto * node = ggml_graph_node(gf, i);
                if (node->op != GGML_OP_NONE && !ggml_is_view(node) &&
                        ggml_backend_sched_get_tensor_backend(sched.get(), node) != sampled_input_backend) {
                    LLAMA_LOG_ERROR("%s: rebuilt graph requires another backend for %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                    ret = GGML_STATUS_FAILED;
                    return nullptr;
                }
            }
        }
        gf_res_prev_active = res;
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        acquire_shared_workspace();
        if (use_sampled_input) {
            if (use_sampled_input_async) {
                set_sampled_inputs(res, ubatch);
            } else {
                res->set_inputs(&ubatch, true);
            }
            for (auto * tokens : res->get_inp_token_tensors()) {
                if (!tokens->buffer) {
                    continue;
                }
                GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), tokens) == sampled_input_backend);
                GGML_ASSERT(ggml_nelements(tokens) == ubatch.n_tokens);
                for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                    GGML_ASSERT(ubatch.n_seq_id[i] == 1);
                    auto * source = sampled_input_by_seq.at(ubatch.seq_id[i][0]);
                    GGML_ASSERT(source);
                    ggml_tensor row = *source;
                    row.buffer = tokens->buffer;
                    row.data = static_cast<char *>(tokens->data) + i*sizeof(llama_token);
                    row.view_src = tokens;
                    row.view_offs = i*sizeof(llama_token);
                    ggml_backend_tensor_copy_async(sampled_input_backend, sampled_input_backend, source, &row);
                }
            }
        } else {
            res->set_inputs(&ubatch);
        }

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1, &ubatch, execution_intent);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    sampled_output_positions.clear();
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.output[i]) {
            sampled_output_positions.emplace_back(ubatch.n_seq_id[i] == 1 ? ubatch.seq_id[i][0] : -1, ubatch.pos[i]);
        }
    }
    ret = GGML_STATUS_SUCCESS;

    return res;
}

int32_t llama_context::decode_sampled(llama_seq_id seq_id, llama_pos pos, llama_token * previous) {
    const llama_sampled_decode_item item = {seq_id, pos};
    return decode_sampled(&item, 1, previous);
}

int32_t llama_context::decode_sampled(const llama_sampled_decode_item * items, int32_t n_items, llama_token * previous) {
    if (!items || n_items <= 0 || (uint32_t) n_items > n_seq_max() ||
            (uint32_t) n_items > cparams.n_batch || (uint32_t) n_items > cparams.n_ubatch ||
            model.n_devices() != 1 || cparams.pipeline_parallel || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT ||
            cparams.embeddings || cparams.embeddings_nextn || cparams.cb_eval || !memory || n_outputs == 0) {
        return 1;
    }

    auto * res = get_gf_res_prev();
    const bool host_inputs = !res->can_decode_sampled() || !memory->can_decode_sampled();
    if ((host_inputs && (!previous || !can_decode_sampled_host())) || sampled_output_positions.size() != res->t_sampled.size()) {
        return 1;
    }

    std::vector<ggml_tensor *> sources;
    std::vector<bool> seen(n_seq_max(), false);
    for (int32_t i = 0; i < n_items; ++i) {
        const auto & item = items[i];
        if (item.seq_id < 0 || (uint32_t) item.seq_id >= n_seq_max() || seen[item.seq_id] ||
                sampling.samplers.count(item.seq_id) != 1 || item.pos < 0 || item.pos != memory->seq_pos_max(item.seq_id) + 1) {
            return 1;
        }
        seen[item.seq_id] = true;
        auto * chain = sampling.samplers.at(item.seq_id);
        const int n_samplers = llama_sampler_chain_n(chain);
        if (n_samplers < 1) {
            return 1;
        }
        const char * terminal = llama_sampler_name(llama_sampler_chain_get(chain, n_samplers - 1));
        if (strcmp(terminal, "+greedy") != 0 &&
                (strcmp(terminal, "+dist") != 0 || cparams.n_outputs_max_per_seq != 1)) {
            return 1;
        }
        for (int j = 0; j + 1 < n_samplers; ++j) {
            const std::string name = llama_sampler_name(llama_sampler_chain_get(chain, j));
            if (name != "+logit-bias" && name != "+top-k" && name != "+top-p" && name != "+min-p" &&
                    name != "+temp" && name != "+temp-ext" && name != "?top-k" && name != "?top-p" &&
                    name != "?min-p" && name != "?temp" && name != "?temp-ext" && name != "?typical" &&
                    name != "?xtc" && name != "?penalties" && name != "?dry" && name != "?top-n-sigma" && name != "?logit-bias") {
                return 1;
            }
        }
        const auto position = std::make_pair(item.seq_id, item.pos - 1);
        const auto it = std::find(sampled_output_positions.begin(), sampled_output_positions.end(), position);
        if (it == sampled_output_positions.end()) {
            return 1;
        }
        auto * source = res->t_sampled[it - sampled_output_positions.begin()];
        if (!source || source->type != GGML_TYPE_I32 || ggml_nelements(source) != 1) {
            return 1;
        }
        sources.push_back(source);
    }

    auto * backend = ggml_backend_sched_get_tensor_backend(sched.get(), sources[0]);
    auto * device = backend ? ggml_backend_get_device(backend) : nullptr;
    if (!device || strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(device)), "CUDA") != 0 ||
            (!host_inputs && (!model.tok_embd || !model.tok_embd->buffer || ggml_backend_buffer_is_host(model.tok_embd->buffer) ||
             ggml_backend_buft_get_device(ggml_backend_buffer_get_type(model.tok_embd->buffer)) != device))) {
        return 1;
    }
    for (auto * source : sources) {
        if (ggml_backend_sched_get_tensor_backend(sched.get(), source) != backend || ggml_backend_buffer_is_host(source->buffer)) {
            return 1;
        }
    }
    if (host_inputs) {
        if (!loras->empty()) {
            return decode_sampled_host(items, n_items, sources, previous);
        }
        if (!staged_inputs_checked) {
            staged_inputs = llama_staged_inputs::create(model, backend, ple_prefetch);
            staged_inputs_checked = true;
            LLAMA_LOG_INFO("%s: Flash Next staged inputs %s\n", __func__, staged_inputs ? "enabled" : "unavailable, using host inputs");
            if (staged_inputs && ple_prefetch) {
                LLAMA_LOG_INFO("%s: staged PLE prefetch enabled\n", __func__);
            }
        }
        if (!staged_inputs) {
            return decode_sampled_host(items, n_items, sources, previous);
        }
    }
    const auto & token_tensors = res->get_inp_token_tensors();
    const bool move_tokens = std::any_of(token_tensors.begin(), token_tensors.end(), [&](ggml_tensor * input) {
        return ggml_backend_sched_get_tensor_backend(sched.get(), input) != backend;
    });
    if (previous) {
        if (shared_workspace_peer() || !ggml_backend_dev_host_buffer_type(device)) {
            return 1;
        }
        auto * gf = res->get_gf();
        for (int i = 0; !host_inputs && i < ggml_graph_n_nodes(gf); ++i) {
            auto * node = ggml_graph_node(gf, i);
            if (node->op != GGML_OP_NONE && !ggml_is_view(node) &&
                    ggml_backend_sched_get_tensor_backend(sched.get(), node) != backend) {
                return 1;
            }
        }
    }

    if (!sampled_input) {
        sampled_input_ctx.reset(ggml_init({ggml_tensor_overhead()*(n_seq_max() + 1), nullptr, true}));
        if (!sampled_input_ctx) {
            return -2;
        }
        auto * input = ggml_new_tensor_1d(sampled_input_ctx.get(), GGML_TYPE_I32, n_seq_max());
        ggml_set_name(input, "decode_sampled_input");
        sampled_input_rows.clear();
        for (uint32_t i = 0; i < n_seq_max(); ++i) {
            sampled_input_rows.push_back(ggml_view_1d(sampled_input_ctx.get(), input, 1, i*sizeof(llama_token)));
        }
        sampled_input_buf.reset(ggml_backend_alloc_ctx_tensors(sampled_input_ctx.get(), backend));
        if (!sampled_input_buf) {
            return -2;
        }
        sampled_input = input;
        sampled_input_backend = backend;
    }
    if (sampled_input_backend != backend) {
        return 1;
    }
    if (!sampled_output_ready || !sampled_output_host) {
        sampled_output_ready.reset(ggml_backend_event_new(device));
        sampled_output_host.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(device), n_seq_max()*sizeof(llama_token)));
        if (!sampled_output_ready || !sampled_output_host) {
            return -2;
        }
    }

    // Preserve every selected output before decode can reuse the graph and host storage.
    sampled_input_by_seq.assign(n_seq_max(), nullptr);
    for (int32_t i = 0; i < n_items; ++i) {
        ggml_backend_tensor_copy_async(backend, backend, sources[i], sampled_input_rows[i]);
        sampled_input_by_seq[items[i].seq_id] = sampled_input_rows[i];
    }
    auto * host = static_cast<llama_token *>(ggml_backend_buffer_get_base(sampled_output_host.get()));
    ggml_backend_tensor_get_async(backend, sampled_input, host, 0, n_items*sizeof(llama_token));
    ggml_backend_event_record(sampled_output_ready.get(), backend);
    if (host_inputs) {
        staged_inputs->set_source(host, sampled_output_ready.get());
    }

    if (!previous) {
        ggml_backend_event_synchronize(sampled_output_ready.get());
    }
    if (!sampled_batch) {
        sampled_batch = std::make_unique<llama_batch_ext>(this);
    }
    sampled_batch->clear();
    for (int32_t i = 0; i < n_items; ++i) {
        llama_batch_ext::token token;
        token.id = previous ? 0 : host[i];
        token.pos[0] = items[i].pos;
        token.seq_ids.insert(items[i].seq_id);
        token.output = true;
        sampled_batch->tokens.push_back(std::move(token));
    }
    use_sampled_input = true;
    use_sampled_input_async = previous != nullptr;
    sched_need_reserve |= move_tokens || (use_sampled_input_async && !sampled_inputs_device);
    const int64_t preceding_tokens = n_queued_tokens;
    const uint64_t preceding_generation = compute_sync_generation;
    int32_t ret;
    try {
        ret = decode(*sampled_batch);
        if (host_inputs) {
            staged_inputs->finish();
        }
        if (previous) {
            ggml_backend_event_synchronize(sampled_output_ready.get());
            if (preceding_generation == compute_sync_generation && preceding_tokens > 0) {
                const int64_t now = ggml_time_us();
                finish_compute(preceding_tokens, now - t_compute_start_us);
                n_queued_tokens -= preceding_tokens;
                t_compute_start_us = n_queued_tokens > 0 ? now : 0;
            }
            std::copy_n(host, n_items, previous);
            if (ret == 0) {
                for (int32_t i = 0; i < n_items; ++i) {
                    memory->seq_set_last_token(items[i].seq_id, items[i].pos, previous[i]);
                }
            }
        }
    } catch (...) {
        use_sampled_input = false;
        use_sampled_input_async = false;
        if (host_inputs) {
            try { staged_inputs->finish(); } catch (...) {}
        }
        synchronize();
        throw;
    }
    use_sampled_input = false;
    use_sampled_input_async = false;
    return ret == 0 ? 0 : (ret < 0 ? ret : -3);
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // Encoders output every token; memoryless decoders honor the requested output flags.
    llama_graph_execution_intent execution_intent;
    llama_speculative_execution_policy speculative_policy;
    llama_speculative_execution_policy * speculative_policy_out =
        cparams.ctx_type == LLAMA_CONTEXT_TYPE_DRAFT ? &speculative_policy : nullptr;
    if (!batch_init_with_speculative_execution_policy(
            *balloc, cparams.ctx_type, batch_inp, model.vocab, memory || cparams.embeddings,
            model.moe_expert_cache_slots(), moe_required_grouped_execution_supported, speculative_policy_out)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    try {
        sched_reserve(n_tokens);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to reserve compute workspace: %s\n", __func__, err.what());
        return -2;
    }
    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(
        ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status,
        speculative_policy.preserve_intent ? &execution_intent : nullptr);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        // chain mode: logits are [2, n_chain] (token_id, prob) pairs, not [n_vocab, n_outputs]
        const size_t logits_bytes = cparams.mtp_chain ? ggml_nbytes(t_logits) : (size_t) n_outputs * n_vocab * sizeof(float);
        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, logits_bytes);
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_nextn();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if ((model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp, const llama_decode_execution_intent * intent) {
    llama_graph_execution_intent execution_intent;
    bool has_execution_intent = false;
    if (intent != nullptr && (!memory || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT ||
            intent->verification_span > cparams.n_ubatch ||
            !target_verification_intent_valid(intent, batch_inp, execution_intent))) {
        LLAMA_LOG_ERROR("%s: invalid target verification execution intent\n", __func__);
        return -1;
    }
    has_execution_intent = intent != nullptr;
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    llama_speculative_execution_policy speculative_policy;
    llama_speculative_execution_policy * speculative_policy_out = !has_execution_intent &&
        (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DRAFT || cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) ?
            &speculative_policy : nullptr;
    if (!batch_init_with_speculative_execution_policy(
            *balloc, cparams.ctx_type, batch_inp, vocab, output_all,
            model.moe_expert_cache_slots(), moe_required_grouped_execution_supported, speculative_policy_out,
            intent != nullptr ? intent->verification_span : 0)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    if (speculative_policy_out != nullptr) {
        if (speculative_policy.fail_closed) {
            LLAMA_LOG_ERROR("%s: unsupported speculative grouped MoE batch structure\n", __func__);
            return -2;
        }
        if (speculative_policy.preserve_intent) {
            execution_intent.domain = speculative_policy.domain;
            execution_intent.row_semantics = speculative_policy.row_semantics;
            has_execution_intent = true;
        }
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    const bool live_exact_batch_plan = cparams.live_context_workspace;

    if (!live_exact_batch_plan) {
        try {
            sched_reserve(n_tokens_all);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: failed to reserve compute workspace: %s\n", __func__, err.what());
            return -2;
        }
    }
    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    bool did_optimize = false;

    // handle any pending shifts/copies
    try {
        memory_update(false, live_exact_batch_plan ? n_tokens_all : 0);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to update memory: %s\n", __func__, err.what());
        return -2;
    }

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        bool optimized;
                        try {
                            optimized = memory_update(true, live_exact_batch_plan ? n_tokens_all : 0);
                        } catch (const std::exception & err) {
                            LLAMA_LOG_ERROR("%s: failed to optimize memory: %s\n", __func__, err.what());
                            return -2;
                        }
                        if (optimized) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    if (live_exact_batch_plan) {
        try {
            sched_reserve(n_tokens_all, mctx->get_attn_reserve_n_kv());
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: failed to reserve live-context workspace: %s\n", __func__, err.what());
            return -2;
        }
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    do {
        const auto & ubatch = mctx->get_ubatch();
        if (has_execution_intent && !ubatch_matches_graph_execution_intent(
                cparams.ctx_type, model.moe_expert_cache_slots(), ubatch, execution_intent)) {
            LLAMA_LOG_ERROR("%s: ubatch does not match the validated execution intent\n", __func__);
            return -2;
        }

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        const auto * res = process_ubatch(
            ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status,
            has_execution_intent ? &execution_intent : nullptr);

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                // chain mode: logits are [2, n_chain] pairs, not [n_vocab, n_outputs]
                const size_t extract_bytes = cparams.mtp_chain
                    ? ggml_nbytes(t_logits)
                    : (size_t) n_outputs * n_vocab * sizeof(float);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, extract_bytes);
            }
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_nextn();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out   = hparams.n_embd_out();
    const auto n_embd_nextn = hparams.n_embd_nextn();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_nextn*n_outputs_max : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_nextn * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        if (!use_sampled_input_async) {
            std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
        }
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;
    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);
    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();
    const uint64_t n_embd_nextn = model.hparams.n_embd_nextn();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_nextn; k++) {
                std::swap(embd_nextn.data[i0*n_embd_nextn + k], embd_nextn.data[i1*n_embd_nextn + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_nextn; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_nextn + k], embd_nextn.data[j*n_embd_nextn + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    refresh_moe_layer_owners();
    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type), true);

    res->reset();

    auto * gf = model.build_graph(gparams);

    // verify transform coverage on the pristine graph: after scheduling,
    // cross-backend copies break the producer chain the check follows
    if (gf && (!model.hadamard_rotations.empty() || !model.hadamard_inverses.empty())) {
        llama_verify_hadamard_graph(gf, model.hadamard_rotations, model.hadamard_inverses, moe_cache.get());
    }
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    if (cparams.decode_boundary_overlap && n_tokens == n_seqs) {
        size_t size = 0;
        for (auto * tensor = ggml_get_first_tensor(res->get_ctx()); tensor; tensor = ggml_get_next_tensor(res->get_ctx(), tensor)) {
            if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
                size = sampled_input_staging_size(size, tensor);
            }
        }
        sampled_staging_reserve = std::max(sampled_staging_reserve, size);
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    place_moe_regions(res);
    place_sampled_inputs(res);
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        // a failed reserve can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                                   bool   is_reserve) const {
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.is_reserve  =*/ is_reserve,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales    =*/ &model.w_scales,
        /*.hadamard_rotations =*/&model.hadamard_rotations,
        /*.hadamard_inverses  =*/&model.hadamard_inverses,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
        /*.staged_inputs =*/ use_sampled_input_async && !is_reserve && ubatch.n_tokens == 1 ? staged_inputs.get() : nullptr,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched,
    const llama_ubatch * ubatch,
    const llama_graph_execution_intent * execution_intent) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    if (shared_workspace_peer() != nullptr) {
        workspace_in_flight = true;
    }

    copy_experts.reset();

    ggml_status status;
    const bool  required_grouped_supported = moe_graph_supports_required_grouped(gf);
    if (ubatch != nullptr && execution_intent != nullptr &&
            execution_intent->domain == GGML_GRAPH_EXECUTION_DOMAIN_MAIN) {
        if (!ubatch_matches_graph_execution_intent(
                cparams.ctx_type, model.moe_expert_cache_slots(), *ubatch, *execution_intent)) {
            LLAMA_LOG_ERROR("%s: target verification ubatch does not match the validated intent\n", __func__);
            return GGML_STATUS_FAILED;
        }
        ggml_graph_execution_certificate certificate = {};
        certificate.magic = GGML_GRAPH_EXECUTION_CERTIFICATE_MAGIC;
        certificate.abi_version = GGML_GRAPH_EXECUTION_CERTIFICATE_VERSION;
        certificate.struct_size = sizeof(certificate);
        certificate.flags =
            required_grouped_execution_flags(model.moe_expert_cache_slots(), required_grouped_supported);
        certificate.domain = GGML_GRAPH_EXECUTION_DOMAIN_MAIN;
        certificate.row_semantics = GGML_GRAPH_EXECUTION_ROW_SEMANTICS_SPECULATIVE;
        certificate.owner_namespace = graph_execution_owner_namespace;
        certificate.owner_generation = graph_execution_owner_generation;
        certificate.n_rows = ubatch->n_tokens;
        certificate.n_sequences = ubatch->n_seqs_unq;
        status = ggml_backend_sched_graph_compute_async_ext(sched.get(), gf, &certificate);
    } else if (ubatch != nullptr && execution_intent != nullptr &&
            (execution_intent->domain == GGML_GRAPH_EXECUTION_DOMAIN_DRAFT ||
             execution_intent->domain == GGML_GRAPH_EXECUTION_DOMAIN_MTP)) {
        if (!ubatch_matches_graph_execution_intent(
                cparams.ctx_type, model.moe_expert_cache_slots(), *ubatch, *execution_intent)) {
            LLAMA_LOG_ERROR("%s: speculative ubatch does not match the validated grouped intent\n", __func__);
            return GGML_STATUS_FAILED;
        }
        ggml_graph_execution_certificate certificate = {};
        certificate.magic = GGML_GRAPH_EXECUTION_CERTIFICATE_MAGIC;
        certificate.abi_version = GGML_GRAPH_EXECUTION_CERTIFICATE_VERSION;
        certificate.struct_size = sizeof(certificate);
        certificate.flags =
            required_grouped_execution_flags(model.moe_expert_cache_slots(), required_grouped_supported);
        certificate.domain = execution_intent->domain;
        certificate.row_semantics = execution_intent->row_semantics;
        certificate.owner_namespace = graph_execution_owner_namespace;
        certificate.owner_generation = graph_execution_owner_generation;
        certificate.n_rows = ubatch->n_tokens;
        certificate.n_sequences = ubatch->n_seqs_unq;
        status = ggml_backend_sched_graph_compute_async_ext(sched.get(), gf, &certificate);
    } else if (execution_intent != nullptr) {
        LLAMA_LOG_ERROR("%s: unsupported graph execution intent\n", __func__);
        return GGML_STATUS_FAILED;
    } else if (ubatch != nullptr && ubatch_has_independent_rows(*ubatch)) {
        ggml_graph_execution_certificate certificate = {};
        certificate.magic = GGML_GRAPH_EXECUTION_CERTIFICATE_MAGIC;
        certificate.abi_version = GGML_GRAPH_EXECUTION_CERTIFICATE_VERSION;
        certificate.struct_size = sizeof(certificate);
        certificate.owner_namespace = graph_execution_owner_namespace;
        certificate.owner_generation = graph_execution_owner_generation;
        certificate.n_rows = ubatch->n_tokens;
        certificate.n_sequences = ubatch->n_seqs_unq;
        certificate.row_semantics = GGML_GRAPH_EXECUTION_ROW_SEMANTICS_INDEPENDENT;
        switch (cparams.ctx_type) {
            case LLAMA_CONTEXT_TYPE_DEFAULT: certificate.domain = GGML_GRAPH_EXECUTION_DOMAIN_MAIN;  break;
            case LLAMA_CONTEXT_TYPE_DRAFT  : certificate.domain = GGML_GRAPH_EXECUTION_DOMAIN_DRAFT; break;
            case LLAMA_CONTEXT_TYPE_MTP    : certificate.domain = GGML_GRAPH_EXECUTION_DOMAIN_MTP;   break;
        }
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DRAFT || cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            certificate.flags =
                required_grouped_execution_flags(model.moe_expert_cache_slots(), required_grouped_supported);
        }
        status = ggml_backend_sched_graph_compute_async_ext(sched.get(), gf, &certificate);
    } else {
        if ((cparams.ctx_type == LLAMA_CONTEXT_TYPE_DRAFT || cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) &&
            required_grouped_execution_flags(model.moe_expert_cache_slots(), required_grouped_supported) !=
                GGML_GRAPH_EXECUTION_CERTIFICATE_FLAG_NONE) {
            LLAMA_LOG_ERROR("%s: unsupported speculative grouped MoE execution shape\n", __func__);
            return GGML_STATUS_FAILED;
        }
        status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // with n_copies > 1, the scheduler shares one device copy across splits, so later passes would miss experts
    if (ggml_backend_sched_get_n_copies(lctx->sched.get()) > 1) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e && !lctx->moe_cache->upload_experts(src, dst, next*expert_size, (e - next)*expert_size)) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0 && !(lctx->moe_cache && lctx->moe_cache->upload_experts(src, dst, offset, size))) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    if (lctx->moe_cache) {
        lctx->moe_cache->flush_uploads(backend);
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_layout : public llama_io_write_i {
public:
    bool layout_only() const override { return true; }

    void write(const void * src, size_t size) override {
        const auto * bytes = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
        size_written += size;
    }

    void write_tensor(ggml_tensor *, size_t, size_t) override {}

    size_t n_bytes() override { return size_written; }

    uint64_t hash = 14695981039346656037ULL; // FNV-1a
    size_t size_written = 0;
};

uint64_t llama_state_seq_compat_id(const llama_context * ctx) {
    const auto & model   = ctx->get_model();
    const auto & cparams = ctx->get_cparams();

    llama_io_write_layout io;
    const auto add = [&io](const auto & value) {
        io.write(&value, sizeof(value));
    };

    add((uint32_t) LLAMA_STATE_SEQ_VERSION);
    add(model.arch);
    add(cparams.ctx_type);
    add(cparams.n_rs_seq);
    add(cparams.causal_attn);
    add(cparams.rope_freq_base);
    add(cparams.rope_freq_scale);

    for (uint32_t il = 0; il < model.layers.size(); ++il) {
        if (!model.hparams.has_rope(il)) {
            continue;
        }
        const auto rp = model.get_rope_params(cparams, il);
        add(il);
        add(rp.n_rot);
        add(rp.n_offs);
        add(rp.type);
        add(rp.n_ctx_orig);
        add(rp.freq_base);
        add(rp.freq_scale);
        add(rp.ext_factor);
        add(rp.attn_factor);
        add(rp.beta_fast);
        add(rp.beta_slow);
        io.write_string(rp.factors ? ggml_get_name(rp.factors) : "");
    }

    if (const auto * memory = ctx->get_memory()) {
        memory->state_write(io, 0);
    }
    return io.hash;
}

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else if (!sched_child) {
        // the compute buffers shared with the parent context are counted by the parent
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

llama_test_moe_cache_borrow_info llama_context::moe_cache_borrow_info(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_info(dev) : llama_test_moe_cache_borrow_info{};
}

size_t llama_context::moe_cache_borrow_size(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_size(dev) : 0;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.kv_gpu_layers               =*/ 0,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_mode              =*/ LLAMA_MOE_CACHE_MODE_UNSPECIFIED,
        /*.moe_cache_budget_mib        =*/ 0,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.kv_offload_dir              =*/ nullptr,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.sched_async_cpu             =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.kv_cpu_pinned               =*/ false,
        /*.recurrent_state_offload     =*/ false,
        /*.phase_aware_workspace       =*/ false,
        /*.live_context_workspace      =*/ false,
        /*.decode_boundary_overlap     =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
        /*.kv_stream_arena_mib         =*/ 0,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    // TurboQuant cache types require flash attention — auto-enable if disabled
    if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED &&
        (params.type_k == GGML_TYPE_TURBO2_0 || params.type_k == GGML_TYPE_TURBO3_0 || params.type_k == GGML_TYPE_TURBO4_0 ||
         params.type_v == GGML_TYPE_TURBO2_0 || params.type_v == GGML_TYPE_TURBO3_0 || params.type_v == GGML_TYPE_TURBO4_0)) {
        LLAMA_LOG_WARN("%s: turbo cache types require flash_attn — enabling automatically\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        const bool k_is_turbo = (params.type_k == GGML_TYPE_TURBO2_0 ||
                                 params.type_k == GGML_TYPE_TURBO3_0 ||
                                 params.type_k == GGML_TYPE_TURBO4_0);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            uint32_t head_k = model->hparams.n_embd_head_k(il);
            // Turbo types zero-pad heads to next multiple of 128 in llama-kv-cache.cpp
            if (k_is_turbo && head_k % 128 != 0) {
                head_k = ((head_k + 127) / 128) * 128;
            }
            if (head_k % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        const bool v_is_turbo = (params.type_v == GGML_TYPE_TURBO2_0 ||
                                 params.type_v == GGML_TYPE_TURBO3_0 ||
                                 params.type_v == GGML_TYPE_TURBO4_0);
        const bool is_mla = model->hparams.is_mla();
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            uint32_t head_v = model->hparams.n_embd_head_v(il);
            // Turbo types zero-pad; MLA has no separate V cache (V = view of K)
            if (v_is_turbo && !is_mla && head_v % 128 != 0) {
                head_v = ((head_v + 127) / 128) * 128;
            }
            if (head_v % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

bool llama_recurrent_sparse_snapshots_supported(const llama_context * ctx) {
    return ctx != nullptr && ctx->recurrent_sparse_snapshots_supported();
}

bool llama_recurrent_set_sparse_snapshot_mode(llama_context * ctx, bool enabled, int32_t selected_token) {
    if (ctx == nullptr || ctx->get_memory() == nullptr || (enabled && !ctx->recurrent_sparse_snapshots_supported())) {
        return false;
    }
    return ctx->get_memory()->recurrent_set_sparse_snapshot_mode(enabled, selected_token);
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

void llama_set_decode_phase(
        llama_context * ctx, enum llama_decode_phase phase) {
    ctx->set_decode_phase(phase);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

uint32_t llama_n_spans_max(const llama_context * ctx) {
    return llm_graph_n_spans_max(ctx->get_cparams());
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

bool llama_set_embeddings_layer_inp_attn(llama_context * ctx, bool value) {
    return ctx->set_embeddings_layer_inp_attn(value);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

bool llama_set_ple_prefetch(llama_context * ctx, bool enabled) {
    return ctx->set_ple_prefetch(enabled);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

bool llama_model_supports_mtp_chain(const llama_model * model) {
    return model != nullptr && model->arch == LLM_ARCH_QWEN35;
}

void llama_set_mtp_chain(llama_context * ctx, bool value) {
    ctx->set_mtp_chain(value);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

enum ggml_type llama_get_kv_cache_type_k(const struct llama_context * ctx) {
    if (!ctx) {
        return GGML_TYPE_COUNT;
    }

    return ctx->get_kv_type_k();
}

enum ggml_type llama_get_kv_cache_type_v(const struct llama_context * ctx) {
    if (!ctx) {
        return GGML_TYPE_COUNT;
    }

    return ctx->get_kv_type_v();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}





// Public legacy batches use the same canonical extended implementation.
int llama_context::encode(const llama_batch & batch_inp) {
    if (!batch_compat) {
        batch_compat = std::make_unique<llama_batch_ext>(this);
    }
    batch_compat->clear();
    llama_batch_compat::init(*batch_compat, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*batch_compat);
}

int llama_context::decode(const llama_batch & batch_inp, const llama_decode_execution_intent * intent) {
    // Intent-bearing legacy calls require explicit token/position/sequence/output arrays.
    if (intent != nullptr && (batch_inp.token == nullptr || batch_inp.embd != nullptr ||
            batch_inp.pos == nullptr || batch_inp.n_seq_id == nullptr || batch_inp.seq_id == nullptr ||
            batch_inp.logits == nullptr)) {
        return -1;
    }
    if (intent != nullptr) {
        for (int32_t row = 0; row < batch_inp.n_tokens; ++row) {
            if (batch_inp.n_seq_id[row] != 1 || batch_inp.seq_id[row] == nullptr) {
                return -1;
            }
        }
    }
    if (!batch_compat) {
        batch_compat = std::make_unique<llama_batch_ext>(this);
    }
    batch_compat->clear();
    llama_batch_compat::init(*batch_compat, batch_inp);
    return decode(*batch_compat, intent);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch, nullptr);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode_ext(
        llama_context * ctx,
          llama_batch   batch,
    const llama_decode_execution_intent * intent) {
    const int ret = ctx->decode(batch, intent);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode_sampled(llama_context * ctx, llama_seq_id seq_id, llama_pos pos) {
    return ctx ? ctx->decode_sampled(seq_id, pos) : -1;
}

int32_t llama_decode_sampled_async(llama_context * ctx, llama_seq_id seq_id, llama_pos pos, llama_token * previous) {
    return ctx && previous ? ctx->decode_sampled(seq_id, pos, previous) : -1;
}

int32_t llama_decode_sampled_batch_async(llama_context * ctx, const llama_sampled_decode_item * items, int32_t n_items, llama_token * previous) {
    return ctx && previous ? ctx->decode_sampled(items, n_items, previous) : -1;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    return llama_process_ext(ctx, type, batch, nullptr);
}

int32_t llama_process_ext(
        llama_context * ctx,
        llama_process_type type,
        llama_batch_ext * batch,
        const llama_decode_execution_intent * intent) {
    if (ctx == nullptr || batch == nullptr) {
        return -1;
    }
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return intent == nullptr ? ctx->encode(*batch) : -1;
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch, intent);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_info(dev);
}

size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_size(dev);
}

bool llama_get_compute_shareable(const struct llama_context * ctx) {
    return ctx->sched_shareable();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

int32_t llama_attach_shared_workspace(llama_context * borrower, llama_context * owner) {
    if (borrower == nullptr || owner == nullptr) {
        return 0;
    }
    return borrower->attach_shared_workspace(*owner);
}

bool llama_contexts_share_workspace(const llama_context * ctx_a, const llama_context * ctx_b) {
    return ctx_a != nullptr && ctx_b != nullptr && ctx_a->shares_workspace_with(*ctx_b);
}

uint64_t llama_trim_transient_memory(llama_context * ctx) {
    return ctx != nullptr ? ctx->trim_transient_memory() : 0;
}
