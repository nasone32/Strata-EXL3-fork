#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::plan {

struct Geometry {
    int n_layers = 48;
    int n_qsa_layers = 12;
    int n_kv_heads = 2;
    int head_dim = 256;
    int kv_group = 64;
    int qsa_block = 4;
    int indexer_q_heads = 4;
    int indexer_key_heads = 1;
    int indexer_key_dim = 128;

    int ssm_state_size = 128;
    int ssm_v_heads = 48;
    int ssm_d_conv = 4;
    int ssm_conv_channels = 10240;

    int n_gdn_layers() const { return n_layers - n_qsa_layers; }
};

struct Costs {
    uint64_t expert_blob = 1382400;
    uint64_t dense_bytes = 0;
    uint64_t embd_bytes = 0;
    uint64_t mtp_bytes = 0;
    uint64_t workspace_bytes = 0;
    uint64_t state_bytes = 0;
};

inline uint64_t state_bytes(const Geometry& g) {
    const uint64_t per_layer = (uint64_t) g.ssm_state_size * (uint64_t) g.ssm_v_heads *
                                   (uint64_t) g.ssm_state_size * sizeof(float) +
                               (uint64_t) (g.ssm_d_conv - 1) * (uint64_t) g.ssm_conv_channels * sizeof(float);
    return (uint64_t) g.n_gdn_layers() * per_layer;
}

inline uint64_t kv_bytes_per_token(const Geometry& g) {
    const uint64_t kv_elems = 2ull * g.n_kv_heads * g.head_dim;
    const uint64_t kv_scales = (kv_elems / (uint64_t)g.kv_group) * 2;
    const uint64_t per_layer = kv_elems * 1 + kv_scales;
    const uint64_t idx_layer =
        (uint64_t) g.indexer_key_heads * (uint64_t) g.indexer_key_dim / (uint64_t) g.qsa_block;
    return (uint64_t)g.n_qsa_layers * (per_layer + idx_layer);
}

struct Plan {
    uint64_t max_context = 0;
    uint64_t kv_bytes = 0;
    uint64_t state_bytes = 0;
    uint64_t cache_bytes = 0;
    uint64_t cache_slots = 0;
    uint64_t vram_budget = 0;
    uint64_t vram_used = 0;
    uint64_t dram_experts = 0;
    std::vector<std::string> notes;
};

struct DoesNotClose : std::runtime_error {
    explicit DoesNotClose(const std::string& w) : std::runtime_error(w) {}
};

inline uint64_t vram_pool_bytes() {
    return 5943000000ull;
}

inline Plan make_plan(uint64_t max_context, const Geometry& g, const Costs& c,
                      uint64_t pool = vram_pool_bytes()) {
    Plan p;
    p.max_context = max_context;
    p.vram_budget = pool;
    p.kv_bytes = kv_bytes_per_token(g) * max_context;
    p.state_bytes = c.state_bytes;
    p.dram_experts = c.dense_bytes + c.embd_bytes;

    const uint64_t fixed = c.dense_bytes + c.embd_bytes + c.mtp_bytes + c.workspace_bytes + c.state_bytes;
    if (p.kv_bytes + fixed > pool) {
        throw DoesNotClose("max-context " + std::to_string(max_context) + " needs " +
                           std::to_string(p.kv_bytes + fixed) + " B of the " + std::to_string(pool) +
                           " B VRAM pool; reduce --max-context");
    }
    p.cache_bytes = pool - p.kv_bytes - fixed;
    p.cache_slots = p.cache_bytes / c.expert_blob;
    p.vram_used = pool - p.cache_bytes % c.expert_blob;
    if (p.cache_slots == 0) {
        throw DoesNotClose("no room for even one expert cache slot at max-context " +
                           std::to_string(max_context));
    }
    return p;
}

inline std::string to_string(const Plan& p) {
    auto gb = [](uint64_t b) { return std::to_string(b / 1e9); };
    std::string s;
    s += "memory plan  --max-context " + std::to_string(p.max_context) + "\n";
    s += "  KV + indexer keys   " + gb(p.kv_bytes) + " GB\n";
    s += "  recurrent state     " + gb(p.state_bytes) + " GB  (GDN recurrence + conv history, NOT evictable)\n";
    s += "  expert cache        " + gb(p.cache_bytes) + " GB  (" + std::to_string(p.cache_slots) +
         " slots of 1,382,400 B)\n";
    s += "  VRAM pool           " + gb(p.vram_budget) + " GB\n";
    s += "  expert arena (DRAM) " + gb(p.dram_experts) + " GB\n";
    for (const std::string& n : p.notes) s += "  note: " + n + "\n";
    return s;
}

}
