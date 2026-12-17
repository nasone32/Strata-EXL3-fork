#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "hy4_gpu.hpp"

namespace strata::hy4p {

constexpr int kMaxChunk = hy4g::kMaxPrefillChunk;
constexpr size_t kMainWorkspaceBytes = 836ull << 20;

bool supported(int device);

struct PrefillCallbacks {
    void* ctx = nullptr;
    uint8_t (*tier_of)(void* ctx, int il, int expert) = nullptr;
    const hy4x::DeviceExpert* (*main_expert)(void* ctx, int il, int expert) = nullptr;
    const hy4x::DeviceExpert* (*peer_expert)(void* ctx, int il, int expert) = nullptr;
    const uint8_t* (*cold_record)(void* ctx, int il, int expert) = nullptr;
    const uint8_t* arena_base = nullptr;
    size_t arena_bytes = 0;
    void (*cpu_moe_bg)(void* ctx, int il, const float* xr_host, int m_tokens, const int* ids,
                       const int* tok_rows, const int* out_rows, int count, float* out_host) = nullptr;
    void (*cpu_moe_join)(void* ctx, int il) = nullptr;
    void (*observe_routes)(void* ctx, int il, int m_tokens, const int32_t* ids_host) = nullptr;
};

struct ChunkInput {
    int m = 0;
    int pos0 = 0;
    const float* tok_rows = nullptr;
    const float* engram_rows[4]{};
    const uint8_t* engram_active[4]{};
    const float* rope = nullptr;
    const float* rope_pooled = nullptr;
    bool final_chunk = false;
    bool want_full_logits = false;
};

class PrefillEngine {
public:
    PrefillEngine(hy4g::Engine& engine, int max_chunk, size_t total_prompt_plus_gen,
                  uint8_t* lent_dev, size_t lent_bytes, size_t main_reserve_bytes,
                  int peer_device, size_t peer_reserve_bytes, bool band8_experts, bool fractional_experts,
                  bool avx2_swz2_experts = false);
    ~PrefillEngine();
    PrefillEngine(const PrefillEngine&) = delete;
    PrefillEngine& operator=(const PrefillEngine&) = delete;

    void run_chunk(const ChunkInput& in, const PrefillCallbacks& cb,
                   int* out_argmax, float* out_logits);

    static size_t workspace_bytes(int max_chunk, size_t max_sparse_rows = 65536, bool fractional_experts = false);
    size_t main_extra_bytes() const;
    size_t peer_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

bool self_test(int device);

}
