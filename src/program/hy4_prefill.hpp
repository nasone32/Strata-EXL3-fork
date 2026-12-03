// src/program/hy4_prefill.hpp - Stage 5 high-speed batched prefill for Hy4 Flash EXL3 (gfx1100 WMMA).
//
// Self-contained prefill engine for M = 64..2048 prompt chunks on RDNA3 (gfx11):
//   * Dense EXL3 K5/K3 projections: 128x128 tile reconstruction into a single reusable 100 MiB FP16 slab
//     followed by BK=64 grouped RDNA3 WMMA GEMM (v_wmma_f32_16x16x16_f16_w32);
//   * Per-head planar Q8_0 k_b and gated v_b: batched strided 64x64 4-wave WMMA;
//   * Attention: unified 16-head x 32-key causal WMMA Flash-MLA with LDS V reuse and sink folding,
//     plus parallel sparse indexer pooling and WMMA group scoring (pos >= 2048);
//   * MoE: self-contained clamped K3 mul1 routed_wmma (Band-8 + Native, stg_slots = 9, K = 32 paired MMA)
//     across Main GPU 0 resident hits, Peer GPU 1 on-card weighted folding, double-buffered cold arena
//     waves via a 16-slot pinned staging ring, and background AVX-512 Band-8 CPU assist on tiny tail groups.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "hy4_gpu.hpp"

namespace strata::hy4p {

constexpr int kMaxChunk = hy4g::kMaxPrefillChunk;   // 2048 tokens per prefill chunk
constexpr size_t kMainWorkspaceBytes = 836ull << 20; // fits inside R = 8 lent ranks (8 x 104.5 MiB)

// True when `device` is an RDNA3 (gfx11) wave32 GPU supporting v_wmma_f32_16x16x16_f16_w32.
bool supported(int device);

struct PrefillCallbacks {
    void* ctx = nullptr;
    // 0: cold / CPU tier, 1: Main GPU 0 resident, 2: Peer GPU 1 resident
    uint8_t (*tier_of)(void* ctx, int il, int expert) = nullptr;
    const hy4x::DeviceExpert* (*main_expert)(void* ctx, int il, int expert) = nullptr;
    const hy4x::DeviceExpert* (*peer_expert)(void* ctx, int il, int expert) = nullptr;
    // Non-null when --expert-arena is staged: returns the 2.55 MiB record in host RAM (Band-8 or Native).
    const uint8_t* (*cold_record)(void* ctx, int il, int expert) = nullptr;
    const uint8_t* arena_base = nullptr;
    size_t arena_bytes = 0;
    // Background CPU MoE service for small cold tail groups (or all cold groups without --expert-arena).
    void (*cpu_moe_bg)(void* ctx, int il, const float* xr_host, int m_tokens, const int* ids,
                       const int* tok_rows, const int* out_rows, int count, float* out_host) = nullptr;
    void (*cpu_moe_join)(void* ctx, int il) = nullptr;
    // Per-layer route accounting (--record-routes, tier counters, --expert-adapt observation).
    void (*observe_routes)(void* ctx, int il, int m_tokens, const int32_t* ids_host) = nullptr;
};

struct ChunkInput {
    int m = 0;                                // tokens in this chunk, 1..kMaxChunk
    int pos0 = 0;                             // absolute position of chunk row 0
    const float* tok_rows = nullptr;          // [m][H]
    const float* engram_rows[4]{};            // [m][F] per Engram module 0..3
    const uint8_t* engram_active[4]{};        // [m] per Engram module 0..3
    const float* rope = nullptr;              // [m][2][R/2][2]
    const float* rope_pooled = nullptr;       // [m][R/2][2]
    bool final_chunk = false;                 // evaluate lm_head on row m - 1 and latch DFly2 taps
    bool want_full_logits = false;            // download all Vocab logits on final_chunk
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

// --self-test-hip: synthetic checks of dense trellis recon + BK=64 WMMA, batched planar Q8_0 WMMA,
// causal 16-head x 32-key WMMA Flash-MLA (with sink), and clamped K3 mul1 routed_wmma (Native + Band-8).
bool self_test(int device);

} // namespace strata::hy4p
