// src/program/hy4_prefill.hip - Stage 5 high-speed batched prefill engine & self-tests for Hy4 Flash EXL3.

#include "hy4_prefill.hpp"

#include "hy4_dfly.hpp"
#include "hy4_exl3.hpp"
#include "hy4_prefill_attn.cuh"
#include "hy4_prefill_dense.cuh"
#include "hy4_prefill_moe.cuh"
#include "hy4_prefill_stager.cuh"

#include "strata/core/exl3_band8_permute.hpp"
#include "strata/kernels/cpu/exl3.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <immintrin.h>
#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::hy4p {

namespace {

using namespace detail;

constexpr int kPeerRowsCap = 16384; // > 50% of 32,768 routes (multi-pass if exceeded)
constexpr int kScoreBatchQueries = 256;

void check_hip(hipError_t code, const char* op) {
    if (code != hipSuccess)
        throw std::runtime_error(std::string("Hy4 Prefill: ") + op + ": " + hipGetErrorString(code));
}

struct DevGuard {
    int prev = 0;
    explicit DevGuard(int d) {
        (void)hipGetDevice(&prev);
        if (prev != d) check_hip(hipSetDevice(d), "select device");
    }
    ~DevGuard() {
        if (prev >= 0) (void)hipSetDevice(prev);
    }
};

constexpr size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

hy4x::RecordParts k3_record_layout(bool frac = false) {
    const hy4::TrellisLinear probe{nullptr, nullptr, nullptr, F / 16, F / 16, 3, 2, F, int(frac)};
    return hy4x::expert_record_layout(probe, probe, probe);
}

struct MainWorkspacePlan {
    size_t total_bytes = 0;
    // Persistent
    size_t off_x = 0, off_rope = 0, off_rope_pooled = 0, off_engram = 0, off_engram_act = 0, off_dfly_sel = 0;
    std::array<size_t, kNumColdBufs> off_moe_cold{};
    // Sub-Phase A: Engram
    size_t off_eng_x16 = 0, off_eng_w = 0, off_eng_out = 0;
    // Sub-Phase B: Attention + Sparse Indexer
    size_t off_att_post = 0, off_att_w = 0, off_att_gate = 0, off_att_q = 0;
    size_t off_att_cur = 0, off_att_x16 = 0, off_att_qr = 0, off_att_kv = 0;
    size_t off_swa_qa = 0;
    size_t off_sp_ik = 0, off_sp_widx = 0, off_sp_qidx = 0, off_sp_vg = 0, off_sp_sel = 0, off_sp_scores = 0, off_sp_qa = 0;
    // Sub-Phase C: Dense MLP (Layer 0)
    size_t off_mlp_post = 0, off_mlp_w = 0, off_mlp_cur = 0, off_mlp_x16 = 0, off_mlp_a0 = 0, off_mlp_b0 = 0, off_mlp_a16 = 0, off_mlp_y = 0;
    // Sub-Phase D: MoE Layers 1..41
    size_t off_moe_post = 0, off_moe_w = 0, off_moe_sh_out = 0;
    size_t off_moe_rt_logits = 0, off_moe_xr = 0, off_moe_xr16 = 0, off_moe_ids = 0, off_moe_wrt = 0, off_moe_mask = 0;
    size_t off_moe_sh_cur = 0, off_moe_sh_x16 = 0, off_moe_sh_a = 0, off_moe_sh_b = 0, off_moe_sh_a16 = 0;
    size_t off_moe_parts = 0, off_moe_peer_sum = 0, off_moe_cpu_sum = 0, off_moe_y16 = 0, off_moe_out = 0;
    size_t off_moe_groups = 0, off_moe_tok_rows = 0, off_moe_dst_slots = 0, off_moe_route_grp = 0;
    size_t off_wmma_x = 0, off_wmma_g = 0, off_wmma_u = 0, off_wmma_h = 0;
    size_t off_z_small = 0, off_z_down = 0, off_mid_pairs = 0, off_mid_scale = 0;

    static MainWorkspacePlan build(int M, size_t scores_stride, size_t rec_bytes) {
        MainWorkspacePlan p{};
        size_t cur = 0;
        auto push = [&](size_t& dst, size_t bytes) {
            dst = cur;
            cur += align256(bytes);
        };

        // Persistent across all 42 layers of chunk (including 3 x 32 cold VRAM buffers so pre-staging
        // can DMA into cold[0..2] concurrently while GPU 0 executes Engram & Attention!)
        push(p.off_x, size_t(M) * HC * H * sizeof(float));
        push(p.off_rope, size_t(M) * 2 * R * sizeof(float));
        push(p.off_rope_pooled, size_t(M) * R * sizeof(float));
        push(p.off_engram, 4 * size_t(M) * padded_ld(F) * sizeof(uint16_t));
        push(p.off_engram_act, 4 * size_t(M) * sizeof(uint8_t));
        push(p.off_dfly_sel, 5 * size_t(hy4g::kMaxSelected) * sizeof(int32_t));
        for (int b = 0; b < kNumColdBufs; ++b)
            push(p.off_moe_cold[size_t(b)], size_t(kColdWaveSlots) * rec_bytes);
        const size_t base = cur;
        size_t peak = base;

        // Sub-Phase A: Engram (off_engram is already padded FP16!)
        cur = base;
        p.off_eng_x16 = p.off_engram;
        push(p.off_eng_w, size_t((HC + 1) * H) * padded_ld(F) * sizeof(uint16_t));
        push(p.off_eng_out, size_t(M) * (HC + 1) * H * sizeof(float));
        peak = std::max(peak, cur);

        // Sub-Phase B: Attention + Sparse Indexer
        // Layout: [post, gate_bf16 (64 MiB), q (128 MiB)] -> [b1: cur, x16, qr, kv] -> [sp_proj: ik, widx, qidx] -> [att_w (97 MiB)].
        cur = base;
        push(p.off_att_post, size_t(M) * HC * sizeof(float));
        push(p.off_att_gate, size_t(M) * 64 * V * sizeof(uint16_t));
        push(p.off_att_q, size_t(M) * 64 * (NoR + R) * sizeof(float));
        const size_t b1_start = cur;
        push(p.off_att_cur, size_t(M) * H * sizeof(float));
        push(p.off_att_x16, size_t(M) * padded_ld(H) * sizeof(uint16_t));
        push(p.off_att_qr, size_t(M) * Qr * sizeof(float));
        push(p.off_att_kv, size_t(M) * (Kr + R) * sizeof(float));
        push(p.off_sp_ik, size_t(M) * I * sizeof(float));
        push(p.off_sp_widx, size_t(M) * IH * sizeof(float));
        push(p.off_sp_qidx, size_t(M) * IH * I * sizeof(float));
        const size_t sp_proj_end = cur;

        push(p.off_att_w, size_t(64 * V) * padded_ld(H) * sizeof(uint16_t)); // ~97.0 MiB, live only in projections + L.out
        peak = std::max(peak, cur);

        // SWA attention phase: after kv_norm_rope, cur/x16/qr/kv/att_w are dead -> swa_qa starts at b1_start
        cur = b1_start;
        push(p.off_swa_qa, size_t(M) * 64 * Kr * sizeof(float));
        peak = std::max(peak, cur);

        // Sparse attention phase: after iq, att_w is dead while b1 + sp_proj stay live -> sp_vg..sp_qa start at sp_proj_end
        cur = sp_proj_end;
        push(p.off_sp_vg, size_t(M + 4) * 2 * I * sizeof(float));
        push(p.off_sp_sel, size_t(M) * hy4g::kMaxSelected * sizeof(int32_t));
        push(p.off_sp_scores, size_t(std::min(M, kScoreBatchQueries)) * scores_stride * sizeof(float));
        push(p.off_sp_qa, size_t(M) * 32 * Kr * sizeof(float));
        peak = std::max(peak, cur);

        // Sub-Phase C: Layer 0 Dense MLP (width = 13824; mlp_cur is dead once mlp_x16 is written, so mlp_y aliases mlp_cur)
        constexpr int kDenseW = 13824;
        cur = base;
        push(p.off_mlp_post, size_t(M) * HC * sizeof(float));
        push(p.off_mlp_w, size_t(kDenseW) * padded_ld(H) * sizeof(uint16_t));
        push(p.off_mlp_cur, size_t(M) * H * sizeof(float));
        push(p.off_mlp_x16, size_t(M) * padded_ld(H) * sizeof(uint16_t));
        push(p.off_mlp_a0, size_t(M) * kDenseW * sizeof(float));
        push(p.off_mlp_b0, size_t(M) * kDenseW * sizeof(float));
        push(p.off_mlp_a16, size_t(M) * padded_ld(kDenseW) * sizeof(uint16_t));
        p.off_mlp_y = p.off_mlp_cur;
        peak = std::max(peak, cur);

        // Sub-Phase D: MoE Layers 1..41
        cur = base;
        push(p.off_moe_post, size_t(M) * HC * sizeof(float));
        push(p.off_moe_w, size_t(H) * padded_ld(H) * sizeof(uint16_t));
        push(p.off_moe_sh_out, size_t(M) * H * sizeof(float));
        push(p.off_moe_rt_logits, size_t(M) * E * sizeof(float));
        push(p.off_moe_xr, size_t(M) * F * sizeof(float));
        push(p.off_moe_xr16, size_t(M) * F * sizeof(uint16_t));
        push(p.off_moe_ids, size_t(M) * Top * sizeof(int32_t));
        push(p.off_moe_wrt, size_t(M) * Top * sizeof(float));
        push(p.off_moe_mask, size_t(M) * Top * sizeof(uint8_t));

        // Shared-expert temporaries (cur, x16, a_sh, b_sh, a_sh16) are dead before MoE writes parts_d!
        const size_t sh_tmp_base = cur;
        push(p.off_moe_sh_cur, size_t(M) * H * sizeof(float));
        push(p.off_moe_sh_x16, size_t(M) * padded_ld(H) * sizeof(uint16_t));
        push(p.off_moe_sh_a, size_t(M) * F * sizeof(float));
        push(p.off_moe_sh_b, size_t(M) * F * sizeof(float));
        push(p.off_moe_sh_a16, size_t(M) * padded_ld(F) * sizeof(uint16_t));
        const size_t sh_tmp_end = cur;

        cur = sh_tmp_base;
        push(p.off_moe_parts, size_t(M) * Top * F * sizeof(float));
        cur = std::max(cur, sh_tmp_end);

        push(p.off_moe_groups, size_t(E) * sizeof(PfGroup));
        push(p.off_moe_tok_rows, size_t(M) * Top * sizeof(int32_t));
        push(p.off_moe_dst_slots, size_t(M) * Top * sizeof(int32_t));
        push(p.off_moe_route_grp, size_t(M) * Top * sizeof(int16_t));

        // Alias Step 4/6 MoE pass scratch with Step 7 Combine/LatentUp buffers (both run sequentially on main_st)
        const size_t moe_pass_base = cur;
        push(p.off_wmma_x, size_t(kWmmaBatchCap) * F * sizeof(uint16_t));
        const size_t z_small_bytes = 2 * size_t(kSmallRoutesCap) * kK3Parts * F * sizeof(float);
        const size_t group_y_bytes = size_t(kWmmaBatchCap) * F * sizeof(float);
        push(p.off_z_small, std::max(z_small_bytes, group_y_bytes));
        const size_t wmma_guh_base = cur;
        push(p.off_wmma_g, size_t(kWmmaBatchCap) * F * sizeof(uint16_t));
        push(p.off_wmma_u, size_t(kWmmaBatchCap) * F * sizeof(uint16_t));
        push(p.off_wmma_h, size_t(kWmmaBatchCap) * F * sizeof(uint16_t));
        const size_t wmma_guh_end = cur;
        cur = wmma_guh_base;
        push(p.off_z_down, size_t(kSmallRoutesCap) * kK3Parts * F * sizeof(float));
        cur = std::max(cur, wmma_guh_end);
        push(p.off_mid_pairs, size_t(kSmallRoutesCap) * (F / 2) * sizeof(uint32_t));
        push(p.off_mid_scale, size_t(kSmallRoutesCap) * sizeof(float));
        const size_t moe_pass_end = cur;

        cur = moe_pass_base;
        push(p.off_moe_peer_sum, size_t(M) * F * sizeof(float));
        push(p.off_moe_cpu_sum, size_t(M) * F * sizeof(float));
        push(p.off_moe_y16, size_t(M) * padded_ld(F) * sizeof(uint16_t));
        push(p.off_moe_out, size_t(M) * H * sizeof(float));
        cur = std::max(cur, moe_pass_end);
        peak = std::max(peak, cur);

        p.total_bytes = peak + 256;
        return p;
    }
};

struct ActiveExpertGroup {
    int expert = 0;
    int first = 0; // offset in CSR
    int rows = 0;
    hy4x::DeviceExpert dev{};
};

// Enqueues a list of expert groups onto `st`, sorting by `rows` ascending so `routed_wmma`
// (`ROW_TILES in {1, 2, 4}`, up to 64 homogeneously-sized experts per launch) and `rdna_k3_grouped`
// (`MAX_ROWS in {1, 2, 4, 8, 16}`) execute with minimal empty tiles and minimal kernel launches.
template <bool SCALED_F16>
void enqueue_expert_groups(
        const ActiveExpertGroup* groups_in, int n_groups,
        const int32_t* csr_tok, const int32_t* csr_dst,
        bool band8, float clamp, const uint16_t* x16_dev,
        PfGroup* h_grp_base, int32_t* h_tok_base, int32_t* h_dst_base, int16_t* h_rgrp_base,
        PfGroup* d_grp_base, int32_t* d_tok_base, int32_t* d_dst_base, int16_t* d_rgrp_base,
        int& grp_cursor, int& route_cursor_io, int& rgrp_cursor,
        const MoePassScratch& sc, float* out_f32, uint16_t* out_f16, float* out_scales,
        hipStream_t st) {
    if (n_groups <= 0) return;
    const bool frac = groups_in[0].dev.gate.frac != 0;

    std::vector<int> wmma_ord, small_ord;
    wmma_ord.reserve(size_t(n_groups));
    small_ord.reserve(size_t(n_groups));
    for (int i = 0; i < n_groups; ++i) {
        if (groups_in[i].rows >= 16) wmma_ord.push_back(i);
        else if (groups_in[i].rows > 0) small_ord.push_back(i);
    }
    std::sort(wmma_ord.begin(), wmma_ord.end(), [&](int a, int b) {
        if (groups_in[a].rows != groups_in[b].rows) return groups_in[a].rows < groups_in[b].rows;
        return groups_in[a].expert < groups_in[b].expert;
    });
    std::sort(small_ord.begin(), small_ord.end(), [&](int a, int b) {
        if (groups_in[a].rows != groups_in[b].rows) return groups_in[a].rows < groups_in[b].rows;
        return groups_in[a].expert < groups_in[b].expert;
    });

    // 1. Compact sorted WMMA groups (rows >= 16) into immutable slice [grp_cursor..], [route_cursor_io..]
    PfGroup* h_grp_w = h_grp_base + grp_cursor;
    PfGroup* d_grp_w = d_grp_base + grp_cursor;
    int32_t* h_tok_w = h_tok_base + route_cursor_io;
    int32_t* d_tok_w = d_tok_base + route_cursor_io;
    int32_t* h_dst_w = h_dst_base + route_cursor_io;
    int32_t* d_dst_w = d_dst_base + route_cursor_io;

    int wmma_g_cnt = 0;
    int wmma_routes = 0;
    for (int ord : wmma_ord) {
        const auto& g = groups_in[ord];
        std::memcpy(h_tok_w + wmma_routes, csr_tok + g.first, size_t(g.rows) * sizeof(int32_t));
        std::memcpy(h_dst_w + wmma_routes, csr_dst + g.first, size_t(g.rows) * sizeof(int32_t));
        h_grp_w[wmma_g_cnt] = {to_pf_mat(g.dev.gate), to_pf_mat(g.dev.up), to_pf_mat(g.dev.down),
                               wmma_routes, g.rows};
        ++wmma_g_cnt;
        wmma_routes += g.rows;
    }
    grp_cursor += wmma_g_cnt;
    route_cursor_io += wmma_routes;

    auto wmma_rt_of = [](int rows) { return rows >= 48 ? 4 : (rows >= 24 ? 2 : 1); };
    struct WmmaSpan {
        int g_begin, g_count, r_offset, total_rows, max_rows;
    };
    std::vector<WmmaSpan> wmma_spans;
    for (int g = 0; g < wmma_g_cnt;) {
        const int r0 = h_grp_w[g].first;
        const int min_r = h_grp_w[g].rows;
        const int rt0 = wmma_rt_of(min_r);
        const int tiles0 = (min_r + 16 * rt0 - 1) / (16 * rt0);
        int j = g, sum_r = 0, max_r = 0;
        while (j < wmma_g_cnt && (j - g) < 64 &&
               wmma_rt_of(h_grp_w[j].rows) == rt0 &&
               ((h_grp_w[j].rows + 16 * rt0 - 1) / (16 * rt0)) == tiles0 &&
               sum_r + h_grp_w[j].rows <= kWmmaBatchCap) {
            h_grp_w[j].first = sum_r; // within-batch prefix
            max_r = std::max(max_r, h_grp_w[j].rows);
            sum_r += h_grp_w[j].rows;
            ++j;
        }
        if (sum_r == 0) {
            h_grp_w[g].first = 0;
            wmma_spans.push_back({g, 1, r0, h_grp_w[g].rows, h_grp_w[g].rows});
            ++g;
        } else {
            wmma_spans.push_back({g, j - g, r0, sum_r, max_r});
            g = j;
        }
    }

    if (wmma_g_cnt > 0) {
        check_hip(hipMemcpyAsync(d_grp_w, h_grp_w, size_t(wmma_g_cnt) * sizeof(PfGroup),
                                 hipMemcpyHostToDevice, st), "upload WMMA group descriptors");
        check_hip(hipMemcpyAsync(d_tok_w, h_tok_w, size_t(wmma_routes) * sizeof(int32_t),
                                 hipMemcpyHostToDevice, st), "upload WMMA token rows");
        check_hip(hipMemcpyAsync(d_dst_w, h_dst_w, size_t(wmma_routes) * sizeof(int32_t),
                                 hipMemcpyHostToDevice, st), "upload WMMA dst slots");
        for (const auto& sp : wmma_spans) {
            launch_wmma_moe_batch<SCALED_F16>(
                d_grp_w + sp.g_begin, sp.g_count, sp.total_rows, sp.max_rows, band8, clamp,
                x16_dev, d_tok_w + sp.r_offset, d_dst_w + sp.r_offset, sc,
                out_f32, out_f16, out_scales, st, frac);
        }
    }

    // 2. Sorted small groups (1 <= rows < 16) bucketed by {1, 2, 4, 8, 16} so tiny groups never pad to 16!
    auto small_bucket_of = [](int rows) {
        if (rows <= 1) return 1;
        if (rows <= 2) return 2;
        if (rows <= 4) return 4;
        if (rows <= 8) return 8;
        return 16;
    };
    size_t s_idx = 0;
    while (s_idx < small_ord.size()) {
        PfGroup* h_grp_s = h_grp_base + grp_cursor;
        PfGroup* d_grp_s = d_grp_base + grp_cursor;
        int32_t* h_tok_s = h_tok_base + route_cursor_io;
        int32_t* d_tok_s = d_tok_base + route_cursor_io;
        int32_t* h_dst_s = h_dst_base + route_cursor_io;
        int32_t* d_dst_s = d_dst_base + route_cursor_io;
        int16_t* h_rgrp_s = h_rgrp_base + rgrp_cursor;
        int16_t* d_rgrp_s = d_rgrp_base + rgrp_cursor;

        const int bkt0 = small_bucket_of(groups_in[small_ord[s_idx]].rows);
        int sg_cnt = 0, sr_cnt = 0, max_grows = 1;
        while (s_idx < small_ord.size()) {
            const auto& g = groups_in[small_ord[s_idx]];
            if (sg_cnt > 0 && (sr_cnt + g.rows > kSmallRoutesCap || small_bucket_of(g.rows) != bkt0)) break;
            std::memcpy(h_tok_s + sr_cnt, csr_tok + g.first, size_t(g.rows) * sizeof(int32_t));
            std::memcpy(h_dst_s + sr_cnt, csr_dst + g.first, size_t(g.rows) * sizeof(int32_t));
            for (int r = 0; r < g.rows; ++r) h_rgrp_s[sr_cnt + r] = int16_t(sg_cnt);
            h_grp_s[sg_cnt] = {to_pf_mat(g.dev.gate), to_pf_mat(g.dev.up), to_pf_mat(g.dev.down),
                               sr_cnt, g.rows};
            max_grows = std::max(max_grows, g.rows);
            ++sg_cnt;
            sr_cnt += g.rows;
            ++s_idx;
        }
        grp_cursor += sg_cnt;
        route_cursor_io += sr_cnt;
        rgrp_cursor += sr_cnt;

        if (sg_cnt > 0) {
            check_hip(hipMemcpyAsync(d_grp_s, h_grp_s, size_t(sg_cnt) * sizeof(PfGroup),
                                     hipMemcpyHostToDevice, st), "upload small group descriptors");
            check_hip(hipMemcpyAsync(d_tok_s, h_tok_s, size_t(sr_cnt) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, st), "upload small token rows");
            check_hip(hipMemcpyAsync(d_dst_s, h_dst_s, size_t(sr_cnt) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, st), "upload small dst slots");
            check_hip(hipMemcpyAsync(d_rgrp_s, h_rgrp_s, size_t(sr_cnt) * sizeof(int16_t),
                                     hipMemcpyHostToDevice, st), "upload small route->group map");

            launch_pf_rdna_k3_grouped<true>(
                max_grows, band8, dim3(unsigned(kMoeTiles / 8), unsigned(kK3Parts), unsigned(2 * sg_cnt)),
                st, x16_dev, d_tok_s, nullptr, nullptr, d_grp_s, sg_cnt, kSmallRoutesCap, sc.z_small, frac);
            pf_middle_grouped_f16_kernel<<<unsigned(sr_cnt), 256, 0, st>>>(
                sc.z_small, sc.z_small + size_t(kSmallRoutesCap) * kK3Parts * F,
                d_grp_s, d_rgrp_s, clamp, sc.mid_pairs, sc.mid_scale);
            launch_pf_rdna_k3_grouped<false>(
                max_grows, band8, dim3(unsigned(kMoeTiles / 8), unsigned(kK3Parts), unsigned(sg_cnt)),
                st, nullptr, nullptr, sc.mid_pairs, sc.mid_scale, d_grp_s, sg_cnt, kSmallRoutesCap, sc.z_down, frac);
            pf_postscale_grouped_scatter_kernel<SCALED_F16><<<unsigned(sr_cnt), 256, 0, st>>>(
                sc.z_down, d_grp_s, d_rgrp_s, d_dst_s, out_f32, out_f16, out_scales);
        }
    }
}

} // namespace

// =====================================================================================================
//  supported() and workspace_bytes()
// =====================================================================================================

bool supported(int device) {
    if (device < 0) return false;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    return prop.warpSize == 32 && strata::kernels::gfx_arch_is_rdna34_wmma(prop.gcnArchName);
}

size_t PrefillEngine::workspace_bytes(int max_chunk, size_t max_sparse_rows, bool fractional_experts) {
    const int M = std::clamp(max_chunk, 1, kMaxChunk);
    const size_t scores_stride = std::max<size_t>(16384, (max_sparse_rows + Group - 1) / Group);
    return MainWorkspacePlan::build(M, scores_stride, k3_record_layout(fractional_experts).bytes).total_bytes;
}

// =====================================================================================================
//  PrefillEngine::Impl
// =====================================================================================================

struct PrefillEngine::Impl {
    hy4g::Engine& engine;
    hy4g::Engine::PrefillBind bind{};
    int max_chunk = 0;
    int peer_dev = -1;
    bool band8 = false;
    bool avx2_swz2 = false;
    bool frac = false;
    hy4x::RecordParts rec_layout{};
    size_t scores_stride = 16384;
    MainWorkspacePlan plan{};

    // Main GPU 0 buffers & streams
    uint8_t* ws_main = nullptr;
    uint8_t* own_main = nullptr;
    size_t own_main_bytes = 0;
    hipStream_t main_st = nullptr;
    hipStream_t copy_st = nullptr;
    hipStream_t d2h_st = nullptr;
    hipEvent_t input_copied_ev = nullptr;
    bool input_copied_in_use = false;
    hipEvent_t attn_done_ev = nullptr;
    hipEvent_t router_post_ev = nullptr;
    hipEvent_t router_done_ev = nullptr;
    std::array<hipEvent_t, kNumColdBufs> wave_copied_ev{};
    std::array<hipEvent_t, kNumColdBufs> wave_consumed_ev{};
    std::array<bool, kNumColdBufs> wave_in_use{};
    int next_cold_buf = 0;

    // Persistent background non-temporal cold-expert stager (80-slot NonCoherent pinned ring)
    PrefillStager stager;
    std::array<std::array<uint32_t, E>, NL> cold_freq{};
    std::array<bool, NL> cold_freq_ready{};

    // Consolidated pinned host slab for Main GPU 0
    uint8_t* h_main_slab = nullptr;
    float* h_tok_in = nullptr;
    uint16_t* h_eng_in = nullptr;
    uint8_t* h_eng_act = nullptr;
    float* h_rope_in = nullptr;
    float* h_rope_pl_in = nullptr;
    int32_t* h_ids = nullptr;
    float* h_wrt = nullptr;
    uint16_t* h_xr16 = nullptr;
    uint8_t* h_gpu0_mask = nullptr;
    float* h_cpu_sum = nullptr;
    PfGroup* h_main_grp = nullptr;
    int32_t* h_main_tok = nullptr;
    int32_t* h_main_dst = nullptr;
    int16_t* h_main_rgrp = nullptr;

    // Cacheable host CSR & CPU tail scratch (never uncached hipHostMalloc!)
    std::vector<float> h_xr_cpu;
    std::vector<float> cpu_out_rows;
    std::vector<int> cpu_ids, cpu_toks, cpu_out_idx;

    // Peer GPU 1 workspace (0 peer ranks lent!)
    uint8_t* own_peer = nullptr;
    size_t own_peer_bytes = 0;
    hipStream_t peer_st = nullptr;
    hipStream_t peer_warm_st = nullptr;
    std::array<hipEvent_t, 2> peer_done_ev{};
    uint16_t* p_d_x16 = nullptr;
    float* p_d_sum = nullptr;
    uint16_t* p_d_sum_bf16 = nullptr;
    uint16_t* p_d_rows16 = nullptr;
    float* p_d_scales = nullptr;
    PfGroup* p_d_grp = nullptr;
    int32_t* p_d_tok = nullptr;
    int32_t* p_d_dst = nullptr;
    int16_t* p_d_rgrp = nullptr;
    int32_t* p_d_slot_map = nullptr;
    float* p_d_weights = nullptr;
    uint32_t* p_d_pulse_sink = nullptr;
    MoePassScratch peer_sc{};
    // Consolidated pinned host slab for Peer GPU 1
    uint8_t* h_peer_slab = nullptr;
    uint16_t* h_peer_sum = nullptr;
    PfGroup* h_peer_grp = nullptr;
    int32_t* h_peer_tok = nullptr;
    int32_t* h_peer_dst = nullptr;
    int16_t* h_peer_rgrp = nullptr;
    int32_t* h_peer_slot_map = nullptr;
    uint32_t* h_peer_pulse_stop = nullptr;
    uint32_t* d_peer_pulse_stop = nullptr;
    bool peer_pulse_running = false;

    // DFly2 tap mapping: decoder layer -> tap slot 0..4 (-1 if not a tap)
    std::array<int, NL> dfly_tap_of{};

    Impl(hy4g::Engine& eng, int mc, size_t total_rows,
         uint8_t* lent_dev, size_t lent_bytes, size_t main_reserve,
         int pdev, size_t peer_reserve, bool b8, bool fractional_experts, bool swz2)
        : engine(eng), max_chunk(std::clamp(mc, 1, kMaxChunk)), peer_dev(pdev), band8(b8), avx2_swz2(swz2),
          frac(fractional_experts) {
        bind = engine.bind_prefill(total_rows);
        if (!supported(bind.device))
            throw std::runtime_error("Hy4 Prefill: device " + std::to_string(bind.device) + " is not RDNA3/RDNA4 WMMA");

        rec_layout = k3_record_layout(frac);
        scores_stride = std::max<size_t>(4096, (bind.sparse_cap + Group - 1) / Group);
        plan = MainWorkspacePlan::build(max_chunk, scores_stride, rec_layout.bytes);

        dfly_tap_of.fill(-1);
        for (int i = 0; i < 5; ++i) dfly_tap_of[size_t(hy4dfly::kTargetLayers[i])] = i;

        {
            DevGuard g0(bind.device);
            main_st = static_cast<hipStream_t>(bind.main_stream);
            check_hip(hipStreamCreateWithFlags(&copy_st, hipStreamNonBlocking), "create prefill copy stream");
            check_hip(hipStreamCreateWithFlags(&d2h_st, hipStreamNonBlocking), "create prefill d2h stream");
            check_hip(hipEventCreateWithFlags(&input_copied_ev, hipEventDisableTiming), "create input_copied event");
            check_hip(hipEventCreateWithFlags(&attn_done_ev, hipEventDisableTiming), "create attn_done event");
            check_hip(hipEventCreateWithFlags(&router_post_ev, hipEventDisableTiming), "create router_post event");
            check_hip(hipEventCreateWithFlags(&router_done_ev, hipEventDisableTiming), "create router_done event");
            for (int i = 0; i < kNumColdBufs; ++i) {
                check_hip(hipEventCreateWithFlags(&wave_copied_ev[size_t(i)], hipEventDisableTiming), "create wave_copied");
                check_hip(hipEventCreateWithFlags(&wave_consumed_ev[size_t(i)], hipEventDisableTiming), "create wave_consumed");
                wave_in_use[size_t(i)] = false;
            }

            size_t free0 = 0, total0 = 0;
            check_hip(hipMemGetInfo(&free0, &total0), "query main GPU VRAM");
            if (lent_dev && lent_bytes >= plan.total_bytes) {
                if (free0 < main_reserve)
                    throw std::runtime_error("Hy4 Prefill: main GPU free VRAM (" + std::to_string(free0 >> 20) +
                                             " MiB) is below reserve (" + std::to_string(main_reserve >> 20) + " MiB)");
                ws_main = lent_dev;
            } else {
                if (plan.total_bytes + main_reserve > free0)
                    throw std::runtime_error("Hy4 Prefill: main workspace (" + std::to_string(plan.total_bytes >> 20) +
                                             " MiB) does not fit on device " + std::to_string(bind.device) +
                                             " above reserve (" + std::to_string(main_reserve >> 20) + " MiB; " +
                                             std::to_string(free0 >> 20) + " MiB free)");
                check_hip(hipMalloc(reinterpret_cast<void**>(&own_main), plan.total_bytes), "allocate main prefill workspace");
                own_main_bytes = plan.total_bytes;
                ws_main = own_main;
            }

            stager.init(rec_layout.bytes, rec_layout.trellis, rec_layout.suh, rec_layout.svh,
                        uint32_t(F / 16), 3, avx2_swz2);

            for (int pass = 0; pass < 2; ++pass) {
                size_t hcur = 0;
                auto hplace = [&](void*& field, size_t bytes) {
                    const size_t at = hcur;
                    hcur += align256(bytes);
                    if (pass == 1) field = h_main_slab + at;
                };
#define HBUF(ptr, count, T)                                     \
    {                                                           \
        void* tmp = nullptr;                                    \
        hplace(tmp, size_t(count) * sizeof(T));                 \
        if (pass == 1) ptr = reinterpret_cast<T*>(tmp);         \
    }
                HBUF(h_tok_in, size_t(max_chunk) * H, float);
                HBUF(h_eng_in, 4 * size_t(max_chunk) * padded_ld(F), uint16_t);
                HBUF(h_eng_act, 4 * size_t(max_chunk), uint8_t);
                HBUF(h_rope_in, size_t(max_chunk) * 2 * R, float);
                HBUF(h_rope_pl_in, size_t(max_chunk) * R, float);
                HBUF(h_ids, size_t(max_chunk) * Top, int32_t);
                HBUF(h_wrt, size_t(max_chunk) * Top, float);
                HBUF(h_xr16, size_t(max_chunk) * F, uint16_t);
                HBUF(h_gpu0_mask, size_t(max_chunk) * Top, uint8_t);
                HBUF(h_cpu_sum, size_t(max_chunk) * F, float);
                HBUF(h_main_grp, E, PfGroup);
                HBUF(h_main_tok, size_t(max_chunk) * Top, int32_t);
                HBUF(h_main_dst, size_t(max_chunk) * Top, int32_t);
                HBUF(h_main_rgrp, size_t(max_chunk) * Top, int16_t);
#undef HBUF
                if (pass == 0) {
                    check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_main_slab), hcur + 256, hipHostMallocPortable),
                              "alloc h_main_slab");
                }
            }
            h_xr_cpu.resize(size_t(max_chunk) * F);
        }

        if (peer_dev >= 0) {
            if (!supported(peer_dev))
                throw std::runtime_error("Hy4 Prefill: peer device " + std::to_string(peer_dev) + " is not RDNA3/RDNA4 WMMA");
            DevGuard gp(peer_dev);
            int lo_prio = 0, hi_prio = 0;
            (void)hipDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
            check_hip(hipStreamCreateWithPriority(&peer_st, hipStreamNonBlocking, hi_prio), "create peer prefill stream");
            check_hip(hipStreamCreateWithPriority(&peer_warm_st, hipStreamNonBlocking, lo_prio), "create peer warm stream");
            for (int i = 0; i < 2; ++i)
                check_hip(hipEventCreateWithFlags(&peer_done_ev[size_t(i)], hipEventDisableTiming), "create peer_done event");

            // Layout Peer GPU 1 workspace (~240 MiB, 0 peer ranks lent!)
            for (int pass = 0; pass < 2; ++pass) {
                size_t pcur = 0;
                auto pplace = [&](void*& field, size_t bytes) {
                    const size_t at = pcur;
                    pcur += align256(bytes);
                    if (pass == 1) field = own_peer + at;
                };
#define PBUF(ptr, count, T)                                     \
    {                                                           \
        void* tmp = nullptr;                                    \
        pplace(tmp, size_t(count) * sizeof(T));                 \
        if (pass == 1) ptr = reinterpret_cast<T*>(tmp);         \
    }
                PBUF(p_d_x16, size_t(max_chunk) * F, uint16_t);
                PBUF(p_d_sum, size_t(max_chunk) * F, float);
                PBUF(p_d_sum_bf16, size_t(max_chunk) * F, uint16_t);
                PBUF(p_d_rows16, size_t(kPeerRowsCap) * F, uint16_t);
                PBUF(p_d_scales, kPeerRowsCap, float);
                PBUF(p_d_grp, E, PfGroup);
                PBUF(p_d_tok, size_t(max_chunk) * Top, int32_t);
                PBUF(p_d_dst, size_t(max_chunk) * Top, int32_t);
                PBUF(p_d_rgrp, size_t(max_chunk) * Top, int16_t);
                PBUF(p_d_slot_map, size_t(max_chunk) * Top, int32_t);
                PBUF(p_d_weights, size_t(max_chunk) * Top, float);
                PBUF(peer_sc.wmma_x, size_t(kWmmaBatchCap) * F, uint16_t);
                const size_t z_elems = std::max(2 * size_t(kSmallRoutesCap) * kK3Parts * F, size_t(kWmmaBatchCap) * F);
                PBUF(peer_sc.z_small, z_elems, float);
                // Alias wmma_g/u/h (36 MiB, used only in WMMA batch) with z_down (36 MiB, used only in rdna_k3_grouped)
                const size_t wmma_guh_base = pcur;
                PBUF(peer_sc.wmma_g, size_t(kWmmaBatchCap) * F, uint16_t);
                PBUF(peer_sc.wmma_u, size_t(kWmmaBatchCap) * F, uint16_t);
                PBUF(peer_sc.wmma_h, size_t(kWmmaBatchCap) * F, uint16_t);
                const size_t wmma_guh_end = pcur;
                pcur = wmma_guh_base;
                PBUF(peer_sc.z_down, size_t(kSmallRoutesCap) * kK3Parts * F, float);
                pcur = std::max(pcur, wmma_guh_end);
                PBUF(peer_sc.mid_pairs, size_t(kSmallRoutesCap) * (F / 2), uint32_t);
                PBUF(peer_sc.mid_scale, kSmallRoutesCap, float);
                PBUF(p_d_pulse_sink, 4, uint32_t);
#undef PBUF
                if (pass == 0) {
                    own_peer_bytes = pcur + 256;
                    size_t freep = 0, totalp = 0;
                    check_hip(hipMemGetInfo(&freep, &totalp), "query peer GPU VRAM");
                    const size_t floor_after = peer_reserve > (512ull << 20)
                                                   ? (peer_reserve - std::min<size_t>(own_peer_bytes + (64ull << 20), peer_reserve / 2))
                                                   : peer_reserve;
                    if (own_peer_bytes + floor_after > freep)
                        throw std::runtime_error("Hy4 Prefill: peer workspace (" + std::to_string(own_peer_bytes >> 20) +
                                                 " MiB) does not fit on peer device " + std::to_string(peer_dev) +
                                                 " (" + std::to_string(freep >> 20) + " MiB free)");
                    check_hip(hipMalloc(reinterpret_cast<void**>(&own_peer), own_peer_bytes), "allocate peer prefill workspace");
                }
            }
            peer_sc.group_y = peer_sc.z_small;

            for (int pass = 0; pass < 2; ++pass) {
                size_t phcur = 0;
                auto phplace = [&](void*& field, size_t bytes) {
                    const size_t at = phcur;
                    phcur += align256(bytes);
                    if (pass == 1) field = h_peer_slab + at;
                };
#define PHBUF(ptr, count, T)                                    \
    {                                                           \
        void* tmp = nullptr;                                    \
        phplace(tmp, size_t(count) * sizeof(T));                \
        if (pass == 1) ptr = reinterpret_cast<T*>(tmp);         \
    }
                PHBUF(h_peer_sum, size_t(max_chunk) * F, uint16_t);
                PHBUF(h_peer_grp, E, PfGroup);
                PHBUF(h_peer_tok, size_t(max_chunk) * Top, int32_t);
                PHBUF(h_peer_dst, size_t(max_chunk) * Top, int32_t);
                PHBUF(h_peer_rgrp, size_t(max_chunk) * Top, int16_t);
                PHBUF(h_peer_slot_map, 2 * size_t(max_chunk) * Top, int32_t);
                PHBUF(h_peer_pulse_stop, 4, uint32_t);
#undef PHBUF
                if (pass == 0) {
                    check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_peer_slab), phcur + 256, hipHostMallocPortable),
                              "alloc h_peer_slab");
                }
            }
            *h_peer_pulse_stop = 1u;
            check_hip(hipHostGetDevicePointer(reinterpret_cast<void**>(&d_peer_pulse_stop), h_peer_pulse_stop, 0),
                      "map peer pulse stop flag");
        }
    }

    ~Impl() {
        {
            (void)hipSetDevice(bind.device);
            stager.finish_batch_workers_only();
            if (main_st) (void)hipStreamSynchronize(main_st);
            if (copy_st) (void)hipStreamSynchronize(copy_st);
            if (d2h_st) (void)hipStreamSynchronize(d2h_st);
            stager.shutdown();
            for (int i = 0; i < kNumColdBufs; ++i) {
                if (wave_copied_ev[size_t(i)]) (void)hipEventDestroy(wave_copied_ev[size_t(i)]);
                if (wave_consumed_ev[size_t(i)]) (void)hipEventDestroy(wave_consumed_ev[size_t(i)]);
            }
            if (input_copied_ev) (void)hipEventDestroy(input_copied_ev);
            if (attn_done_ev) (void)hipEventDestroy(attn_done_ev);
            if (router_post_ev) (void)hipEventDestroy(router_post_ev);
            if (router_done_ev) (void)hipEventDestroy(router_done_ev);
            if (d2h_st) (void)hipStreamDestroy(d2h_st);
            if (copy_st) (void)hipStreamDestroy(copy_st);
            if (own_main) (void)hipFree(own_main);
            if (h_main_slab) (void)hipHostFree(h_main_slab);
        }
        if (peer_dev >= 0) {
            (void)hipSetDevice(peer_dev);
            if (h_peer_pulse_stop) __atomic_store_n(h_peer_pulse_stop, 1u, __ATOMIC_RELEASE);
            if (peer_warm_st) (void)hipStreamSynchronize(peer_warm_st);
            if (peer_st) (void)hipStreamSynchronize(peer_st);
            for (int i = 0; i < 2; ++i)
                if (peer_done_ev[size_t(i)]) (void)hipEventDestroy(peer_done_ev[size_t(i)]);
            if (peer_warm_st) (void)hipStreamDestroy(peer_warm_st);
            if (peer_st) (void)hipStreamDestroy(peer_st);
            if (own_peer) (void)hipFree(own_peer);
            if (h_peer_slab) (void)hipHostFree(h_peer_slab);
        }
    }

    template <typename T>
    T* ptr(size_t off) const {
        return reinterpret_cast<T*>(ws_main + off);
    }

    hy4x::DeviceExpert wave_slot_expert(int buf, int slot) const {
        const uint8_t* base8 = ptr<uint8_t>(plan.off_moe_cold[size_t(buf)]) + size_t(slot) * rec_layout.bytes;
        const auto* base16 = reinterpret_cast<const uint16_t*>(base8);
        hy4x::DeviceExpert de{};
        hy4x::DeviceLinear* out[3] = {&de.gate, &de.up, &de.down};
        for (int p = 0; p < 3; ++p)
            *out[p] = {base16 + rec_layout.trellis[size_t(p)] / 2,
                       base16 + rec_layout.suh[size_t(p)] / 2,
                       base16 + rec_layout.svh[size_t(p)] / 2,
                       F / 16, F / 16, 3, 2, int(frac)};
        return de;
    }

    // Launches speculative background non-temporal pre-staging of Layer `il`'s cold experts
    // at the very start of Layer `il` so host copies and H2D DMAs overlap with GPU 0's Engram + Attention!
    bool start_layer_prestage(int il, int m, const PrefillCallbacks& cb,
                              std::array<int16_t, E>& prestage_idx, int& n_pre_dma) {
        prestage_idx.fill(-1);
        n_pre_dma = 0;
        static const bool allow_prestage = [] {
            const char* v = std::getenv("HY4_PREFILL_PRESTAGE");
            return !v || !*v || std::strcmp(v, "0") != 0;
        }();
        static const int min_prestage_m = [] {
            const char* v = std::getenv("HY4_PREFILL_PRESTAGE_MIN_M");
            return (v && *v) ? std::max(64, std::atoi(v)) : 512;
        }();
        if (!allow_prestage || !cb.cold_record || m < min_prestage_m) return false;

        std::vector<int> cands;
        cands.reserve(E);
        for (int e = 0; e < E; ++e) {
            const uint8_t tier = cb.tier_of ? cb.tier_of(cb.ctx, il, e) : 0;
            if (tier == 0) cands.push_back(e);
        }
        if (cands.empty()) return false;

        if (cold_freq_ready[size_t(il)]) {
            const auto& fq = cold_freq[size_t(il)];
            std::sort(cands.begin(), cands.end(), [&](int a, int b) {
                if (fq[size_t(a)] != fq[size_t(b)]) return fq[size_t(a)] > fq[size_t(b)];
                return a < b;
            });
        }

        const int max_dma = (cands.size() > 160 && !cold_freq_ready[size_t(il)])
                                ? (2 * kColdWaveSlots)
                                : (kNumColdBufs * kColdWaveSlots);
        n_pre_dma = std::min<int>(int(cands.size()), max_dma);
        const int n_total = std::min<int>({int(cands.size()), kMaxStagerBatch, kStagerRing + n_pre_dma});

        std::array<const uint8_t*, kMaxStagerBatch> srcs{};
        for (int j = 0; j < n_total; ++j) {
            const int e = cands[size_t(j)];
            srcs[size_t(j)] = cb.cold_record(cb.ctx, il, e);
            prestage_idx[size_t(e)] = int16_t(j);
        }

        uint8_t* cold_bufs[kNumColdBufs];
        for (int b = 0; b < kNumColdBufs; ++b) cold_bufs[b] = ptr<uint8_t>(plan.off_moe_cold[size_t(b)]);
        stager.start_batch(srcs.data(), n_total, n_pre_dma, cold_bufs);
        next_cold_buf = ((n_pre_dma + kColdWaveSlots - 1) / kColdWaveSlots) % kNumColdBufs;
        return true;
    }

    bool pump_prestage(int limit_job, bool blocking) {
        if (stager.auto_dma_count() <= 0) return false;
        return stager.pump_auto_dma(copy_st, wave_in_use, wave_consumed_ev, wave_copied_ev, limit_job, blocking);
    }

    // Streams unprestaged cold groups across `cold[0..2]` in triple-buffered waves using `PrefillStager`.
    void stream_unprestaged_waves(
            int il, ActiveExpertGroup* groups, int n_groups,
            const int32_t* csr_tok, const int32_t* csr_pair,
            float clamp, const uint16_t* d_xr16,
            PfGroup* d_grp, int32_t* d_tok, int32_t* d_dst, int16_t* d_rgrp,
            int& m_grp_cur, int& m_route_cur, int& m_rgrp_cur,
            const MoePassScratch& main_sc, float* d_parts,
            const PrefillCallbacks& cb) {
        if (n_groups <= 0) return;
        constexpr int kSuperCap = kNumColdBufs * kColdWaveSlots; // 96 experts per 3-wave cycle
        std::array<const uint8_t*, kMaxStagerBatch> srcs{};

        for (int base = 0; base < n_groups; base += kSuperCap) {
            const int batch_n = std::min(kSuperCap, n_groups - base);
            const int num_w = (batch_n + kColdWaveSlots - 1) / kColdWaveSlots;
            const int rot0 = next_cold_buf;

            uint8_t* cold_rot[kNumColdBufs];
            std::array<bool, kNumColdBufs> in_use_rot{};
            std::array<hipEvent_t, kNumColdBufs> cons_rot{};
            std::array<hipEvent_t, kNumColdBufs> copy_rot{};
            for (int b = 0; b < kNumColdBufs; ++b) {
                const int phys = (rot0 + b) % kNumColdBufs;
                cold_rot[b] = ptr<uint8_t>(plan.off_moe_cold[size_t(phys)]);
                in_use_rot[size_t(b)] = wave_in_use[size_t(phys)];
                cons_rot[size_t(b)] = wave_consumed_ev[size_t(phys)];
                copy_rot[size_t(b)] = wave_copied_ev[size_t(phys)];
            }

            for (int j = 0; j < batch_n; ++j)
                srcs[size_t(j)] = cb.cold_record(cb.ctx, il, groups[base + j].expert);

            stager.start_batch(srcs.data(), batch_n, batch_n, cold_rot);

            for (int w = 0; w < num_w; ++w) {
                const int phys = (rot0 + w) % kNumColdBufs;
                const int w_off = w * kColdWaveSlots;
                const int w_cnt = std::min(kColdWaveSlots, batch_n - w_off);
                const int w_end = w_off + w_cnt;

                stager.pump_auto_dma(copy_st, in_use_rot, cons_rot, copy_rot, w_end, /*blocking=*/true);

                for (int j = 0; j < w_cnt; ++j)
                    groups[base + w_off + j].dev = wave_slot_expert(phys, j);

                check_hip(hipStreamWaitEvent(main_st, wave_copied_ev[size_t(phys)], 0), "wait wave_copied");
                enqueue_expert_groups<false>(
                    groups + base + w_off, w_cnt, csr_tok, csr_pair,
                    band8, clamp, d_xr16,
                    h_main_grp, h_main_tok, h_main_dst, h_main_rgrp,
                    d_grp, d_tok, d_dst, d_rgrp,
                    m_grp_cur, m_route_cur, m_rgrp_cur,
                    main_sc, d_parts, nullptr, nullptr, main_st);
                check_hip(hipEventRecord(wave_consumed_ev[size_t(phys)], main_st), "record wave_consumed");
                wave_in_use[size_t(phys)] = true;
            }
            next_cold_buf = (rot0 + num_w) % kNumColdBufs;
            stager.finish_batch_workers_only();
        }
    }

    void start_peer_pulse(int m, int wait_ev_slot) {
        static const bool allow_pulse = [] {
            const char* v = std::getenv("HY4_PREFILL_PEER_PULSE");
            return !v || !*v || std::strcmp(v, "0") != 0;
        }();
        static const int pulse_iters = [] {
            const char* v = std::getenv("HY4_PREFILL_PEER_PULSE_ITERS");
            return (v && *v) ? std::max(0, std::atoi(v)) : 1200;
        }();
        if (!allow_pulse || pulse_iters <= 0 || peer_dev < 0 || !peer_warm_st || m < 512) return;
        DevGuard gp(peer_dev);
        if (wait_ev_slot >= 0 && peer_done_ev[size_t(wait_ev_slot)]) {
            check_hip(hipStreamWaitEvent(peer_warm_st, peer_done_ev[size_t(wait_ev_slot)], 0),
                      "order peer pulse after peer_done");
        }
        constexpr size_t kMask = ((16ull << 20) / sizeof(uint4)) - 1u;
        pf_peer_clock_pulse_kernel<<<4, 256, 0, peer_warm_st>>>(
            reinterpret_cast<const uint4*>(p_d_rows16), kMask, p_d_pulse_sink, pulse_iters);
        peer_pulse_running = true;
    }

    void stop_peer_pulse(bool sync_stream) {
        if (peer_dev < 0) return;
        if (sync_stream && peer_warm_st) {
            DevGuard gp(peer_dev);
            (void)hipStreamSynchronize(peer_warm_st);
        }
        peer_pulse_running = false;
    }

    void launch_peer_moe(const std::vector<ActiveExpertGroup>& peer_groups,
                         const int32_t* csr_tok, const int32_t* csr_pair,
                         int m, float clamp, int ev_slot) {
        DevGuard gp(peer_dev);
        const size_t routes = size_t(m) * Top;
        check_hip(hipMemcpyAsync(p_d_x16, h_xr16, size_t(m) * F * sizeof(uint16_t),
                                 hipMemcpyHostToDevice, peer_st), "upload peer xr16");
        check_hip(hipMemcpyAsync(p_d_weights, h_wrt, routes * sizeof(float),
                                 hipMemcpyHostToDevice, peer_st), "upload peer weights");

        int g_idx = 0;
        int pass_num = 0;
        int p_grp_cur = 0, p_route_cur = 0, p_rgrp_cur = 0;
        while (g_idx < int(peer_groups.size())) {
            int32_t* slot_map_pass = h_peer_slot_map + size_t(pass_num & 1) * routes;
            std::fill_n(slot_map_pass, routes, int32_t(-1));
            int g_begin = g_idx;
            int compact_rows = 0;
            std::vector<int32_t> pass_dst;
            pass_dst.reserve(kPeerRowsCap);
            std::vector<ActiveExpertGroup> sub_groups;
            while (g_idx < int(peer_groups.size())) {
                const auto& g = peer_groups[size_t(g_idx)];
                if (compact_rows + g.rows > kPeerRowsCap && g_idx > g_begin) break;
                for (int r = 0; r < g.rows; ++r) {
                    const int pair = csr_pair[g.first + r];
                    slot_map_pass[pair] = compact_rows + r;
                    pass_dst.push_back(compact_rows + r);
                }
                ActiveExpertGroup sg = g;
                sg.first = compact_rows;
                sub_groups.push_back(sg);
                compact_rows += g.rows;
                ++g_idx;
            }
            // Build compact csr_tok for sub_groups
            std::vector<int32_t> pass_tok(static_cast<size_t>(compact_rows));
            int cur_off = 0;
            for (int k = g_begin; k < g_idx; ++k) {
                const auto& orig = peer_groups[size_t(k)];
                std::memcpy(pass_tok.data() + cur_off, csr_tok + orig.first, size_t(orig.rows) * sizeof(int32_t));
                cur_off += orig.rows;
            }

            enqueue_expert_groups<true>(
                sub_groups.data(), int(sub_groups.size()), pass_tok.data(), pass_dst.data(),
                band8, clamp, p_d_x16,
                h_peer_grp, h_peer_tok, h_peer_dst, h_peer_rgrp,
                p_d_grp, p_d_tok, p_d_dst, p_d_rgrp,
                p_grp_cur, p_route_cur, p_rgrp_cur,
                peer_sc, nullptr, p_d_rows16, p_d_scales, peer_st);

            check_hip(hipMemcpyAsync(p_d_slot_map, slot_map_pass, routes * sizeof(int32_t),
                                     hipMemcpyHostToDevice, peer_st), "upload peer slot map");
            const bool is_last_pass = (g_idx >= int(peer_groups.size()));
            pf_peer_fold_sum_kernel<<<dim3(unsigned(F / 256), unsigned(m)), 256, 0, peer_st>>>(
                p_d_rows16, p_d_scales, p_d_slot_map, p_d_weights,
                p_d_sum, is_last_pass ? p_d_sum_bf16 : nullptr, m, pass_num > 0 ? 1 : 0);
            ++pass_num;
        }
        check_hip(hipMemcpyAsync(h_peer_sum, p_d_sum_bf16, size_t(m) * F * sizeof(uint16_t),
                                 hipMemcpyDeviceToHost, peer_st), "download peer folded bf16 sums");
        check_hip(hipEventRecord(peer_done_ev[size_t(ev_slot)], peer_st), "record peer_done");
    }

    void run_chunk(const ChunkInput& in, const PrefillCallbacks& cb,
                   int* out_argmax, float* out_logits) {
        if (in.m < 1 || in.m > max_chunk || in.pos0 < 0 || !in.tok_rows || !in.rope || !in.rope_pooled)
            throw std::runtime_error("Hy4 Prefill: invalid ChunkInput");
        if (size_t(in.pos0 + in.m) > bind.sparse_cap)
            throw std::runtime_error("Hy4 Prefill: chunk exceeds sparse KV capacity");

        DevGuard g0(bind.device);
        const int m = in.m;
        const int pos0 = in.pos0;
        const bool sync_pulse_on_exit = in.final_chunk;
        start_peer_pulse(m, -1);
        struct PeerPulseGuard {
            Impl& self;
            bool sync_exit;
            ~PeerPulseGuard() {
                if (sync_exit) self.stop_peer_pulse(true);
            }
        } pulse_guard{*this, sync_pulse_on_exit};

        float* d_x = ptr<float>(plan.off_x);
        float* d_rope = ptr<float>(plan.off_rope);
        float* d_rope_pl = ptr<float>(plan.off_rope_pooled);
        uint16_t* d_eng16 = ptr<uint16_t>(plan.off_engram);
        uint8_t* d_eng_act = ptr<uint8_t>(plan.off_engram_act);
        int32_t* d_dfly_sel = ptr<int32_t>(plan.off_dfly_sel);

        const int ld_f_eng = padded_ld(F);
        if (input_copied_in_use) {
            while (hipEventQuery(input_copied_ev) == hipErrorNotReady) _mm_pause();
            check_hip(hipEventQuery(input_copied_ev), "wait previous chunk input H2D");
        }
        // Stage chunk inputs through pinned host memory -> async H2D
        std::memcpy(h_tok_in, in.tok_rows, size_t(m) * H * sizeof(float));
        std::memcpy(h_rope_in, in.rope, size_t(m) * 2 * R * sizeof(float));
        std::memcpy(h_rope_pl_in, in.rope_pooled, size_t(m) * R * sizeof(float));
        for (int e = 0; e < 4; ++e) {
            uint16_t* dst_e16 = h_eng_in + size_t(e) * max_chunk * ld_f_eng;
            if (in.engram_rows[e] && in.engram_active[e]) {
                const float* src_ef = in.engram_rows[e];
                const uint8_t* act_e = in.engram_active[e];
                for (int r = 0; r < m; ++r) {
                    uint64_t* row64 = reinterpret_cast<uint64_t*>(dst_e16 + size_t(r) * ld_f_eng);
                    if (!act_e[r]) {
                        std::memset(row64, 0, size_t(ld_f_eng) * sizeof(uint16_t));
                        continue;
                    }
                    const float* rowf = src_ef + size_t(r) * F;
                    for (int j = 0; j < F; j += 4) {
                        const uint64_t h0 = kernels::f16_from_f32(rowf[j + 0]);
                        const uint64_t h1 = kernels::f16_from_f32(rowf[j + 1]);
                        const uint64_t h2 = kernels::f16_from_f32(rowf[j + 2]);
                        const uint64_t h3 = kernels::f16_from_f32(rowf[j + 3]);
                        row64[j >> 2] = h0 | (h1 << 16) | (h2 << 32) | (h3 << 48);
                    }
                    for (int j = F; j < ld_f_eng; j += 4) row64[j >> 2] = 0;
                }
                std::memcpy(h_eng_act + size_t(e) * max_chunk, act_e, size_t(m));
            } else {
                std::memset(dst_e16, 0, size_t(m) * ld_f_eng * sizeof(uint16_t));
                std::memset(h_eng_act + size_t(e) * max_chunk, 0, size_t(m));
            }
        }

        // Upload tok_rows temporarily into off_att_cur (m * H floats) to initialize d_x
        float* d_tok_tmp = ptr<float>(plan.off_att_cur);
        check_hip(hipMemcpyAsync(d_tok_tmp, h_tok_in, size_t(m) * H * sizeof(float), hipMemcpyHostToDevice, main_st), "upload tok_rows");
        check_hip(hipMemcpyAsync(d_rope, h_rope_in, size_t(m) * 2 * R * sizeof(float), hipMemcpyHostToDevice, main_st), "upload rope");
        check_hip(hipMemcpyAsync(d_rope_pl, h_rope_pl_in, size_t(m) * R * sizeof(float), hipMemcpyHostToDevice, main_st), "upload rope_pooled");
        for (int e = 0; e < 4; ++e) {
            check_hip(hipMemcpyAsync(d_eng16 + size_t(e) * m * ld_f_eng, h_eng_in + size_t(e) * max_chunk * ld_f_eng,
                                     size_t(m) * ld_f_eng * sizeof(uint16_t), hipMemcpyHostToDevice, main_st), "upload engram16");
            check_hip(hipMemcpyAsync(d_eng_act + size_t(e) * m, h_eng_act + size_t(e) * max_chunk,
                                     size_t(m), hipMemcpyHostToDevice, main_st), "upload engram_active");
        }
        check_hip(hipEventRecord(input_copied_ev, main_st), "record input_copied");
        input_copied_in_use = true;

        pf_embed_init_kernel<<<dim3(unsigned(H / 256), unsigned(m)), 256, 0, main_st>>>(d_tok_tmp, d_x, m);
        check_hip(hipGetLastError(), "launch pf_embed_init");

        std::array<int32_t, E + 1> csr_off{};
        std::vector<int32_t> csr_tok(size_t(m) * Top);
        std::vector<int32_t> csr_pair(size_t(m) * Top);
        std::vector<ActiveExpertGroup> main_hits, peer_hits, cold_cpu, ov_pinned, ov_unprestaged;
        std::array<std::vector<ActiveExpertGroup>, kNumColdBufs> pre_wave_hits;
        main_hits.reserve(E);
        peer_hits.reserve(E);
        cold_cpu.reserve(64);
        ov_pinned.reserve(64);
        ov_unprestaged.reserve(E);
        for (int b = 0; b < kNumColdBufs; ++b) pre_wave_hits[size_t(b)].reserve(kColdWaveSlots);

        using PClock = std::chrono::steady_clock;
        const auto ms_since = [](PClock::time_point a, PClock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        static const bool pf_prof = [] {
            const char* v = std::getenv("HY4_PREFILL_PROFILE");
            return v && *v && std::strcmp(v, "0") != 0;
        }();
        double t_router_wait = 0, t_csr_plan = 0, t_cold_stage = 0, t_cpu_join = 0, t_peer_wait = 0, t_tail_sync = 0;
        size_t tot_main_e = 0, tot_peer_e = 0, tot_cold_pre_e = 0, tot_cold_ov_e = 0, tot_cold_cpu_e = 0;
        const auto chunk_t0 = PClock::now();

        for (int il = 0; il < bind.nlayers; ++il) {
            const hy4g::LayerIn& L = bind.layers[il];
            const int heads = L.heads;
            const int hv = heads * V;
            const int hq = heads * (NoR + R);
            const int hk = heads * Kr;

            std::array<int16_t, E> prestage_idx{};
            int n_pre_dma = 0;
            const bool prestage_active = L.moe && start_layer_prestage(il, m, cb, prestage_idx, n_pre_dma);

            // ---------------- Sub-Phase A: Engram ----------------
            if (L.engram >= 0) {
                uint16_t* eng_x16 = d_eng16 + size_t(L.engram) * m * ld_f_eng;
                uint16_t* eng_w = ptr<uint16_t>(plan.off_eng_w);
                float* eng_out = ptr<float>(plan.off_eng_out);
                const int ld_f = ld_f_eng;
                dequant_q8_planar_f16_kernel<<<dim3(unsigned((F / 8 + 63) / 64), unsigned((L.ekv.rows + 3) / 4)), 256, 0, main_st>>>(
                    L.ekv.base, L.ekv.rows, L.ekv.cols, eng_w, ld_f);
                launch_gemm_bk64_f16(eng_x16, ld_f, eng_w, ld_f, eng_out, (HC + 1) * H, m, (HC + 1) * H, F, main_st);
                pf_engram_gate_add_kernel<<<unsigned(m), 256, 0, main_st>>>(
                    eng_out, L.ekvb, L.epg, L.eg, L.ehs, d_eng_act + size_t(L.engram) * m, d_x);
                check_hip(hipGetLastError(), "launch Engram prefill");
                if (prestage_active) (void)pump_prestage(n_pre_dma, /*blocking=*/false);
            }

            // ---------------- Sub-Phase B: Attention + Sparse Indexer ----------------
            float* d_post = ptr<float>(plan.off_att_post);
            uint16_t* w_slab = ptr<uint16_t>(plan.off_att_w);
            uint16_t* d_gate16 = ptr<uint16_t>(plan.off_att_gate);
            float* d_q = ptr<float>(plan.off_att_q);
            float* d_cur = ptr<float>(plan.off_att_cur);
            uint16_t* d_x16 = ptr<uint16_t>(plan.off_att_x16);
            float* d_qr = ptr<float>(plan.off_att_qr);
            float* d_kv = ptr<float>(plan.off_att_kv);

            pf_ihc_reduce_norm_kernel<<<unsigned(m), 256, 0, main_st>>>(
                d_x, L.attn_fn, L.attn_base, L.attn_scale, bind.eps, bind.hc_eps, bind.hc_mag, L.an, d_cur, d_post);

            const int ld_h = padded_ld(H);
            pf_f32_to_16_pad_kernel<false><<<dim3(unsigned((H / 4 + 255) / 256), unsigned(m)), 256, 0, main_st>>>(
                d_cur, H, d_x16, ld_h, m, H);

            launch_trellis_bk64_bf16_out(L.gate, d_x16, ld_h, w_slab, d_gate16, hv, m, main_st);
            launch_trellis_bk64(L.q_a, d_x16, ld_h, w_slab, d_qr, Qr, m, main_st);
            launch_trellis_bk64(L.kv_a, d_x16, ld_h, w_slab, d_kv, Kr + R, m, main_st);
            if (prestage_active) (void)pump_prestage(n_pre_dma, /*blocking=*/false);

            const bool gather_any = !L.sliding && (((pos0 + m - 1) >> 2) > bind.max_groups);
            float* d_ik = ptr<float>(plan.off_sp_ik);
            float* d_widx = ptr<float>(plan.off_sp_widx);
            float* d_qidx = ptr<float>(plan.off_sp_qidx);
            int32_t* d_sel = ptr<int32_t>(plan.off_sp_sel);

            if (!L.sliding) {
                // Convert d_cur to BF16 in d_x16 for BF16 ik and iw projections
                pf_f32_to_16_pad_kernel<true><<<dim3(unsigned((H / 4 + 255) / 256), unsigned(m)), 256, 0, main_st>>>(
                    d_cur, H, d_x16, ld_h, m, H);
                launch_gemm_bk64_bf16(d_x16, ld_h, L.ik, H, d_ik, I, m, I, H, 1.0f, main_st);
                if (gather_any) {
                    const float iw_scale = 1.0f / std::sqrt(float(I * IH));
                    launch_gemm_bk64_bf16(d_x16, ld_h, L.iw, H, d_widx, IH, m, IH, H, iw_scale, main_st);
                }
            }

            // Norm qr and convert directly to FP16 in d_x16
            const int ld_qr = padded_ld(Qr);
            pf_norm_qr_to_f16_kernel<<<unsigned(m), 256, 0, main_st>>>(d_qr, L.q_n, bind.eps, d_x16, ld_qr);
            launch_trellis_bk64(L.q_b, d_x16, ld_qr, w_slab, d_q, hq, m, main_st);
            if (gather_any) {
                launch_trellis_bk64(L.iq, d_x16, ld_qr, w_slab, d_qidx, IH * I, m, main_st);
            }
            if (prestage_active) (void)pump_prestage(n_pre_dma, /*blocking=*/false);

            // KV RMSNorm + RoPE + cache writeout + Query RoPE
            const float* rope_layer = d_rope + (L.sliding ? R : 0);
            if (bind.kv_q8)
                pf_kv_norm_rope_kernel<true><<<unsigned(m), 256, 0, main_st>>>(
                    d_kv, Kr + R, L.kv_n, bind.eps, rope_layer, 2 * R,
                    bind.swa, bind.sparse, bind.sparse_cap, L.swa_index, L.sparse_index, pos0, d_q, heads, hq);
            else
                pf_kv_norm_rope_kernel<false><<<unsigned(m), 256, 0, main_st>>>(
                    d_kv, Kr + R, L.kv_n, bind.eps, rope_layer, 2 * R,
                    bind.swa, bind.sparse, bind.sparse_cap, L.swa_index, L.sparse_index, pos0, d_q, heads, hq);

            // k_b per-head planar Q8_0 -> qa (in off_swa_qa or off_sp_qa)
            float* d_qa = ptr<float>(L.sliding ? plan.off_swa_qa : plan.off_sp_qa);
            q8_batched_wmma_64x64_4w<false, false, float>
                <<<dim3(unsigned(Kr / 64), unsigned((m + 63) / 64), unsigned(heads)), 128, 0, main_st>>>(
                    L.k_b.base, Kr, NoR, d_q, hq, NoR + R, static_cast<const float*>(nullptr), 0, d_qa, nullptr, hk, m);

            // Parallel sparse indexer + WMMA group scorer + radix top-511 selection
            if (!L.sliding) {
                float* eng_vg = bind.index_vg + size_t(L.sparse_index) * 16 * 2 * I;
                float* pl = bind.pooled + size_t(L.sparse_index) * (bind.sparse_cap / Group) * I;
                float* vg_chunk = ptr<float>(plan.off_sp_vg);
                launch_parallel_indexer_post(d_ik, L, bind.eps, eng_vg, vg_chunk, pl, d_rope_pl, pos0, m, main_st);

                if (gather_any) {
                    pf_q_idx_rope_kernel<<<unsigned(m), 256, 0, main_st>>>(
                        d_qidx, d_rope, 2 * R, pos0, bind.max_groups, m);
                    float* d_scores = ptr<float>(plan.off_sp_scores);
                    for (int bq0 = 0; bq0 < m; bq0 += kScoreBatchQueries) {
                        const int bq_end = std::min(m, bq0 + kScoreBatchQueries);
                        const int last_g = (pos0 + bq_end - 1) >> 2;
                        if (last_g > bind.max_groups) {
                            const dim3 sc_grid(unsigned((last_g + 255) / 256),
                                               unsigned((bq_end - bq0 + 15) / 16), 1);
                            hy4_indexer_scores_wmma_kernel<<<sc_grid, 256, 0, main_st>>>(
                                pl, d_qidx, d_widx, pos0, bq0, bq_end, scores_stride, d_scores);
                        }
                        pf_sparse_select_from_scores_kernel<<<unsigned(bq_end - bq0), 1024, 0, main_st>>>(
                            d_scores, scores_stride, pos0, bq0, bind.max_groups, d_sel);
                    }
                    if (in.final_chunk && dfly_tap_of[size_t(il)] >= 0) {
                        const int tap = dfly_tap_of[size_t(il)];
                        check_hip(hipMemcpyAsync(d_dfly_sel + size_t(tap) * hy4g::kMaxSelected,
                                                 d_sel + size_t(m - 1) * hy4g::kMaxSelected,
                                                 size_t(hy4g::kMaxSelected) * sizeof(int32_t),
                                                 hipMemcpyDeviceToDevice, main_st),
                                  "save DFly2 sparse selection");
                    }
                }
            }
            if (prestage_active) (void)pump_prestage(n_pre_dma, /*blocking=*/false);

            // Unified 16-head x 32-key causal WMMA Flash-MLA (in-place d_qa -> d_accum!)
            float* d_accum = d_qa;
            if (bind.kv_q8) {
                hy4g::kv8::rotate_heads<false><<<dim3(unsigned(heads), unsigned(m)), 256, 0, main_st>>>(d_qa, hk);
                if (L.sliding) {
                    const uint16_t* cache = bind.swa + size_t(L.swa_index) * hy4g::kSwaRing * hy4g::kv8::Words;
                    hy4_mla_wmma_kernel<true, true><<<dim3(unsigned(m), unsigned(heads / 16)), 256, 0, main_st>>>(
                        d_q, hq, d_qa, hk, cache, nullptr, L.sinks, pos0, bind.max_groups, heads, d_accum, hk);
                } else {
                    const uint16_t* cache = bind.sparse + size_t(L.sparse_index) * bind.sparse_cap * hy4g::kv8::Words;
                    hy4_mla_wmma_kernel<false, true><<<dim3(unsigned(m), unsigned(heads / 16)), 256, 0, main_st>>>(
                        d_q, hq, d_qa, hk, cache, gather_any ? d_sel : nullptr, L.sinks, pos0, bind.max_groups,
                        heads, d_accum, hk);
                }
                hy4g::kv8::rotate_heads<true><<<dim3(unsigned(heads), unsigned(m)), 256, 0, main_st>>>(d_accum, hk);
            } else if (L.sliding) {
                const uint16_t* swa_cache = bind.swa + size_t(L.swa_index) * hy4g::kSwaRing * (Kr + R);
                hy4_mla_wmma_kernel<true><<<dim3(unsigned(m), unsigned(heads / 16)), 256, 0, main_st>>>(
                    d_q, hq, d_qa, hk, swa_cache, nullptr, L.sinks, pos0, bind.max_groups, heads, d_accum, hk);
            } else {
                const uint16_t* sp_cache = bind.sparse + size_t(L.sparse_index) * bind.sparse_cap * (Kr + R);
                hy4_mla_wmma_kernel<false><<<dim3(unsigned(m), unsigned(heads / 16)), 256, 0, main_st>>>(
                    d_q, hq, d_qa, hk, sp_cache, gather_any ? d_sel : nullptr, L.sinks, pos0, bind.max_groups, heads, d_accum, hk);
            }

            // v_b per-head planar Q8_0 with fused * sigmoid(gate) -> FP16 v16 (reusing dead d_q!)
            const int ld_v = padded_ld(hv);
            uint16_t* d_v16 = reinterpret_cast<uint16_t*>(d_q);
            q8_batched_wmma_64x64_4w<true, true, uint16_t>
                <<<dim3(unsigned(V / 64), unsigned((m + 63) / 64), unsigned(heads)), 128, 0, main_st>>>(
                    L.v_b.base, V, Kr, d_accum, hk, Kr, d_gate16, hv, nullptr, d_v16, ld_v, m);

            // o_proj -> att (reusing dead 64 MiB d_gate16 >= 24 MiB!) + norm_ihc_add into d_x
            float* d_att = reinterpret_cast<float*>(d_gate16);
            launch_trellis_bk64(L.out, d_v16, ld_v, w_slab, d_att, H, m, main_st);
            pf_norm_ihc_add_kernel<<<unsigned(m), 256, 0, main_st>>>(d_att, L.an_post, bind.eps, d_x, d_post);
            check_hip(hipEventRecord(attn_done_ev, main_st), "record attn_done");
            check_hip(hipGetLastError(), "launch Attention prefill");
            if (prestage_active) (void)pump_prestage(n_pre_dma, /*blocking=*/false);

            // ---------------- Sub-Phase C/D: FFN ----------------
            if (!L.moe) {
                const int width = L.dense_down.ki * 16;
                float* m_post = ptr<float>(plan.off_mlp_post);
                uint16_t* m_w = ptr<uint16_t>(plan.off_mlp_w);
                float* m_cur = ptr<float>(plan.off_mlp_cur);
                uint16_t* m_x16 = ptr<uint16_t>(plan.off_mlp_x16);
                float* m_a0 = ptr<float>(plan.off_mlp_a0);
                float* m_b0 = ptr<float>(plan.off_mlp_b0);
                uint16_t* m_a16 = ptr<uint16_t>(plan.off_mlp_a16);
                float* m_y = ptr<float>(plan.off_mlp_y);

                pf_ihc_reduce_norm_kernel<<<unsigned(m), 256, 0, main_st>>>(
                    d_x, L.ffn_fn, L.ffn_base, L.ffn_scale, bind.eps, bind.hc_eps, bind.hc_mag, L.fn, m_cur, m_post);
                pf_f32_to_16_pad_kernel<false><<<dim3(unsigned((H / 4 + 255) / 256), unsigned(m)), 256, 0, main_st>>>(
                    m_cur, H, m_x16, ld_h, m, H);
                launch_trellis_bk64(L.dense_gate, m_x16, ld_h, m_w, m_a0, width, m, main_st);
                launch_trellis_bk64(L.dense_up, m_x16, ld_h, m_w, m_b0, width, m, main_st);
                const int ld_dw = padded_ld(width);
                pf_swiglu_f16_kernel<<<dim3(unsigned((width + 255) / 256), unsigned(m)), 256, 0, main_st>>>(
                    m_a0, m_b0, m_a16, ld_dw, m, width);
                launch_trellis_bk64(L.dense_down, m_a16, ld_dw, m_w, m_y, H, m, main_st);
                pf_post_ffn_kernel<<<unsigned(m), 256, 0, main_st>>>(m_y, nullptr, L.fn_post, bind.eps, d_x, m_post);
                check_hip(hipGetLastError(), "launch Dense MLP prefill");
            } else {
                float* m_post = ptr<float>(plan.off_moe_post);
                uint16_t* m_w = ptr<uint16_t>(plan.off_moe_w);
                float* d_sh_out = ptr<float>(plan.off_moe_sh_out);
                float* d_rt_logits = ptr<float>(plan.off_moe_rt_logits);
                float* d_xr = ptr<float>(plan.off_moe_xr);
                uint16_t* d_xr16 = ptr<uint16_t>(plan.off_moe_xr16);
                int32_t* d_ids = ptr<int32_t>(plan.off_moe_ids);
                float* d_wrt = ptr<float>(plan.off_moe_wrt);
                uint8_t* d_mask = ptr<uint8_t>(plan.off_moe_mask);

                float* d_sh_cur = ptr<float>(plan.off_moe_sh_cur);
                uint16_t* d_sh_x16 = ptr<uint16_t>(plan.off_moe_sh_x16);
                float* d_sh_a = ptr<float>(plan.off_moe_sh_a);
                float* d_sh_b = ptr<float>(plan.off_moe_sh_b);
                uint16_t* d_sh_a16 = ptr<uint16_t>(plan.off_moe_sh_a16);

                // 1. FFN norm -> router + latent_down + router_post + async D2H BEFORE shared expert!
                pf_ihc_reduce_norm_kernel<<<unsigned(m), 256, 0, main_st>>>(
                    d_x, L.ffn_fn, L.ffn_base, L.ffn_scale, bind.eps, bind.hc_eps, bind.hc_mag, L.fn, d_sh_cur, m_post);
                pf_f32_to_16_pad_kernel<false><<<dim3(unsigned((H / 4 + 255) / 256), unsigned(m)), 256, 0, main_st>>>(
                    d_sh_cur, H, d_sh_x16, ld_h, m, H);

                launch_gemm_bk64_f16(d_sh_x16, ld_h, L.router, H, d_rt_logits, E, m, E, H, main_st);
                launch_trellis_bk64(L.latent_down, d_sh_x16, ld_h, m_w, d_xr, F, m, main_st);
                pf_router_post_kernel<<<unsigned(m), 256, 0, main_st>>>(
                    d_rt_logits, L.bias, bind.route_scale, d_xr, d_xr16, d_ids, d_wrt);

                const bool can_stream_cold = (cb.cold_record != nullptr);
                static const bool use_cpu_cold = [] {
                    const char* v = std::getenv("HY4_PREFILL_CPU_COLD");
                    return !v || !*v || std::strcmp(v, "0") != 0;
                }();
                static const int cpu_cold_cap_env = [] {
                    const char* v = std::getenv("HY4_PREFILL_CPU_CAP");
                    return (v && *v) ? std::max(0, std::atoi(v)) : -1;
                }();
                const int cpu_cold_cap = cpu_cold_cap_env >= 0 ? cpu_cold_cap_env : (prestage_active ? 38 : 32);
                static const int cpu_cold_max_rows_env = [] {
                    const char* v = std::getenv("HY4_PREFILL_CPU_MAX_ROWS");
                    return (v && *v) ? std::max(1, std::atoi(v)) : 0;
                }();
                const int cpu_cold_max_rows = cpu_cold_max_rows_env > 0
                                                  ? cpu_cold_max_rows_env
                                                  : (prestage_active ? 32 : 4);
                check_hip(hipEventRecord(router_post_ev, main_st), "record router_post");
                check_hip(hipStreamWaitEvent(d2h_st, router_post_ev, 0), "d2h wait router_post");
                check_hip(hipMemcpyAsync(h_ids, d_ids, size_t(m) * Top * sizeof(int32_t), hipMemcpyDeviceToHost, d2h_st), "download ids");
                check_hip(hipMemcpyAsync(h_wrt, d_wrt, size_t(m) * Top * sizeof(float), hipMemcpyDeviceToHost, d2h_st), "download wrt");
                const bool need_h_xr16 = (peer_dev >= 0) || (cb.cpu_moe_bg != nullptr && (!can_stream_cold || use_cpu_cold));
                if (need_h_xr16)
                    check_hip(hipMemcpyAsync(h_xr16, d_xr16, size_t(m) * F * sizeof(uint16_t), hipMemcpyDeviceToHost, d2h_st), "download xr16");
                check_hip(hipEventRecord(router_done_ev, d2h_st), "record router_done");

                // 2. Enqueue Shared Expert on main_st so GPU 0 stays busy while host builds CSR & launches Peer/CPU!
                const int ld_f = padded_ld(F);
                launch_trellis_bk64(L.dense_gate, d_sh_x16, ld_h, m_w, d_sh_a, F, m, main_st);
                launch_trellis_bk64(L.dense_up, d_sh_x16, ld_h, m_w, d_sh_b, F, m, main_st);
                pf_swiglu_f16_kernel<<<dim3(unsigned((F + 255) / 256), unsigned(m)), 256, 0, main_st>>>(
                    d_sh_a, d_sh_b, d_sh_a16, ld_f, m, F);
                launch_trellis_bk64(L.dense_down, d_sh_a16, ld_f, m_w, d_sh_out, H, m, main_st);

                // 3. Wait for router_done_ev while pumping background pre-stage micro-DMAs onto copy_st!
                const auto pr0 = PClock::now();
                while (hipEventQuery(router_done_ev) == hipErrorNotReady) {
                    if (!prestage_active || !pump_prestage(n_pre_dma, /*blocking=*/false)) _mm_pause();
                }
                check_hip(hipEventQuery(router_done_ev), "sync router_done");
                stop_peer_pulse(false); // let Peer's 4-CU warm pulse exit (<4 us) while host builds CSR!
                if (prestage_active) (void)pump_prestage(n_pre_dma, /*blocking=*/false);
                const auto pr1 = PClock::now();
                t_router_wait += ms_since(pr0, pr1);

                if (cb.observe_routes) cb.observe_routes(cb.ctx, il, m, h_ids);

                const int total_routes = m * Top;
                csr_off.fill(0);
                for (int r = 0; r < total_routes; ++r) ++csr_off[size_t(h_ids[r] + 1)];
                for (int e = 0; e < E; ++e) csr_off[size_t(e + 1)] += csr_off[size_t(e)];
                std::array<int32_t, E> cur_pos;
                std::copy_n(csr_off.data(), E, cur_pos.data());
                for (int r = 0; r < total_routes; ++r) {
                    const int e = h_ids[r];
                    const int at = cur_pos[size_t(e)]++;
                    csr_tok[size_t(at)] = r / Top;
                    csr_pair[size_t(at)] = r;
                }

                // Partition active experts across Main (1), Peer (2), Pre-staged GPU Cold, CPU tail, and Cold Overflow
                main_hits.clear();
                peer_hits.clear();
                cold_cpu.clear();
                ov_pinned.clear();
                ov_unprestaged.clear();
                for (int b = 0; b < kNumColdBufs; ++b) pre_wave_hits[size_t(b)].clear();
                std::memset(h_gpu0_mask, 0, size_t(total_routes));

                struct ColdCand {
                    int expert, first, rows;
                };
                std::vector<ColdCand> cold_rem;
                cold_rem.reserve(192);

                for (int e = 0; e < E; ++e) {
                    const int first = csr_off[size_t(e)];
                    const int rows = csr_off[size_t(e + 1)] - first;
                    if (rows <= 0) continue;
                    const uint8_t tier = cb.tier_of ? cb.tier_of(cb.ctx, il, e) : 0;
                    if (tier == 1 && cb.main_expert) {
                        const hy4x::DeviceExpert* de = cb.main_expert(cb.ctx, il, e);
                        if (de) {
                            main_hits.push_back({e, first, rows, *de});
                            for (int r = 0; r < rows; ++r) h_gpu0_mask[csr_pair[size_t(first + r)]] = 1;
                            continue;
                        }
                    } else if (tier == 2 && peer_dev >= 0 && cb.peer_expert) {
                        const hy4x::DeviceExpert* de = cb.peer_expert(cb.ctx, il, e);
                        if (de) {
                            peer_hits.push_back({e, first, rows, *de});
                            continue;
                        }
                    }

                    cold_freq[size_t(il)][size_t(e)] += uint32_t(rows);
                    if (can_stream_cold && prestage_active && prestage_idx[size_t(e)] >= 0 &&
                        prestage_idx[size_t(e)] < n_pre_dma) {
                        const int j = prestage_idx[size_t(e)];
                        const int buf = j / kColdWaveSlots;
                        const int slot = j % kColdWaveSlots;
                        pre_wave_hits[size_t(buf)].push_back({e, first, rows, wave_slot_expert(buf, slot)});
                        for (int r = 0; r < rows; ++r) h_gpu0_mask[csr_pair[size_t(first + r)]] = 1;
                        continue;
                    }
                    cold_rem.push_back({e, first, rows});
                }
                cold_freq_ready[size_t(il)] = true;

                if (!can_stream_cold) {
                    for (const auto& c : cold_rem) cold_cpu.push_back({c.expert, c.first, c.rows, {}});
                } else {
                    std::vector<uint8_t> to_cpu(cold_rem.size(), 0);
                    if (use_cpu_cold && cb.cpu_moe_bg != nullptr && cpu_cold_cap > 0) {
                        std::vector<int> small_idx;
                        for (size_t i = 0; i < cold_rem.size(); ++i)
                            if (cold_rem[i].rows <= cpu_cold_max_rows) small_idx.push_back(int(i));
                        std::sort(small_idx.begin(), small_idx.end(),
                                  [&](int a, int b) { return cold_rem[size_t(a)].rows < cold_rem[size_t(b)].rows; });
                        const int take_cpu = std::min<int>(int(small_idx.size()), cpu_cold_cap);
                        for (int k = 0; k < take_cpu; ++k) to_cpu[size_t(small_idx[size_t(k)])] = 1;
                    }
                    for (size_t i = 0; i < cold_rem.size(); ++i) {
                        const auto& c = cold_rem[i];
                        if (to_cpu[i]) {
                            cold_cpu.push_back({c.expert, c.first, c.rows, {}});
                        } else {
                            for (int r = 0; r < c.rows; ++r) h_gpu0_mask[csr_pair[size_t(c.first + r)]] = 1;
                            if (prestage_active && prestage_idx[size_t(c.expert)] >= n_pre_dma) {
                                ov_pinned.push_back({c.expert, c.first, c.rows, {}});
                            } else {
                                ov_unprestaged.push_back({c.expert, c.first, c.rows, {}});
                            }
                        }
                    }
                }

                // 4. Launch Peer GPU 1 async MoE FIRST (GPU 0 is already busy running Shared Expert!),
                //    then enqueue Main GPU 0 Wave 0 + resident hits + CPU background tail!
                const int peer_ev_slot = il & 1;
                const bool peer_active = !peer_hits.empty();
                if (peer_active) {
                    launch_peer_moe(peer_hits, csr_tok.data(), csr_pair.data(), m, L.clamp, peer_ev_slot);
                    check_hip(hipSetDevice(bind.device), "reselect main device after peer launch");
                }

                float* d_parts = ptr<float>(plan.off_moe_parts);
                PfGroup* d_grp = ptr<PfGroup>(plan.off_moe_groups);
                int32_t* d_tok = ptr<int32_t>(plan.off_moe_tok_rows);
                int32_t* d_dst = ptr<int32_t>(plan.off_moe_dst_slots);
                int16_t* d_rgrp = ptr<int16_t>(plan.off_moe_route_grp);
                MoePassScratch main_sc{
                    ptr<uint16_t>(plan.off_wmma_x),
                    ptr<float>(plan.off_z_small),
                    ptr<uint16_t>(plan.off_wmma_g),
                    ptr<uint16_t>(plan.off_wmma_u),
                    ptr<uint16_t>(plan.off_wmma_h),
                    ptr<float>(plan.off_z_small),
                    ptr<float>(plan.off_z_down),
                    ptr<uint32_t>(plan.off_mid_pairs),
                    ptr<float>(plan.off_mid_scale),
                };

                int m_grp_cur = 0, m_route_cur = 0, m_rgrp_cur = 0;
                check_hip(hipMemcpyAsync(d_mask, h_gpu0_mask, size_t(total_routes), hipMemcpyHostToDevice, main_st),
                          "upload gpu0 route mask");
                // Enqueue Pre-staged Wave 0 BEFORE main_hits so `cold[0]` is freed ~4.2 ms earlier,
                // allowing `ov_pinned` (Wave 2) to DMA into `cold[0]` completely hidden behind `main_hits + Wave 1`!
                int pre_wave_start = 0;
                if (prestage_active && n_pre_dma > 0) {
                    const int w0_end = std::min(n_pre_dma, kColdWaveSlots);
                    (void)pump_prestage(w0_end, /*blocking=*/true);
                    if (!pre_wave_hits[0].empty()) {
                        check_hip(hipStreamWaitEvent(main_st, wave_copied_ev[0], 0), "wait prestage wave0_copied");
                        enqueue_expert_groups<false>(
                            pre_wave_hits[0].data(), int(pre_wave_hits[0].size()),
                            csr_tok.data(), csr_pair.data(),
                            band8, L.clamp, d_xr16,
                            h_main_grp, h_main_tok, h_main_dst, h_main_rgrp,
                            d_grp, d_tok, d_dst, d_rgrp,
                            m_grp_cur, m_route_cur, m_rgrp_cur,
                            main_sc, d_parts, nullptr, nullptr, main_st);
                        check_hip(hipEventRecord(wave_consumed_ev[0], main_st), "record prestage wave0_consumed");
                        wave_in_use[0] = true;
                    }
                    pre_wave_start = 1;
                }
                if (!main_hits.empty()) {
                    enqueue_expert_groups<false>(
                        main_hits.data(), int(main_hits.size()), csr_tok.data(), csr_pair.data(),
                        band8, L.clamp, d_xr16,
                        h_main_grp, h_main_tok, h_main_dst, h_main_rgrp,
                        d_grp, d_tok, d_dst, d_rgrp,
                        m_grp_cur, m_route_cur, m_rgrp_cur,
                        main_sc, d_parts, nullptr, nullptr, main_st);
                }

                int cpu_total_rows = 0;
                if (!cold_cpu.empty() && cb.cpu_moe_bg) {
                    for (const auto& g : cold_cpu) cpu_total_rows += g.rows;
                    cpu_ids.resize(size_t(cpu_total_rows));
                    cpu_toks.resize(size_t(cpu_total_rows));
                    cpu_out_idx.resize(size_t(cpu_total_rows));
                    cpu_out_rows.resize(size_t(cpu_total_rows) * F);
                    std::vector<uint8_t> tok_seen(size_t(m), 0);
                    int at = 0;
                    for (const auto& g : cold_cpu) {
                        for (int r = 0; r < g.rows; ++r, ++at) {
                            const int tk_r = csr_tok[size_t(g.first + r)];
                            cpu_ids[size_t(at)] = g.expert;
                            cpu_toks[size_t(at)] = tk_r;
                            cpu_out_idx[size_t(at)] = at;
                            if (!tok_seen[size_t(tk_r)]) {
                                tok_seen[size_t(tk_r)] = 1;
                                const uint16_t* s16 = h_xr16 + size_t(tk_r) * F;
                                float* df32 = h_xr_cpu.data() + size_t(tk_r) * F;
                                for (int j = 0; j < F; ++j) df32[j] = kernels::f32_from_f16(s16[j]);
                            }
                        }
                    }
                    cb.cpu_moe_bg(cb.ctx, il, h_xr_cpu.data(), m, cpu_ids.data(), cpu_toks.data(),
                                  cpu_out_idx.data(), cpu_total_rows, cpu_out_rows.data());
                }

                // 6. Enqueue remaining Attention-prestaged GPU cold waves + any pinned/unprestaged overflow waves
                const auto pc0 = PClock::now();
                t_csr_plan += ms_since(pr1, pc0);
                tot_main_e += main_hits.size();
                tot_peer_e += peer_hits.size();
                for (int b = 0; b < kNumColdBufs; ++b) tot_cold_pre_e += pre_wave_hits[size_t(b)].size();
                tot_cold_ov_e += ov_pinned.size() + ov_unprestaged.size();
                tot_cold_cpu_e += cold_cpu.size();

                if (prestage_active && n_pre_dma > 0) {
                    const int num_pre_waves = (n_pre_dma + kColdWaveSlots - 1) / kColdWaveSlots;
                    for (int b = pre_wave_start; b < num_pre_waves; ++b) {
                        const int w_end = std::min(n_pre_dma, (b + 1) * kColdWaveSlots);
                        (void)pump_prestage(w_end, /*blocking=*/true);
                        if (!pre_wave_hits[size_t(b)].empty()) {
                            check_hip(hipStreamWaitEvent(main_st, wave_copied_ev[size_t(b)], 0), "wait prestage wave_copied");
                            enqueue_expert_groups<false>(
                                pre_wave_hits[size_t(b)].data(), int(pre_wave_hits[size_t(b)].size()),
                                csr_tok.data(), csr_pair.data(),
                                band8, L.clamp, d_xr16,
                                h_main_grp, h_main_tok, h_main_dst, h_main_rgrp,
                                d_grp, d_tok, d_dst, d_rgrp,
                                m_grp_cur, m_route_cur, m_rgrp_cur,
                                main_sc, d_parts, nullptr, nullptr, main_st);
                            check_hip(hipEventRecord(wave_consumed_ev[size_t(b)], main_st), "record prestage wave_consumed");
                            wave_in_use[size_t(b)] = true;
                        }
                    }
                }

                if (!ov_pinned.empty()) {
                    const int n_ov = int(ov_pinned.size());
                    for (int base = 0; base < n_ov; base += kColdWaveSlots) {
                        const int cnt = std::min(kColdWaveSlots, n_ov - base);
                        const int phys = next_cold_buf;
                        next_cold_buf = (next_cold_buf + 1) % kNumColdBufs;
                        if (wave_in_use[size_t(phys)]) {
                            check_hip(hipStreamWaitEvent(copy_st, wave_consumed_ev[size_t(phys)], 0),
                                      "wait ov_pinned wave_consumed");
                        }
                        uint8_t* dst_base = ptr<uint8_t>(plan.off_moe_cold[size_t(phys)]);
                        for (int k = 0; k < cnt; ++k) {
                            const int j = prestage_idx[size_t(ov_pinned[size_t(base + k)].expert)];
                            int rslot = 0;
                            const uint8_t* h_src = stager.wait_extra_job(j, rslot);
                            check_hip(hipMemcpyAsync(dst_base + size_t(k) * rec_layout.bytes, h_src, rec_layout.bytes,
                                                     hipMemcpyHostToDevice, copy_st),
                                      "DMA ov_pinned expert");
                            stager.mark_slot_dma(rslot, copy_st);
                            ov_pinned[size_t(base + k)].dev = wave_slot_expert(phys, k);
                        }
                        check_hip(hipEventRecord(wave_copied_ev[size_t(phys)], copy_st), "record ov_pinned wave_copied");
                        check_hip(hipStreamWaitEvent(main_st, wave_copied_ev[size_t(phys)], 0), "wait ov_pinned wave_copied");
                        enqueue_expert_groups<false>(
                            ov_pinned.data() + base, cnt, csr_tok.data(), csr_pair.data(),
                            band8, L.clamp, d_xr16,
                            h_main_grp, h_main_tok, h_main_dst, h_main_rgrp,
                            d_grp, d_tok, d_dst, d_rgrp,
                            m_grp_cur, m_route_cur, m_rgrp_cur,
                            main_sc, d_parts, nullptr, nullptr, main_st);
                        check_hip(hipEventRecord(wave_consumed_ev[size_t(phys)], main_st), "record ov_pinned wave_consumed");
                        wave_in_use[size_t(phys)] = true;
                    }
                }

                if (prestage_active) stager.finish_batch_workers_only();

                if (!ov_unprestaged.empty()) {
                    stream_unprestaged_waves(
                        il, ov_unprestaged.data(), int(ov_unprestaged.size()),
                        csr_tok.data(), csr_pair.data(), L.clamp, d_xr16,
                        d_grp, d_tok, d_dst, d_rgrp,
                        m_grp_cur, m_route_cur, m_rgrp_cur,
                        main_sc, d_parts, cb);
                }

                // 7. Join CPU tail + Peer GPU 1 and combine in exact rank order
                const auto pj0 = PClock::now();
                t_cold_stage += ms_since(pc0, pj0);
                float* d_cpu_sum = nullptr;
                if (cpu_total_rows > 0 && cb.cpu_moe_join) {
                    cb.cpu_moe_join(cb.ctx, il);
                    std::memset(h_cpu_sum, 0, size_t(m) * F * sizeof(float));
                    int at = 0;
                    for (const auto& g : cold_cpu) {
                        for (int r = 0; r < g.rows; ++r, ++at) {
                            const int pair = csr_pair[size_t(g.first + r)];
                            const int tok = pair / Top;
                            const float weight = h_wrt[pair];
                            const float* src_row = cpu_out_rows.data() + size_t(at) * F;
                            float* dst_row = h_cpu_sum + size_t(tok) * F;
                            for (int j = 0; j < F; ++j) dst_row[j] += weight * src_row[j];
                        }
                    }
                    d_cpu_sum = ptr<float>(plan.off_moe_cpu_sum);
                    check_hip(hipMemcpyAsync(d_cpu_sum, h_cpu_sum, size_t(m) * F * sizeof(float),
                                             hipMemcpyHostToDevice, main_st), "upload cpu tail sum");
                }
                const auto pj1 = PClock::now();
                t_cpu_join += ms_since(pj0, pj1);

                uint16_t* d_peer_sum = nullptr;
                if (peer_active) {
                    check_hip(hipSetDevice(peer_dev), "select peer for event query");
                    while (hipEventQuery(peer_done_ev[size_t(peer_ev_slot)]) == hipErrorNotReady) _mm_pause();
                    check_hip(hipEventQuery(peer_done_ev[size_t(peer_ev_slot)]), "complete peer MoE");
                    if (il + 1 < bind.nlayers) start_peer_pulse(m, -1);
                    check_hip(hipSetDevice(bind.device), "reselect main device");
                    d_peer_sum = ptr<uint16_t>(plan.off_moe_peer_sum);
                    check_hip(hipMemcpyAsync(d_peer_sum, h_peer_sum, size_t(m) * F * sizeof(uint16_t),
                                             hipMemcpyHostToDevice, main_st), "upload peer folded bf16 sum");
                } else if (il + 1 < bind.nlayers) {
                    start_peer_pulse(m, -1);
                }
                t_peer_wait += ms_since(pj1, PClock::now());

                uint16_t* d_y16 = ptr<uint16_t>(plan.off_moe_y16);
                float* d_moe_out = ptr<float>(plan.off_moe_out);
                pf_combine_prefill_kernel<<<dim3(unsigned(F / 256), unsigned(m)), 256, 0, main_st>>>(
                    d_parts, d_mask, d_wrt, d_peer_sum, d_cpu_sum, d_y16, ld_f, m);
                launch_trellis_bk64(L.latent_up, d_y16, ld_f, m_w, d_moe_out, H, m, main_st);
                pf_post_ffn_kernel<<<unsigned(m), 256, 0, main_st>>>(
                    d_moe_out, d_sh_out, L.fn_post, bind.eps, d_x, m_post);
                check_hip(hipGetLastError(), "launch MoE FFN tail");
            }
        }

        const auto pt0 = PClock::now();
        if (in.final_chunk) {
            std::array<const int32_t*, 5> tap_ptrs{};
            for (int i = 0; i < 5; ++i) tap_ptrs[size_t(i)] = d_dfly_sel + size_t(i) * hy4g::kMaxSelected;
            engine.finish_prefill_tail(
                d_x + size_t(m - 1) * HC * H, pos0 + m - 1, tap_ptrs.data(),
                in.want_full_logits, out_argmax, out_logits);
        } else if (pf_prof) {
            check_hip(hipStreamSynchronize(main_st), "synchronize non-final prefill chunk for profile");
        }
        t_tail_sync = ms_since(pt0, PClock::now());
        if (pf_prof) {
            const double tot_ms = ms_since(chunk_t0, PClock::now());
            std::cerr << "Hy4 Prefill chunk pos0=" << pos0 << " m=" << m << " total=" << tot_ms
                      << " ms (" << (1000.0 * m / tot_ms) << " tok/s): router_wait=" << t_router_wait
                      << " ms, csr+launch=" << t_csr_plan << " ms, cold_post=" << t_cold_stage
                      << " ms, cpu_join=" << t_cpu_join << " ms, peer_wait=" << t_peer_wait
                      << " ms, tail_sync=" << t_tail_sync << " ms | experts main=" << tot_main_e
                      << " peer=" << tot_peer_e << " cold_pre=" << tot_cold_pre_e
                      << " cold_ov=" << tot_cold_ov_e << " cold_cpu=" << tot_cold_cpu_e << "\n";
        }
    }
};

PrefillEngine::PrefillEngine(hy4g::Engine& engine, int max_chunk, size_t total_prompt_plus_gen,
                             uint8_t* lent_dev, size_t lent_bytes, size_t main_reserve_bytes,
                             int peer_device, size_t peer_reserve_bytes, bool band8_experts, bool fractional_experts,
                             bool avx2_swz2_experts)
    : impl(std::make_unique<Impl>(engine, max_chunk, total_prompt_plus_gen,
                                  lent_dev, lent_bytes, main_reserve_bytes,
                                  peer_device, peer_reserve_bytes, band8_experts, fractional_experts,
                                  avx2_swz2_experts)) {}

PrefillEngine::~PrefillEngine() = default;

void PrefillEngine::run_chunk(const ChunkInput& in, const PrefillCallbacks& cb,
                              int* out_argmax, float* out_logits) {
    impl->run_chunk(in, cb, out_argmax, out_logits);
}

size_t PrefillEngine::main_extra_bytes() const { return impl->own_main_bytes; }
size_t PrefillEngine::peer_bytes() const { return impl->own_peer_bytes; }

// =====================================================================================================
//  --self-test-hip: Synthetic verification of all Stage 5 prefill kernels
// =====================================================================================================

bool self_test(int device) {
    if (!supported(device)) {
        std::cout << "Hy4 Prefill HIP self-test: skipped (device " << device << " is not RDNA3/RDNA4 WMMA)\n";
        return true;
    }
    try {
        DevGuard g(device);
        hipStream_t st = nullptr;
        check_hip(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "create test stream");
        struct StreamClean {
            hipStream_t s;
            ~StreamClean() { if (s) (void)hipStreamDestroy(s); }
        } clean{st};

        uint64_t seed = 0x9E3779B97F4A7C15ull;
        auto rng = [&]() -> uint64_t {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            return seed * 2685821657736338717ull;
        };
        auto rf = [&]() -> float { return (float(int(rng() % 2001) - 1000)) * 0.001f; };

        auto rel_l2 = [](const float* a, const float* b, size_t n) -> double {
            double diff = 0.0, norm = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double d = double(a[i]) - double(b[i]);
                diff += d * d;
                norm += double(b[i]) * double(b[i]);
            }
            return std::sqrt(diff / std::max(norm, 1e-30));
        };

        // 1. Dense EXL3 K5 & K3 recon_tile + kernel_bk64 (with padded K=2048 -> ldw=2112 & sliced N=576 of 640, m=67)
        double max_dense_err = 0.0;
        for (int bits : {3, 5}) {
            const int M = 67, K = 2048, N_stored = 640, N_out = 576;
            const int ki = K / 16, nj = N_stored / 16;
            std::vector<uint16_t> tr(size_t(ki) * nj * 16 * bits), suh(K), svh(N_stored);
            for (auto& w : tr) w = uint16_t(rng());
            for (auto& v : suh) v = kernels::f16_from_f32(0.5f + 0.5f * std::fabs(rf()));
            for (auto& v : svh) v = kernels::f16_from_f32(0.5f + 0.5f * std::fabs(rf()));
            std::vector<float> x(size_t(M) * K), ref(size_t(M) * N_out, 0.0f), got(size_t(M) * N_out, 0.0f);
            for (auto& v : x) v = rf();

            // CPU reference via exl3_reconstruct_weight [K, N_stored]
            std::vector<uint16_t> w_ref(size_t(K) * N_stored);
            kernels::cpu::exl3_reconstruct_weight(
                tr.data(), ki, nj, bits, kernels::cpu::Exl3Codebook::Mul1, suh.data(), svh.data(), w_ref.data());
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N_out; ++n) {
                    float s = 0.0f;
                    for (int k = 0; k < K; ++k)
                        s += kernels::f32_from_f16(kernels::f16_from_f32(x[size_t(m) * K + k])) *
                             kernels::f32_from_f16(w_ref[size_t(k) * N_stored + n]);
                    ref[size_t(m) * N_out + n] = s;
                }
            }

            uint16_t *d_tr = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_x16 = nullptr, *d_w = nullptr;
            float *d_x = nullptr, *d_y = nullptr;
            const int ldx = padded_ld(K);
            check_hip(hipMalloc(&d_tr, tr.size() * 2), "tr");
            check_hip(hipMalloc(&d_suh, suh.size() * 2), "suh");
            check_hip(hipMalloc(&d_svh, svh.size() * 2), "svh");
            check_hip(hipMalloc(&d_x, x.size() * 4), "x");
            check_hip(hipMalloc(&d_x16, size_t(M) * ldx * 2), "x16");
            check_hip(hipMalloc(&d_w, size_t(N_stored) * ldx * 2), "w");
            check_hip(hipMalloc(&d_y, got.size() * 4), "y");
            check_hip(hipMemcpy(d_tr, tr.data(), tr.size() * 2, hipMemcpyHostToDevice), "up tr");
            check_hip(hipMemcpy(d_suh, suh.data(), suh.size() * 2, hipMemcpyHostToDevice), "up suh");
            check_hip(hipMemcpy(d_svh, svh.data(), svh.size() * 2, hipMemcpyHostToDevice), "up svh");
            check_hip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice), "up x");

            pf_f32_to_16_pad_kernel<false><<<dim3(unsigned((K / 4 + 255) / 256), unsigned(M)), 256, 0, st>>>(
                d_x, K, d_x16, ldx, M, K);
            const hy4g::Lin lin{d_tr, d_suh, d_svh, ki, nj, bits, N_out, 1, ki};
            launch_trellis_bk64(lin, d_x16, ldx, d_w, d_y, N_out, M, st);
            check_hip(hipMemcpyAsync(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost, st), "dl y");
            check_hip(hipStreamSynchronize(st), "sync dense");
            for (void* p : {static_cast<void*>(d_tr), static_cast<void*>(d_suh), static_cast<void*>(d_svh),
                            static_cast<void*>(d_x), static_cast<void*>(d_x16), static_cast<void*>(d_w), static_cast<void*>(d_y)})
                (void)hipFree(p);

            const double err = rel_l2(got.data(), ref.data(), got.size());
            max_dense_err = std::max(max_dense_err, err);
            if (!(err < 1e-3)) throw std::runtime_error("dense recon+BK64 error too high: " + std::to_string(err));
        }

        // 2. Batched strided planar Q8_0 WMMA (gated FP16 v_b shape [4 heads, 256, 512], M = 73)
        double q8_err = 0.0;
        {
            const int M = 73, heads = 4, N = 256, K = 512;
            const size_t one_q8 = hy4g::Engine::q8_bytes(N, K);
            std::vector<uint8_t> h_q8(size_t(heads) * one_q8);
            std::vector<float> w_src(K), x(size_t(M) * heads * K), gate(size_t(M) * heads * N);
            for (int h = 0; h < heads; ++h) {
                uint8_t* base = h_q8.data() + size_t(h) * one_q8;
                uint16_t* sc = reinterpret_cast<uint16_t*>(base + size_t(N) * K);
                for (int r = 0; r < N; ++r) {
                    for (int c = 0; c < K; ++c) w_src[size_t(c)] = rf();
                    hy4g::quantize_q8_row(w_src.data(), K, base + size_t(r) * K, sc + size_t(r) * (K / 32));
                }
            }
            for (auto& v : x) v = rf();
            for (auto& v : gate) v = rf();

            const int ldy = padded_ld(heads * N);
            std::vector<float> ref(size_t(M) * heads * N, 0.0f), got(size_t(M) * heads * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int h = 0; h < heads; ++h) {
                    const uint8_t* base = h_q8.data() + size_t(h) * one_q8;
                    const uint16_t* sc = reinterpret_cast<const uint16_t*>(base + size_t(N) * K);
                    for (int n = 0; n < N; ++n) {
                        float s = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            const int8_t code = int8_t(base[size_t(n) * K + k]);
                            const float wv = float(code) * kernels::f32_from_f16(sc[size_t(n) * (K / 32) + (k >> 5)]);
                            s += x[(size_t(m) * heads + h) * K + k] * wv;
                        }
                        const float gv = gate[(size_t(m) * heads + h) * N + n];
                        ref[(size_t(m) * heads + h) * N + n] = s / (1.0f + std::exp(-gv));
                    }
                }
            }

            uint8_t* d_q8 = nullptr;
            float *d_x = nullptr, *d_g = nullptr;
            uint16_t* d_y16 = nullptr;
            std::vector<uint16_t> h_y16(size_t(M) * ldy);
            check_hip(hipMalloc(&d_q8, h_q8.size()), "q8");
            check_hip(hipMalloc(&d_x, x.size() * 4), "x");
            check_hip(hipMalloc(&d_g, gate.size() * 4), "g");
            check_hip(hipMalloc(&d_y16, h_y16.size() * 2), "y16");
            check_hip(hipMemcpy(d_q8, h_q8.data(), h_q8.size(), hipMemcpyHostToDevice), "up q8");
            check_hip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice), "up x");
            check_hip(hipMemcpy(d_g, gate.data(), gate.size() * 4, hipMemcpyHostToDevice), "up g");
            q8_batched_wmma_64x64_4w<true, true>
                <<<dim3(unsigned(N / 64), unsigned((M + 63) / 64), unsigned(heads)), 128, 0, st>>>(
                    d_q8, N, K, d_x, heads * K, K, d_g, heads * N, nullptr, d_y16, ldy, M);
            check_hip(hipMemcpyAsync(h_y16.data(), d_y16, h_y16.size() * 2, hipMemcpyDeviceToHost, st), "dl y16");
            check_hip(hipStreamSynchronize(st), "sync q8");
            for (void* p : {static_cast<void*>(d_q8), static_cast<void*>(d_x), static_cast<void*>(d_g), static_cast<void*>(d_y16)})
                (void)hipFree(p);
            for (int m = 0; m < M; ++m)
                for (int i = 0; i < heads * N; ++i)
                    got[size_t(m) * heads * N + i] = kernels::f32_from_f16(h_y16[size_t(m) * ldy + i]);
            q8_err = rel_l2(got.data(), ref.data(), got.size());
            if (!(q8_err < 2e-3)) throw std::runtime_error("batched Q8_0 WMMA error too high: " + std::to_string(q8_err));
        }

        // 3. Causal 16-head x 32-key WMMA Flash-MLA (32 heads = 2 CTAs/tok, M = 40, pos0 = 20, with sinks)
        double mla_err = 0.0;
        {
            const int M = 40, pos0 = 20, heads = 32, total_kv = pos0 + M;
            std::vector<uint16_t> h_kv(size_t(total_kv) * (Kr + R));
            std::vector<float> h_q(size_t(M) * heads * (NoR + R)), h_qa(size_t(M) * heads * Kr), h_sinks(heads);
            for (auto& v : h_kv) v = kernels::f16_from_f32(rf());
            for (auto& v : h_q) v = rf();
            for (auto& v : h_qa) v = rf();
            for (int h = 0; h < heads; ++h) h_sinks[size_t(h)] = -1.5f + 0.1f * float(h % 7);

            std::vector<float> ref(size_t(M) * heads * Kr, 0.0f), got(size_t(M) * heads * Kr, 0.0f);
            for (int qi = 0; qi < M; ++qi) {
                const int n_keys = pos0 + qi + 1;
                for (int h = 0; h < heads; ++h) {
                    std::vector<float> scores(static_cast<size_t>(n_keys));
                    float mx = h_sinks[size_t(h)];
                    for (int c = 0; c < n_keys; ++c) {
                        float dot = 0.0f;
                        for (int d = 0; d < Kr; ++d)
                            dot += h_qa[(size_t(qi) * heads + h) * Kr + d] *
                                   kernels::f32_from_f16(h_kv[size_t(c) * (Kr + R) + d]);
                        for (int r = 0; r < R; ++r)
                            dot += h_q[(size_t(qi) * heads + h) * (NoR + R) + NoR + r] *
                                   kernels::f32_from_f16(h_kv[size_t(c) * (Kr + R) + Kr + r]);
                        scores[size_t(c)] = dot * (1.0f / 16.0f);
                        mx = std::max(mx, scores[size_t(c)]);
                    }
                    float denom = std::exp(h_sinks[size_t(h)] - mx);
                    for (int c = 0; c < n_keys; ++c) {
                        scores[size_t(c)] = std::exp(scores[size_t(c)] - mx);
                        denom += scores[size_t(c)];
                    }
                    for (int d = 0; d < Kr; ++d) {
                        float acc = 0.0f;
                        for (int c = 0; c < n_keys; ++c)
                            acc += scores[size_t(c)] * kernels::f32_from_f16(h_kv[size_t(c) * (Kr + R) + d]);
                        ref[(size_t(qi) * heads + h) * Kr + d] = acc / denom;
                    }
                }
            }

            uint16_t* d_kv = nullptr;
            float *d_q = nullptr, *d_qa = nullptr, *d_sinks = nullptr;
            check_hip(hipMalloc(&d_kv, h_kv.size() * 2), "kv");
            check_hip(hipMalloc(&d_q, h_q.size() * 4), "q");
            check_hip(hipMalloc(&d_qa, h_qa.size() * 4), "qa");
            check_hip(hipMalloc(&d_sinks, h_sinks.size() * 4), "sinks");
            check_hip(hipMemcpy(d_kv, h_kv.data(), h_kv.size() * 2, hipMemcpyHostToDevice), "up kv");
            check_hip(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice), "up q");
            check_hip(hipMemcpy(d_qa, h_qa.data(), h_qa.size() * 4, hipMemcpyHostToDevice), "up qa");
            check_hip(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4, hipMemcpyHostToDevice), "up sinks");

            // Test in-place d_qa -> d_qa overwrite!
            hy4_mla_wmma_kernel<false><<<dim3(unsigned(M), unsigned(heads / 16)), 256, 0, st>>>(
                d_q, heads * (NoR + R), d_qa, heads * Kr, d_kv, nullptr, d_sinks, pos0, 511, heads, d_qa, heads * Kr);
            check_hip(hipMemcpyAsync(got.data(), d_qa, got.size() * 4, hipMemcpyDeviceToHost, st), "dl mla");
            check_hip(hipStreamSynchronize(st), "sync mla");
            for (void* p : {static_cast<void*>(d_kv), static_cast<void*>(d_q), static_cast<void*>(d_qa), static_cast<void*>(d_sinks)})
                (void)hipFree(p);
            mla_err = rel_l2(got.data(), ref.data(), got.size());
            if (!(mla_err < 2e-3)) throw std::runtime_error("WMMA Flash-MLA error too high: " + std::to_string(mla_err));
        }

        // 4. Clamped K3 mul1 routed_wmma (20+22 rt=1 batch, 28+30 rt=2 batch) + rdna_k3_grouped (11 rows) in Native AND Band-8!
        double moe_native_err = 0.0, moe_band8_err = 0.0, moe_frac_err = 0.0;
        for (const int frac : {0, 1}) {
            constexpr int n_exp = 7;
            const int exp_rows[n_exp] = {56, 20, 22, 28, 30, 11, 3}; // rt=4, rt=1, rt=2, mr=16 & mr=4 small buckets!
            const int total_routes = 56 + 20 + 22 + 28 + 30 + 11 + 3;
            const int M = 64;
            const float clamp = 7.0f;
            const auto rec_lay = k3_record_layout(frac);

            struct HostExp {
                std::vector<uint16_t> g_tr, g_su, g_sv, u_tr, u_su, u_sv, d_tr, d_su, d_sv;
            };
            std::array<HostExp, n_exp> hexp;
            auto init_mat = [&](std::vector<uint16_t>& tr, std::vector<uint16_t>& su, std::vector<uint16_t>& sv) {
                tr.resize(size_t(F / 16) * (F / 16) * (48 + 8 * frac));
                su.resize(F);
                sv.resize(F);
                for (auto& w : tr) w = uint16_t(rng());
                for (auto& v : su) v = kernels::f16_from_f32(0.5f + 0.5f * std::fabs(rf()));
                for (auto& v : sv) v = kernels::f16_from_f32(0.5f + 0.5f * std::fabs(rf()));
            };
            for (int e = 0; e < n_exp; ++e) {
                init_mat(hexp[size_t(e)].g_tr, hexp[size_t(e)].g_su, hexp[size_t(e)].g_sv);
                init_mat(hexp[size_t(e)].u_tr, hexp[size_t(e)].u_su, hexp[size_t(e)].u_sv);
                init_mat(hexp[size_t(e)].d_tr, hexp[size_t(e)].d_su, hexp[size_t(e)].d_sv);
            }

            std::vector<uint16_t> x16(size_t(M) * F);
            for (auto& v : x16) v = kernels::f16_from_f32(rf());

            std::vector<int32_t> csr_tok(total_routes), csr_dst(total_routes);
            for (int r = 0; r < total_routes; ++r) {
                csr_tok[size_t(r)] = (r * 7) % M;
                csr_dst[size_t(r)] = r;
            }

            // Scalar reference via exl3_reconstruct_weight
            std::vector<float> ref(size_t(total_routes) * F, 0.0f);
            int r_base = 0;
            for (int e = 0; e < n_exp; ++e) {
                std::vector<uint16_t> wg(size_t(F) * F), wu(size_t(F) * F), wd(size_t(F) * F);
                const auto& w = hexp[size_t(e)];
                const auto recon = [&](const auto& tr, const auto& su, const auto& sv, auto& dst) {
                    kernels::cpu::exl3_reconstruct_weight(tr.data(), 96, 96, 3, kernels::cpu::Exl3Codebook::Mul1,
                                                         su.data(), sv.data(), dst.data(), frac);
                };
                recon(w.g_tr, w.g_su, w.g_sv, wg);
                recon(w.u_tr, w.u_su, w.u_sv, wu);
                recon(w.d_tr, w.d_su, w.d_sv, wd);
                for (int r = 0; r < exp_rows[e]; ++r) {
                    const int tok = csr_tok[size_t(r_base + r)];
                    std::vector<float> mid(F);
                    for (int n = 0; n < F; ++n) {
                        float g_acc = 0.0f, u_acc = 0.0f;
                        for (int k = 0; k < F; ++k) {
                            const float xv = kernels::f32_from_f16(x16[size_t(tok) * F + k]);
                            g_acc += xv * kernels::f32_from_f16(wg[size_t(k) * F + n]);
                            u_acc += xv * kernels::f32_from_f16(wu[size_t(k) * F + n]);
                        }
                        const float gv = std::min(clamp, g_acc);
                        const float uv = std::clamp(u_acc, -clamp, clamp);
                        mid[size_t(n)] = (gv / (1.0f + std::exp(-gv))) * uv;
                    }
                    for (int n = 0; n < F; ++n) {
                        float d_acc = 0.0f;
                        for (int k = 0; k < F; ++k)
                            d_acc += mid[size_t(k)] * kernels::f32_from_f16(wd[size_t(k) * F + n]);
                        ref[size_t(r_base + r) * F + n] = d_acc;
                    }
                }
                r_base += exp_rows[e];
            }

            std::vector<float> got_native(size_t(total_routes) * F, 0.0f), got_band8(size_t(total_routes) * F, 0.0f);
            for (int mode = 0; mode < 2 - frac; ++mode) {
                const bool b8 = (mode == 1);
                std::vector<uint8_t> recs(size_t(n_exp) * rec_lay.bytes);
                for (int e = 0; e < n_exp; ++e) {
                    std::vector<uint16_t> gt = hexp[size_t(e)].g_tr, ut = hexp[size_t(e)].u_tr, dt = hexp[size_t(e)].d_tr;
                    if (b8) {
                        strata::exl3_band8_permute(hexp[size_t(e)].g_tr.data(), gt.data(), 96, 96, 48);
                        strata::exl3_band8_permute(hexp[size_t(e)].u_tr.data(), ut.data(), 96, 96, 48);
                        strata::exl3_band8_permute(hexp[size_t(e)].d_tr.data(), dt.data(), 96, 96, 48);
                    }
                    const auto& w = hexp[size_t(e)];
                    const hy4::TrellisLinear lg{gt.data(), w.g_su.data(), w.g_sv.data(), 96, 96, 3, 2, F, frac};
                    const hy4::TrellisLinear lu{ut.data(), w.u_su.data(), w.u_sv.data(), 96, 96, 3, 2, F, frac};
                    const hy4::TrellisLinear ld{dt.data(), w.d_su.data(), w.d_sv.data(), 96, 96, 3, 2, F, frac};
                    hy4x::gather_expert_record(recs.data() + size_t(e) * rec_lay.bytes, lg, lu, ld);
                }

                uint8_t* d_recs = nullptr;
                uint16_t* d_x16 = nullptr;
                float* d_out = nullptr;
                PfGroup *h_grp = nullptr, *d_grp = nullptr;
                int32_t *h_tok = nullptr, *d_tok = nullptr, *h_dst = nullptr, *d_dst = nullptr;
                int16_t *h_rgrp = nullptr, *d_rgrp = nullptr;
                MoePassScratch sc{};

                check_hip(hipMalloc(&d_recs, recs.size()), "recs");
                check_hip(hipMalloc(&d_x16, x16.size() * 2), "x16");
                check_hip(hipMalloc(&d_out, size_t(total_routes) * F * 4), "out");
                check_hip(hipMalloc(&d_grp, n_exp * sizeof(PfGroup)), "d_grp");
                check_hip(hipMalloc(&d_tok, total_routes * 4), "d_tok");
                check_hip(hipMalloc(&d_dst, total_routes * 4), "d_dst");
                check_hip(hipMalloc(&d_rgrp, kSmallRoutesCap * 2), "d_rgrp");
                check_hip(hipMalloc(&sc.wmma_x, size_t(kWmmaBatchCap) * F * 2), "wx");
                check_hip(hipMalloc(&sc.wmma_g, size_t(kWmmaBatchCap) * F * 2), "wg");
                check_hip(hipMalloc(&sc.wmma_u, size_t(kWmmaBatchCap) * F * 2), "wu");
                check_hip(hipMalloc(&sc.wmma_h, size_t(kWmmaBatchCap) * F * 2), "wh");
                check_hip(hipMalloc(&sc.z_small, 2 * size_t(kSmallRoutesCap) * kK3Parts * F * 4), "zs");
                check_hip(hipMalloc(&sc.z_down, size_t(kSmallRoutesCap) * kK3Parts * F * 4), "zd");
                check_hip(hipMalloc(&sc.mid_pairs, size_t(kSmallRoutesCap) * (F / 2) * 4), "mp");
                check_hip(hipMalloc(&sc.mid_scale, size_t(kSmallRoutesCap) * 4), "ms");
                sc.group_y = sc.z_small;

                check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_grp), n_exp * sizeof(PfGroup), hipHostMallocPortable), "hg");
                check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_tok), total_routes * 4, hipHostMallocPortable), "ht");
                check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_dst), total_routes * 4, hipHostMallocPortable), "hd");
                check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_rgrp), kSmallRoutesCap * 2, hipHostMallocPortable), "hr");

                check_hip(hipMemcpy(d_recs, recs.data(), recs.size(), hipMemcpyHostToDevice), "up recs");
                check_hip(hipMemcpy(d_x16, x16.data(), x16.size() * 2, hipMemcpyHostToDevice), "up x16");

                std::array<ActiveExpertGroup, n_exp> groups_in{};
                int cur = 0;
                for (int e = 0; e < n_exp; ++e) {
                    const auto* b16 = reinterpret_cast<const uint16_t*>(d_recs + size_t(e) * rec_lay.bytes);
                    hy4x::DeviceExpert de{};
                    hy4x::DeviceLinear* dl[3] = {&de.gate, &de.up, &de.down};
                    for (int p = 0; p < 3; ++p)
                        *dl[p] = {b16 + rec_lay.trellis[size_t(p)] / 2, b16 + rec_lay.suh[size_t(p)] / 2,
                                  b16 + rec_lay.svh[size_t(p)] / 2, 96, 96, 3, 2, frac};
                    groups_in[size_t(e)] = {e, cur, exp_rows[e], de};
                    cur += exp_rows[e];
                }

                int g_cur = 0, r_cur = 0, rg_cur = 0;
                enqueue_expert_groups<false>(
                    groups_in.data(), n_exp, csr_tok.data(), csr_dst.data(),
                    b8, clamp, d_x16, h_grp, h_tok, h_dst, h_rgrp,
                    d_grp, d_tok, d_dst, d_rgrp, g_cur, r_cur, rg_cur,
                    sc, d_out, nullptr, nullptr, st);
                std::vector<float>& dst_vec = b8 ? got_band8 : got_native;
                check_hip(hipMemcpyAsync(dst_vec.data(), d_out, dst_vec.size() * 4, hipMemcpyDeviceToHost, st), "dl moe");
                check_hip(hipStreamSynchronize(st), "sync moe");

                for (void* p : {static_cast<void*>(d_recs), static_cast<void*>(d_x16), static_cast<void*>(d_out),
                                static_cast<void*>(d_grp), static_cast<void*>(d_tok), static_cast<void*>(d_dst),
                                static_cast<void*>(d_rgrp), static_cast<void*>(sc.wmma_x), static_cast<void*>(sc.wmma_g),
                                static_cast<void*>(sc.wmma_u), static_cast<void*>(sc.wmma_h), static_cast<void*>(sc.z_small),
                                static_cast<void*>(sc.z_down), static_cast<void*>(sc.mid_pairs), static_cast<void*>(sc.mid_scale)})
                    (void)hipFree(p);
                for (void* p : {static_cast<void*>(h_grp), static_cast<void*>(h_tok), static_cast<void*>(h_dst), static_cast<void*>(h_rgrp)})
                    (void)hipHostFree(p);
            }
            if (frac) {
                moe_frac_err = rel_l2(got_native.data(), ref.data(), ref.size());
                if (!(moe_frac_err < 2e-3)) throw std::runtime_error("K3.5 routed MoE error too high");
                continue;
            }
            moe_native_err = rel_l2(got_native.data(), ref.data(), ref.size());
            moe_band8_err = rel_l2(got_band8.data(), ref.data(), ref.size());
            if (!(moe_native_err < 2e-3 && moe_band8_err < 2e-3))
                throw std::runtime_error("routed_wmma MoE error too high");
            if (std::memcmp(got_native.data(), got_band8.data(), got_native.size() * 4) != 0)
                throw std::runtime_error("routed_wmma Band-8 vs Native is not bitwise identical!");
        }

        // 5. WMMA sparse indexer group scorer (M = 40 queries at pos0 = 2048 -> 512..521 groups)
        double scorer_err = 0.0;
        {
            const int M = 40, pos0 = 2048, n_groups = (pos0 + M) >> 2;
            const size_t sc_stride = 1024;
            std::vector<float> h_pl(size_t(n_groups) * I), h_qi(size_t(M) * IH * I), h_wi(size_t(M) * IH);
            for (auto& v : h_pl) v = rf();
            for (auto& v : h_qi) v = rf() * 3.0f;
            for (auto& v : h_wi) v = rf() * 0.25f;

            std::vector<float> ref_sc, got_sc;
            std::vector<float> h_scores(size_t(M) * sc_stride, 0.0f);
            float *d_pl = nullptr, *d_qi = nullptr, *d_wi = nullptr, *d_sc = nullptr;
            check_hip(hipMalloc(&d_pl, h_pl.size() * 4), "pl");
            check_hip(hipMalloc(&d_qi, h_qi.size() * 4), "qi");
            check_hip(hipMalloc(&d_wi, h_wi.size() * 4), "wi");
            check_hip(hipMalloc(&d_sc, h_scores.size() * 4), "sc");
            check_hip(hipMemcpy(d_pl, h_pl.data(), h_pl.size() * 4, hipMemcpyHostToDevice), "up pl");
            check_hip(hipMemcpy(d_qi, h_qi.data(), h_qi.size() * 4, hipMemcpyHostToDevice), "up qi");
            check_hip(hipMemcpy(d_wi, h_wi.data(), h_wi.size() * 4, hipMemcpyHostToDevice), "up wi");

            hy4_indexer_scores_wmma_kernel<<<dim3(unsigned((n_groups + 255) / 256), unsigned((M + 15) / 16), 1), 256, 0, st>>>(
                d_pl, d_qi, d_wi, pos0, 0, M, sc_stride, d_sc);
            check_hip(hipMemcpyAsync(h_scores.data(), d_sc, h_scores.size() * 4, hipMemcpyDeviceToHost, st), "dl sc");
            check_hip(hipStreamSynchronize(st), "sync sc");
            for (void* p : {static_cast<void*>(d_pl), static_cast<void*>(d_qi), static_cast<void*>(d_wi), static_cast<void*>(d_sc)})
                (void)hipFree(p);

            for (int q = 0; q < M; ++q) {
                const int g_lim = (pos0 + q) >> 2;
                for (int grp = 0; grp < g_lim; ++grp) {
                    float s = 0.0f;
                    for (int h = 0; h < IH; ++h) {
                        float d = 0.0f;
                        for (int k = 0; k < I; ++k)
                            d += h_pl[size_t(grp) * I + k] * h_qi[(size_t(q) * IH + h) * I + k];
                        s += std::max(0.0f, d) * h_wi[size_t(q) * IH + h];
                    }
                    ref_sc.push_back(s);
                    got_sc.push_back(h_scores[size_t(q) * sc_stride + grp]);
                }
            }
            scorer_err = rel_l2(got_sc.data(), ref_sc.data(), got_sc.size());
            if (!(scorer_err < 1e-3)) throw std::runtime_error("WMMA indexer scorer error too high: " + std::to_string(scorer_err));
        }

        std::cout << "Hy4 Prefill HIP self-test passed (dense recon+BK64 rel L2 " << max_dense_err
                  << ", Q8_0 WMMA " << q8_err << ", causal 16x32 WMMA MLA " << mla_err
                  << ", WMMA indexer scorer " << scorer_err
                  << ", clamped K3 MoE Native/Band8 " << moe_native_err << " bitwise equal, K3.5 MoE " << moe_frac_err
                  << ", workspace "
                  << (PrefillEngine::workspace_bytes(kMaxChunk) >> 20) << " MiB)\n";
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Hy4 Prefill HIP self-test failed: " << e.what() << '\n';
        return false;
    }
}

} // namespace strata::hy4p
