// src/program/hy4_prefill_attn.cuh - KV norm+RoPE, parallel sparse indexer pooling,
// WMMA group scorer + radix top-511 selection, and 16-head x 32-key causal WMMA Flash-MLA.
#pragma once

#include "hy4_prefill_dense.cuh"
#include "hy4_kv_q8.cuh"

#include <climits>

namespace strata::hy4p::detail {

// =====================================================================================================
//  KV RMSNorm + RoPE + FP16 cache writeout (SWA ring 2560 or Sparse block) + Query RoPE
// =====================================================================================================

template<bool Q8>
__global__ void __launch_bounds__(256) pf_kv_norm_rope_kernel(
        float* __restrict__ kv, int kv_stride, const float* __restrict__ kv_n, float eps,
        const float* __restrict__ rope_base, int rope_row_stride,
        uint16_t* __restrict__ swa, uint16_t* __restrict__ sparse, size_t sparse_cap,
        int swa_index, int sparse_index, int pos0,
        float* __restrict__ q, int heads, int q_stride) {
    __shared__ float red[8];
    const int row_idx = int(blockIdx.x);
    float* row = kv + size_t(row_idx) * kv_stride;
    const int i0 = int(threadIdx.x), i1 = i0 + 256;
    const int p = pos0 + row_idx;
    const float* cs = rope_base + size_t(row_idx) * rope_row_stride;

    float ss = fmaf(row[i0], row[i0], row[i1] * row[i1]);
    ss = warp_sum(ss);
    if ((i0 & 31) == 0) red[i0 >> 5] = ss;
    __syncthreads();
    const float d = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(Kr) + eps);
    row[i0] = row[i0] * d * kv_n[i0];
    row[i1] = row[i1] * d * kv_n[i1];
    __syncthreads();

    if (i0 < R / 2) {
        const float a = row[Kr + 2 * i0], b = row[Kr + 2 * i0 + 1];
        row[Kr + 2 * i0] = a * cs[2 * i0] - b * cs[2 * i0 + 1];
        row[Kr + 2 * i0 + 1] = b * cs[2 * i0] + a * cs[2 * i0 + 1];
    }
    __syncthreads();

    constexpr int words = Q8 ? hy4g::kv8::Words : hy4g::kv8::Fp16Words;
    uint16_t* cache = sparse_index >= 0
                          ? sparse + (size_t(sparse_index) * sparse_cap + size_t(p)) * words
                          : swa + (size_t(swa_index) * hy4g::kSwaRing + size_t(p % hy4g::kSwaRing)) * words;
    if constexpr (Q8) hy4g::kv8::store(cache, row, i0);
    else for (int i = i0; i < Kr + R; i += 256) cache[i] = f16b(row[i]);

    for (int idx = i0; idx < heads * (R / 2); idx += 256) {
        const int h = idx >> 5, j = idx & 31;
        float* qh = q + size_t(row_idx) * q_stride + size_t(h) * (NoR + R) + NoR + 2 * j;
        const float a = qh[0], b = qh[1];
        qh[0] = a * cs[2 * j] - b * cs[2 * j + 1];
        qh[1] = b * cs[2 * j] + a * cs[2 * j + 1];
    }
}

// =====================================================================================================
//  Parallel Sparse Indexer: proj_vg<<<m + 1, 128>>> + pool_groups<<<n_groups, 128>>> + tail_save<<<1, 128>>>
// =====================================================================================================

__global__ void __launch_bounds__(128) pf_indexer_proj_vg_kernel(
        const float* __restrict__ ik_raw, const float* __restrict__ ikn, float eps,
        const float* __restrict__ iv, const float* __restrict__ ig,
        const float* __restrict__ engine_index_vg, float* __restrict__ vg_chunk,
        int pos0, int m) {
    __shared__ float xn[I], red[4];
    const int t = int(threadIdx.x);
    const int base_pos = pos0 & ~3;
    const int prefix = pos0 - base_pos; // 0..3 prior tokens in partial group

    if (blockIdx.x == 0) {
        for (int c = 0; c < prefix; ++c) {
            const int p = base_pos + c;
            vg_chunk[c * (2 * I) + t] = engine_index_vg[(p & 15) * (2 * I) + t];
            vg_chunk[c * (2 * I) + I + t] = engine_index_vg[(p & 15) * (2 * I) + I + t];
        }
        return;
    }

    const int row = int(blockIdx.x) - 1;
    if (row >= m) return;
    const float* x = ik_raw + size_t(row) * I;
    float ss = x[t] * x[t];
    ss = warp_sum(ss);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    const float d = rsqrtf((red[0] + red[1] + red[2] + red[3]) / float(I) + eps);
    xn[t] = x[t] * d * ikn[t];
    __syncthreads();

    float sv = 0.0f, sg = 0.0f;
#pragma unroll 8
    for (int k = 0; k < I; ++k) {
        sv = fmaf(iv[t * I + k], xn[k], sv);
        sg = fmaf(ig[t * I + k], xn[k], sg);
    }
    float* dst = vg_chunk + size_t(prefix + row) * (2 * I);
    dst[t] = sv;
    dst[I + t] = sg;
}

__global__ void __launch_bounds__(128) pf_indexer_pool_groups_kernel(
        const float* __restrict__ vg_chunk, const float* __restrict__ iape,
        const float* __restrict__ ipn, float eps, const float* __restrict__ rope_pooled,
        float* __restrict__ pooled, int pos0, int first_grp, int n_groups) {
    __shared__ float pv[I], red[4];
    const int grp_rel = int(blockIdx.x);
    if (grp_rel >= n_groups) return;
    const int t = int(threadIdx.x);
    const int grp = first_grp + grp_rel;
    const int base_pos = pos0 & ~3;
    const int slot0 = grp * Group - base_pos;
    const int row_end = (grp * Group + (Group - 1)) - pos0;

    float v[Group];
    float hi = -INFINITY;
#pragma unroll
    for (int c = 0; c < Group; ++c) {
        v[c] = vg_chunk[size_t(slot0 + c) * (2 * I) + I + t] + iape[c * I + t];
        hi = fmaxf(hi, v[c]);
    }
    float sum = 0.0f, val = 0.0f;
#pragma unroll
    for (int c = 0; c < Group; ++c) {
        const float a = expf(v[c] - hi);
        sum += a;
        val = fmaf(a, vg_chunk[size_t(slot0 + c) * (2 * I) + t], val);
    }
    pv[t] = val / sum;
    __syncthreads();

    float ss = pv[t] * pv[t];
    ss = warp_sum(ss);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    const float dp = rsqrtf((red[0] + red[1] + red[2] + red[3]) / float(I) + eps);
    float* pr = pooled + size_t(grp) * I;
    pr[t] = pv[t] * dp * ipn[t];
    __syncthreads();

    if (t < R / 2) {
        const float cs = rope_pooled[size_t(row_end) * R + 2 * t];
        const float sn = rope_pooled[size_t(row_end) * R + 2 * t + 1];
        const float a = pr[I - R + 2 * t], b = pr[I - R + 2 * t + 1];
        pr[I - R + 2 * t] = a * cs - b * sn;
        pr[I - R + 2 * t + 1] = b * cs + a * sn;
    }
}

__global__ void __launch_bounds__(128) pf_indexer_tail_save_kernel(
        const float* __restrict__ vg_chunk, float* __restrict__ engine_index_vg, int pos0, int m) {
    const int t = int(threadIdx.x);
    const int prefix = pos0 & 3;
    const int start_row = m > 16 ? (m - 16) : 0;
    for (int row = start_row; row < m; ++row) {
        const int p = pos0 + row;
        const float* src = vg_chunk + size_t(prefix + row) * (2 * I);
        float* dst = engine_index_vg + (p & 15) * (2 * I);
        dst[t] = src[t];
        dst[I + t] = src[I + t];
    }
}

inline void launch_parallel_indexer_post(
        const float* ik_raw, const hy4g::LayerIn& L, float eps,
        float* engine_index_vg, float* vg_chunk, float* pooled,
        const float* rope_pooled, int pos0, int m, hipStream_t st) {
    pf_indexer_proj_vg_kernel<<<unsigned(m + 1), 128, 0, st>>>(
        ik_raw, L.ikn, eps, L.iv, L.ig, engine_index_vg, vg_chunk, pos0, m);
    const int first_grp = pos0 >> 2;
    const int last_grp = (pos0 + m >= Group) ? ((pos0 + m - Group) >> 2) : -1;
    const int n_groups = last_grp >= first_grp ? (last_grp - first_grp + 1) : 0;
    if (n_groups > 0) {
        pf_indexer_pool_groups_kernel<<<unsigned(n_groups), 128, 0, st>>>(
            vg_chunk, L.iape, L.ipn, eps, rope_pooled, pooled, pos0, first_grp, n_groups);
    }
    pf_indexer_tail_save_kernel<<<1, 128, 0, st>>>(vg_chunk, engine_index_vg, pos0, m);
}

// =====================================================================================================
//  WMMA Group Scorer (pos >= 2048) + Radix Top-511 Selection
//  16 queries x 256 pooled groups per CTA (256 threads = 8 waves, 2 passes of 8 indexer heads)
// =====================================================================================================

__global__ void __launch_bounds__(256) pf_q_idx_rope_kernel(
        float* __restrict__ q_idx, const float* __restrict__ rope_sparse,
        int rope_row_stride, int pos0, int max_groups, int m) {
    const int row = int(blockIdx.x);
    if (row >= m) return;
    const int p = pos0 + row;
    if ((p >> 2) <= max_groups) return;
    const float* cs = rope_sparse + size_t(row) * rope_row_stride;
    for (int idx = int(threadIdx.x); idx < IH * (R / 2); idx += 256) {
        const int h = idx >> 5, j = idx & 31;
        float* qh = q_idx + size_t(row) * (IH * I) + size_t(h) * I + (I - R) + 2 * j;
        const float a = qh[0], b = qh[1];
        qh[0] = a * cs[2 * j] - b * cs[2 * j + 1];
        qh[1] = b * cs[2 * j] + a * cs[2 * j + 1];
    }
}

__global__ void __launch_bounds__(256) hy4_indexer_scores_wmma_kernel(
        const float* __restrict__ pooled, const float* __restrict__ q_idx,
        const float* __restrict__ w_idx, int pos0, int batch_q0, int batch_end,
        size_t scores_stride, float* __restrict__ scores_batch) {
    constexpr int WQT = 16;
    constexpr int QLD = I + 8; // 136 halves = 272 bytes (16-byte aligned, bank-conflict-free)
    __shared__ __align__(16) uint16_t sq[8][WQT][QLD];
    __shared__ float s_wq[WQT][IH];
    __shared__ float s_qup[WQT][IH];
    __shared__ int s_g[WQT];

    const int q0 = batch_q0 + int(blockIdx.y) * WQT;
    if (q0 >= batch_end) return;
    const int last_q = min(q0 + WQT, batch_end) - 1;
    const int b_cta = int(blockIdx.x) * 256;
    const int max_g_cta = (pos0 + last_q) >> 2;
    if (b_cta >= max_g_cta) return;

    const int tid = int(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;

    if (tid < WQT) {
        s_g[tid] = (q0 + tid < batch_end) ? ((pos0 + q0 + tid) >> 2) : 0;
    }

    // 256 (qr, h) pairs: compute power-of-2 exponent scale per (qr, h) across 8 waves x 32 steps
    for (int pair_base = 0; pair_base < WQT * IH; pair_base += 8) {
        const int pair_idx = pair_base + wave;
        const int qr = pair_idx >> 4, h = pair_idx & 15;
        float qm = 0.0f;
        if (q0 + qr < batch_end) {
            const float4 v = reinterpret_cast<const float4*>(
                q_idx + (size_t(q0 + qr) * IH + h) * I)[lane];
            qm = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        }
        qm = warp_max(qm);
        if (lane == 0) {
            int qe = 0;
            if (qm > 0.0f) frexpf(qm, &qe);
            const float qup = ldexpf(1.0f, 12 - qe);
            const float qdown = ldexpf(1.0f, qe - 12);
            s_qup[qr][h] = qup;
            s_wq[qr][h] = (q0 + qr < batch_end) ? (w_idx[size_t(q0 + qr) * IH + h] * qdown) : 0.0f;
        }
    }
    __syncthreads();

    float score[2][8];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int e = 0; e < 8; ++e) score[nt][e] = 0.0f;

    // Two 8-head passes (heads 0..7, then 8..15) keep sq at 34 KiB LDS and VGPRs low.
    for (int h_blk = 0; h_blk < IH; h_blk += 8) {
        // Cooperatively stage 8 heads x 16 queries x 128 floats -> sq[8][16][136]
        for (int idx = tid; idx < 8 * WQT * (I / 4); idx += 256) {
            const int c4 = (idx & 31) << 2;
            const int rem = idx >> 5;
            const int qr = rem & 15;
            const int hl = rem >> 4;
            const int h = h_blk + hl;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float qup = 0.0f;
            if (q0 + qr < batch_end) {
                v = *reinterpret_cast<const float4*>(q_idx + (size_t(q0 + qr) * IH + h) * I + c4);
                qup = s_qup[qr][h];
            }
            const uint2 pk = make_uint2(
                uint32_t(f16b(v.x * qup)) | (uint32_t(f16b(v.y * qup)) << 16),
                uint32_t(f16b(v.z * qup)) | (uint32_t(f16b(v.w * qup)) << 16));
            *reinterpret_cast<uint2*>(&sq[hl][qr][c4]) = pk;
        }
        __syncthreads();

        for (int nt = 0; nt < 2; ++nt) {
            const int grp0 = b_cta + wave * 32 + nt * 16;
            if (grp0 >= max_g_cta) break;
            const int grp = grp0 + l16;
            const bool gv = grp < max_g_cta;

            // Load pooled[grp, 0..127] once into 8 B-fragments with power-of-2 exponent scaling
            float kx[I];
            float km = 0.0f;
            if (gv) {
                const float4* kp4 = reinterpret_cast<const float4*>(pooled + size_t(grp) * I);
#pragma unroll
                for (int j = 0; j < I / 4; ++j) {
                    const float4 kv = kp4[j];
                    kx[4 * j + 0] = kv.x;
                    kx[4 * j + 1] = kv.y;
                    kx[4 * j + 2] = kv.z;
                    kx[4 * j + 3] = kv.w;
                    km = fmaxf(km, fmaxf(fabsf(kv.x), fabsf(kv.y)));
                    km = fmaxf(km, fmaxf(fabsf(kv.z), fabsf(kv.w)));
                }
            } else {
#pragma unroll
                for (int i = 0; i < I; ++i) kx[i] = 0.0f;
            }
            int ke = 0;
            if (km > 0.0f) frexpf(km, &ke);
            const float kup = ldexpf(1.0f, 12 - ke);
            const float kdown = (km > 0.0f) ? ldexpf(1.0f, ke - 12) : 0.0f;

            h16_vec b_frag[8];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint16_t tmp16[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) tmp16[i] = f16b(kx[kk * 16 + i] * kup);
                b_frag[kk] = __builtin_bit_cast(h16_vec, tmp16);
            }

            for (int hl = 0; hl < 8; ++hl) {
                f8_vec acc{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const h16_vec a_frag = load_frag_f16(&sq[hl][l16][kk * 16]);
                    acc = wmma_f16(a_frag, b_frag[kk], acc);
                }
                const int h = h_blk + hl;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int qr = wmma_row(e, hi);
                    const float d_pos = fmaxf(0.0f, acc[e]) * kdown;
                    score[nt][e] = fmaf(d_pos, s_wq[qr][h], score[nt][e]);
                }
            }
        }
        __syncthreads();
    }

    // Write completed group scores for this CTA's 16 queries x 256 groups
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int grp = b_cta + wave * 32 + nt * 16 + l16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int qr = wmma_row(e, hi);
            if (q0 + qr < batch_end && grp < s_g[qr]) {
                scores_batch[size_t(q0 + qr - batch_q0) * scores_stride + grp] = score[nt][e];
            }
        }
    }
}

__device__ __forceinline__ uint32_t pf_score_key(float s) {
    const uint32_t bits = __float_as_uint(s);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Radix top-511 selection + ordered compaction + bitonic sort + group expansion from precomputed scores.
__global__ void __launch_bounds__(1024) pf_sparse_select_from_scores_kernel(
        const float* __restrict__ scores_batch, size_t scores_stride,
        int pos0, int batch_q0, int max_groups, int32_t* __restrict__ sel_ids) {
    __shared__ int hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ int sh_need, sh_count;
    __shared__ int flag[1024];
    __shared__ int selg[1024];

    const int tid = int(threadIdx.x);
    const int rel_q = int(blockIdx.x);
    const int row = batch_q0 + rel_q;
    const int p = pos0 + row;
    const int g = p >> 2;
    int32_t* sel_row = sel_ids + size_t(row) * hy4g::kMaxSelected;

    if (g <= max_groups) {
        for (int i = tid; i <= p; i += 1024)
            if (i < hy4g::kMaxSelected) sel_row[i] = i;
        return;
    }

    const float* sc = scores_batch + size_t(rel_q) * scores_stride;
    uint32_t prefix = 0u;
    int need = max_groups;
    if (tid == 0) {
        sh_prefix = 0u;
        sh_need = max_groups;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += 1024) hist[b] = 0;
        __syncthreads();
        for (int i = tid; i < g; i += 1024) {
            const uint32_t k = pf_score_key(sc[i]);
            const uint32_t above = shift == 24 ? 0u : (k >> (shift + 8));
            if (above == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int above = 0, chosen = 0, new_need = need;
            for (int b = 255; b >= 0; --b) {
                if (above + hist[b] >= need) {
                    chosen = b;
                    new_need = need - above;
                    break;
                }
                above += hist[b];
            }
            sh_prefix = (prefix << 8) | uint32_t(chosen);
            sh_need = new_need;
        }
        __syncthreads();
        prefix = sh_prefix;
        need = sh_need;
    }

    if (tid == 0) sh_count = 0;
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        for (int base = 0; base < g; base += 1024) {
            if (pass == 1 && sh_count >= max_groups) break;
            const int i = base + tid;
            const uint32_t k = i < g ? pf_score_key(sc[i]) : 0u;
            const int f = i < g ? (pass == 0 ? (k > prefix) : (k == prefix)) : 0;
            flag[tid] = f;
            __syncthreads();
#pragma unroll
            for (int d = 1; d < 1024; d <<= 1) {
                const int v = tid >= d ? flag[tid - d] : 0;
                __syncthreads();
                flag[tid] += v;
                __syncthreads();
            }
            const int total = flag[1023];
            const int count0 = sh_count;
            if (f) {
                const int at = count0 + flag[tid] - 1;
                if (at < max_groups) selg[at] = i;
            }
            __syncthreads();
            if (tid == 0) sh_count = count0 + total;
            __syncthreads();
        }
    }

    for (int i = max_groups + tid; i < 1024; i += 1024) selg[i] = INT_MAX;
    __syncthreads();
    for (int size = 2; size <= 1024; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            const int partner = tid ^ stride;
            if (partner > tid) {
                const int a = selg[tid], b = selg[partner];
                const bool ascending = (tid & size) == 0;
                if ((ascending && a > b) || (!ascending && a < b)) {
                    selg[partner] = a;
                    selg[tid] = b;
                }
            }
        }
    }
    __syncthreads();

    const int total = max_groups * Group + (p & 3) + 1;
    for (int i = tid; i < total; i += 1024) {
        sel_row[i] = i < max_groups * Group ? (selg[i >> 2] * Group + (i & 3))
                                            : (g * Group + (i - max_groups * Group));
    }
}

// =====================================================================================================
//  Unified Causal 16-Head x 32-Key WMMA Flash-MLA (SWA 64 heads = 4 CTAs/tok, Sparse 32 heads = 2 CTAs/tok)
//  Stages c_kv[32 keys, 576] into S.kv[8][32][72] + S.kr[4][32][24] ONCE per chunk, runs 576-dim Q*K^T,
//  online softmax, and 512-dim P*V re-reading S.kv directly in LDS (zero extra global V reads!),
//  folding sinks[h] at writeout. Safe for in-place qa -> accum overwrite!
// =====================================================================================================

struct alignas(16) MlaWmmaSmem {
    uint16_t kv[8][32][72];  // 8 waves x 32 keys x (64 + 8 pad) fp16 = 36,864 B (16-B aligned)
    uint16_t kr[4][32][24];  // 4 waves x 32 keys x (16 + 8 pad) fp16 =  6,144 B (16-B aligned)
    float part[8][16][33];   // 8 waves x 16 heads x 32 keys (+1 pad) = 16,896 B
    uint16_t p16[16][40];    // 16 heads x (32 + 8 pad) fp16          =  1,280 B (16-B aligned)
    float s_qup[16];
    float s_qdown[16];
    float mrow[16];
    float lsum[16];
    float alpha[16];
};

template <bool SWA, bool Q8 = false>
__global__ void __launch_bounds__(256) hy4_mla_wmma_kernel(
        const float* __restrict__ q, int q_stride,
        const float* __restrict__ qa, int qa_stride,
        const uint16_t* __restrict__ cache, const int32_t* __restrict__ sel_ids,
        const float* __restrict__ sinks, int pos0, int max_groups, int heads,
        float* __restrict__ accum, int acc_stride) {
    __shared__ MlaWmmaSmem S;

    const int qi = int(blockIdx.x);
    const int hg = int(blockIdx.y);
    const int h0 = hg * 16;
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int pos = pos0 + qi;

    int n_keys = 0;
    int first_pos = 0;
    bool gather = false;
    if constexpr (SWA) {
        n_keys = min(Window, pos + 1);
        first_pos = pos - n_keys + 1;
    } else {
        const int g = pos >> 2;
        gather = (g > max_groups);
        n_keys = gather ? (max_groups * Group + (pos & 3) + 1) : (pos + 1);
    }
    const int32_t* sel_row = (!SWA && gather) ? (sel_ids + size_t(qi) * hy4g::kMaxSelected) : nullptr;

    // Per-head power-of-2 exponent normalization across the 16 heads (16 threads per head)
    {
        const int lh = tid >> 4;  // 0..15
        const int sub = tid & 15; // 0..15
        const float* a_h = qa + size_t(qi) * qa_stride + size_t(h0 + lh) * Kr;
        const float* r_h = q + size_t(qi) * q_stride + size_t(h0 + lh) * (NoR + R) + NoR;
        float qm = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 v = reinterpret_cast<const float4*>(a_h)[sub * 8 + j];
            qm = fmaxf(qm, fmaxf(fabsf(v.x), fabsf(v.y)));
            qm = fmaxf(qm, fmaxf(fabsf(v.z), fabsf(v.w)));
        }
        const float4 rv = reinterpret_cast<const float4*>(r_h)[sub];
        qm = fmaxf(qm, fmaxf(fabsf(rv.x), fabsf(rv.y)));
        qm = fmaxf(qm, fmaxf(fabsf(rv.z), fabsf(rv.w)));
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) qm = fmaxf(qm, __shfl_xor(qm, o, 32));
        if (sub == 0) {
            int qe = 0;
            if (qm > 0.0f) frexpf(qm, &qe);
            S.s_qup[lh] = ldexpf(1.0f, 12 - qe);
            S.s_qdown[lh] = (qm > 0.0f) ? ldexpf(1.0f / 16.0f, qe - 12) : 0.0f;
            S.mrow[lh] = -INFINITY;
            S.lsum[lh] = 0.0f;
        }
    }
    __syncthreads();

    // Load A fragments for Q*K^T into wave registers (qa is never read again -> safe for in-place accum!)
    const float qup_my = S.s_qup[l16];
    h16_vec qn_frag[4];
    {
        const float* a_src = qa + size_t(qi) * qa_stride + size_t(h0 + l16) * Kr + wave * 64;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint16_t tmp[16];
            const float4* src4 = reinterpret_cast<const float4*>(a_src + kk * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 v = src4[j];
                tmp[4 * j + 0] = f16b(v.x * qup_my);
                tmp[4 * j + 1] = f16b(v.y * qup_my);
                tmp[4 * j + 2] = f16b(v.z * qup_my);
                tmp[4 * j + 3] = f16b(v.w * qup_my);
            }
            qn_frag[kk] = __builtin_bit_cast(h16_vec, tmp);
        }
    }
    h16_vec qr_frag{};
    if (wave < 4) {
        const float* r_src = q + size_t(qi) * q_stride + size_t(h0 + l16) * (NoR + R) + NoR + wave * 16;
        uint16_t tmp[16];
        const float4* src4 = reinterpret_cast<const float4*>(r_src);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 v = src4[j];
            tmp[4 * j + 0] = f16b(v.x * qup_my);
            tmp[4 * j + 1] = f16b(v.y * qup_my);
            tmp[4 * j + 2] = f16b(v.z * qup_my);
            tmp[4 * j + 3] = f16b(v.w * qup_my);
        }
        qr_frag = __builtin_bit_cast(h16_vec, tmp);
    }

    f8_vec acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = f8_vec{0, 0, 0, 0, 0, 0, 0, 0};

    const int n_chunks = (n_keys + 31) >> 5;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * 32;

        // 1. Coalesced stage of c_kv[32 keys, 576] -> S.kv[8][32][72] + S.kr[4][32][24] ONCE
#pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int idx = tid + 256 * pass; // 0..2047 uint4s = 32 keys x 64 uint4s (512 halves)
            const int key = idx >> 6;         // 0..31
            const int u4 = idx & 63;          // 0..63
            const int w_dst = u4 >> 3;        // 0..7
            const int off_w = (u4 & 7) << 3;  // 0..56
            uint4 val = make_uint4(0, 0, 0, 0);
            if (c0 + key < n_keys) {
                int k_row;
                if constexpr (SWA) {
                    k_row = (first_pos + c0 + key) % hy4g::kSwaRing;
                } else {
                    k_row = gather ? __ldg(sel_row + c0 + key) : (c0 + key);
                }
                if constexpr (Q8) {
                    const auto& row8 = reinterpret_cast<const hy4g::kv8::Row*>(cache)[k_row];
                    const float scale = dh2f(row8.scales[u4 / 4]);
                    uint16_t expanded[8];
                    const int8_t* codes = reinterpret_cast<const int8_t*>(row8.codes) + u4 * 8;
#pragma unroll
                    for (int j = 0; j < 8; ++j) expanded[j] = f16b(float(codes[j]) * scale);
                    val = __builtin_bit_cast(uint4, expanded);
                } else
                    val = *reinterpret_cast<const uint4*>(cache + size_t(k_row) * (Kr + R) + u4 * 8);
            }
            *reinterpret_cast<uint4*>(&S.kv[w_dst][key][off_w]) = val;
        }
        {
            // 256 threads load 32 keys x 8 uint4s (64 rope halves)
            const int key = tid >> 3;          // 0..31
            const int u4 = tid & 7;            // 0..7
            const int w_dst = u4 >> 1;         // 0..3
            const int off_w = (u4 & 1) << 3;   // 0 or 8
            uint4 val = make_uint4(0, 0, 0, 0);
            if (c0 + key < n_keys) {
                int k_row;
                if constexpr (SWA) {
                    k_row = (first_pos + c0 + key) % hy4g::kSwaRing;
                } else {
                    k_row = gather ? __ldg(sel_row + c0 + key) : (c0 + key);
                }
                const uint16_t* rope = Q8 ? reinterpret_cast<const hy4g::kv8::Row*>(cache)[k_row].rope
                                           : cache + size_t(k_row) * (Kr + R) + Kr;
                val = *reinterpret_cast<const uint4*>(rope + u4 * 8);
            }
            *reinterpret_cast<uint4*>(&S.kr[w_dst][key][off_w]) = val;
        }
        __syncthreads();

        // 2. 576-dim Q * K^T via WMMA across two 16-key tiles
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            f8_vec s{0, 0, 0, 0, 0, 0, 0, 0};
            const int key_col = nt * 16 + l16;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const h16_vec b = load_frag_f16(&S.kv[wave][key_col][kk * 16]);
                s = wmma_f16(qn_frag[kk], b, s);
            }
            if (wave < 4) {
                const h16_vec br = load_frag_f16(&S.kr[wave][key_col][0]);
                s = wmma_f16(qr_frag, br, s);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                S.part[wave][wmma_row(i, hi)][key_col] = s[i];
            }
        }
        __syncthreads();

        // 3. Online softmax across 16 heads x 32 keys (16 threads per head, 2 keys per thread)
        {
            const int lh = tid >> 4;  // 0..15
            const int sub = tid & 15; // 0..15
            const float qdown = S.s_qdown[lh];
            float sc[2];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = 2 * sub + j;
                if (c0 + c < n_keys) {
                    const float tot = (((S.part[0][lh][c] + S.part[1][lh][c]) +
                                        (S.part[2][lh][c] + S.part[3][lh][c])) +
                                       ((S.part[4][lh][c] + S.part[5][lh][c]) +
                                        (S.part[6][lh][c] + S.part[7][lh][c])));
                    sc[j] = tot * qdown;
                } else {
                    sc[j] = -INFINITY;
                }
                mx = fmaxf(mx, sc[j]);
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));

            const float m_old = S.mrow[lh];
            const float m_new = fmaxf(m_old, mx);
            const float e0 = (sc[0] == -INFINITY) ? 0.0f : fast_exp(sc[0] - m_new);
            const float e1 = (sc[1] == -INFINITY) ? 0.0f : fast_exp(sc[1] - m_new);
            *reinterpret_cast<uint32_t*>(&S.p16[lh][2 * sub]) =
                uint32_t(f16b(e0)) | (uint32_t(f16b(e1)) << 16);

            float sum = e0 + e1;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor(sum, o, 32);

            if (sub == 0) {
                const float alpha = (m_old == -INFINITY) ? 0.0f : fast_exp(m_old - m_new);
                S.alpha[lh] = alpha;
                S.lsum[lh] = fmaf(S.lsum[lh], alpha, sum);
                S.mrow[lh] = m_new;
            }
        }
        __syncthreads();

        // 4. 512-dim P * V via WMMA re-reading S.kv already in LDS (zero extra global V reads!)
        {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float a = S.alpha[wmma_row(i, hi)];
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[j][i] *= a;
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const h16_vec p_frag = load_frag_f16(&S.p16[l16][ks * 16]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * 16 + l16;
                    uint16_t v_tmp[16];
#pragma unroll
                    for (int i = 0; i < 16; ++i) v_tmp[i] = S.kv[wave][ks * 16 + i][d];
                    const h16_vec v_frag = __builtin_bit_cast(h16_vec, v_tmp);
                    acc[j] = wmma_f16(p_frag, v_frag, acc[j]);
                }
            }
        }
        __syncthreads();
    }

    // 5. Fold attention sink sinks[h0 + lh] and write accum[qi, h0 + lh, wave * 64 + d]
    float out_scale[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int lh = wmma_row(i, hi);
        const float sink = sinks[h0 + lh];
        const float mf = S.mrow[lh];
        const float lf = S.lsum[lh];
        const float M = fmaxf(sink, mf);
        const float fw = (mf == -INFINITY) ? 0.0f : fast_exp(mf - M);
        const float L = expf(sink - M) + lf * fw;
        out_scale[i] = (L > 0.0f) ? (fw / L) : 0.0f;
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = wave * 64 + j * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lh = wmma_row(i, hi);
            if (h0 + lh < heads) {
                accum[size_t(qi) * acc_stride + size_t(h0 + lh) * Kr + d] = acc[j][i] * out_scale[i];
            }
        }
    }
}

} // namespace strata::hy4p::detail
