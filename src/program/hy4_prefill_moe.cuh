// src/program/hy4_prefill_moe.cuh - Batched WMMA K3 mul1 MoE (stg_slots = 9, K = 32 paired MMA,
// Band-8 + Native, Hy4 clamped SwiGLU) + multi-group RDNA3 K3 fdot2 (1..15 rows) + Peer/Main combine.
#pragma once

#include "hy4_prefill_dense.cuh"

#include <type_traits>

namespace strata::hy4p::detail {

constexpr int kMoeTiles = F / 16;   // 96 tiles along K and N (1536 / 16)
constexpr int kK3Parts = 6;         // 6 partitions x 16 k-tiles (256 dims)
constexpr int kWmmaBatchCap = 4096; // max routes in one expert_batch launch
constexpr int kSmallRoutesCap = 1024; // max routes per rdna_k3_grouped sub-launch

struct PfMat {
    const uint16_t* trellis;
    const uint16_t* suh;
    const uint16_t* svh;
    int32_t ki;
    int32_t nj;
    int32_t words;
};

struct PfGroup {
    PfMat gate;
    PfMat up;
    PfMat down;
    int32_t first;
    int32_t rows;
};

inline PfMat to_pf_mat(const hy4x::DeviceLinear& L) {
    return {L.trellis, L.suh, L.svh, L.ki, L.nj, L.words()};
}

// =====================================================================================================
//  Router top-16 + normalized weights + fused xr -> xr16 conversion
// =====================================================================================================

__global__ void __launch_bounds__(256) pf_router_post_kernel(
        const float* __restrict__ logits, const float* __restrict__ bias, float route_scale,
        const float* __restrict__ xr_src, uint16_t* __restrict__ xr16_dst,
        int32_t* __restrict__ ids, float* __restrict__ w) {
    const int tid = int(threadIdx.x);
    const size_t row = size_t(blockIdx.x);

    if (xr_src && xr16_dst) {
        const float* s = xr_src + row * F;
        uint16_t* d = xr16_dst + row * F;
        for (int j = tid; j < F; j += 256) d[j] = f16b(s[j]);
    }

    if (tid < 32) {
        const int lane = tid;
        const float* lg = logits + row * E;
        float rank[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = lane + 32 * i;
            rank[i] = d_sigmoid(lg[e]) + bias[e];
        }
        int32_t* idrow = ids + row * Top;
        float* wrow = w + row * Top;
        float sum = 0.0f;
        for (int k = 0; k < Top; ++k) {
            float best = -INFINITY;
            int be = E;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int e = lane + 32 * i;
                if (rank[i] > best || (rank[i] == best && e < be)) {
                    best = rank[i];
                    be = e;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float rb = __shfl_xor(best, o, 32);
                const int eb = __shfl_xor(be, o, 32);
                if (rb > best || (rb == best && eb < be)) {
                    best = rb;
                    be = eb;
                }
            }
            const float pw = d_sigmoid(lg[be]);
            sum += pw;
            const int sel = be >> 5;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (i == sel && (be & 31) == lane) rank[i] = -INFINITY;
            if (lane == 0) {
                idrow[k] = be;
                wrow[k] = pw;
            }
        }
        if (lane == 0) {
            const float norm = route_scale / fmaxf(sum, 6.103515625e-5f);
#pragma unroll
            for (int k = 0; k < Top; ++k) wrow[k] *= norm;
        }
    }
}

// =====================================================================================================
//  Clamped SwiGLU helper (Hy4 routed expert activation)
// =====================================================================================================

__device__ __forceinline__ float pf_clamped_swiglu(float g, float u, float clamp) {
    if (!(clamp > 0.0f)) return (g / (1.0f + expf(-g))) * u;
    const float gv = fminf(clamp, g);
    const float uv = fminf(clamp, fmaxf(-clamp, u));
    return (gv / (1.0f + expf(-gv))) * uv;
}

__global__ void pf_clamped_swiglu_f16_kernel(
        const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
        uint16_t* __restrict__ h_out, float clamp, int64_t total_elems) {
    const int64_t i = int64_t(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= total_elems) return;
    h_out[i] = f16b(pf_clamped_swiglu(dh2f(g[i]), dh2f(u[i]), clamp));
}

// =====================================================================================================
//  Self-contained K3 mul1 WMMA MoE (stg_slots = 9, K = 32 paired MMA, Band-8 + Native)
// =====================================================================================================

__device__ __forceinline__ uint32_t pf_funnel(uint32_t lo, uint32_t hi, int shift) {
    return uint32_t(((uint64_t(hi) << 32) | uint64_t(lo)) >> shift);
}

__device__ __forceinline__ uint32_t pf_bytesum(uint32_t x, uint32_t add) {
#if defined(__GFX11__) && __has_builtin(__builtin_amdgcn_sudot4)
    return uint32_t(__builtin_amdgcn_sudot4(false, x, false, 0x01010101u, add, false));
#else
    return (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24) + add;
#endif
}

__device__ __forceinline__ __half2 pf_mul1_h2(uint32_t x0, uint32_t x1) {
    x0 *= 0x83DCD12Du;
    x1 *= 0x83DCD12Du;
    const uint16_t s0 = uint16_t(pf_bytesum(x0, 0x6400u));
    const uint16_t s1 = uint16_t(pf_bytesum(x1, 0x6400u));
    return __hfma2(__halves2half2(__ushort_as_half(s0), __ushort_as_half(s1)),
                   __half2half2(__ushort_as_half(uint16_t(0x1eeeu))),
                   __half2half2(__ushort_as_half(uint16_t(0xc931u))));
}

struct PfFrag {
    __half2 v[2];
};

template<bool Frac>
__device__ __forceinline__ void pf_decode_k3_mul1(const uint32_t* ptr, int offset, PfFrag& f0, PfFrag& f1) {
    if constexpr (Frac) {
        const auto* words = reinterpret_cast<const uint16_t*>(ptr);
        f0.v[0] = pf_mul1_h2(pf_read_window(words, offset, 3, 1), pf_read_window(words, offset + 1, 3, 1));
        f0.v[1] = pf_mul1_h2(pf_read_window(words, offset + 2, 3, 1), pf_read_window(words, offset + 3, 3, 1));
        f1.v[0] = pf_mul1_h2(pf_read_window(words, offset + 4, 3, 1), pf_read_window(words, offset + 5, 3, 1));
        f1.v[1] = pf_mul1_h2(pf_read_window(words, offset + 6, 3, 1), pf_read_window(words, offset + 7, 3, 1));
        return;
    }
    const int b1 = (offset + 257) * 3;
    const int b0 = b1 - 16;
    const int b2 = b1 + 3 * 7;
    const int i0 = b0 / 32, i2 = (b2 - 1) / 32;
    const int shift = (i2 + 1) * 32 - b2;
    const uint32_t lo = ptr[i2 % 24], hi = ptr[i0 % 24];
    const uint32_t w7 = pf_funnel(lo, hi, shift);
    const uint32_t w6 = w7 >> 3, w5 = w6 >> 3, w4 = w5 >> 3;
    const uint32_t w3 = pf_funnel(lo, hi, shift + 12);
    const uint32_t w2 = w3 >> 3, w1 = w2 >> 3, w0 = w1 >> 3;
    f0.v[0] = pf_mul1_h2(w0 & 0xffffu, w1 & 0xffffu);
    f0.v[1] = pf_mul1_h2(w2 & 0xffffu, w3 & 0xffffu);
    f1.v[0] = pf_mul1_h2(w4 & 0xffffu, w5 & 0xffffu);
    f1.v[1] = pf_mul1_h2(w6 & 0xffffu, w7 & 0xffffu);
}

// Gather input rows, fold suh and 128-point Hadamard via warp shuffles, emit FP16.
// Note: pass input_rows = nullptr for `down` (projection == 2) since wmma_h is already route-major!
template <bool BATCHED>
__global__ void pf_gather_h128_f16_kernel(
        const uint16_t* __restrict__ x, const int32_t* __restrict__ input_rows,
        const uint16_t* __restrict__ suh, uint16_t* __restrict__ out, int in_features,
        const PfGroup* __restrict__ groups, int projection) {
    int route = int(blockIdx.y);
    if constexpr (BATCHED) {
        const PfGroup group = groups[blockIdx.z];
        if (route >= group.rows) return;
        route += group.first;
        suh = (projection == 0 ? group.gate : (projection == 1 ? group.up : group.down)).suh;
    }
    const int lane = int(threadIdx.x);
    const uint16_t* src = x + size_t(input_rows ? input_rows[route] : route) * in_features;
    uint16_t* dst = out + size_t(route) * in_features;
    const int base = int(blockIdx.x) * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = dh2f(src[base + i]) * dh2f(suh[base + i]);
    float h0 = v[0] + v[1], h1 = v[0] - v[1], h2 = v[2] + v[3], h3 = v[2] - v[3];
    const float s0 = h0 + h2, d0 = h1 + h3, s1 = h0 - h2, d1 = h1 - h3;
    h0 = s0; h1 = d0; h2 = s1; h3 = d1;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float p0 = __shfl_xor(h0, mask, 32);
        const float p1 = __shfl_xor(h1, mask, 32);
        const float p2 = __shfl_xor(h2, mask, 32);
        const float p3 = __shfl_xor(h3, mask, 32);
        h0 = (lane & mask ? -h0 : h0) + p0;
        h1 = (lane & mask ? -h1 : h1) + p1;
        h2 = (lane & mask ? -h2 : h2) + p2;
        h3 = (lane & mask ? -h3 : h3) + p3;
    }
    dst[base + 0] = f16b(h0 * kUnit);
    dst[base + 1] = f16b(h1 * kUnit);
    dst[base + 2] = f16b(h2 * kUnit);
    dst[base + 3] = f16b(h3 * kUnit);
}

template <int ROW_TILES, bool BATCHED, int STG_SLOTS, bool BAND8, bool Frac = false>
__global__ void __launch_bounds__(512) pf_routed_wmma_k3_kernel(
        const uint16_t* __restrict__ input16, const uint16_t* __restrict__ trellis,
        float* __restrict__ output, int rows, int in_features, int out_features,
        const PfGroup* __restrict__ groups, int projection) {
    if constexpr (BATCHED) {
        const PfGroup group = groups[blockIdx.z];
        const PfMat m = projection == 0 ? group.gate : (projection == 1 ? group.up : group.down);
        input16 += size_t(group.first) * in_features;
        output += size_t(group.first) * out_features;
        trellis = m.trellis;
        rows = group.rows;
    }

    constexpr int kWarps = 16;
    constexpr int kChunk = 16;
    constexpr int kWords16 = Frac ? 56 : 48;
    __shared__ __half2 sh_a[kChunk][16 * ROW_TILES][STG_SLOTS];

    const int lane = int(threadIdx.x) & 31, wave = int(threadIdx.x) >> 5;
    const int lo = lane & 15, hi = lane >> 4;
    const int rows_total = in_features >> 4;
    const int subtile = int(blockIdx.y) * kWarps + wave;
    const bool active = subtile * 16 < out_features;

    for (int base_m = int(blockIdx.x) * 16 * ROW_TILES; base_m < rows; base_m += int(gridDim.x) * 16 * ROW_TILES) {
        const int match_count = min(16 * ROW_TILES, rows - base_m);
        f8_vec acc[ROW_TILES];
#pragma unroll
        for (int rt = 0; rt < ROW_TILES; ++rt) acc[rt] = f8_vec{0, 0, 0, 0, 0, 0, 0, 0};

        for (int kc = 0; kc < rows_total; kc += kChunk) {
            const int kct = min(kChunk, rows_total - kc);
            const __half2 zero2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            for (int i = int(threadIdx.x); i < kct * 16 * ROW_TILES * 8; i += 512) {
                const int p = i & 7;
                const int m = (i >> 3) % (16 * ROW_TILES);
                const int k = i / (16 * ROW_TILES * 8);
                const int m_idx = m < match_count ? (base_m + m) : -1;
                sh_a[k][m][p] = m_idx < 0 ? zero2
                                          : *reinterpret_cast<const __half2*>(
                                                input16 + size_t(m_idx) * in_features + (kc + k) * 16 + p * 2);
            }
            __syncthreads();

            int k = 0;
            for (; k + 1 < kct; k += 2) { // K = 32 paired MMA
                uint32_t d00[2] = {0, 0}, d01[2] = {0, 0}, d10[2] = {0, 0}, d11[2] = {0, 0};
                if (active) {
#pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        const uint32_t* packed;
                        if constexpr (BAND8) {
                            packed = reinterpret_cast<const uint32_t*>(
                                trellis + ((size_t(subtile >> 3) * rows_total * 8 +
                                            size_t(kc + k + step) * 8 + size_t(subtile & 7)) * kWords16));
                        } else {
                            packed = reinterpret_cast<const uint32_t*>(
                                trellis + (size_t(kc + k + step) * (out_features >> 4) + size_t(subtile)) * kWords16);
                        }
                        PfFrag f0, f1;
                        pf_decode_k3_mul1<Frac>(packed, lane * 8, f0, f1);
                        d00[step] = __builtin_bit_cast(uint32_t, f0.v[0]);
                        d01[step] = __builtin_bit_cast(uint32_t, f0.v[1]);
                        d10[step] = __builtin_bit_cast(uint32_t, f1.v[0]);
                        d11[step] = __builtin_bit_cast(uint32_t, f1.v[1]);
                    }
                }
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    uint32_t bw[8];
#pragma unroll
                    for (int group = 0; group < 4; ++group) {
                        const int src_lane = 4 * (lo & 7) + group;
                        const uint32_t v00 = __shfl(d00[step], src_lane, 32);
                        const uint32_t v01 = __shfl(d01[step], src_lane, 32);
                        const uint32_t v10 = __shfl(d10[step], src_lane, 32);
                        const uint32_t v11 = __shfl(d11[step], src_lane, 32);
                        bw[group] = lo < 8 ? v00 : v10;
                        bw[4 + group] = lo < 8 ? v01 : v11;
                    }
                    const h16_vec b = __builtin_bit_cast(h16_vec, bw);
#pragma unroll
                    for (int rt = 0; rt < ROW_TILES; ++rt) {
                        uint32_t aw[8];
                        const int m = rt * 16 + lo;
#pragma unroll
                        for (int pair = 0; pair < 8; ++pair)
                            aw[pair] = __builtin_bit_cast(uint32_t, sh_a[k + step][m][pair]);
                        const h16_vec a = __builtin_bit_cast(h16_vec, aw);
                        acc[rt] = wmma_f16(a, b, acc[rt]);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int rt = 0; rt < ROW_TILES; ++rt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rel = rt * 16 + wmma_row(e, hi);
                if (active && rel < match_count) {
                    output[size_t(base_m + rel) * out_features + subtile * 16 + lo] = acc[rt][e];
                }
            }
        }
    }
}

template <bool BATCHED>
__global__ void pf_postscale_rows_f16_kernel(
        const float* __restrict__ z, const uint16_t* __restrict__ svh, uint16_t* __restrict__ y,
        int n, const PfGroup* __restrict__ groups, int projection) {
    __shared__ float b[kHad];
    int r = int(blockIdx.y);
    if constexpr (BATCHED) {
        const PfGroup group = groups[blockIdx.z];
        if (r >= group.rows) return;
        r += group.first;
        svh = (projection == 0 ? group.gate : group.up).svh;
    }
    const int t = int(threadIdx.x), idx = int(blockIdx.x) * kHad + t;
    b[t] = z[size_t(r) * n + idx];
    __syncthreads();
    for (int step = 1; step < kHad; step <<= 1) {
        if ((t & step) == 0) {
            const float a = b[t], d = b[t | step];
            b[t] = a + d;
            b[t | step] = a - d;
        }
        __syncthreads();
    }
    y[size_t(r) * n + idx] = f16b(b[t] * kUnit * dh2f(svh[idx]));
}

// Output-side Hadamard + down.svh, scattering either FP32 (Main GPU 0 -> parts_d) or
// normalized FP16 + scale (Peer GPU 1 -> peer_rows16 + peer_scales).
template <bool BATCHED, bool SCALED_F16>
__global__ void __launch_bounds__(256) pf_postscale_rows_scatter_kernel(
        const float* __restrict__ z, const uint16_t* __restrict__ svh,
        const PfGroup* __restrict__ groups, const int32_t* __restrict__ destinations,
        float* __restrict__ out_f32, uint16_t* __restrict__ out_f16, float* __restrict__ out_scales) {
    __shared__ float bfly[2][kHad];
    __shared__ float smax[256];

    int r = int(blockIdx.x);
    if constexpr (BATCHED) {
        const PfGroup group = groups[blockIdx.y];
        if (r >= group.rows) return;
        r += group.first;
        svh = group.down.svh;
    }
    const int dst = destinations ? destinations[r] : r;
    const int tid = int(threadIdx.x);
    const int half = tid >> 7, t = tid & 127;

    float vals[6];
    float local_max = 0.0f;
#pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * kHad + t;
        float v = z[size_t(r) * F + idx];
#pragma unroll
        for (int step = 1; step < kHad; step <<= 1) {
            __syncthreads();
            bfly[half][t] = v;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            v = (t & step) ? (d - v) : (d + v);
        }
        v = v * kUnit * dh2f(svh[idx]);
        vals[p] = v;
        if constexpr (SCALED_F16) local_max = fmaxf(local_max, fabsf(v));
    }

    if constexpr (SCALED_F16) {
        smax[tid] = local_max;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
            __syncthreads();
        }
        const float amax = smax[0];
        const float scale = (amax > 0.0f) ? (amax * (1.0f / 32.0f)) : 1.0f;
        const float inv = (amax > 0.0f) ? (32.0f / amax) : 0.0f;
        if (tid == 0) out_scales[dst] = scale;
        uint16_t* dst16 = out_f16 + size_t(dst) * F;
#pragma unroll
        for (int p = 0; p < 6; ++p) {
            const int idx = (2 * p + half) * kHad + t;
            dst16[idx] = f16b(vals[p] * inv);
        }
    } else {
        float* dst32 = out_f32 + size_t(dst) * F;
#pragma unroll
        for (int p = 0; p < 6; ++p) {
            const int idx = (2 * p + half) * kHad + t;
            dst32[idx] = vals[p];
        }
    }
}

// =====================================================================================================
//  Multi-group RDNA3 K3 mul1 fdot2 for 1..15 row tail groups (supports MAX_ROWS = 1, 2, 4, 8, 16)
// =====================================================================================================

__device__ __forceinline__ float pf_rdna_dot2(uint32_t a, uint32_t b, float c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(HalfPair, a), __builtin_bit_cast(HalfPair, b), c, false);
#else
    return (c + dh2f(uint16_t(a)) * dh2f(uint16_t(b))) + dh2f(uint16_t(a >> 16)) * dh2f(uint16_t(b >> 16));
#endif
}

__device__ __forceinline__ uint32_t pf_rdna_raw_pair_mul1(uint32_t w0, uint32_t w1) {
#if defined(__GFX11__)
    const uint32_t ha = (w0 & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t hb = (w1 & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t s = __builtin_amdgcn_sad_u8(ha, 0u, 0x64006400u);
    return __builtin_amdgcn_sad_hi_u8(hb, 0u, s);
#else
    auto bytes = [](uint32_t u) { return (u & 0xFFu) + ((u >> 8) & 0xFFu) + ((u >> 16) & 0xFFu) + (u >> 24); };
    const uint32_t ha = (w0 & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t hb = (w1 & 0xFFFFu) * 0x83DCD12Du;
    return ((0x6400u + bytes(hb)) << 16) | (0x6400u + bytes(ha));
#endif
}

__device__ __forceinline__ uint32_t pf_rdna_alignbit(uint32_t a, uint32_t b, uint32_t s) {
#if defined(__GFX11__)
    return __builtin_amdgcn_alignbit(a, b, s);
#else
    return uint32_t(((uint64_t(a) << 32) | uint64_t(b)) >> (s & 31u));
#endif
}

__device__ __forceinline__ void pf_rdna_sched_barrier() {
#if defined(__GFX11__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

template <int MAX_ROWS, bool FUSED_PRE, bool BAND8, bool Frac = false>
__global__ void __launch_bounds__(256) pf_rdna_k3_grouped_kernel(
        const uint16_t* __restrict__ x16_dev, const int32_t* __restrict__ rows_dev,
        const uint32_t* __restrict__ xh_pairs, const float* __restrict__ xh_scale,
        const PfGroup* __restrict__ groups, int num_groups, int routes_cap,
        float* __restrict__ z) {
    constexpr int kWords = Frac ? 28 : 24;
    constexpr int last = Frac ? 11 : 9;
    constexpr int second = Frac ? 7 : 6;
    constexpr int third = Frac ? 4 : 3;
    constexpr int kPartTiles = kMoeTiles / kK3Parts; // 16 k-tiles = 256 elements
    __shared__ uint32_t slices[MAX_ROWS][kPartTiles * 8];
    __shared__ float sh_scale[MAX_ROWS];

    const int tid = int(threadIdx.x);
    const int bz = int(blockIdx.z);
    const int g = (!FUSED_PRE || bz < num_groups) ? bz : (bz - num_groups);
    const PfGroup gd = groups[g];
    const PfMat m = !FUSED_PRE ? gd.down : (bz >= num_groups ? gd.up : gd.gate);
    const int first = gd.first;
    const int rows = gd.rows < MAX_ROWS ? gd.rows : MAX_ROWS;

    const int lane = tid & 31, wave = tid >> 5;
    const int part = int(blockIdx.y);
    const int kt0 = part * kPartTiles, kt1 = kt0 + kPartTiles;
    const int nt = int(blockIdx.x) * 8 + wave;

    if constexpr (FUSED_PRE) {
        (void)xh_pairs;
        (void)xh_scale;
        for (int rw = wave; rw < rows; rw += 8) {
            const uint16_t* xrow = x16_dev + size_t(rows_dev[first + rw]) * F + kt0 * 16;
            const uint16_t* suh = m.suh + kt0 * 16;
            float raw[2][4];
            float amax = 0.0f;
#pragma unroll
            for (int rd = 0; rd < 2; ++rd) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int pos = rd * 128 + lane + 32 * i;
                    float v = dh2f(xrow[pos]) * dh2f(suh[pos]);
#pragma unroll
                    for (int s = 1; s < 32; s <<= 1) {
                        const float d = __shfl_xor(v, s, 32);
                        v = (lane & s) ? (d - v) : (v + d);
                    }
                    raw[rd][i] = v;
                }
                const float a0 = raw[rd][0], a1 = raw[rd][1], a2 = raw[rd][2], a3 = raw[rd][3];
                raw[rd][0] = a0 + a1;
                raw[rd][1] = a0 - a1;
                raw[rd][2] = a2 + a3;
                raw[rd][3] = a2 - a3;
                const float c0 = raw[rd][0], c1 = raw[rd][1], c2 = raw[rd][2], c3 = raw[rd][3];
                raw[rd][0] = (c0 + c2) * kUnit;
                raw[rd][1] = (c1 + c3) * kUnit;
                raw[rd][2] = (c0 - c2) * kUnit;
                raw[rd][3] = (c1 - c3) * kUnit;
#pragma unroll
                for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(raw[rd][i]));
            }
            amax = warp_max(amax);
            const float sc = (amax > 0.0f) ? (amax * (1.0f / 32.0f)) : 1.0f;
            const float inv = (amax > 0.0f) ? (32.0f / amax) : 0.0f;
            if (lane == 0) sh_scale[rw] = sc;
#pragma unroll
            for (int rd = 0; rd < 2; ++rd) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = raw[rd][i] * inv;
                    const float nx = __shfl_down(v, 1, 32);
                    if ((lane & 1) == 0) {
                        slices[rw][rd * 64 + (lane >> 1) + 16 * i] =
                            uint32_t(f16b(v)) | (uint32_t(f16b(nx)) << 16);
                    }
                }
            }
        }
    } else {
        (void)x16_dev;
        (void)rows_dev;
        for (int mm = 0; mm < rows; ++mm) {
            const uint32_t* src = xh_pairs + size_t(first + mm) * (F / 2) + kt0 * 8;
            if (tid < kPartTiles * 8) slices[mm][tid] = src[tid];
        }
        if (tid < rows) sh_scale[tid] = xh_scale[first + tid];
    }
    __syncthreads();

    const uint32_t* tr = reinterpret_cast<const uint32_t*>(m.trellis);
    const int bf0 = 3 * (8 * lane + 1) + int(Frac) * 4 * lane - 16 + kWords * 32;
    const int bf1 = bf0 + (Frac ? 14 : 12);
    const int w0a = (bf0 >> 5) % kWords, w0b = ((bf0 + last + 15) >> 5) % kWords;
    const int w1a = (bf1 >> 5) % kWords, w1b = ((bf1 + last + 15) >> 5) % kWords;
    const uint32_t sh0 = uint32_t(32 * ((bf0 + last + 15) >> 5) + 16 - last - bf0);
    const uint32_t sh1 = uint32_t(32 * ((bf1 + last + 15) >> 5) + 16 - last - bf1);

    uint32_t pf0[4], pf1[4], pf2[4], pf3[4];
    auto load = [&](int kt, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
        a = b = c = d = 0;
        if (kt >= kt1 || nt >= kMoeTiles) return;
        const uint32_t* tw = BAND8
                                 ? (tr + (size_t(blockIdx.x) * kMoeTiles * 8 + size_t(kt) * 8 + size_t(wave)) * kWords)
                                 : (tr + (size_t(kt) * kMoeTiles + size_t(nt)) * kWords);
        a = tw[w0a]; b = tw[w0b];
        c = tw[w1a]; d = tw[w1b];
    };
#pragma unroll
    for (int p = 0; p < 4; ++p) load(kt0 + p, pf0[p], pf1[p], pf2[p], pf3[p]);

    float acc0[MAX_ROWS], acc1[MAX_ROWS], xsum[MAX_ROWS];
#pragma unroll
    for (int mm = 0; mm < MAX_ROWS; ++mm) acc0[mm] = acc1[mm] = xsum[mm] = 0.0f;

    const int lane_pair = lane & 3;
    for (int kt = kt0; kt < kt1; ++kt) {
        const int at = (kt - kt0) & 3;
        const uint32_t a = pf0[at], b = pf1[at], c = pf2[at], d = pf3[at];
        load(kt + 4, pf0[at], pf1[at], pf2[at], pf3[at]);
        pf_rdna_sched_barrier();

        const uint32_t run0 = pf_rdna_alignbit(a, b, sh0);
        const uint32_t run1 = pf_rdna_alignbit(c, d, sh1);
        const uint32_t w0 = pf_rdna_raw_pair_mul1(run0 >> last, run0 >> second);
        const uint32_t w1 = pf_rdna_raw_pair_mul1(run0 >> third, run0);
        const uint32_t w2 = pf_rdna_raw_pair_mul1(run1 >> last, run1 >> second);
        const uint32_t w3 = pf_rdna_raw_pair_mul1(run1 >> third, run1);

        const int p0 = (kt - kt0) * 8 + lane_pair;
        const int p1 = p0 + 4;
#pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            const uint32_t x0 = slices[mm][p0];
            const uint32_t x1 = slices[mm][p1];
            acc0[mm] = pf_rdna_dot2(w0, x0, acc0[mm]);
            acc0[mm] = pf_rdna_dot2(w1, x1, acc0[mm]);
            acc1[mm] = pf_rdna_dot2(w2, x0, acc1[mm]);
            acc1[mm] = pf_rdna_dot2(w3, x1, acc1[mm]);
            xsum[mm] += dh2f(uint16_t(x0)) + dh2f(uint16_t(x0 >> 16)) +
                        dh2f(uint16_t(x1)) + dh2f(uint16_t(x1 >> 16));
        }
    }

#pragma unroll
    for (int delta = 1; delta <= 2; delta <<= 1) {
#pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            acc0[mm] += __shfl_xor(acc0[mm], delta, 32);
            acc1[mm] += __shfl_xor(acc1[mm], delta, 32);
            xsum[mm] += __shfl_xor(xsum[mm], delta, 32);
        }
    }

    if ((lane & 3) == 0 && nt < kMoeTiles) {
        const int col = nt * 16 + (lane >> 2);
        const int route_offset = (FUSED_PRE && bz >= num_groups) ? routes_cap : 0;
#pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            const int r_idx = route_offset + first + mm;
            const float sc = sh_scale[mm];
            float* dst = z + (size_t(r_idx) * kK3Parts + part) * F + col;
            dst[0] = fmaf(acc0[mm], 0.00676727294921875f, xsum[mm] * -10.3828125f) * sc;
            dst[8] = fmaf(acc1[mm], 0.00676727294921875f, xsum[mm] * -10.3828125f) * sc;
        }
    }
}

__global__ void __launch_bounds__(256) pf_middle_grouped_f16_kernel(
        const float* __restrict__ zg, const float* __restrict__ zu,
        const PfGroup* __restrict__ groups, const int16_t* __restrict__ route_grp,
        float clamp, uint32_t* __restrict__ mid_pairs, float* __restrict__ mid_scale) {
    __shared__ float bfly[2][kHad];
    __shared__ float smax[256];
    const int tid = int(threadIdx.x);
    const int r = int(blockIdx.x);
    const int half = tid >> 7, t = tid & 127;
    const PfGroup& gd = groups[route_grp[r]];
    const uint16_t* g_svh = gd.gate.svh;
    const uint16_t* u_svh = gd.up.svh;
    const uint16_t* d_suh = gd.down.suh;

    float vals[6];
    float local_max = 0.0f;
#pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * kHad + t;
        float g = zg[size_t(r) * kK3Parts * F + idx];
        float u = zu[size_t(r) * kK3Parts * F + idx];
#pragma unroll
        for (int k = 1; k < kK3Parts; ++k) {
            g += zg[(size_t(r) * kK3Parts + k) * F + idx];
            u += zu[(size_t(r) * kK3Parts + k) * F + idx];
        }
#pragma unroll
        for (int step = 1; step < kHad; step <<= 1) {
            __syncthreads();
            bfly[half][t] = g;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            g = (t & step) ? (d - g) : (d + g);
        }
        const float gate = g * kUnit * dh2f(g_svh[idx]);

#pragma unroll
        for (int step = 1; step < kHad; step <<= 1) {
            __syncthreads();
            bfly[half][t] = u;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            u = (t & step) ? (d - u) : (d + u);
        }
        const float up = u * kUnit * dh2f(u_svh[idx]);

        float m = pf_clamped_swiglu(gate, up, clamp) * dh2f(d_suh[idx]);
#pragma unroll
        for (int step = 1; step < kHad; step <<= 1) {
            __syncthreads();
            bfly[half][t] = m;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            m = (t & step) ? (d - m) : (d + m);
        }
        m *= kUnit;
        vals[p] = m;
        local_max = fmaxf(local_max, fabsf(m));
    }
    smax[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        __syncthreads();
    }
    const float amax = smax[0];
    const float scale = (amax > 0.0f) ? (amax * (1.0f / 32.0f)) : 1.0f;
    const float inv = (amax > 0.0f) ? (32.0f / amax) : 0.0f;
    if (tid == 0) mid_scale[r] = scale;

    uint16_t* dst16 = reinterpret_cast<uint16_t*>(mid_pairs + size_t(r) * (F / 2));
#pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * kHad + t;
        dst16[idx] = f16b(vals[p] * inv);
    }
}

template <bool SCALED_F16>
__global__ void __launch_bounds__(256) pf_postscale_grouped_scatter_kernel(
        const float* __restrict__ z_down, const PfGroup* __restrict__ groups,
        const int16_t* __restrict__ route_grp, const int32_t* __restrict__ dst_slots,
        float* __restrict__ out_f32, uint16_t* __restrict__ out_f16, float* __restrict__ out_scales) {
    __shared__ float bfly[2][kHad];
    __shared__ float smax[256];
    const int tid = int(threadIdx.x);
    const int r = int(blockIdx.x);
    const int dst = dst_slots ? dst_slots[r] : r;
    const int half = tid >> 7, t = tid & 127;
    const uint16_t* svh = groups[route_grp[r]].down.svh;

    float vals[6];
    float local_max = 0.0f;
#pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * kHad + t;
        float v = z_down[size_t(r) * kK3Parts * F + idx];
#pragma unroll
        for (int k = 1; k < kK3Parts; ++k) v += z_down[(size_t(r) * kK3Parts + k) * F + idx];
#pragma unroll
        for (int step = 1; step < kHad; step <<= 1) {
            __syncthreads();
            bfly[half][t] = v;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            v = (t & step) ? (d - v) : (d + v);
        }
        v = v * kUnit * dh2f(svh[idx]);
        vals[p] = v;
        if constexpr (SCALED_F16) local_max = fmaxf(local_max, fabsf(v));
    }

    if constexpr (SCALED_F16) {
        smax[tid] = local_max;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
            __syncthreads();
        }
        const float amax = smax[0];
        const float scale = (amax > 0.0f) ? (amax * (1.0f / 32.0f)) : 1.0f;
        const float inv = (amax > 0.0f) ? (32.0f / amax) : 0.0f;
        if (tid == 0) out_scales[dst] = scale;
        uint16_t* dst16 = out_f16 + size_t(dst) * F;
#pragma unroll
        for (int p = 0; p < 6; ++p) {
            const int idx = (2 * p + half) * kHad + t;
            dst16[idx] = f16b(vals[p] * inv);
        }
    } else {
        float* dst32 = out_f32 + size_t(dst) * F;
#pragma unroll
        for (int p = 0; p < 6; ++p) {
            const int idx = (2 * p + half) * kHad + t;
            dst32[idx] = vals[p];
        }
    }
}

template <bool FUSED_PRE>
inline void launch_pf_rdna_k3_grouped(
        int max_grows, bool band8, dim3 grid, hipStream_t st,
        const uint16_t* x16_dev, const int32_t* rows_dev,
        const uint32_t* xp, const float* xs, const PfGroup* groups_dev,
        int num_groups, int routes_cap, float* z_out, bool frac = false) {
    auto go = [&](auto mr, auto b8, auto half_rate) {
        pf_rdna_k3_grouped_kernel<decltype(mr)::value, FUSED_PRE, decltype(b8)::value, decltype(half_rate)::value>
            <<<grid, 256, 0, st>>>(
            x16_dev, rows_dev, xp, xs, groups_dev, num_groups, routes_cap, z_out);
    };
    auto by_rows = [&](auto b8, auto half_rate) {
        if (max_grows <= 1) go(std::integral_constant<int, 1>{}, b8, half_rate);
        else if (max_grows <= 2) go(std::integral_constant<int, 2>{}, b8, half_rate);
        else if (max_grows <= 4) go(std::integral_constant<int, 4>{}, b8, half_rate);
        else if (max_grows <= 8) go(std::integral_constant<int, 8>{}, b8, half_rate);
        else go(std::integral_constant<int, 16>{}, b8, half_rate);
    };
    if (frac) by_rows(std::false_type{}, std::true_type{});
    else if (band8) by_rows(std::true_type{}, std::false_type{});
    else by_rows(std::false_type{}, std::false_type{});
}

// =====================================================================================================
//  Peer weighted fold + Main GPU 0 deterministic rank-ordered combine
// =====================================================================================================

__device__ __forceinline__ uint16_t pf_f32_to_bf16_bits(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) <= 0x7F800000u)
        u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ float pf_bf16_bits_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}

// 4-CU zero-PCIe clock-warmth pulse (~10 ms pure on-card MALL/VRAM dependent walk, 0 host/PCIe reads!)
// launched on `peer_warm_st` right after `peer_done_ev` so Peer GPU's remaining idle gap before next
// layer's MoE is < 8 ms (below AMD SMU's ~14 ms mclk/sclk downclock threshold) without touching PCIe!
__global__ void __launch_bounds__(256) pf_peer_clock_pulse_kernel(
        const uint4* __restrict__ buf, size_t mask,
        uint32_t* __restrict__ sink, int outer_iters) {
    size_t idx = (size_t(blockIdx.x) * 256 + threadIdx.x) & mask;
    uint32_t acc = uint32_t(idx);
    for (int outer = 0; outer < outer_iters; ++outer) {
#pragma unroll 8
        for (int k = 0; k < 64; ++k) {
            idx = (idx + 1024 + (acc & 64u)) & mask;
            const uint4 v = buf[idx];
            acc = (acc ^ v.x) * 1664525u + v.y + 1013904223u;
        }
    }
    if (acc == 0xFFFFFFFFu && sink) *sink = acc;
}

__global__ void pf_peer_fold_sum_kernel(
        const uint16_t* __restrict__ rows16, const float* __restrict__ row_scales,
        const int32_t* __restrict__ tok_slot_map, const float* __restrict__ weights,
        float* __restrict__ sum_out, uint16_t* __restrict__ sum_bf16_out,
        int m, int accumulate) {
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t = int(blockIdx.y);
    if (t >= m || j >= F) return;
    float s = accumulate ? sum_out[size_t(t) * F + j] : 0.0f;
    const size_t base = size_t(t) * Top;
#pragma unroll
    for (int k = 0; k < Top; ++k) {
        const int slot = tok_slot_map[base + k];
        if (slot >= 0) {
            const float rv = dh2f(rows16[size_t(slot) * F + j]) * row_scales[slot];
            s = fmaf(weights[base + k], rv, s);
        }
    }
    sum_out[size_t(t) * F + j] = s;
    if (sum_bf16_out) sum_bf16_out[size_t(t) * F + j] = pf_f32_to_bf16_bits(s);
}

__global__ void pf_combine_prefill_kernel(
        const float* __restrict__ parts_d, const uint8_t* __restrict__ gpu0_mask,
        const float* __restrict__ weights_d, const uint16_t* __restrict__ peer_sum_bf16_d,
        const float* __restrict__ cpu_sum_d, uint16_t* __restrict__ y16_out, int ld_y16, int m) {
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t = int(blockIdx.y);
    if (t >= m || j >= F) return;
    float s = 0.0f;
    const size_t base = size_t(t) * Top;
#pragma unroll
    for (int k = 0; k < Top; ++k) {
        if (gpu0_mask[base + k]) {
            s = fmaf(weights_d[base + k], parts_d[(base + k) * F + j], s);
        }
    }
    if (peer_sum_bf16_d) s += pf_bf16_bits_to_f32(peer_sum_bf16_d[size_t(t) * F + j]);
    if (cpu_sum_d) s += cpu_sum_d[size_t(t) * F + j];
    y16_out[size_t(t) * ld_y16 + j] = f16b(s);
}

// Scratch pointers for running a list of homogeneous K3 mul1 MoE groups on either Main or Peer.
struct MoePassScratch {
    uint16_t* wmma_x = nullptr;  // [kWmmaBatchCap, F]
    float* group_y = nullptr;    // [kWmmaBatchCap, F] (aliased with rdna z [2 * kSmallRoutesCap * 6 * F])
    uint16_t* wmma_g = nullptr;  // [kWmmaBatchCap, F]
    uint16_t* wmma_u = nullptr;  // [kWmmaBatchCap, F]
    uint16_t* wmma_h = nullptr;  // [kWmmaBatchCap, F]
    float* z_small = nullptr;    // [2 * kSmallRoutesCap * kK3Parts * F]
    float* z_down = nullptr;     // [kSmallRoutesCap * kK3Parts * F]
    uint32_t* mid_pairs = nullptr; // [kSmallRoutesCap * (F / 2)]
    float* mid_scale = nullptr;  // [kSmallRoutesCap]
};

template <bool SCALED_F16>
inline void launch_wmma_moe_batch(
        const PfGroup* groups_dev, int batch_count, int total_rows, int max_rows,
        bool band8, float clamp, const uint16_t* x16_dev,
        const int32_t* tok_rows_dev, const int32_t* dst_slots_dev,
        const MoePassScratch& sc, float* out_f32, uint16_t* out_f16, float* out_scales,
        hipStream_t st, bool frac = false) {
    const int rt = max_rows >= 48 ? 4 : (max_rows >= 24 ? 2 : 1);
    const int mb = min((max_rows + 16 * rt - 1) / (16 * rt), 32);
    const dim3 wmma_grid(unsigned(mb), unsigned(F / 256), unsigned(batch_count));

    auto run_proj = [&](int proj, const uint16_t* in_ptr, const int32_t* r_ptr, uint16_t* h_out) {
        pf_gather_h128_f16_kernel<true><<<dim3(unsigned(F / 128), unsigned(max_rows), unsigned(batch_count)), 32, 0, st>>>(
            in_ptr, r_ptr, nullptr, sc.wmma_x, F, groups_dev, proj);
        if (frac) {
            if (rt == 1)
                pf_routed_wmma_k3_kernel<1, true, 9, false, true><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
            else if (rt == 2)
                pf_routed_wmma_k3_kernel<2, true, 9, false, true><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
            else
                pf_routed_wmma_k3_kernel<4, true, 9, false, true><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
        } else if (band8) {
            if (rt == 1)
                pf_routed_wmma_k3_kernel<1, true, 9, true><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
            else if (rt == 2)
                pf_routed_wmma_k3_kernel<2, true, 9, true><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
            else
                pf_routed_wmma_k3_kernel<4, true, 9, true><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
        } else {
            if (rt == 1)
                pf_routed_wmma_k3_kernel<1, true, 9, false><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
            else if (rt == 2)
                pf_routed_wmma_k3_kernel<2, true, 9, false><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
            else
                pf_routed_wmma_k3_kernel<4, true, 9, false><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
        }
        if (h_out) {
            pf_postscale_rows_f16_kernel<true><<<dim3(unsigned(F / kHad), unsigned(max_rows), unsigned(batch_count)), kHad, 0, st>>>(
                sc.group_y, nullptr, h_out, F, groups_dev, proj);
        } else {
            pf_postscale_rows_scatter_kernel<true, SCALED_F16>
                <<<dim3(unsigned(max_rows), unsigned(batch_count), 1), 256, 0, st>>>(
                    sc.group_y, nullptr, groups_dev, dst_slots_dev, out_f32, out_f16, out_scales);
        }
    };

    run_proj(0, x16_dev, tok_rows_dev, sc.wmma_g);
    run_proj(1, x16_dev, tok_rows_dev, sc.wmma_u);
    const int64_t hidden = int64_t(total_rows) * F;
    pf_clamped_swiglu_f16_kernel<<<unsigned((hidden + 255) / 256), 256, 0, st>>>(
        sc.wmma_g, sc.wmma_u, sc.wmma_h, clamp, hidden);
    // CRITICAL: wmma_h is route-major -> pass input_rows = nullptr on down!
    run_proj(2, sc.wmma_h, nullptr, nullptr);
}

} // namespace strata::hy4p::detail
