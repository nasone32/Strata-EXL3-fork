#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::prefill {
namespace {

constexpr int N = (int) strata::core::kCompiledGeometry.n_embd,
              HC = (int) strata::core::kCompiledGeometry.hc, D = N * HC,
              LR = (int) strata::core::kCompiledGeometry.hc_lr;
constexpr int S = (int) strata::core::kCompiledGeometry.ssm_state_size,
              HK = (int) strata::core::kCompiledGeometry.ssm_k_heads,
              HV = (int) strata::core::kCompiledGeometry.ssm_v_heads,
              C = (int) strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int K_TOP = (int) strata::core::kCompiledGeometry.n_expert_used,
              NH = (int) strata::core::kCompiledGeometry.n_head,
              HD = (int) strata::core::kCompiledGeometry.head_dim,
              FF = (int) strata::core::kCompiledGeometry.n_ff;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__device__ __forceinline__ uint16_t bf_lo(float f, uint16_t hi) { return bf(f - __uint_as_float((uint32_t) hi << 16)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }

__device__ __forceinline__ uint16_t hf_sat(float f) { return hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)); }

#if defined(__HIPCC__)
__device__ int g_act_f16 = 0;
__device__ __forceinline__ uint16_t act16(float f) { return g_act_f16 ? hf_sat(f) : bf(f); }
#else
__device__ __forceinline__ uint16_t act16(float f) { return bf(f); }
#endif

__device__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "prefill %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

__global__ void gr_norm_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                               float* __restrict__ xn, uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        xn[row * N + d] = v;
        const uint16_t h = act16(v);
        xn16[row * N + d] = h;
        if (xn16_lo) xn16_lo[row * N + d] = bf_lo(v, h);
    }
}

__global__ void gr_norm_rs_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                                  float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                  uint16_t* __restrict__ xn16_lo, int64_t ldx) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    const int64_t xo = (row / HC) * ldx + (int64_t) c * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        const uint16_t h = act16(v);
        xn16[xo + d] = h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(v, h);
    }
}
__global__ void gr_mix_r_kernel(const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                                const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                int64_t T, uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float x = R[j] * rs[t * HC + c] * w[c * N + d];
        s = fmaf(x, sigm(g[j]), s);
    }
    s /= (float) HC;
    if (mixed) mixed[i] = s;
    if (mixed16) {
        const uint16_t h = act16(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}

constexpr int GRW_PER = (N + 255) / 256;
__global__ void __launch_bounds__(256) gr_write_norm_rs_kernel(float* __restrict__ R, const float* __restrict__ bo,
                                                               const float* __restrict__ inj, int64_t inj_ld,
                                                               const float* __restrict__ w, float eps,
                                                               float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                                               uint16_t* __restrict__ xn16_lo, int64_t ldx) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;
    const int64_t t = row / HC;
    const int c = (int) (row % HC);
    float* r = R + row * N;
    const int64_t xo = t * ldx + (int64_t) c * N;
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
    float v[GRW_PER];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float x = fmaf(bo[t * N + d], sc, r[d]);
        r[d] = x;
        v[k] = x;
        ss += x * x;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float x = v[k] * rs * w[c * N + d];
        const uint16_t h = act16(x);
        xn16[xo + d] = h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(x, h);
    }
}

__global__ void __launch_bounds__(256) gr_write_cvec_norm_rs_kernel(
    float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj, int64_t inj_ld,
    const float* __restrict__ v_l, const float* __restrict__ s_l, const int* __restrict__ on, int mode, int n_dirs,
    const float* __restrict__ w, float eps, float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
    uint16_t* __restrict__ xn16_lo, int64_t ldx) {
    __shared__ float sh[32];
    __shared__ float part[4][8];
    const int64_t row = blockIdx.x;
    const int64_t t = row / HC;
    const int c = (int) (row % HC);
    float* r = R + row * N;
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
    const float s = *s_l;
    const bool steer = *on != 0 && s != 0.0f;
    const bool is_proj = (mode == 0 || mode == 2);
    float x[GRW_PER];
    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float xv = fmaf(bo[t * N + d], sc, r[d]);
        x[k] = xv;
        if (steer && is_proj) {
            for (int j = 0; j < n_dirs; ++j) dot[j] = fmaf(xv, v_l[j * N + d], dot[j]);
        }
    }
    if (steer && is_proj) {
        for (int j = 0; j < n_dirs; ++j) {
            float dj = dot[j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dj += __shfl_xor_sync(0xffffffffu, dj, o);
            if ((threadIdx.x & 31) == 0) part[j][threadIdx.x >> 5] = dj;
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            for (int j = 0; j < n_dirs; ++j) {
                float p = threadIdx.x < 8 ? part[j][threadIdx.x] : 0.0f;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
                if (threadIdx.x == 0) part[j][0] = p;
            }
        }
        __syncthreads();
        for (int j = 0; j < n_dirs; ++j) {
            float dj = part[j][0];
            if (mode == 2) dj = fmaxf(0.0f, dj);
            dot[j] = dj * s;
        }
    }
    float ss = 0.0f;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        float xv = x[k];
        if (steer) {
            if (is_proj) {
                for (int j = 0; j < n_dirs; ++j) xv = fmaf(-dot[j], v_l[j * N + d], xv);
            } else {
                xv = xv + v_l[d];
            }
        }
        r[d] = xv;
        x[k] = xv;
        ss += xv * xv;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float y = x[k] * rs * w[c * N + d];
        const uint16_t h = act16(y);
        xn16[t * ldx + (int64_t) c * N + d] = h;
        if (xn16_lo) xn16_lo[t * ldx + (int64_t) c * N + d] = bf_lo(y, h);
    }
}
__global__ void gr_silu_kernel(const float* __restrict__ lo, uint16_t* __restrict__ lo16, uint16_t* __restrict__ lo16_lo,
                               int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] / (float) HC;
    const float v = x / (1.0f + __expf(-x));
    const uint16_t h = act16(v);
    lo16[i] = h;
    if (lo16_lo) lo16_lo[i] = bf_lo(v, h);
}
__global__ void gr_mix_kernel(const float* __restrict__ xn, const float* __restrict__ g, float* __restrict__ mixed,
                              uint16_t* __restrict__ mixed16, int64_t T, uint16_t* __restrict__ mixed_h,
                              uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        s = fmaf(xn[j], sigm(g[j]), s);
    }
    s /= (float) HC;
    mixed[i] = s;
    if (mixed16) {
        const uint16_t h = act16(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
__global__ void gr_write_kernel(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
                                int64_t inj_ld, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, c = (i % D) / N, d = i % N;
    R[i] = fmaf(bo[t * N + d], 2.0f * sigm(inj[t * inj_ld + c] / (float) HC), R[i]);
}
__global__ void gr_broadcast_kernel(const float* __restrict__ e, float* __restrict__ R, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, d = i % N;
    R[i] = e[t * N + d];
}

__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                 int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = sigm(ab[t * 2 * HV + HV + h]);
}

__global__ void gdn_conv_kernel(float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                                float* __restrict__ h, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = 0; t < T; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
    hist[c * 3] = v0; hist[c * 3 + 1] = v1; hist[c * 3 + 2] = v2;
}

constexpr int CONV_TILE = 64;
__global__ void gdn_conv_tiled_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                      const float* __restrict__ w, float* __restrict__ h, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
}

__global__ void gdn_conv_l2_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                   const float* __restrict__ w, float* __restrict__ h, int64_t T, float eps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
    if (blockIdx.x >= 2 * HK) return;
    __shared__ float part[16][4];
    for (int64_t tb = t0; tb < t1; tb += 16) {
        const int n = (int) (t1 - tb < 16 ? t1 - tb : 16);
        for (int j = 0; j < n; ++j) {
            const float v = h[(tb + j) * C + c];

            float sq = __fmaf_rn(v, v, __shfl_xor_sync(0xffffffffu, __fmul_rn(v, v), 16));
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
            if ((threadIdx.x & 31) == 0) part[j][threadIdx.x >> 5] = sq;
        }
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            const float ss = part[j][0] + part[j][1] + part[j][2] + part[j][3];
            h[(tb + j) * C + c] = h[(tb + j) * C + c] * rsqrtf(ss + eps);
        }
        __syncthreads();
    }
}

__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}
__global__ void gdn_l2_kernel(float* __restrict__ h, float eps) {

    const int64_t t = blockIdx.y;
    const int head = blockIdx.x;
    float* x = h + t * C + head * S;
    const float v = x[threadIdx.x];
    float sq = warp_sum(v * v);
    __shared__ float part[4];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    x[threadIdx.x] = v * rsqrtf(ss + eps);
}
constexpr int RG = 4, RPG = S / RG;
__global__ void __launch_bounds__(S * RG) gdn_rec_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                         const float* __restrict__ gate,
                                                         const float* __restrict__ beta, const float* __restrict__ z,
                                                         const float* __restrict__ gamma, float eps,
                                                         float* __restrict__ y, uint16_t* __restrict__ y16, int64_t T,
                                                         int64_t ld16) {
    __shared__ float sk[S], sq[S], red[RG][S], wsum[16];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    const float g_col = gamma[col];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col] = kv;
        __syncthreads();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sp = 0.0f;
        if (rg == 0) {
            oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
            sp = oc * oc;
        }
        sp = warp_sum(sp);
        if ((tid & 31) == 0) wsum[tid >> 5] = sp;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float v = oc * rsqrtf(ss / (float) S + eps) * g_col * sigm(z[t * HV * S + head * S + col]);
            y[t * HV * S + head * S + col] = v;
            y16[t * ld16 + head * S + col] = hf(v);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}

constexpr int CB = 32, NCB = S / CB;
__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                const float* __restrict__ gate,
                                                                const float* __restrict__ beta,
                                                                float* __restrict__ oc_out, int64_t T) {
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) oc_out[t * HV * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}

__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_pipe_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ oc_out, int64_t T) {
    constexpr int NT = CB * RG, LPT = S / NT;
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    float nq[LPT], nk[LPT], nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * C;
#pragma unroll
        for (int u = 0; u < LPT; ++u) { nq[u] = ht[qh * S + tid + u * NT]; nk[u] = ht[HK * S + qh * S + tid + u * NT]; }
        nv = ht[2 * HK * S + head * S + col];
        ng = gate[t * HV + head];
        nb = beta[t * HV + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        float cq[LPT], ck[LPT];
#pragma unroll
        for (int u = 0; u < LPT; ++u) { cq[u] = nq[u]; ck[u] = nk[u]; }
        const float cv = nv, cg = ng, cbt = nb;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < LPT; ++u) { sq[tid + u * NT] = cq[u]; sk[tid + u * NT] = ck[u]; }
        __syncthreads();
        if (t + 1 < T) fetch(t + 1);
        const float g = __expf(cg);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) oc_out[t * HV * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}
#if !defined(__HIPCC__)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define STRATA_GDN_CP_ASYNC 0
#else
#define STRATA_GDN_CP_ASYNC 1
#endif
__device__ __forceinline__ void gdn_cp4(float* smem, const float* gmem) {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *smem = *gmem;
#endif
}
__device__ __forceinline__ void gdn_cp16(float* smem, const float* gmem) {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void gdn_cp_commit() {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void gdn_cp_wait_prev() {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}
constexpr int GDN_TB = 8, VPK = HV / HK;
__global__ void __launch_bounds__(CB * RG) gdn_rec_kh_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                               const float* __restrict__ gate,
                                                               const float* __restrict__ beta,
                                                               float* __restrict__ oc_out, int64_t T) {
    constexpr int TB = GDN_TB, NT = CB * RG, QKP = S / 4, VP = CB / 4;
    __shared__ __align__(16) float sq[2][TB][S];
    __shared__ __align__(16) float sk[2][TB][S];
    __shared__ __align__(16) float sv[2][TB][VPK][CB];
    __shared__ float sg[2][TB][VPK], sb[2][TB][VPK], rkv[VPK][RG][CB], ro[VPK][RG][CB];
    const int qh = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    float s[VPK][RPG];
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        const float* base = state + ((size_t) (rg * RPG) * HV + qh + j * HK) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[j][r] = base[r * rs];
    }
    const int64_t nblk = (T + TB - 1) / TB;
    auto stage = [&](int64_t k) {
        const int bb = (int) (k & 1);
        const int64_t t0 = k * TB;
        for (int p = tid; p < TB * 2 * QKP; p += NT) {
            const int i = p / (2 * QKP), w = p % (2 * QKP), isk = w / QKP, jj = (w % QKP) * 4;
            if (t0 + i < T)
                gdn_cp16(isk ? &sk[bb][i][jj] : &sq[bb][i][jj], h + (t0 + i) * C + (isk ? HK * S : 0) + qh * S + jj);
        }
        for (int p = tid; p < TB * VPK * VP; p += NT) {
            const int i = p / (VPK * VP), w = p % (VPK * VP), j = w / VP, jj = (w % VP) * 4;
            if (t0 + i < T)
                gdn_cp16(&sv[bb][i][j][jj], h + (t0 + i) * C + 2 * HK * S + (qh + j * HK) * S + cb * CB + jj);
        }
        for (int p = tid; p < 2 * TB * VPK; p += NT) {
            const int isb = p / (TB * VPK), w = p % (TB * VPK), i = w / VPK, j = w % VPK;
            if (t0 + i < T)
                gdn_cp4(isb ? &sb[bb][i][j] : &sg[bb][i][j], (isb ? beta : gate) + (t0 + i) * HV + qh + j * HK);
        }
    };
    if (nblk > 0) stage(0);
    gdn_cp_commit();
    for (int64_t k = 0; k < nblk; ++k) {

        if (k + 1 < nblk) stage(k + 1);
        gdn_cp_commit();
        gdn_cp_wait_prev();
        __syncthreads();
        const int bb = (int) (k & 1);
        const int n = (int) ((T - k * TB) < TB ? (T - k * TB) : TB);
        for (int i = 0; i < n; ++i) {
            const int64_t t = k * TB + i;
            float kc[RPG];
#pragma unroll
            for (int r = 0; r < RPG; ++r) kc[r] = sk[bb][i][rg * RPG + r];
            float g[VPK], kv[VPK], delta[VPK], o[VPK];
#pragma unroll
            for (int j = 0; j < VPK; ++j) { g[j] = __expf(sg[bb][i][j]); kv[j] = 0.0f; o[j] = 0.0f; }
#pragma unroll
            for (int r = 0; r < RPG; ++r)
#pragma unroll
                for (int j = 0; j < VPK; ++j) kv[j] = fmaf(s[j][r], kc[r], kv[j]);
#pragma unroll
            for (int j = 0; j < VPK; ++j) rkv[j][rg][c] = kv[j];
            __syncthreads();
#pragma unroll
            for (int j = 0; j < VPK; ++j) {
                const float kv_col = rkv[j][0][c] + rkv[j][1][c] + rkv[j][2][c] + rkv[j][3][c];
                delta[j] = (sv[bb][i][j][c] - g[j] * kv_col) * sb[bb][i][j];
            }
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float qr = sq[bb][i][rg * RPG + r];
#pragma unroll
                for (int j = 0; j < VPK; ++j) {
                    s[j][r] = fmaf(g[j], s[j][r], kc[r] * delta[j]);
                    o[j] = fmaf(s[j][r], qr, o[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < VPK; ++j) ro[j][rg][c] = o[j];
            __syncthreads();
            if (rg < VPK)
                oc_out[t * HV * S + (qh + rg * HK) * S + col] =
                    (ro[rg][0][c] + ro[rg][1][c] + ro[rg][2][c] + ro[rg][3][c]) * rsqrtf((float) S);
        }
    }
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        float* base = state + ((size_t) (rg * RPG) * HV + qh + j * HK) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * rs] = s[j][r];
    }
}

bool gdn_keyhead_ok() {
    static const bool off = [] { const char* v = std::getenv("STRATA_GDN_KEYHEAD"); return v != nullptr && std::atoi(v) == 0; }();
    if (off) return false;
    static int known[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (known[dev] == 0) {
        int major = 0, sms = 0, per_sm = 0;
        const bool yes = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && major >= 8 &&
                         cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, gdn_rec_kh_kernel, CB * RG, 0) ==
                             cudaSuccess &&
                         (int64_t) per_sm * sms >= (int64_t) HK * NCB;
        if (!yes) cudaGetLastError();
        known[dev] = yes ? 1 : 2;
    }
    return known[dev] == 1;
}

constexpr int64_t kGdnChunkedMin = 128;
constexpr int GCH = 32;
constexpr int GSB = 2048;
constexpr int GDV = 16;
constexpr int GKP = S + 4;
constexpr int GTP = GCH + 1;
static_assert(GCH == 32, "gdn_chunk_prep_kernel: a lane per token of the chunk");
constexpr size_t kChunkPrepSmem = sizeof(float) * (2 * GCH * (S + 1) + 2 * GCH * GTP);
static_assert(VPK * GCH * GTP <= 2 * GCH * (S + 1), "gdn_chunk_prep_kernel: A fits where k and q were");
constexpr size_t kChunkScanSmem = sizeof(float) * (3 * GCH * GKP + VPK * (S * GDV + 3 * GCH * GDV));

__global__ void __launch_bounds__(256) gdn_chunk_prep_kernel(const float* __restrict__ h, const float* __restrict__ gate,
                                                             const float* __restrict__ beta, float* __restrict__ tm,
                                                             float* __restrict__ pm, float* __restrict__ gm, int64_t t0,
                                                             int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    float* sk = gsm;
    float* sq = sk + GCH * (S + 1);
    float* skk = sq + GCH * (S + 1);
    float* sqk = skk + GCH * GTP;
    float* sa = gsm;

    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);
    {
        constexpr int NP = GCH * S / 4 / 256;
        float4 kv[NP], qv[NP];
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            kv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + HK * S + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            float* dk = sk + t * (S + 1) + r;
            float* dq = sq + t * (S + 1) + r;
            dk[0] = kv[m].x; dk[1] = kv[m].y; dk[2] = kv[m].z; dk[3] = kv[m].w;
            dq[0] = qv[m].x; dq[1] = qv[m].y; dq[2] = qv[m].z; dq[3] = qv[m].w;
        }
    }
    __syncthreads();
    {
        constexpr int RW = GCH / 8;
        float kk[RW] = {}, qk[RW] = {};
        for (int r = 0; r < S; ++r) {
            const float ki = sk[lane * (S + 1) + r];
#pragma unroll
            for (int m = 0; m < RW; ++m) {
                kk[m] = fmaf(sk[(warp + 8 * m) * (S + 1) + r], ki, kk[m]);
                qk[m] = fmaf(sq[(warp + 8 * m) * (S + 1) + r], ki, qk[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < RW; ++m) {
            const int t = warp + 8 * m;
            skk[t * GTP + lane] = lane <= t ? kk[m] : 0.0f;
            sqk[t * GTP + lane] = lane <= t ? qk[m] : 0.0f;
        }
    }
    __syncthreads();
    if (warp >= VPK) return;
    const int vh = qh + warp * HK, i = lane;
    float* a = sa + warp * GCH * GTP;
    const float b = i < n ? beta[(tb + i) * HV + vh] : 0.0f;
    float gam = i < n ? gate[(tb + i) * HV + vh] : 0.0f;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();

    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
#pragma unroll 8
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], a[k * GTP + i], v);
        __syncwarp();
        if (i < t) a[t * GTP + i] = v;
        __syncwarp();
    }
    float* T_ = tm + ((int64_t) ch * HV + vh) * GCH * GCH;
    float* P_ = pm + ((int64_t) ch * HV + vh) * GCH * GCH;
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t);
        T_[t * GCH + i] = a[t * GTP + i];
        P_[t * GCH + i] = i <= t ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f;
    }
    gm[((int64_t) ch * HV + vh) * GCH + i] = gam;
}

__device__ __forceinline__ void gdn_pf_l2(const float* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ void gdn_cp_wait_all() {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}

template <bool FP16_STATE = false>
__global__ void __launch_bounds__(128 * VPK) gdn_chunk_scan_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                   const float* __restrict__ beta, const float* __restrict__ tm,
                                                                   const float* __restrict__ pm, const float* __restrict__ gm,
                                                                   float* __restrict__ oc_out, int64_t t0, int nch, int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    constexpr int NT = 128 * VPK, HEAD = S * GDV + 3 * GCH * GDV;
    float* kbuf = gsm;
    float* sq = kbuf + 2 * GCH * GKP;
    const int qh = blockIdx.x, c0 = blockIdx.y * GDV, j = threadIdx.x / 128, tid = threadIdx.x % 128;
    const int vh = qh + j * HK;
    float* ss = sq + GCH * GKP + j * HEAD;
    float* sy = ss + S * GDV;
    float* sd = sy + GCH * GDV;
    float* sdd = sd + GCH * GDV;
    const int rq = tid >> 2, vq = tid & 3;
    const int tt = tid >> 2, vv = 4 * vq;
    const size_t rs = (size_t) HV * S;
    auto stage_kq = [&](int64_t c_t0, int n, float* dst, bool isq) {
        for (int p = threadIdx.x; p < GCH * (S / 4); p += NT) {
            const int t = p / (S / 4), r = (p % (S / 4)) * 4;
            if (t < n) gdn_cp16(dst + t * GKP + r, h + (c_t0 + t) * C + (isq ? 0 : HK * S) + qh * S + r);
            else *reinterpret_cast<float4*>(dst + t * GKP + r) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };

    auto load_vgb = [&](int ch, int64_t c_t0, int n, float4& v4, float& gam, float& bet, float& glast) {
        v4 = tt < n ? __ldg(reinterpret_cast<const float4*>(h + (c_t0 + tt) * C + 2 * HK * S + vh * S + c0 + vv))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float* g = gm + ((int64_t) ch * HV + vh) * GCH;
        gam = __ldg(g + tt);
        glast = __ldg(g + GCH - 1);
        bet = tt < n ? __ldg(beta + (c_t0 + tt) * HV + vh) : 0.0f;
    };
    float s[4][4];
#pragma unroll
    for (int x = 0; x < 4; ++x) {
#pragma unroll
        for (int y = 0; y < 4; ++y) {
            const size_t idx = (size_t) (4 * rq + x) * rs + (size_t) vh * S + c0 + vv + y;
            if constexpr (FP16_STATE) s[x][y] = __half2float(reinterpret_cast<const __half*>(state)[idx]);
            else s[x][y] = state[idx];
        }
        *reinterpret_cast<float4*>(&ss[(4 * rq + x) * GDV + vv]) = make_float4(s[x][0], s[x][1], s[x][2], s[x][3]);
    }
    const float out_scale = rsqrtf((float) S);
    float4 v4;
    float gam, bet, glast;
    {
        const int n0 = (int) min((int64_t) GCH, T - t0);
        stage_kq(t0, n0, kbuf, false);
        stage_kq(t0, n0, sq, true);
        gdn_cp_commit();
        load_vgb(0, t0, n0, v4, gam, bet, glast);
        gdn_cp_wait_all();
        __syncthreads();
    }
    for (int ch = 0; ch < nch; ++ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        const bool more = ch + 1 < nch;
        const int64_t n_t0 = c_t0 + GCH;
        const int nn = more ? (int) min((int64_t) GCH, T - n_t0) : 0;
        const float* sk = kbuf + (ch & 1) * GCH * GKP;

        float tr[GCH], pr[GCH];
        {
            const float4* T4 = reinterpret_cast<const float4*>(tm + (((int64_t) ch * HV + vh) * GCH + tt) * GCH);
            const float4* P4 = reinterpret_cast<const float4*>(pm + (((int64_t) ch * HV + vh) * GCH + tt) * GCH);
#pragma unroll
            for (int i = 0; i < GCH / 4; ++i) {
                const float4 a = __ldg(T4 + i), b = __ldg(P4 + i);
                tr[4 * i] = a.x; tr[4 * i + 1] = a.y; tr[4 * i + 2] = a.z; tr[4 * i + 3] = a.w;
                pr[4 * i] = b.x; pr[4 * i + 1] = b.y; pr[4 * i + 2] = b.z; pr[4 * i + 3] = b.w;
            }
        }
        float4 nv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float ngam = 0.0f, nbet = 0.0f, nglast = 0.0f;
        if (more) {
            load_vgb(ch + 1, n_t0, nn, nv4, ngam, nbet, nglast);
            const int64_t f_t0 = n_t0 + GCH;
            const int t = threadIdx.x >> 3, l = threadIdx.x & 7;
            if (t < GCH && f_t0 + t < T) gdn_pf_l2(h + (f_t0 + t) * C + (l < 4 ? HK * S : 0) + qh * S + 32 * (l & 3));
            if (tid < GCH) {
                gdn_pf_l2(tm + (((int64_t) (ch + 1) * HV + vh) * GCH + tid) * GCH);
                gdn_pf_l2(pm + (((int64_t) (ch + 1) * HV + vh) * GCH + tid) * GCH);
            }
        }

        float x[4] = {0.f, 0.f, 0.f, 0.f}, qs[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int r = 0; r < S; r += 4) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sk[tt * GKP + r]);
            const float4 q4 = *reinterpret_cast<const float4*>(&sq[tt * GKP + r]);
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w}, qq[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const float4 s4 = *reinterpret_cast<const float4*>(&ss[(r + jj) * GDV + vv]);
                x[0] = fmaf(kk[jj], s4.x, x[0]); x[1] = fmaf(kk[jj], s4.y, x[1]);
                x[2] = fmaf(kk[jj], s4.z, x[2]); x[3] = fmaf(kk[jj], s4.w, x[3]);
                qs[0] = fmaf(qq[jj], s4.x, qs[0]); qs[1] = fmaf(qq[jj], s4.y, qs[1]);
                qs[2] = fmaf(qq[jj], s4.z, qs[2]); qs[3] = fmaf(qq[jj], s4.w, qs[3]);
            }
        }
        const float e = expf(gam);
        *reinterpret_cast<float4*>(&sy[tt * GDV + vv]) = make_float4(bet * (v4.x - e * x[0]), bet * (v4.y - e * x[1]),
                                                                     bet * (v4.z - e * x[2]), bet * (v4.w - e * x[3]));
        __syncthreads();
        if (more) {
            stage_kq(n_t0, nn, kbuf + ((ch + 1) & 1) * GCH * GKP, false);
            stage_kq(n_t0, nn, sq, true);
            gdn_cp_commit();
        }

        float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < GCH; ++i) {
            const float4 y4 = *reinterpret_cast<const float4*>(&sy[i * GDV + vv]);
            d[0] = fmaf(tr[i], y4.x, d[0]); d[1] = fmaf(tr[i], y4.y, d[1]);
            d[2] = fmaf(tr[i], y4.z, d[2]); d[3] = fmaf(tr[i], y4.w, d[3]);
        }
        const float f = expf(glast - gam);
        *reinterpret_cast<float4*>(&sd[tt * GDV + vv]) = make_float4(d[0], d[1], d[2], d[3]);
        *reinterpret_cast<float4*>(&sdd[tt * GDV + vv]) = make_float4(f * d[0], f * d[1], f * d[2], f * d[3]);
        __syncthreads();

        float o[4] = {e * qs[0], e * qs[1], e * qs[2], e * qs[3]};
#pragma unroll
        for (int i = 0; i < GCH; ++i) {
            const float4 d4 = *reinterpret_cast<const float4*>(&sd[i * GDV + vv]);
            o[0] = fmaf(pr[i], d4.x, o[0]); o[1] = fmaf(pr[i], d4.y, o[1]);
            o[2] = fmaf(pr[i], d4.z, o[2]); o[3] = fmaf(pr[i], d4.w, o[3]);
        }
        if (tt < n)
            *reinterpret_cast<float4*>(oc_out + (c_t0 + tt) * HV * S + vh * S + c0 + vv) =
                make_float4(o[0] * out_scale, o[1] * out_scale, o[2] * out_scale, o[3] * out_scale);

        const float gL = expf(glast);
#pragma unroll
        for (int xx = 0; xx < 4; ++xx)
#pragma unroll
            for (int y = 0; y < 4; ++y) s[xx][y] *= gL;
#pragma unroll 4
        for (int t = 0; t < GCH; ++t) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sk[t * GKP + 4 * rq]);
            const float4 d4 = *reinterpret_cast<const float4*>(&sdd[t * GDV + vv]);
            const float kx[4] = {k4.x, k4.y, k4.z, k4.w}, dy[4] = {d4.x, d4.y, d4.z, d4.w};
#pragma unroll
            for (int xx = 0; xx < 4; ++xx)
#pragma unroll
                for (int y = 0; y < 4; ++y) s[xx][y] = fmaf(kx[xx], dy[y], s[xx][y]);
        }
#pragma unroll
        for (int xx = 0; xx < 4; ++xx)
            *reinterpret_cast<float4*>(&ss[(4 * rq + xx) * GDV + vv]) = make_float4(s[xx][0], s[xx][1], s[xx][2], s[xx][3]);
        v4 = nv4; gam = ngam; bet = nbet; glast = nglast;
        gdn_cp_wait_all();
        __syncthreads();
    }
#pragma unroll
    for (int xx = 0; xx < 4; ++xx)
#pragma unroll
        for (int y = 0; y < 4; ++y) {
            const size_t idx = (size_t) (4 * rq + xx) * rs + (size_t) vh * S + c0 + vv + y;
            if constexpr (FP16_STATE) reinterpret_cast<__half*>(state)[idx] = __float2half_rn(s[xx][y]);
            else state[idx] = s[xx][y];
        }
}

float* gdn_chunk_scratch() {
    static float* bufs[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return nullptr; }
    if (bufs[dev] == nullptr) {
        const size_t n = (size_t) (GSB / GCH) * HV * (2 * GCH * GCH + GCH);
        if (cudaMalloc((void**) &bufs[dev], n * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            bufs[dev] = nullptr;
        }
    }
    return bufs[dev];
}

cudaError_t gdn_rec_chunked(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                            cudaStream_t s) {
    if (T <= 0) return cudaSuccess;
    {

        int dev = 0, major = 0, sms = 0, smem = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
            cudaGetLastError();
            return cudaErrorNotSupported;
        }

        static const bool any_sms = [] { const char* v = std::getenv("STRATA_GDN_CHUNKED"); return v != nullptr && std::atoi(v) >= 2; }();
        if (strata::cc_major_of(major) < 8 || (!any_sms && sms < HK * (S / GDV)) || (size_t) strata::smem_optin_of(smem) < kChunkScanSmem)
            return cudaErrorNotSupported;
    }
    float* scratch = gdn_chunk_scratch();
    if (scratch == nullptr) return cudaErrorMemoryAllocation;
    const int nb = (int) ((std::min<int64_t>(GSB, T) + GCH - 1) / GCH);
    const size_t tsz = (size_t) nb * HV * GCH * GCH;
    float *tm = scratch, *pm = tm + tsz, *gm = pm + tsz;
    static const bool fp16_state = [] {
        const char* e = std::getenv("STRATA_GDN_FP16_STATE");
        return !e || !*e || std::atoi(e) != 0;
    }();
    {
        static bool attrs[64] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !attrs[dev]) {
            cudaFuncSetAttribute(gdn_chunk_prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kChunkPrepSmem);
            cudaFuncSetAttribute(gdn_chunk_scan_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kChunkScanSmem);
            cudaFuncSetAttribute(gdn_chunk_scan_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kChunkScanSmem);
            attrs[dev] = true;
        }
    }
    for (int64_t t0 = 0; t0 < T; t0 += GSB) {
        const int nch = (int) ((std::min<int64_t>(GSB, T - t0) + GCH - 1) / GCH);
        gdn_chunk_prep_kernel<<<dim3((unsigned) nch, HK), 256, kChunkPrepSmem, s>>>(h, gate, beta, tm, pm, gm, t0, T);
        gdn_chunk_scan_kernel<false><<<dim3(HK, S / GDV), 128 * VPK, kChunkScanSmem, s>>>(state, h, beta, tm, pm, gm, y, t0, nch, T);
    }
    return cudaSuccess;
}
#endif
#if defined(__HIPCC__)

constexpr int HT = 4;
constexpr int QCB = 32;
constexpr int QTH = QCB * 4;
constexpr int QRS = 36;

constexpr int QPF = HT * 2 * S / 4 / QTH;
__global__ void __launch_bounds__(QTH) gdn_rec_quad_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                           const float* __restrict__ gate, const float* __restrict__ beta,
                                                           float* __restrict__ oc_out, int64_t T) {
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];
    __shared__ float sgb[2][2][HT];
    __shared__ float sv[2][HT][QCB];
    const int head = blockIdx.x / (S / QCB), cb = blockIdx.x % (S / QCB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane >> 3, cl = wave * 8 + (lane & 7), col = cb * QCB + cl;
    const int qh = head % HK;
    float s[32];
    {
        const float* base = state + ((size_t) (g * 32) * HV + head) * S + col;
#pragma unroll
        for (int r = 0; r < 32; ++r) s[r] = base[(size_t) r * HV * S];
    }
    float4 pf[QPF];
    float pv[HT], pgb = 0.0f;

    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[tt] = t < T ? h[t * C + 2 * HK * S + head * S + col] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? gate : beta)[t * HV + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int src0 = lane & 7;
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) sv[b][tt][cl] = pv[tt];
        }
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        for (int tt = 0; tt < nt; ++tt) {
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kv = fmaf(s[r], k[r], kv);
            const float p0 = __shfl_sync(0xffffffffu, kv, src0), p1 = __shfl_sync(0xffffffffu, kv, src0 + 8),
                        p2 = __shfl_sync(0xffffffffu, kv, src0 + 16), p3 = __shfl_sync(0xffffffffu, kv, src0 + 24);
            const float kv_col = p0 + p1 + p2 + p3;
            const float cvt = sv[b][tt][cl], cbt = sgb[b][1][tt];
            const float delta = (cvt - g_exp * kv_col) * cbt;
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                s[r] = fmaf(g_exp, s[r], k[r] * delta);
                o = fmaf(s[r], q[r], o);
            }
            const float o0 = __shfl_sync(0xffffffffu, o, src0), o1 = __shfl_sync(0xffffffffu, o, src0 + 8),
                        o2 = __shfl_sync(0xffffffffu, o, src0 + 16), o3 = __shfl_sync(0xffffffffu, o, src0 + 24);
            if (g == 0) oc_out[(t0 + tt) * HV * S + head * S + col] = (o0 + o1 + o2 + o3) * rs_s;
        }
    }
    {
        float* base = state + ((size_t) (g * 32) * HV + head) * S + col;
#pragma unroll
        for (int r = 0; r < 32; ++r) base[(size_t) r * HV * S] = s[r];
    }
}

__global__ void __launch_bounds__(QTH) gdn_rec_quad_pp_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                           const float* __restrict__ gate, const float* __restrict__ beta,
                                                           float* __restrict__ oc_out, int64_t T) {
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];
    __shared__ float sgb[2][2][HT];
    __shared__ float sv[2][HT][QCB];
    const int head = blockIdx.x / (S / QCB), cb = blockIdx.x % (S / QCB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane >> 3, cl = wave * 8 + (lane & 7), col = cb * QCB + cl;
    const int qh = head % HK;
    float s[32];
    {
        const float* sb = state + (size_t) head * S;
        const uint32_t voff = (uint32_t) ((g * 32) * HV * S + col);
#pragma unroll
        for (int r = 0; r < 32; ++r) s[r] = sb[(size_t) r * HV * S + voff];
    }
    float4 pf[QPF];
    float pv[HT], pgb = 0.0f;

    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[tt] = t < T ? h[t * C + 2 * HK * S + head * S + col] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? gate : beta)[t * HV + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int src0 = lane & 7;
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) sv[b][tt][cl] = pv[tt];
        }
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        auto token = [&](int tt, float (&sin)[32], float (&sout)[32]) {
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kv = fmaf(sin[r], k[r], kv);
            const float p0 = __shfl_sync(0xffffffffu, kv, src0), p1 = __shfl_sync(0xffffffffu, kv, src0 + 8),
                        p2 = __shfl_sync(0xffffffffu, kv, src0 + 16), p3 = __shfl_sync(0xffffffffu, kv, src0 + 24);
            const float kv_col = p0 + p1 + p2 + p3;
            const float cvt = sv[b][tt][cl], cbt = sgb[b][1][tt];
            const float delta = (cvt - g_exp * kv_col) * cbt;
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                sout[r] = fmaf(g_exp, sin[r], k[r] * delta);
                o = fmaf(sout[r], q[r], o);
            }
            const float o0 = __shfl_sync(0xffffffffu, o, src0), o1 = __shfl_sync(0xffffffffu, o, src0 + 8),
                        o2 = __shfl_sync(0xffffffffu, o, src0 + 16), o3 = __shfl_sync(0xffffffffu, o, src0 + 24);
            if (g == 0) oc_out[(t0 + tt) * HV * S + head * S + col] = (o0 + o1 + o2 + o3) * rs_s;
        };
        if (nt == HT) {
            float s2[32];
            token(0, s, s2);
            token(1, s2, s);
            token(2, s, s2);
            token(3, s2, s);
        } else {
            for (int tt = 0; tt < nt; ++tt) {
                float s2[32];
                token(tt, s, s2);
#pragma unroll
                for (int r = 0; r < 32; ++r) s[r] = s2[r];
            }
        }
    }
    {
        float* sb = state + (size_t) head * S;
        uint32_t voff = (uint32_t) ((g * 32) * HV * S + col);
        asm volatile("" : "+v"(voff));
#pragma unroll
        for (int r = 0; r < 32; ++r) sb[(size_t) r * HV * S + voff] = s[r];
    }
}

constexpr int C2CB = 64;
constexpr int C2PF = HT * 2 * S / 4 / QTH;
__global__ void __launch_bounds__(QTH) gdn_rec_quad2c_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                             const float* __restrict__ gate, const float* __restrict__ beta,
                                                             float* __restrict__ oc_out, int64_t T) {
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];
    __shared__ float sgb[2][2][HT];
    __shared__ float sv[2][HT][C2CB];
    const int head = blockIdx.x / (S / C2CB), cb = blockIdx.x % (S / C2CB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane >> 3, cl0 = wave * 16 + (lane & 7), cl1 = cl0 + 8;
    const int col0 = cb * C2CB + cl0, col1 = cb * C2CB + cl1;
    const int qh = head % HK;
    float s0[32], s1[32];
    {
        const float* sb = state + (size_t) head * S;
        const uint32_t voff = (uint32_t) ((g * 32) * HV * S);
#pragma unroll
        for (int r = 0; r < 32; ++r) { s0[r] = sb[(size_t) r * HV * S + voff + col0]; s1[r] = sb[(size_t) r * HV * S + voff + col1]; }
    }
    float4 pf[C2PF];
    float pv[2][HT], pgb = 0.0f;
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < C2PF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[0][tt] = t < T ? h[t * C + 2 * HK * S + head * S + col0] : 0.0f;
                pv[1][tt] = t < T ? h[t * C + 2 * HK * S + head * S + col1] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? gate : beta)[t * HV + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int src0 = lane & 7;
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) { sv[b][tt][cl0] = pv[0][tt]; sv[b][tt][cl1] = pv[1][tt]; }
        }
#pragma unroll
        for (int u = 0; u < C2PF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        for (int tt = 0; tt < nt; ++tt) {
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) { kv0 = fmaf(s0[r], k[r], kv0); kv1 = fmaf(s1[r], k[r], kv1); }
            const float a0 = __shfl_sync(0xffffffffu, kv0, src0), a1 = __shfl_sync(0xffffffffu, kv0, src0 + 8),
                        a2 = __shfl_sync(0xffffffffu, kv0, src0 + 16), a3 = __shfl_sync(0xffffffffu, kv0, src0 + 24);
            const float b0 = __shfl_sync(0xffffffffu, kv1, src0), b1 = __shfl_sync(0xffffffffu, kv1, src0 + 8),
                        b2 = __shfl_sync(0xffffffffu, kv1, src0 + 16), b3 = __shfl_sync(0xffffffffu, kv1, src0 + 24);
            const float kvc0 = a0 + a1 + a2 + a3, kvc1 = b0 + b1 + b2 + b3;
            const float cbt = sgb[b][1][tt];
            const float d0 = (sv[b][tt][cl0] - g_exp * kvc0) * cbt, d1 = (sv[b][tt][cl1] - g_exp * kvc1) * cbt;
            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                s0[r] = fmaf(g_exp, s0[r], k[r] * d0);
                s1[r] = fmaf(g_exp, s1[r], k[r] * d1);
                o0 = fmaf(s0[r], q[r], o0);
                o1 = fmaf(s1[r], q[r], o1);
            }
            const float x0 = __shfl_sync(0xffffffffu, o0, src0), x1 = __shfl_sync(0xffffffffu, o0, src0 + 8),
                        x2 = __shfl_sync(0xffffffffu, o0, src0 + 16), x3 = __shfl_sync(0xffffffffu, o0, src0 + 24);
            const float y0 = __shfl_sync(0xffffffffu, o1, src0), y1 = __shfl_sync(0xffffffffu, o1, src0 + 8),
                        y2 = __shfl_sync(0xffffffffu, o1, src0 + 16), y3 = __shfl_sync(0xffffffffu, o1, src0 + 24);
            if (g == 0) {
                oc_out[(t0 + tt) * HV * S + head * S + col0] = (x0 + x1 + x2 + x3) * rs_s;
                oc_out[(t0 + tt) * HV * S + head * S + col1] = (y0 + y1 + y2 + y3) * rs_s;
            }
        }
    }
    {
        float* sb = state + (size_t) head * S;
        uint32_t voff = (uint32_t) ((g * 32) * HV * S);
        asm volatile("" : "+v"(voff));
#pragma unroll
        for (int r = 0; r < 32; ++r) { sb[(size_t) r * HV * S + voff + col0] = s0[r]; sb[(size_t) r * HV * S + voff + col1] = s1[r]; }
    }
}

template <bool WY>
__global__ void __launch_bounds__(S) gdn_out_norm_loop_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                              float eps, float* __restrict__ y, uint16_t* __restrict__ y16,
                                                              int64_t rows, int64_t ld16) {
    __shared__ float wsum[4];
    const int col = threadIdx.x;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const size_t at = (size_t) row * S + col;
        const float oc = y[at];

        float sp = __fmaf_rn(oc, oc, __shfl_xor_sync(0xffffffffu, __fmul_rn(oc, oc), 16));
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sp = __fadd_rn(sp, __shfl_xor_sync(0xffffffffu, sp, o));
        __syncthreads();
        if ((col & 31) == 0) wsum[col >> 5] = sp;
        __syncthreads();
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float bp = oc * rsqrtf(ss / (float) S + eps) * gamma[col], sg = sigm(z[at]);
        const size_t o16 = (size_t) (row / HV) * ld16 + (size_t) (row % HV) * S + col;
        if constexpr (WY) {
            const float v = bp * sg;
            y[at] = v;
            y16[o16] = hf(v);
        } else {

            unsigned r;
            asm("v_fma_mixlo_f16 %0, %1, %2, 0" : "=v"(r) : "v"(sg), "v"(bp));
            y16[o16] = (uint16_t) r;
        }
    }
}
#endif
__global__ void __launch_bounds__(S) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                         float eps, float* __restrict__ y, uint16_t* __restrict__ y16,
                                                         int64_t ld16) {
    __shared__ float wsum[4];
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const size_t at = (size_t) t * HV * S + (size_t) head * S + col;
    const float oc = y[at];
    float sp = warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float v = oc * rsqrtf(ss / (float) S + eps) * gamma[col] * sigm(z[t * HV * S + head * S + col]);
    y16[(size_t) t * ld16 + (size_t) head * S + col] = hf(v);
}

template <int REG, int KT = 0, int KN = 0>
__global__ void route_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ wout,
                             int64_t T, int k_top = KT, int k_norm = KN) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * (REG * 32);
    float v[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) v[i] = lg[lane + i * 32];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) mx = fmaxf(mx, v[i]);
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    const float rcp = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] *= rcp; if (isnan(v[i])) v[i] = -FLT_MAX; }
    float selected = 0.0f, selected_sum = 0.0f;
    const int K = KT ? KT : k_top;
    const int KD = KN ? KN : (KT ? KT : (k_norm > 0 ? k_norm : K));
    const int KL = (KT && !KN) ? KT : (K > KD ? K : KD);
    for (int rank = 0; rank < KL; ++rank) {
        float best = v[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oi = __shfl_xor_sync(0xffffffffu, ex, m);
            if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
        }
        if ((ex & 31) == lane) {
            v[ex / 32] = -INFINITY;
            if (rank < KD) selected_sum += best;
        }
        if (rank < K && lane == 0) ids[t * K + rank] = ex;
        if (rank < K && rank == lane) selected = best;
    }
    selected_sum = fmaxf(warp_sum(selected_sum), 6.103515625e-5f);
    if (lane < K) wout[t * K + lane] = selected / selected_sum;
}

template <bool HALF>
__global__ void blob_dequant_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu16,
                                    uint16_t* __restrict__ d16) {
    constexpr size_t O_D_CODES = (size_t) 1280 * 640, O_GU_SC = O_D_CODES + (size_t) 2560 * 160,
                     O_D_SC = O_GU_SC + (size_t) 1280 * 40 * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n_gu = 1280LL * 640, n_d = 2560LL * 160;
    if (i < n_gu) {
        const int64_t row = i / 640, byte = i % 640;
        const uint8_t c = blob[row * 640 + byte];
        const uint8_t* sp = blob + O_GU_SC + (size_t) (row * 40 + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = gu16 + row * 2560 + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / 160, byte = j % 160;
        const uint8_t c = blob[O_D_CODES + row * 160 + byte];
        const uint8_t* sp = blob + O_D_SC + (size_t) (row * 10 + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = d16 + row * 640 + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    }
}
__global__ void swiglu_il_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FF) return;
    const int64_t r = i / FF, k = i % FF;
    const float g = gu[r * (2 * FF) + 2 * k], u = gu[r * (2 * FF) + 2 * k + 1];
    h16[i] = hf_sat(g / (1.0f + __expf(-g)) * u);
}
__global__ void swiglu_pair_kernel(const float* __restrict__ g, const float* __restrict__ u, uint16_t* __restrict__ h16,
                                   int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FF) return;
    const float a = g[i];
    h16[i] = hf_sat(a / (1.0f + __expf(-a)) * u[i]);
}
__global__ void gather_rows16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ src,
                                     uint16_t* __restrict__ dst, int64_t n, int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t per = width / 8;
    if (i >= n * per) return;
    const int64_t r = i / per, j = i % per;
    reinterpret_cast<uint4*>(dst)[r * per + j] = reinterpret_cast<const uint4*>(x)[(int64_t) src[r] * per + j];
}

template <int KT = 0>
__global__ void moe_combine_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                   const float* __restrict__ w, const float* __restrict__ shared,
                                   const float* __restrict__ sg, float* __restrict__ bo, int64_t T,
                                   const float* __restrict__ row_sd, int k_top = KT) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    const int K = KT ? KT : k_top;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int64_t r = slot[t * K + k];
        const float v = row_sd ? Dm[r * N + d] * row_sd[r] : Dm[r * N + d];
        s = fmaf(w[t * K + k], v, s);
    }
    bo[i] = s + shared[i] * sigm(sg[t]);
}

template <int KT>
__global__ void moe_combine4_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                    const float* __restrict__ w, const float4* __restrict__ shared,
                                    const float* __restrict__ sg, float4* __restrict__ bo, int64_t T,
                                    const float* __restrict__ row_sd) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * (N / 4)) return;
    const int64_t t = i / (N / 4), d = (i % (N / 4)) * 4;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v[KT];
    float ww[KT];
#pragma unroll
    for (int k = 0; k < KT; ++k) {
        ww[k] = w[t * KT + k];
        const int64_t r = slot[t * KT + k];
        v[k] = *reinterpret_cast<const float4*>(Dm + r * N + d);
        if (row_sd) {
            const float sd = row_sd[r];
            v[k] = make_float4(v[k].x * sd, v[k].y * sd, v[k].z * sd, v[k].w * sd);
        }
    }
#pragma unroll
    for (int k = 0; k < KT; ++k) {
        s.x = fmaf(ww[k], v[k].x, s.x); s.y = fmaf(ww[k], v[k].y, s.y);
        s.z = fmaf(ww[k], v[k].z, s.z); s.w = fmaf(ww[k], v[k].w, s.w);
    }
    const float g = sigm(sg[t]);
    const float4 sh = shared[i];
    bo[i] = make_float4(s.x + sh.x * g, s.y + sh.y * g, s.z + sh.z * g, s.w + sh.w * g);
}

__global__ void rms_rows_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t cols, int64_t ld, float eps) {
    __shared__ float sh[32];
    float* r = x + (int64_t) blockIdx.x * ld;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss += r[c] * r[c];
    const float s = rsqrtf(block_sum(ss, sh) / (float) cols + eps);
    __syncthreads();
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) r[c] = s * r[c] * w[c];
}

__global__ void rms_rows_out_kernel(const float* __restrict__ src, const float* __restrict__ w,
                                    float* __restrict__ dst, int64_t cols, int64_t src_ld, float eps) {
    __shared__ float sh[32];
    const float* r = src + (int64_t) blockIdx.x * src_ld;
    float* out = dst + (int64_t) blockIdx.x * cols;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss += r[c] * r[c];
    const float s = rsqrtf(block_sum(ss, sh) / (float) cols + eps);
    __syncthreads();
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) out[c] = s * r[c] * w[c];
}

template <bool TAB>
__global__ void rope_kernel(float* __restrict__ x, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
                            float theta_scale, float freq_scale, float corr_low, float corr_high,
                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                            strata::kernels::RopeTab rt) {
    const int64_t row = blockIdx.x;
    const int pair = threadIdx.x;
    const int64_t t = row / heads, h = row % heads;
    float* p = x + t * ld + h * dim;
    float c, s;
    if (!(TAB && strata::kernels::rope_tab_cs(rt, strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair, c,
                                              s))) {
        const float theta_extrap =
            (float) strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
        strata::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                           pair, c, s);
    }
    const float a = p[pair], b = p[pair + 32];
    p[pair] = a * c - b * s;
    p[pair + 32] = a * s + b * c;
}
__global__ void split_q_kernel(const float* __restrict__ qf, float* __restrict__ q, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * NH * HD) return;
    const int64_t t = i / (NH * HD), h = (i / HD) % NH, d = i % HD;
    q[i] = qf[t * NH * (2 * HD) + h * (2 * HD) + d];
}
__global__ void gate_attn_kernel(const float* __restrict__ a, const float* __restrict__ qf, uint16_t* __restrict__ o16,
                                 int64_t T, int64_t ld16) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * NH * HD) return;
    const int64_t t = i / (NH * HD), h = (i / HD) % NH, d = i % HD;
    o16[t * ld16 + h * HD + d] = hf(a[i] * (1.0f / (1.0f + expf(-qf[t * NH * (2 * HD) + h * (2 * HD) + HD + d]))));
}

__global__ void kv_append_kernel(const float* __restrict__ K, const float* __restrict__ V, int64_t pos0,
                                 const int32_t* __restrict__ table, int64_t page_size, uint16_t* k_pool,
                                 uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                 strata::kernels::KvHostPools host, strata::kernels::KvHostPools stage) {
    const int64_t t = blockIdx.x;
    const int kvh = blockIdx.y, g = blockIdx.z >> 1;
    const bool is_v = (blockIdx.z & 1) != 0;
    const int d = g * 64 + threadIdx.x;
    const float x = (is_v ? V : K)[t * 512 + kvh * 256 + d];
    const int64_t pos = pos0 + t;
    const int64_t page = table[pos / page_size];
    const int64_t row = (page * 2 + kvh) * page_size + pos % page_size;
    const int64_t row_id = ((pos / page_size) * 2 + kvh) * page_size + pos % page_size;
    if (k_pool != nullptr) {
        const uint16_t h = hf(x);
        if (page >= 0) (is_v ? v_pool : k_pool)[row * 256 + d] = h;
        if (host.k_pool != nullptr) (is_v ? host.v_pool : host.k_pool)[row_id * 256 + d] = h;
        if (stage.k_pool != nullptr) (is_v ? stage.v_pool : stage.k_pool)[row_id * 256 + d] = h;
        return;
    }
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float wm[2];
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(wm[0], wm[1]);
    const uint16_t sb = hf(amax / 127.0f);
    const float sf = __half2float(__ushort_as_half(sb));
    int q = 0;
    if (sf > 0.0f) { q = __float2int_rn(x / sf); q = q < -127 ? -127 : (q > 127 ? 127 : q); }
    if (page >= 0) {
        (is_v ? v_q : k_q)[row * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? v_scale : k_scale)[row * 4 + g] = sb;
    }
    if (host.k_q != nullptr) {
        (is_v ? host.v_q : host.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? host.v_scale : host.k_scale)[row_id * 4 + g] = sb;
    }
    if (stage.k_q != nullptr) {
        (is_v ? stage.v_q : stage.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? stage.v_scale : stage.k_scale)[row_id * 4 + g] = sb;
    }
}
__global__ void to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = hf(x[i]);
}
__global__ void round_f16_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __half2float(__float2half_rn(x[i]));
}
__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, uint16_t* __restrict__ ylo,
                               int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const uint16_t h = act16(x[i]);
        y[i] = h;
        if (ylo) ylo[i] = bf_lo(x[i], h);
    }
}

#if defined(__HIPCC__)
typedef __bf16 um_b16 __attribute__((ext_vector_type(16)));
typedef __bf16 um_b8 __attribute__((ext_vector_type(8)));
typedef float um_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ um_f8 um_wmma(um_b16 a, um_b16 b, um_f8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int hi = (threadIdx.x >> 4) & 1;
    uint32_t au[8], bu[8];
    __builtin_memcpy(au, &a, sizeof(au));
    __builtin_memcpy(bu, &b, sizeof(bu));
    const uint32_t a4[4] = {hi ? au[4] : au[0], hi ? au[5] : au[1], hi ? au[6] : au[2], hi ? au[7] : au[3]};
    const uint32_t b4[4] = {hi ? bu[4] : bu[0], hi ? bu[5] : bu[1], hi ? bu[6] : bu[2], hi ? bu[7] : bu[3]};
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
        __builtin_bit_cast(um_b8, a4), __builtin_bit_cast(um_b8, b4), c);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void) a; (void) b; return c;
#endif
}
constexpr int UM_T = 128, UM_D = 16, UM_LD = LR + 8;
__device__ __forceinline__ um_b16 um_frag(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(um_b16, w);
}

__global__ void __launch_bounds__(256) gr_upmix_kernel(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ wu,
                                                       const float* __restrict__ R, const float* __restrict__ rs,
                                                       const float* __restrict__ w, float* __restrict__ mixed,
                                                       uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h,
                                                       int64_t T) {
    __shared__ __align__(16) uint16_t sB[HC * UM_D][UM_LD];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;

    const int64_t t0 = (int64_t) blockIdx.y * UM_T + 16 * wave;
    const int d0 = blockIdx.x * UM_D;
    for (int i = tid; i < HC * UM_D * (LR / 8); i += 256) {
        const int rr = i / (LR / 8), q = i % (LR / 8);
        const int c = rr / UM_D, dd = rr % UM_D;
        *reinterpret_cast<uint4*>(&sB[rr][8 * q]) = *reinterpret_cast<const uint4*>(wu + (size_t) (c * N + d0 + dd) * LR + 8 * q);
    }
    __syncthreads();
    if (t0 >= T) return;
    const int64_t ta = t0 + l16 < T ? t0 + l16 : T - 1;
    const uint16_t* arow = lo16 + ta * LR;
    um_f8 acc[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) acc[c] = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ks = 0; ks < LR; ks += 16) {
        const um_b16 a = um_frag(arow + ks);
#pragma unroll
        for (int c = 0; c < HC; ++c) acc[c] = um_wmma(a, um_frag(&sB[c * UM_D + l16][ks]), acc[c]);
    }
    const int d = d0 + l16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t t = t0 + strata::kernels::rdna_wmma_row(i, hi);
        if (t >= T) continue;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float x = R[t * D + c * N + d] * rs[t * HC + c] * w[c * N + d];
            s = fmaf(x, sigm(acc[c][i]), s);
        }
        s /= (float) HC;
        mixed[t * N + d] = s;
        if (mixed16) mixed16[t * N + d] = act16(s);
        if (mixed_h) mixed_h[t * N + d] = hf(s);
    }
}

constexpr int kWyChunk = 64;
constexpr int kWyKktPitch = 68;
constexpr int kWyKktTmp = 36;
constexpr int kWyScanKP = 132;
constexpr int kWyScanCP = 68;

__device__ __forceinline__ uint16_t wy_bf16_away(float x) {
    return (uint16_t) ((__float_as_uint(x) + 0x8000u) >> 16);
}
__device__ __forceinline__ uint32_t wy_bf16x2_away(float a, float b) {
    return __builtin_amdgcn_perm(__float_as_uint(b) + 0x8000u, __float_as_uint(a) + 0x8000u, 0x07060302u);
}
__device__ __forceinline__ float wy_bf16_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

__device__ __forceinline__ void wy_store_col16(uint16_t* __restrict__ dst, const float (&v)[8], int hi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    *reinterpret_cast<uint4*>(dst + 8 * hi) = make_uint4(
        wy_bf16x2_away(v[0], v[1]), wy_bf16x2_away(v[2], v[3]),
        wy_bf16x2_away(v[4], v[5]), wy_bf16x2_away(v[6], v[7]));
#else
    const uint32_t p0 = wy_bf16x2_away(v[0], v[1]);
    const uint32_t p1 = wy_bf16x2_away(v[2], v[3]);
    const uint32_t p2 = wy_bf16x2_away(v[4], v[5]);
    const uint32_t p3 = wy_bf16x2_away(v[6], v[7]);
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, p0, 16, 32);
    const uint32_t q1 = __shfl_xor_sync(0xffffffffu, p1, 16, 32);
    const uint32_t q2 = __shfl_xor_sync(0xffffffffu, p2, 16, 32);
    const uint32_t q3 = __shfl_xor_sync(0xffffffffu, p3, 16, 32);
    if (hi == 0) {

        *reinterpret_cast<uint4*>(dst) = make_uint4(
            __builtin_amdgcn_perm(q0, p0, 0x05040100u),
            __builtin_amdgcn_perm(q0, p0, 0x07060302u),
            __builtin_amdgcn_perm(q1, p1, 0x05040100u),
            __builtin_amdgcn_perm(q1, p1, 0x07060302u));
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(
            __builtin_amdgcn_perm(q2, p2, 0x05040100u),
            __builtin_amdgcn_perm(q2, p2, 0x07060302u),
            __builtin_amdgcn_perm(q3, p3, 0x05040100u),
            __builtin_amdgcn_perm(q3, p3, 0x07060302u));
    }
#endif
}
__device__ __forceinline__ um_b16 wy_frag_col(const uint16_t* p, int stride) {
    uint16_t tmp[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) tmp[i] = p[i * stride];
    return __builtin_bit_cast(um_b16, tmp);
}
__device__ __forceinline__ void wy_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__global__ void __launch_bounds__(128) gdn_wy_kkt_solve_kernel(
        const float* __restrict__ h_in, const float* __restrict__ gate, const float* __restrict__ beta,
        uint16_t* __restrict__ q_bf16, uint16_t* __restrict__ k_bf16,
        uint16_t* __restrict__ a_out, float* __restrict__ gcs_out, int64_t T) {
    constexpr int R = HV / HK;
    __shared__ __align__(16) uint16_t sK[kWyChunk][kWyScanKP];
    __shared__ __align__(16) uint16_t sA[kWyChunk][kWyKktPitch];
    __shared__ __align__(16) uint16_t sT[32][kWyKktTmp];
    __shared__ float sg[kWyChunk], sb[kWyChunk];
    const int ch = (int) blockIdx.x, qh = (int) blockIdx.y;
    const int tid = (int) threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int c = lane & 15, hi = lane >> 4;
    const int64_t t0 = (int64_t) ch * kWyChunk;
    const int rows = (int) min((int64_t) kWyChunk, T - t0);
    if (rows <= 0) return;

    {
        uint4* za = reinterpret_cast<uint4*>(&sA[0][0]);
        for (int i = tid; i < (int) (sizeof(sA) / 16); i += 128) za[i] = make_uint4(0u, 0u, 0u, 0u);
        for (int idx = tid; idx < kWyChunk * (S / 4); idx += 128) {
            const int r = idx / (S / 4), d4 = (idx % (S / 4)) * 4;
            uint16_t q4[4] = {0, 0, 0, 0}, k4[4] = {0, 0, 0, 0};
            if (r < rows) {
                const float* row_h = h_in + (t0 + r) * C;
                const float4 qf = *reinterpret_cast<const float4*>(row_h + qh * S + d4);
                const float4 kf = *reinterpret_cast<const float4*>(row_h + HK * S + qh * S + d4);
                q4[0] = wy_bf16_away(qf.x); q4[1] = wy_bf16_away(qf.y);
                q4[2] = wy_bf16_away(qf.z); q4[3] = wy_bf16_away(qf.w);
                k4[0] = wy_bf16_away(kf.x); k4[1] = wy_bf16_away(kf.y);
                k4[2] = wy_bf16_away(kf.z); k4[3] = wy_bf16_away(kf.w);
                const size_t qk_off = ((size_t) (t0 + r) * HK + qh) * S + d4;
                *reinterpret_cast<uint2*>(q_bf16 + qk_off) = *reinterpret_cast<const uint2*>(q4);
                *reinterpret_cast<uint2*>(k_bf16 + qk_off) = *reinterpret_cast<const uint2*>(k4);
            }
            *reinterpret_cast<uint2*>(&sK[r][d4]) = *reinterpret_cast<const uint2*>(k4);
        }
    }
    __syncthreads();

    um_f8 P[3];
    int tm[3], tn[3];
    const int ntiles = wave < 2 ? 3 : 2;
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int ti = wave + 4 * s;
        tm[s] = ti < 4 ? 0 : (ti < 7 ? 1 : (ti < 9 ? 2 : 3));
        tn[s] = tm[s] + ti - (4 * tm[s] - (tm[s] * (tm[s] - 1)) / 2);
        P[s] = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (ti < 10) {
            const uint16_t* ra = &sK[16 * tm[s] + c][0];
            const uint16_t* rb = &sK[16 * tn[s] + c][0];
#pragma unroll
            for (int sk = 0; sk < 8; ++sk) P[s] = um_wmma(um_frag(ra + 16 * sk), um_frag(rb + 16 * sk), P[s]);
        }
    }

    for (int hh = 0; hh < R; ++hh) {
        const int vh = qh + hh * HK;
        if (tid < kWyChunk) {
            float gv = (tid < rows) ? gate[(t0 + tid) * HV + vh] : 0.0f;
            const float bv = (tid < rows) ? beta[(t0 + tid) * HV + vh] : 0.0f;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float u = __shfl_up_sync(0xffffffffu, gv, o);
                if (lane >= o) gv += u;
            }
            sg[tid] = gv;
            sb[tid] = bv;
        }
        __syncthreads();
        if (tid >= 32 && tid < kWyChunk) sg[tid] += sg[31];
        __syncthreads();
        if (tid < rows) gcs_out[(t0 + tid) * HV + vh] = sg[tid];

#pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < ntiles) {
                const int i = 16 * tn[s] + c;
                const bool live = i < rows;
                const float bi = live ? sb[i] : 0.0f;
                const float gi = live ? sg[i] : 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int j = 16 * tm[s] + strata::kernels::rdna_wmma_row(e, hi);
                    const float val = (live && i > j && j < rows) ? (bi * __expf(gi - sg[j])) * P[s][e] : 0.0f;
                    sA[i][j] = wy_bf16_away(val);
                }
            }
        }
        __syncthreads();

        {
            const int p = wave;
            float d[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < i; ++j) acc = fmaf(wy_bf16_f32(sA[16 * p + i][16 * p + j]), d[j], acc);
                d[i] = (i == c ? 1.0f : 0.0f) - acc;
            }
            if (lane < 16) {
#pragma unroll
                for (int i = 0; i < 16; ++i) sA[16 * p + i][16 * p + c] = wy_bf16_away(d[i]);
            }
        }
        __syncthreads();

        if (wave < 2) {
            const int r0 = 32 * wave;
            const um_f8 X = um_wmma(um_frag(&sA[r0 + 16 + c][r0]),
                                    wy_frag_col(&sA[r0][r0 + c], kWyKktPitch),
                                    um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
#pragma unroll
            for (int e = 0; e < 8; ++e) sT[16 * wave + c][strata::kernels::rdna_wmma_row(e, hi)] = wy_bf16_away(X[e]);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
            const um_f8 Y = um_wmma(um_frag(&sA[r0 + 16 + c][r0 + 16]),
                                    um_frag(&sT[16 * wave + c][0]),
                                    um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
#pragma unroll
            for (int e = 0; e < 8; ++e) sA[r0 + 16 + strata::kernels::rdna_wmma_row(e, hi)][r0 + c] = wy_bf16_away(-Y[e]);
        }
        __syncthreads();

        {
            const int mt = wave >> 1, nt = wave & 1;
            um_f8 Y{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int sk = 0; sk < 2; ++sk)
                Y = um_wmma(um_frag(&sA[32 + 16 * mt + c][16 * sk]),
                            wy_frag_col(&sA[16 * sk][16 * nt + c], kWyKktPitch), Y);
#pragma unroll
            for (int e = 0; e < 8; ++e) sT[16 * nt + c][16 * mt + strata::kernels::rdna_wmma_row(e, hi)] = wy_bf16_away(Y[e]);
            __syncthreads();
            um_f8 Z{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int sk = 0; sk < 2; ++sk)
                Z = um_wmma(um_frag(&sA[32 + 16 * mt + c][32 + 16 * sk]),
                            um_frag(&sT[16 * nt + c][16 * sk]), Z);
#pragma unroll
            for (int e = 0; e < 8; ++e) sA[32 + 16 * mt + strata::kernels::rdna_wmma_row(e, hi)][16 * nt + c] = wy_bf16_away(-Z[e]);
        }
        __syncthreads();

        for (int idx = tid; idx < rows * (kWyChunk / 8); idx += 128) {
            const int r = idx / (kWyChunk / 8), q8 = (idx % (kWyChunk / 8)) * 8;
            *reinterpret_cast<uint4*>(a_out + ((t0 + r) * HV + vh) * kWyChunk + q8) =
                *reinterpret_cast<const uint4*>(&sA[r][q8]);
        }
        __syncthreads();
    }
}

struct WyScanLds {
    uint16_t k[kWyChunk][kWyScanKP];
    uint16_t a[kWyChunk][kWyScanCP];
    uint16_t s[kWyChunk][kWyScanKP];
    uint16_t w[kWyChunk][kWyScanCP];
    uint16_t d[kWyChunk][kWyScanCP];
    float ge[kWyChunk], gv[kWyChunk], rs[kWyChunk], bt[kWyChunk];
};
static_assert(sizeof(WyScanLds) == 60928, "WY scan LDS must fit in 64 KiB");

template <bool FP16_STATE>
__global__ void __launch_bounds__(256) gdn_wy_chunk_scan_kernel(
        float* __restrict__ state, const float* __restrict__ h_in,
        const uint16_t* __restrict__ q_bf16, const uint16_t* __restrict__ k_bf16,
        const uint16_t* __restrict__ a_mat, const float* __restrict__ gcs,
        const float* __restrict__ beta, float* __restrict__ y_out, int64_t T) {
    __shared__ __align__(16) WyScanLds L;
    const int bv = (int) blockIdx.x, vh = (int) blockIdx.y;
    const int v0 = 64 * bv;
    const int qh = vh % HK;
    const int tid = (int) threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int c = lane & 15, hi = lane >> 4;
    const int mt = wave >> 1;
    const int ntb = 2 * (wave & 1);
    const int kt0 = 2 * (wave >> 1);
    const int vt0 = 2 * (wave & 1);
    const size_t st_stride = (size_t) HV * S;
    const float scale = rsqrtf((float) S);

    um_f8 St[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int KT = kt0 + (t >> 1), VT = vt0 + (t & 1);
        const int vv = 16 * VT + c;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int kk = 16 * KT + strata::kernels::rdna_wmma_row(e, hi);
            const size_t idx = (size_t) kk * st_stride + (size_t) vh * S + (v0 + vv);
            const float val = FP16_STATE ? __half2float(reinterpret_cast<const __half*>(state)[idx]) : state[idx];
            St[t][e] = val;
            L.s[vv][kk] = wy_bf16_away(val);
        }
    }
    wy_lds_sync();

    const size_t qk_pitch = (size_t) HK * S;
    uint4 pk[4];
    uint2 pv[4];
    float pg = 0.0f, pb = 0.0f, pgl = 0.0f;
    auto stage_load = [&](int64_t cs) {
        const int nv = (int) min((int64_t) kWyChunk, T - cs);
        const int lm = nv - 1;
        pgl = gcs[(cs + lm) * HV + vh];
        if (tid < kWyChunk) {
            pg = (tid < nv) ? gcs[(cs + tid) * HV + vh] : 0.0f;
            pb = (tid < nv) ? beta[(cs + tid) * HV + vh] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + 256 * u;
            const int r = min(i >> 4, lm), sg8 = i & 15;
            pk[u] = *reinterpret_cast<const uint4*>(
                k_bf16 + (size_t) (cs + r) * qk_pitch + (size_t) qh * S + 8 * sg8);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + 256 * u;
            const int r = min(i >> 4, lm), d4 = (i & 15) * 4;
            const float4 vf = *reinterpret_cast<const float4*>(
                h_in + (cs + r) * C + 2 * HK * S + vh * S + v0 + d4);
            pv[u] = make_uint2(wy_bf16x2_away(vf.x, vf.y), wy_bf16x2_away(vf.z, vf.w));
        }
    };
    if (T > 0) stage_load(0);
    wy_lds_sync();

    for (int64_t c0 = 0; c0 < T; c0 += kWyChunk) {
        const int nval = (int) min((int64_t) kWyChunk, T - c0);
        const int lim = nval - 1;
        const float gl = pgl;

#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + 256 * u;
            const int r = i >> 4, sg8 = i & 15;
            *reinterpret_cast<uint4*>(&L.k[r][8 * sg8]) = pk[u];
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + 256 * u;
            const int r = i >> 4, d4 = (i & 15) * 4;
            *reinterpret_cast<uint2*>(&L.d[r][d4]) = pv[u];
        }
        if (tid < kWyChunk) {
            const bool ok = tid < nval;
            L.bt[tid] = pb;
            L.ge[tid] = __expf(pg);
            L.gv[tid] = ok ? __expf(gl - pg) : 0.0f;
            L.rs[tid] = pg;
        }
        if (c0 + kWyChunk < T) stage_load(c0 + kWyChunk);
        wy_lds_sync();

        const int qi = min(16 * mt + c, lim);
        const uint16_t* qrow = q_bf16 + (size_t) (c0 + qi) * qk_pitch + (size_t) qh * S;
        um_f8 U[2] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
        um_f8 O[2] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
        um_f8 P[2] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
#pragma unroll 1
        for (int sk = 0; sk < 8; ++sk) {
            const um_b16 fq = um_frag(qrow + 16 * sk);
            const um_b16 fk = um_frag(&L.k[16 * mt + c][16 * sk]);
            {
                const um_b16 fs0 = um_frag(&L.s[16 * ntb + c][16 * sk]);
                U[0] = um_wmma(fk, fs0, U[0]);
                O[0] = um_wmma(fs0, fq, O[0]);
            }
            {
                const um_b16 fs1 = um_frag(&L.s[16 * (ntb + 1) + c][16 * sk]);
                U[1] = um_wmma(fk, fs1, U[1]);
                O[1] = um_wmma(fs1, fq, O[1]);
            }
            P[0] = um_wmma(um_frag(&L.k[16 * ntb + c][16 * sk]), fq, P[0]);
            P[1] = um_wmma(um_frag(&L.k[16 * (ntb + 1) + c][16 * sk]), fq, P[1]);
        }

        const float og = scale * L.ge[16 * mt + c];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int e = 0; e < 8; ++e) O[i][e] *= og;

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vv = 16 * (ntb + i) + c;
            float wv[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = 16 * mt + strata::kernels::rdna_wmma_row(e, hi);
                wv[e] = L.bt[t] * (wy_bf16_f32(L.d[t][vv]) - L.ge[t] * U[i][e]);
            }
            wy_store_col16(&L.w[vv][16 * mt], wv, hi);
        }
        {
            const int ii = 16 * mt + c;
            const float ri = L.rs[ii];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float av[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int j = 16 * (ntb + i) + strata::kernels::rdna_wmma_row(e, hi);
                    av[e] = (j <= ii) ? P[i][e] * (scale * __expf(fminf(ri - L.rs[j], 0.0f))) : 0.0f;
                }
                wy_store_col16(&L.a[ii][16 * (ntb + i)], av, hi);
            }
        }
        wy_lds_sync();

        {
            const int ai = min(16 * mt + c, lim);
            const uint16_t* arow = a_mat + ((size_t) (c0 + ai) * HV + vh) * kWyChunk;
            um_f8 Vp[2] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
#pragma unroll
            for (int sk = 0; sk < 4; ++sk) {
                const um_b16 fa = um_frag(arow + 16 * sk);
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    Vp[i] = um_wmma(fa, um_frag(&L.w[16 * (ntb + i) + c][16 * sk]), Vp[i]);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int vv = 16 * (ntb + i) + c;
                float dv[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) dv[e] = Vp[i][e];
                wy_store_col16(&L.d[vv][16 * mt], dv, hi);
            }
        }
        wy_lds_sync();

#pragma unroll
        for (int sk = 0; sk < 4; ++sk) {
            const um_b16 fa = um_frag(&L.a[16 * mt + c][16 * sk]);
#pragma unroll
            for (int i = 0; i < 2; ++i)
                O[i] = um_wmma(um_frag(&L.d[16 * (ntb + i) + c][16 * sk]), fa, O[i]);
        }
        {
            const int ti = 16 * mt + c;
            if (ti < nval) {
                float* yp = y_out + ((c0 + ti) * HV + vh) * S + v0;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        yp[16 * (ntb + i) + strata::kernels::rdna_wmma_row(e, hi)] = O[i][e];
                }
            }
        }

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vv = 16 * (ntb + i) + c;
            float wv[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = 16 * mt + strata::kernels::rdna_wmma_row(e, hi);
                wv[e] = wy_bf16_f32(L.d[vv][t]) * L.gv[t];
            }
            wy_store_col16(&L.w[vv][16 * mt], wv, hi);
        }
        wy_lds_sync();
        const float ec = __expf(gl);
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) St[t][e] *= ec;
#pragma unroll 1
        for (int sk = 0; sk < 4; ++sk) {
            const um_b16 fv0 = um_frag(&L.w[16 * vt0 + c][16 * sk]);
            const um_b16 fv1 = um_frag(&L.w[16 * (vt0 + 1) + c][16 * sk]);
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const um_b16 fk = wy_frag_col(&L.k[16 * sk][16 * (kt0 + kt) + c], kWyScanKP);
                St[2 * kt + 0] = um_wmma(fk, fv0, St[2 * kt + 0]);
                St[2 * kt + 1] = um_wmma(fk, fv1, St[2 * kt + 1]);
            }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int KT = kt0 + (t >> 1), VT = vt0 + (t & 1);
            const int vv = 16 * VT + c;
            float sv[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) sv[e] = St[t][e];
            wy_store_col16(&L.s[vv][16 * KT], sv, hi);
        }
        wy_lds_sync();
    }

#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int KT = kt0 + (t >> 1), VT = vt0 + (t & 1);
        const int vv = 16 * VT + c;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int kk = 16 * KT + strata::kernels::rdna_wmma_row(e, hi);
            const size_t idx = (size_t) kk * st_stride + (size_t) vh * S + (v0 + vv);
            if constexpr (FP16_STATE) reinterpret_cast<__half*>(state)[idx] = __float2half_rn(St[t][e]);
            else state[idx] = St[t][e];
        }
    }
}

struct WyScanLds32 {
    uint16_t k[kWyChunk][kWyScanKP];
    union {
        uint16_t s[32][kWyScanKP];
        uint16_t a[kWyChunk][kWyScanCP];
    } SA;
    union {
        uint16_t v_in[kWyChunk][36];
        uint16_t w[32][kWyScanCP];
        uint16_t d[32][kWyScanCP];
    } VWD;
    float ge[kWyChunk], gv[kWyChunk], rs[kWyChunk], bt[kWyChunk];
};
static_assert(sizeof(WyScanLds32) == 31232, "2-CTA/WGP WY scan LDS must fit in <= 32 KiB");

template <bool FP16_STATE>
__global__ void __launch_bounds__(128) gdn_wy_chunk_scan_32_kernel(
        float* __restrict__ state, const float* __restrict__ h_in,
        const uint16_t* __restrict__ q_bf16, const uint16_t* __restrict__ k_bf16,
        const uint16_t* __restrict__ a_mat, const float* __restrict__ gcs,
        const float* __restrict__ beta, float* __restrict__ y_out, int64_t T) {
    __shared__ __align__(16) WyScanLds32 L;
    const int bv = (int) blockIdx.x, vh = (int) blockIdx.y;
    const int v0 = 32 * bv;
    const int qh = vh % HK;
    const int tid = (int) threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int c = lane & 15, hi = lane >> 4;
    const int mt = wave;
    const int kt0 = 2 * wave;
    const size_t st_stride = (size_t) HV * S;
    const float scale = rsqrtf((float) S);

    um_f8 St[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int KT = kt0 + (t >> 1), VT = t & 1;
        const int vv = 16 * VT + c;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int kk = 16 * KT + strata::kernels::rdna_wmma_row(e, hi);
            const size_t idx = (size_t) kk * st_stride + (size_t) vh * S + (v0 + vv);
            const float val = FP16_STATE ? __half2float(reinterpret_cast<const __half*>(state)[idx]) : state[idx];
            St[t][e] = val;
            L.SA.s[vv][kk] = wy_bf16_away(val);
        }
    }
    wy_lds_sync();

    const size_t qk_pitch = (size_t) HK * S;
    uint4 pk[8];
    uint2 pv[4];
    float pg = 0.0f, pb = 0.0f, pgl = 0.0f;
    auto stage_load = [&](int64_t cs) {
        const int nv = (int) min((int64_t) kWyChunk, T - cs);
        const int lm = nv - 1;
        pgl = gcs[(cs + lm) * HV + vh];
        if (tid < kWyChunk) {
            pg = (tid < nv) ? gcs[(cs + tid) * HV + vh] : 0.0f;
            pb = (tid < nv) ? beta[(cs + tid) * HV + vh] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + 128 * u;
            const int r = min(i >> 4, lm), sg8 = i & 15;
            pk[u] = *reinterpret_cast<const uint4*>(
                k_bf16 + (size_t) (cs + r) * qk_pitch + (size_t) qh * S + 8 * sg8);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + 128 * u;
            const int r = min(i >> 3, lm), d4 = (i & 7) * 4;
            const float4 vf = *reinterpret_cast<const float4*>(
                h_in + (cs + r) * C + 2 * HK * S + vh * S + v0 + d4);
            pv[u] = make_uint2(wy_bf16x2_away(vf.x, vf.y), wy_bf16x2_away(vf.z, vf.w));
        }
    };
    if (T > 0) stage_load(0);
    wy_lds_sync();

    for (int64_t c0 = 0; c0 < T; c0 += kWyChunk) {
        const int nval = (int) min((int64_t) kWyChunk, T - c0);
        const int lim = nval - 1;
        const float gl = pgl;

#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + 128 * u;
            const int r = i >> 4, sg8 = i & 15;
            *reinterpret_cast<uint4*>(&L.k[r][8 * sg8]) = pk[u];
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + 128 * u;
            const int r = i >> 3, d4 = (i & 7) * 4;
            *reinterpret_cast<uint2*>(&L.VWD.v_in[r][d4]) = pv[u];
        }
        if (tid < kWyChunk) {
            const bool ok = tid < nval;
            L.bt[tid] = pb;
            L.ge[tid] = __expf(pg);
            L.gv[tid] = ok ? __expf(gl - pg) : 0.0f;
            L.rs[tid] = pg;
        }
        if (c0 + kWyChunk < T) stage_load(c0 + kWyChunk);
        wy_lds_sync();

        const int qi = min(16 * mt + c, lim);
        const uint16_t* qrow = q_bf16 + (size_t) (c0 + qi) * qk_pitch + (size_t) qh * S;
        um_f8 U[2] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
        um_f8 O[2] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
        um_f8 P[4] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f},
                      {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
#pragma unroll 1
        for (int sk = 0; sk < 8; ++sk) {
            const um_b16 fq = um_frag(qrow + 16 * sk);
            const um_b16 fk = um_frag(&L.k[16 * mt + c][16 * sk]);
            {
                const um_b16 fs0 = um_frag(&L.SA.s[0 + c][16 * sk]);
                U[0] = um_wmma(fk, fs0, U[0]);
                O[0] = um_wmma(fs0, fq, O[0]);
            }
            {
                const um_b16 fs1 = um_frag(&L.SA.s[16 + c][16 * sk]);
                U[1] = um_wmma(fk, fs1, U[1]);
                O[1] = um_wmma(fs1, fq, O[1]);
            }
#pragma unroll
            for (int jt = 0; jt < 4; ++jt) {
                if (jt <= mt) P[jt] = um_wmma(um_frag(&L.k[16 * jt + c][16 * sk]), fq, P[jt]);
            }
        }

        const float og = scale * L.ge[16 * mt + c];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int e = 0; e < 8; ++e) O[i][e] *= og;

        float wv_tmp[2][8];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vv = 16 * i + c;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = 16 * mt + strata::kernels::rdna_wmma_row(e, hi);
                wv_tmp[i][e] = L.bt[t] * (wy_bf16_f32(L.VWD.v_in[t][vv]) - L.ge[t] * U[i][e]);
            }
        }

        wy_lds_sync();

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vv = 16 * i + c;
            wy_store_col16(&L.VWD.w[vv][16 * mt], wv_tmp[i], hi);
        }
        {
            const int ii = 16 * mt + c;
            const float ri = L.rs[ii];
#pragma unroll
            for (int jt = 0; jt < 4; ++jt) {
                if (jt <= mt) {
                    float av[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int j = 16 * jt + strata::kernels::rdna_wmma_row(e, hi);
                        av[e] = (j <= ii) ? P[jt][e] * (scale * __expf(fminf(ri - L.rs[j], 0.0f))) : 0.0f;
                    }
                    wy_store_col16(&L.SA.a[ii][16 * jt], av, hi);
                } else if (hi == 0) {
                    *reinterpret_cast<uint4*>(&L.SA.a[ii][16 * jt]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&L.SA.a[ii][16 * jt + 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        wy_lds_sync();

        {
            const int ai = min(16 * mt + c, lim);
            const uint16_t* arow = a_mat + ((size_t) (c0 + ai) * HV + vh) * kWyChunk;
            um_f8 Vp[2] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
#pragma unroll
            for (int sk = 0; sk < 4; ++sk) {
                const um_b16 fa = um_frag(arow + 16 * sk);
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    Vp[i] = um_wmma(fa, um_frag(&L.VWD.w[16 * i + c][16 * sk]), Vp[i]);
            }

            wy_lds_sync();
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int vv = 16 * i + c;
                float dv[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) dv[e] = Vp[i][e];
                wy_store_col16(&L.VWD.d[vv][16 * mt], dv, hi);
            }
        }
        wy_lds_sync();

#pragma unroll
        for (int sk = 0; sk < 4; ++sk) {
            const um_b16 fa = um_frag(&L.SA.a[16 * mt + c][16 * sk]);
#pragma unroll
            for (int i = 0; i < 2; ++i)
                O[i] = um_wmma(um_frag(&L.VWD.d[16 * i + c][16 * sk]), fa, O[i]);
        }
        {
            const int ti = 16 * mt + c;
            if (ti < nval) {
                float* yp = y_out + ((c0 + ti) * HV + vh) * S + v0;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        yp[16 * i + strata::kernels::rdna_wmma_row(e, hi)] = O[i][e];
                }
            }
        }

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vv = 16 * i + c;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = 16 * mt + strata::kernels::rdna_wmma_row(e, hi);
                wv_tmp[i][e] = wy_bf16_f32(L.VWD.d[vv][t]) * L.gv[t];
            }
        }

        wy_lds_sync();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vv = 16 * i + c;
            wy_store_col16(&L.VWD.w[vv][16 * mt], wv_tmp[i], hi);
        }
        wy_lds_sync();

        const float ec = __expf(gl);
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) St[t][e] *= ec;
#pragma unroll 1
        for (int sk = 0; sk < 4; ++sk) {
            const um_b16 fv0 = um_frag(&L.VWD.w[0 + c][16 * sk]);
            const um_b16 fv1 = um_frag(&L.VWD.w[16 + c][16 * sk]);
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const um_b16 fk = wy_frag_col(&L.k[16 * sk][16 * (kt0 + kt) + c], kWyScanKP);
                St[2 * kt + 0] = um_wmma(fk, fv0, St[2 * kt + 0]);
                St[2 * kt + 1] = um_wmma(fk, fv1, St[2 * kt + 1]);
            }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int KT = kt0 + (t >> 1), VT = t & 1;
            const int vv = 16 * VT + c;
            float sv[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) sv[e] = St[t][e];
            wy_store_col16(&L.SA.s[vv][16 * KT], sv, hi);
        }
        wy_lds_sync();
    }

#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int KT = kt0 + (t >> 1), VT = t & 1;
        const int vv = 16 * VT + c;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int kk = 16 * KT + strata::kernels::rdna_wmma_row(e, hi);
            const size_t idx = (size_t) kk * st_stride + (size_t) vh * S + (v0 + vv);
            if constexpr (FP16_STATE) reinterpret_cast<__half*>(state)[idx] = __float2half_rn(St[t][e]);
            else state[idx] = St[t][e];
        }
    }
}

struct WyScratch {
    uint16_t* q_bf16 = nullptr;
    uint16_t* k_bf16 = nullptr;
    uint16_t* a_mat = nullptr;
    float* gcs = nullptr;
    int64_t cap_T = 0;
};
WyScratch* gdn_wy_scratch(int64_t T) {
    static WyScratch bufs[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return nullptr; }
    WyScratch& s = bufs[dev];
    if (s.cap_T < T) {
        if (s.q_bf16) (void) cudaFree(s.q_bf16);
        if (s.k_bf16) (void) cudaFree(s.k_bf16);
        if (s.a_mat) (void) cudaFree(s.a_mat);
        if (s.gcs) (void) cudaFree(s.gcs);
        s = WyScratch{};
        const size_t qk_b = (size_t) T * HK * S * sizeof(uint16_t);
        const size_t a_b = (size_t) T * HV * kWyChunk * sizeof(uint16_t);
        const size_t g_b = (size_t) T * HV * sizeof(float);
        if (cudaMalloc((void**) &s.q_bf16, qk_b) != cudaSuccess ||
            cudaMalloc((void**) &s.k_bf16, qk_b) != cudaSuccess ||
            cudaMalloc((void**) &s.a_mat, a_b) != cudaSuccess ||
            cudaMalloc((void**) &s.gcs, g_b) != cudaSuccess) {
            (void) cudaGetLastError();
            if (s.q_bf16) (void) cudaFree(s.q_bf16);
            if (s.k_bf16) (void) cudaFree(s.k_bf16);
            if (s.a_mat) (void) cudaFree(s.a_mat);
            if (s.gcs) (void) cudaFree(s.gcs);
            s = WyScratch{};
            return nullptr;
        }
        s.cap_T = T;
    }
    return &s;
}
#endif
}

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host, const strata::kernels::KvHostPools* stage) {
    if (T <= 0) return;
    kv_append_kernel<<<dim3((unsigned) T, 2, 8), 64, 0, (cudaStream_t) stream>>>(
        K, V, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale,
        host ? *host : strata::kernels::KvHostPools{}, stage ? *stage : strata::kernels::KvHostPools{});
    check("kv_append");
}
void set_act_f16(bool on) {
#if !defined(__HIPCC__)
    (void) on;
    return;
#else
    const int v = on ? 1 : 0;
    if (cudaMemcpyToSymbol(g_act_f16, &v, sizeof v) != cudaSuccess) {
        std::fprintf(stderr, "prefill: setting the FP16 activation image failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
#endif
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("to_f16");
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    round_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("round_f16");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (n <= 0) return;
    to_bf16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, ylo, n);
    check("to_bf16");
}

namespace {
__global__ void pack_bf16_r_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        uint32_t u = __float_as_uint(x[i]);
        if ((u & 0x7fffffffu) <= 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
        y[i] = (uint16_t) (u >> 16);
    }
}
__global__ void unpack_bf16_r_kernel(const uint16_t* __restrict__ x, float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        y[i] = __uint_as_float(((uint32_t) x[i]) << 16);
    }
}
}

void pack_bf16_r(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    pack_bf16_r_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("pack_bf16_r");
}
void unpack_bf16_r(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    unpack_bf16_r_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("unpack_bf16_r");
}

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo) {
    gr_norm_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, xn, xn16, xn16_lo);
    check("gr_norm");
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo, int64_t ldx) {
    gr_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, rs, xn16, xn16_lo,
                                                                                ldx > 0 ? ldx : D);
    check("gr_norm_rs");
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_r_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(R, rs, w_norm, gated, mixed, mixed16, T,
                                                                          mixed_h, mixed16_lo);
    check("gr_mix_r");
}
bool gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
              float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
#if defined(__HIPCC__) && defined(STRATA_WMMA_GFX11)
    static std::atomic<int> arch_ok[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int c = arch_ok[dev].load(std::memory_order_acquire);
    if (c == 0) {
        cudaDeviceProp p{};
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                        strata::kernels::gfx_arch_is_rdna34_wmma(p.gcnArchName);
        c = ok ? 1 : 2;
        arch_ok[dev].store(c, std::memory_order_release);
    }
    if (c != 1 || T <= 0) return false;
    gr_upmix_kernel<<<dim3(N / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)), 256, 0, (cudaStream_t) stream>>>(
        lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
    check("gr_upmix");
    return true;
#else
    (void) lo16; (void) w_up; (void) R; (void) rs; (void) w_norm; (void) mixed; (void) mixed16; (void) mixed_h;
    (void) T; (void) stream;
    return false;
#endif
}
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx) {
    gr_write_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, inj_ld, w_norm_next, eps,
                                                                                      rs, xn16, xn16_lo,
                                                                                      ldx > 0 ? ldx : D);
    check("gr_write_norm_rs");
}
void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* v_l,
                           const float* s_l, const int* on, int mode, const float* w_norm_next, float eps, float* rs,
                           uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, int n_dirs) {
    const int nd = n_dirs < 1 ? 1 : (n_dirs > 4 ? 4 : n_dirs);
    gr_write_cvec_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(
        R, bo, inj, inj_ld, v_l, s_l, on, mode, nd, w_norm_next, eps, rs, xn16, xn16_lo, ldx > 0 ? ldx : D);
    check("gr_write_cvec_norm_rs");
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    gr_silu_kernel<<<blocks_for(T * LR), 256, 0, (cudaStream_t) stream>>>(lo, lo16, lo16_lo, T * LR);
    check("gr_silu");
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(xn, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
    check("gr_mix");
}
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    gr_write_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, inj_ld, T);
    check("gr_write");
}
void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    gr_broadcast_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(e, R, T);
    check("gr_broadcast");
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    gdn_gates_kernel<<<blocks_for(T * HV), 256, 0, (cudaStream_t) stream>>>(ab, dt, ssm_a, gate, beta, T);
    check("gdn_gates");
}
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    static const bool serial = std::getenv("STRATA_GDN_CONV_SERIAL") != nullptr;
    if (serial || T <= CONV_TILE) {
        gdn_conv_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, T);
    } else {
        static const int fused_env = [] {
            const char* v = std::getenv("STRATA_GDN_CONVL2");
            return (v && v[0]) ? (std::atoi(v) != 0 ? 1 : 0) : -1;
        }();
        bool fused = fused_env == 1;
#if defined(__HIPCC__) && defined(STRATA_WMMA_GFX11)
        if (fused_env < 0) {
            static std::atomic<int> w32_ok[64];
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
                int c = w32_ok[dev].load(std::memory_order_acquire);
                if (c == 0) {
                    cudaDeviceProp p{};
                    c = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.warpSize == 32 &&
                         strata::kernels::gfx_arch_is_rdna34_wmma(p.gcnArchName)) ? 1 : 2;
                    w32_ok[dev].store(c, std::memory_order_release);
                }
                fused = (c == 1);
            }
        }
#endif
        if (fused) {
            gdn_conv_l2_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0,
                                 (cudaStream_t) stream>>>(history, qkv, conv_w, h, T, eps);
            gdn_conv_hist_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T);
            check("gdn_conv");
            return;
        }
        gdn_conv_tiled_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0,
                                (cudaStream_t) stream>>>(history, qkv, conv_w, h, T);
        gdn_conv_hist_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T);
    }
    gdn_l2_kernel<<<dim3(2 * HK, (unsigned) T), S, 0, (cudaStream_t) stream>>>(h, eps);
    check("gdn_conv");
}
__global__ void gdn_state_f16_to_f32_kernel(const float* __restrict__ src_f16, float* __restrict__ dst_f32, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst_f32[i] = __half2float(reinterpret_cast<const __half*>(src_f16)[i]);
}
__global__ void gdn_state_f32_to_f16_kernel(const float* __restrict__ src_f32, float* __restrict__ dst_f16, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) reinterpret_cast<__half*>(dst_f16)[i] = __float2half_rn(src_f32[i]);
}
static float* gdn_fp16_prefill_scratch(size_t n_floats) {
    static float* bufs[64] = {};
    static size_t caps[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return nullptr; }
    if (caps[dev] < n_floats) {
        if (bufs[dev]) cudaFree(bufs[dev]);
        bufs[dev] = nullptr; caps[dev] = 0;
        if (cudaMalloc((void**) &bufs[dev], n_floats * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        caps[dev] = n_floats;
    }
    return bufs[dev];
}

void gdn_recurrence_variant(int variant, float* state, const float* h, const float* gate, const float* beta,
                            const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                            void* stream, int64_t ld16) {
    static const bool fp16_state = [] {
        const char* e = std::getenv("STRATA_GDN_FP16_STATE");
        return !e || !*e || std::atoi(e) != 0;
    }();
    if (ld16 <= 0) ld16 = (int64_t) HV * S;
#if defined(__HIPCC__) && defined(STRATA_WMMA_GFX11)
    static const bool wy_on = [] {
        const char* e = std::getenv("STRATA_GDN_WY");
        return !e || !*e || std::atoi(e) != 0;
    }();
    if (wy_on && T >= 2 * kWyChunk && (variant == 0 || variant == 1)) {
        static std::atomic<int> wy_arch_ok[64];
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            int c = wy_arch_ok[dev].load(std::memory_order_acquire);
            if (c == 0) {
                cudaDeviceProp p{};
                const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                                strata::kernels::gfx_arch_is_rdna34_wmma(p.gcnArchName);
                c = ok ? 1 : 2;
                wy_arch_ok[dev].store(c, std::memory_order_release);
            }
            if (c == 1) {
                if (WyScratch* sc = gdn_wy_scratch(T)) {
                    const unsigned nch = (unsigned) ((T + kWyChunk - 1) / kWyChunk);
                    cudaStream_t st = (cudaStream_t) stream;
                    gdn_wy_kkt_solve_kernel<<<dim3(nch, HK), 128, 0, st>>>(
                        h, gate, beta, sc->q_bf16, sc->k_bf16, sc->a_mat, sc->gcs, T);
                    static const bool wy_2cta = [] {
                        const char* v = std::getenv("STRATA_GDN_WY_2CTA");
                        return !v || !*v || std::atoi(v) != 0;
                    }();
                    if (wy_2cta) {
                        if (fp16_state)
                            gdn_wy_chunk_scan_32_kernel<true><<<dim3(4, HV), 128, 0, st>>>(
                                state, h, sc->q_bf16, sc->k_bf16, sc->a_mat, sc->gcs, beta, y, T);
                        else
                            gdn_wy_chunk_scan_32_kernel<false><<<dim3(4, HV), 128, 0, st>>>(
                                state, h, sc->q_bf16, sc->k_bf16, sc->a_mat, sc->gcs, beta, y, T);
                    } else {
                        if (fp16_state)
                            gdn_wy_chunk_scan_kernel<true><<<dim3(2, HV), 256, 0, st>>>(
                                state, h, sc->q_bf16, sc->k_bf16, sc->a_mat, sc->gcs, beta, y, T);
                        else
                            gdn_wy_chunk_scan_kernel<false><<<dim3(2, HV), 256, 0, st>>>(
                                state, h, sc->q_bf16, sc->k_bf16, sc->a_mat, sc->gcs, beta, y, T);
                    }
                    static const bool noy = [] {
                        const char* v = std::getenv("STRATA_GDN_NOY");
                        return !v || !*v || std::atoi(v) != 0;
                    }();
                    if (noy && y16 != nullptr)
                        gdn_out_norm_loop_kernel<false><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, st>>>(
                            z, gamma, eps, y, y16, T * HV, ld16);
                    else
                        gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, st>>>(
                            z, gamma, eps, y, y16, T * HV, ld16);
                    check("gdn_recurrence (wy wmma)");
                    return;
                }
            }
        }
    }
#endif
    float* orig_state = state;
    const size_t state_n = (size_t) HV * S * S;
    if (fp16_state) {
        float* tmp = gdn_fp16_prefill_scratch(state_n);
        if (tmp != nullptr) {
            gdn_state_f16_to_f32_kernel<<<(unsigned) ((state_n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
                orig_state, tmp, state_n);
            state = tmp;
        }
    }
    struct Fp16StateWriteback {
        bool on; float* src; float* dst; size_t n; cudaStream_t st;
        ~Fp16StateWriteback() {
            if (on) gdn_state_f32_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(src, dst, n);
        }
    } wb{fp16_state && state != orig_state, state, orig_state, state_n, (cudaStream_t) stream};
#if defined(__HIPCC__)
    if (variant == 3) {
        if (T > 0) {
            gdn_rec_quad_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
        }
        return;
    }
    if (variant == 4 || variant == 5) {
        if (T > 0) {
            if (variant == 5)
                gdn_rec_quad2c_kernel<<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else
                gdn_rec_quad_pp_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, (cudaStream_t) stream>>>(
                z, gamma, eps, y, y16, T * HV, ld16);
        }
        check("gdn_recurrence (quad pp)");
        return;
    }
    if (variant == 1) {
        if (T > 0) {
            static const int pp = [] { const char* v = std::getenv("STRATA_GDN_PP"); return v ? std::atoi(v) : 0; }();
            if (pp == 2)
                gdn_rec_quad2c_kernel<<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else if (pp)
                gdn_rec_quad_pp_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else
                gdn_rec_quad_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            static const bool noy = [] {
                const char* v = std::getenv("STRATA_GDN_NOY");
#if defined(STRATA_WMMA_GFX11)
                return !v || !*v || std::atoi(v) != 0;
#else
                return v != nullptr && std::atoi(v) != 0;
#endif
            }();
            if (noy && y16 != nullptr)
                gdn_out_norm_loop_kernel<false><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, (cudaStream_t) stream>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
            else
                gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, (cudaStream_t) stream>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
        }
        check("gdn_recurrence (quad)");
        return;
    }
#else
    (void) variant;
#endif
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    if (serial || T <= 0 || variant == 2) {
        gdn_rec_kernel<<<HV, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, z, gamma, eps, y, y16, T, ld16);
    } else {
        static const bool pipe = [] { const char* v = std::getenv("STRATA_GDN_PIPELINE"); return v == nullptr || std::atoi(v) != 0; }();
#if !defined(__HIPCC__)

        static const bool chunked = [] { const char* v = std::getenv("STRATA_GDN_CHUNKED"); return v != nullptr && std::atoi(v) != 0; }();
        if (chunked && T >= kGdnChunkedMin && gdn_rec_chunked(state, h, gate, beta, y, T, (cudaStream_t) stream) == cudaSuccess) {
        } else if (pipe && gdn_keyhead_ok())
            gdn_rec_kh_kernel<<<HK * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        else
#endif
        if (pipe)
            gdn_rec_cols_pipe_kernel<<<HV * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        else
            gdn_rec_cols_kernel<<<HV * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
    }
    check("gdn_recurrence");
}
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16) {

    static const bool head = [] { const char* v = std::getenv("STRATA_GDN_HEAD"); return v != nullptr && std::atoi(v) != 0; }();
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    bool use_head = head && !serial;
#if defined(__HIPCC__)
    if (use_head) {
        static std::atomic<int> wave32_ok[64];
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            use_head = false;
        } else {
            int c = wave32_ok[dev].load(std::memory_order_acquire);
            if (c == 0) {
                cudaDeviceProp p{};
                c = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.warpSize == 32) ? 1 : 2;
                wave32_ok[dev].store(c, std::memory_order_release);
            }
            use_head = (c == 1);
        }
    }
#endif
    gdn_recurrence_variant(use_head ? 1 : 0, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16);
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream,
           int64_t k_top, int64_t k_norm) {

    const unsigned blocks = (unsigned) ((T + 7) / 8);
    const cudaStream_t st = (cudaStream_t) stream;
    if (k_norm <= 0 || k_norm == k_top) {
        if (n_expert == 512 && k_top == K_TOP)
            route_kernel<16, K_TOP><<<blocks, 256, 0, st>>>(logits, ids, weights, T);
        else if (n_expert == 256 && k_top == K_TOP)
            route_kernel<8, K_TOP><<<blocks, 256, 0, st>>>(logits, ids, weights, T);
        else if (k_top == 16 && n_expert == 512)
            route_kernel<16, 16><<<blocks, 256, 0, st>>>(logits, ids, weights, T);
        else if (k_top == 16 && n_expert == 256)
            route_kernel<8, 16><<<blocks, 256, 0, st>>>(logits, ids, weights, T);
        else if (n_expert == 512 && k_top >= 1 && k_top <= 32)
            route_kernel<16><<<blocks, 256, 0, st>>>(logits, ids, weights, T, (int) k_top);
        else if (n_expert == 256 && k_top >= 1 && k_top <= 32)
            route_kernel<8><<<blocks, 256, 0, st>>>(logits, ids, weights, T, (int) k_top);
        else
            strata::kernels::router_top10(logits, (int) T, (int) n_expert, (int) k_top, ids, weights, stream);
    } else if (n_expert == 256 && k_top == 16 && k_norm == 8) {
        route_kernel<8, 16, 8><<<blocks, 256, 0, st>>>(logits, ids, weights, T);
    } else if (n_expert == 512 && k_top == 16 && k_norm == 10) {
        route_kernel<16, 16, 10><<<blocks, 256, 0, st>>>(logits, ids, weights, T);
    } else if (n_expert == 256 && k_top >= 1 && k_top <= 32 && k_norm >= 1 && k_norm <= 32) {
        route_kernel<8, 0, 0><<<blocks, 256, 0, st>>>(logits, ids, weights, T, (int) k_top, (int) k_norm);
    } else if (n_expert == 512 && k_top >= 1 && k_top <= 32 && k_norm >= 1 && k_norm <= 32) {
        route_kernel<16, 0, 0><<<blocks, 256, 0, st>>>(logits, ids, weights, T, (int) k_top, (int) k_norm);
    } else {
        strata::kernels::router_top10(logits, (int) T, (int) n_expert, (int) k_top, ids, weights, stream, (int) k_norm);
    }
    check("route");
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    blob_dequant_kernel<false><<<blocks_for(1280LL * 640 + 2560LL * 160), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant");
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    blob_dequant_kernel<true><<<blocks_for(1280LL * 640 + 2560LL * 160), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant_f16");
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    swiglu_il_kernel<<<blocks_for(n * FF), 256, 0, (cudaStream_t) stream>>>(gu, h16, n);
    check("swiglu_interleaved");
}
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream) {
    swiglu_pair_kernel<<<blocks_for(n * FF), 256, 0, (cudaStream_t) stream>>>(g, u, h16, n);
    check("swiglu_pair");
}
namespace {
__global__ void copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}
namespace {
__global__ void copy_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n / 4, b = std::min<int64_t>((n4 + 255) / 256, 4096);
    if (n4 > 0) copy_f4_kernel<<<(unsigned) b, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, n4);
    if (n % 4) copy_i32((int32_t*) dst + n4 * 4, (const int32_t*) src + n4 * 4, n % 4, stream);
    check("copy_f32_wide");
}
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t b = (n + 255) / 256;
    copy_i32_kernel<<<(unsigned) (b < 256 ? b : 256), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("copy_i32");
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    gather_rows16_kernel<<<blocks_for(n * (width / 8)), 256, 0, (cudaStream_t) stream>>>(x16, src, dst16, n, width);
    check("gather_rows16");
}
namespace {

template <int KT = 0>
__global__ void moe_combine_peer_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                        const float* __restrict__ w, const float* __restrict__ shared,
                                        const float* __restrict__ sg, const float* __restrict__ peer, int64_t rows_local,
                                        float* __restrict__ bo, int64_t T, int k_top = KT) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    const int K = KT ? KT : k_top;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int32_t r = slot[t * K + k];
        if (r < rows_local) s = fmaf(w[t * K + k], Dm[(int64_t) r * N + d], s);
    }
    bo[i] = (s + peer[i]) + shared[i] * sigm(sg[t]);
}
template <int KT = 0>
__global__ void peer_scatter_add_kernel(float* __restrict__ sum, const float* __restrict__ rows,
                                        const float* __restrict__ wk, const int32_t* __restrict__ pair, int64_t n,
                                        int k_top = KT) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * N) return;
    const int64_t r = i / N, d = i % N;
    const int32_t p = pair[r];
    float* o = sum + (int64_t) (p / (KT ? KT : k_top)) * N + d;
    *o = fmaf(wk[p], rows[i], *o);
}
template <int KT = 0>
__global__ void moe_combine_peer16_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                          const float* __restrict__ w, const float* __restrict__ shared,
                                          const float* __restrict__ sg, const uint16_t* __restrict__ peer16,
                                          int64_t rows_local, float* __restrict__ bo, int64_t T, int k_top = KT) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    const int K = KT ? KT : k_top;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int32_t r = slot[t * K + k];
        if (r < rows_local) s = fmaf(w[t * K + k], Dm[(int64_t) r * N + d], s);
    }
    bo[i] = (s + __half2float(__ushort_as_half(peer16[i]))) + shared[i] * sigm(sg[t]);
}
__global__ void peer_gather_add_kernel(float* __restrict__ sum, const float* __restrict__ rows, int64_t r0,
                                       const float* __restrict__ wk, const int32_t* __restrict__ pair,
                                       const int32_t* __restrict__ tok, const int32_t* __restrict__ start,
                                       const int32_t* __restrict__ list) {
    const int64_t d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= N) return;
    const int b = blockIdx.y;
    float* o = sum + (int64_t) tok[b] * N + d;
    float s = *o;
    for (int i = start[b]; i < start[b + 1]; ++i) {
        const int r = list[i];
        s = fmaf(wk[pair[r]], rows[(r - r0) * N + d], s);
    }
    *o = s;
}
__global__ void sums_to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = hf_sat(x[i]);
}
__global__ void f16_to_f32_wide_kernel(float4* __restrict__ dst, const uint4* __restrict__ src, int64_t n8) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const uint4 v = src[i];
    const __half2* h = reinterpret_cast<const __half2*>(&v);
    const float2 a = __half22float2(h[0]), b = __half22float2(h[1]), c = __half22float2(h[2]), e = __half22float2(h[3]);
    dst[2 * i] = make_float4(a.x, a.y, b.x, b.y);
    dst[2 * i + 1] = make_float4(c.x, c.y, e.x, e.y);
}
}
void moe_combine_peer16(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                        const uint16_t* peer16, int64_t rows_local, float* bo, int64_t T, void* stream, int64_t k_top) {

    if (k_top == K_TOP)
        moe_combine_peer16_kernel<K_TOP><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(
            Dm, slot, w, shared, sg, peer16, rows_local, bo, T);
    else if (k_top == 16)
        moe_combine_peer16_kernel<16><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(
            Dm, slot, w, shared, sg, peer16, rows_local, bo, T);
    else
        moe_combine_peer16_kernel<><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(
            Dm, slot, w, shared, sg, peer16, rows_local, bo, T, (int) k_top);
    check("moe_combine_peer16");
}
void peer_gather_add(float* sum, const float* rows, int64_t r0, const float* wk, const int32_t* pair, const int32_t* tok,
                     const int32_t* start, const int32_t* list, int64_t n_tok, void* stream) {
    if (n_tok <= 0) return;
    peer_gather_add_kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) n_tok), 256, 0, (cudaStream_t) stream>>>(
        sum, rows, r0, wk, pair, tok, start, list);
    check("peer_gather_add");
}
void sums_to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    sums_to_f16_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("sums_to_f16");
}
void f16_to_f32_wide(float* dst, const uint16_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    f16_to_f32_wide_kernel<<<blocks_for(n / 8), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<float4*>(dst),
                                                                                    reinterpret_cast<const uint4*>(src), n / 8);
    check("f16_to_f32_wide");
}
void moe_combine_peer(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                      const float* peer, int64_t rows_local, float* bo, int64_t T, void* stream, int64_t k_top) {
    if (k_top == K_TOP)
        moe_combine_peer_kernel<K_TOP><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(
            Dm, slot, w, shared, sg, peer, rows_local, bo, T);
    else if (k_top == 16)
        moe_combine_peer_kernel<16><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(
            Dm, slot, w, shared, sg, peer, rows_local, bo, T);
    else
        moe_combine_peer_kernel<><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(
            Dm, slot, w, shared, sg, peer, rows_local, bo, T, (int) k_top);
    check("moe_combine_peer");
}
void peer_scatter_add(float* sum, const float* rows, const float* wk, const int32_t* pair, int64_t n, void* stream,
                      int64_t k_top) {
    if (n <= 0) return;
    if (k_top == K_TOP)
        peer_scatter_add_kernel<K_TOP><<<blocks_for(n * N), 256, 0, (cudaStream_t) stream>>>(sum, rows, wk, pair, n);
    else
        peer_scatter_add_kernel<><<<blocks_for(n * N), 256, 0, (cudaStream_t) stream>>>(sum, rows, wk, pair, n, (int) k_top);
    check("peer_scatter_add");
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, const float* row_sd, int64_t k_top) {
#ifndef STRATA_W_NO_COMB
    if (((reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(shared) | reinterpret_cast<uintptr_t>(bo)) & 15) == 0) {

        if (k_top == K_TOP) {
            moe_combine4_kernel<K_TOP><<<blocks_for(T * (N / 4)), 256, 0, (cudaStream_t) stream>>>(
                Dm, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T, row_sd);
            check("moe_combine");
            return;
        }
        if (k_top == 16) {
            moe_combine4_kernel<16><<<blocks_for(T * (N / 4)), 256, 0, (cudaStream_t) stream>>>(
                Dm, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T, row_sd);
            check("moe_combine");
            return;
        }
    }
#endif
    if (k_top == K_TOP) {
        moe_combine_kernel<K_TOP><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T, row_sd);
        check("moe_combine");
        return;
    }
    if (k_top == 16) {
        moe_combine_kernel<16><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T, row_sd);
        check("moe_combine");
        return;
    }
    moe_combine_kernel<><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T, row_sd,
                                                                      (int) k_top);
    check("moe_combine");
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0) return;
    rms_rows_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, w, cols, ld, eps);
    check("rms_rows");
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const strata::kernels::RopeScaling& scaling, void* stream) {

    if (const char* why = strata::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(64);
    const strata::kernels::RopeTab rt = strata::kernels::rope_table_for(scaling);
    if (rt.cos != nullptr)
        rope_kernel<true><<<(unsigned) (T * heads), 32, 0, (cudaStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            strata::kernels::mrope_table(), rt);
    else
        rope_kernel<false><<<(unsigned) (T * heads), 32, 0, (cudaStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            strata::kernels::mrope_table(), rt);
    check("rope");
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    split_q_kernel<<<blocks_for(T * NH * HD), 256, 0, (cudaStream_t) stream>>>(q_full, q, T);
    check("split_q");
}
void split_q_norm(const float* q_full, const float* w, float* q, int64_t T, float eps, void* stream) {
    if (T <= 0) return;
    rms_rows_out_kernel<<<(unsigned) (T * NH), 256, 0, (cudaStream_t) stream>>>(q_full, w, q, HD, 2 * HD, eps);
    check("split_q_norm");
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ld16) {
    gate_attn_kernel<<<blocks_for(T * NH * HD), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out16, T,
                                                                                ld16 > 0 ? ld16 : NH * HD);
    check("gate_attn");
}

}
