#include "strata/kernels/mimo_router.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int kBlockThreads = 256;
constexpr int kWarps = kBlockThreads / 32;
constexpr int kMaxExperts = 256;
constexpr int kMaxK = 32;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}

__launch_bounds__(kBlockThreads, 1)
__global__ void mimo_route(const uint16_t* __restrict__ router, const uint16_t* __restrict__ x,
                           const float* __restrict__ e_score, int32_t* __restrict__ ids,
                           float* __restrict__ weights, int n_embd, int n_expert, int k) {
    __shared__ float s_shared[kMaxExperts];
    __shared__ float b_shared[kMaxExperts];
    const size_t row = blockIdx.x;
    x += row * (size_t) n_embd;
    ids += row * (size_t) k;
    weights += row * (size_t) k;
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    for (int e = (int) threadIdx.x; e < n_expert; e += kBlockThreads) b_shared[e] = e_score[e];
    const int n4 = n_embd >> 3;
    const uint4* xq = reinterpret_cast<const uint4*>(x);
    for (int e = warp; e < n_expert; e += kWarps) {
        const uint4* wq = reinterpret_cast<const uint4*>(router + (size_t) e * n_embd);
        float acc = 0.0f;
        for (int c = lane; c < n4; c += 32) {
            const uint4 wv = wq[c], xv = xq[c];
            const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
            const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __half22float2(w2[j]);
                const float2 xf = __half22float2(x2[j]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, mask, 32);
        if (lane == 0) {
            const float s = 1.0f / (1.0f + expf(-acc));
            s_shared[e] = __isnanf(s) ? 0.0f : s;
        }
    }
    __syncthreads();
    if (warp != 0) return;
    const int v = (n_expert + 31) >> 5;
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + i * 32;
        float c = -FLT_MAX;
        if (i < v && e < n_expert) {
            c = s_shared[e] + b_shared[e];
            if (__isnanf(c)) c = -FLT_MAX;
        }
        values[i] = c;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < k; ++rank) {
        float best = values[0];
        int expert = lane < n_expert ? lane : 0x7fffffff;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        best = s_shared[expert];
        if (expert < n_expert && (expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = warp_sum(selected_sum);
    const float inverse = 1.0f / (selected_sum + 1e-20f);
    if (lane < k) weights[lane] = selected * inverse;
}

bool span_ok(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}

bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}

__global__ void mimo_route_scores(const uint16_t* __restrict__ router, const uint16_t* __restrict__ x,
                                  float* __restrict__ scores, int n_embd, int n_expert) {
    const int e = (int) blockIdx.x, lane = (int) threadIdx.x & 31;
    x += (size_t) blockIdx.y * (size_t) n_embd;
    scores += (size_t) blockIdx.y * (size_t) n_expert;
    const int n4 = n_embd >> 3;
    const uint4* xq = reinterpret_cast<const uint4*>(x);
    const uint4* wq = reinterpret_cast<const uint4*>(router + (size_t) e * n_embd);
    float acc = 0.0f;
    for (int c = lane; c < n4; c += 32) {
        const uint4 wv = wq[c], xv = xq[c];
        const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
        const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __half22float2(w2[j]);
            const float2 xf = __half22float2(x2[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, mask, 32);
    if (lane == 0) {
        const float s = 1.0f / (1.0f + expf(-acc));
        scores[e] = __isnanf(s) ? 0.0f : s;
    }
}

__global__ void mimo_route_pick(const float* __restrict__ scores, const float* __restrict__ e_score,
                                int32_t* __restrict__ ids, float* __restrict__ weights, int n_expert, int k) {
    scores += (size_t) blockIdx.x * (size_t) n_expert;
    ids += (size_t) blockIdx.x * (size_t) k;
    weights += (size_t) blockIdx.x * (size_t) k;
    const int lane = (int) threadIdx.x & 31;
    const int v = (n_expert + 31) >> 5;
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + i * 32;
        float c = -FLT_MAX;
        if (i < v && e < n_expert) {
            c = scores[e] + e_score[e];
            if (__isnanf(c)) c = -FLT_MAX;
        }
        values[i] = c;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < k; ++rank) {
        float best = values[0];
        int expert = lane < n_expert ? lane : 0x7fffffff;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        best = scores[expert];
        if (expert < n_expert && (expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = warp_sum(selected_sum);
    const float inverse = 1.0f / (selected_sum + 1e-20f);
    if (lane < k) weights[lane] = selected * inverse;
}

}

bool mimo_router_supported(int n_expert, int k) {
    return n_expert >= 1 && n_expert <= kMaxExperts && k >= 1 && k <= kMaxK && k <= n_expert;
}

void mimo_router_route(const void* router, const void* x, const void* e_score, int32_t* ids, float* weights,
                       int rows, int n_embd, int n_expert, int k, void* stream) {
    if (!mimo_router_supported(n_expert, k))
        throw std::invalid_argument("mimo_router: 1..256 experts and a top-k up to 32 and to n_expert");
    if (rows < 1 || n_embd <= 0 || n_embd % 8 != 0)
        throw std::invalid_argument("mimo_router: rows >= 1 and n_embd a positive multiple of 8");
    const size_t router_bytes = (size_t) n_expert * (size_t) n_embd * 2;
    const size_t x_bytes = (size_t) rows * (size_t) n_embd * 2;
    const size_t score_bytes = (size_t) n_expert * 4;
    const size_t out_bytes = (size_t) rows * (size_t) k * 4;
    if (!span_ok(router, router_bytes) || !span_ok(x, x_bytes) || !span_ok(e_score, score_bytes) ||
        !span_ok(ids, out_bytes) || !span_ok(weights, out_bytes))
        throw std::invalid_argument("mimo_router: aligned [n_expert,n_embd]/[rows,n_embd] F16 and [rows,k] out buffers");
    const auto r16 = reinterpret_cast<uintptr_t>(router), x16 = reinterpret_cast<uintptr_t>(x);
    if (r16 % 16 != 0 || x16 % 16 != 0)
        throw std::invalid_argument("mimo_router: the F16 buffers must be 16-byte aligned (uint4 loads)");
    if (overlap(router, router_bytes, ids, out_bytes) || overlap(router, router_bytes, weights, out_bytes) ||
        overlap(x, x_bytes, ids, out_bytes) || overlap(x, x_bytes, weights, out_bytes) ||
        overlap(e_score, score_bytes, ids, out_bytes) || overlap(e_score, score_bytes, weights, out_bytes) ||
        overlap(ids, out_bytes, weights, out_bytes))
        throw std::invalid_argument("mimo_router: outputs must be disjoint from the inputs and each other");
    mimo_route<<<(unsigned) rows, kBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(router), static_cast<const uint16_t*>(x),
        static_cast<const float*>(e_score), ids, weights, n_embd, n_expert, k);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void mimo_router_route_decode(const void* router, const void* x, const void* e_score, float* scores,
                              int32_t* ids, float* weights, int n_embd, int n_expert, int k, void* stream) {
    if (!mimo_router_supported(n_expert, k))
        throw std::invalid_argument("mimo_router: 1..256 experts and a top-k up to 32 and to n_expert");
    if (n_embd <= 0 || n_embd % 8 != 0)
        throw std::invalid_argument("mimo_router: n_embd a positive multiple of 8");
    const size_t router_bytes = (size_t) n_expert * (size_t) n_embd * 2;
    const size_t x_bytes = (size_t) n_embd * 2;
    const size_t score_bytes = (size_t) n_expert * 4;
    const size_t out_bytes = (size_t) k * 4;
    if (!span_ok(router, router_bytes) || !span_ok(x, x_bytes) || !span_ok(e_score, score_bytes) ||
        !span_ok(scores, score_bytes) || !span_ok(ids, out_bytes) || !span_ok(weights, out_bytes))
        throw std::invalid_argument("mimo_router: aligned [n_expert,n_embd]/[n_embd] F16 and [k] out buffers");
    const auto r16 = reinterpret_cast<uintptr_t>(router), x16 = reinterpret_cast<uintptr_t>(x);
    if (r16 % 16 != 0 || x16 % 16 != 0)
        throw std::invalid_argument("mimo_router: the F16 buffers must be 16-byte aligned (uint4 loads)");
    if (overlap(router, router_bytes, ids, out_bytes) || overlap(router, router_bytes, weights, out_bytes) ||
        overlap(x, x_bytes, ids, out_bytes) || overlap(x, x_bytes, weights, out_bytes) ||
        overlap(e_score, score_bytes, ids, out_bytes) || overlap(e_score, score_bytes, weights, out_bytes) ||
        overlap(scores, score_bytes, ids, out_bytes) || overlap(scores, score_bytes, weights, out_bytes) ||
        overlap(ids, out_bytes, weights, out_bytes))
        throw std::invalid_argument("mimo_router: outputs must be disjoint from the inputs and each other");
    const auto st = static_cast<cudaStream_t>(stream);
    mimo_route_scores<<<(unsigned) n_expert, 32, 0, st>>>(
        static_cast<const uint16_t*>(router), static_cast<const uint16_t*>(x), scores, n_embd, n_expert);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    mimo_route_pick<<<1, 32, 0, st>>>(scores, static_cast<const float*>(e_score), ids, weights, n_expert, k);
    error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void mimo_router_route_window(const void* router, const void* x, const void* e_score, float* scores,
                              int32_t* ids, float* weights, int rows, int n_embd, int n_expert, int k,
                              void* stream) {
    if (!mimo_router_supported(n_expert, k))
        throw std::invalid_argument("mimo_router: 1..256 experts and a top-k up to 32 and to n_expert");
    if (rows < 1 || rows > 8)
        throw std::invalid_argument("mimo_router: the window arm routes 1..8 rows (the verify-window envelope)");
    if (n_embd <= 0 || n_embd % 8 != 0)
        throw std::invalid_argument("mimo_router: n_embd a positive multiple of 8");
    const size_t router_bytes = (size_t) n_expert * (size_t) n_embd * 2;
    const size_t x_bytes = (size_t) rows * (size_t) n_embd * 2;
    const size_t bias_bytes = (size_t) n_expert * 4;
    const size_t score_bytes = (size_t) rows * (size_t) n_expert * 4;
    const size_t out_bytes = (size_t) rows * (size_t) k * 4;
    if (!span_ok(router, router_bytes) || !span_ok(x, x_bytes) || !span_ok(e_score, bias_bytes) ||
        !span_ok(scores, score_bytes) || !span_ok(ids, out_bytes) || !span_ok(weights, out_bytes))
        throw std::invalid_argument("mimo_router: aligned [n_expert,n_embd]/[rows,n_embd] F16 and "
                                    "[rows,n_expert]/[rows,k] out buffers");
    const auto r16 = reinterpret_cast<uintptr_t>(router), x16 = reinterpret_cast<uintptr_t>(x);
    if (r16 % 16 != 0 || x16 % 16 != 0)
        throw std::invalid_argument("mimo_router: the F16 buffers must be 16-byte aligned (uint4 loads)");
    if (overlap(router, router_bytes, ids, out_bytes) || overlap(router, router_bytes, weights, out_bytes) ||
        overlap(x, x_bytes, ids, out_bytes) || overlap(x, x_bytes, weights, out_bytes) ||
        overlap(e_score, bias_bytes, ids, out_bytes) || overlap(e_score, bias_bytes, weights, out_bytes) ||
        overlap(router, router_bytes, scores, score_bytes) || overlap(x, x_bytes, scores, score_bytes) ||
        overlap(e_score, bias_bytes, scores, score_bytes) ||
        overlap(scores, score_bytes, ids, out_bytes) || overlap(scores, score_bytes, weights, out_bytes) ||
        overlap(ids, out_bytes, weights, out_bytes))
        throw std::invalid_argument("mimo_router: outputs must be disjoint from the inputs and each other");
    const auto st = static_cast<cudaStream_t>(stream);
    mimo_route_scores<<<dim3((unsigned) n_expert, (unsigned) rows), 32, 0, st>>>(
        static_cast<const uint16_t*>(router), static_cast<const uint16_t*>(x), scores, n_embd, n_expert);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    mimo_route_pick<<<(unsigned) rows, 32, 0, st>>>(scores, static_cast<const float*>(e_score), ids,
                                                    weights, n_expert, k);
    error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

}
