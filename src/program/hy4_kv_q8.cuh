// Hy4 MLA shares one latent between K and V. Store it in a rotated basis;
// rotate Q into that basis and rotate the attention result back before v_b.
#pragma once

#include "hy4_gpu.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace strata::hy4g::kv8 {

using hy4::Kr;
using hy4::R;

constexpr int Block = 32;
constexpr int Blocks = Kr / Block;
constexpr int Fp16Words = Kr + R;

struct alignas(16) Row {
    uint32_t codes[Kr / 4];
    uint16_t scales[Blocks];
    uint16_t rope[R];
};
static_assert(sizeof(Row) == Kr + 2 * (Blocks + R));
constexpr int Words = sizeof(Row) / sizeof(uint16_t);
inline int row_words(bool q8) { return q8 ? Words : Fp16Words; }

__device__ __forceinline__ float half(uint16_t x) {
    return __half2float(__ushort_as_half(x));
}
__device__ __forceinline__ uint16_t bits(float x) {
    return __half_as_ushort(__float2half_rn(x));
}
__device__ __forceinline__ float sign(int lane) {
    return (0x9e3779b9u >> lane) & 1u ? -1.f : 1.f;
}
template<bool Inverse>
__device__ __forceinline__ float rotate(float x, int lane) {
    if constexpr (!Inverse) x *= sign(lane);
#pragma unroll
    for (int step = 1; step < Block; step *= 2) {
        const float other = __shfl_xor(x, step, Block);
        x = (lane & step) ? other - x : x + other;
    }
    x *= 0.1767766952966369f;  // 1 / sqrt(32)
    if constexpr (Inverse) x *= sign(lane);
    return x;
}

// One wave per block of 32; a row has 16 independently scaled blocks.
__device__ __forceinline__ void pack_block(Row* dst, const float* src, int i) {
    const int lane = i % Block;
    const float x = rotate<false>(src[i], lane);
    float peak = fabsf(x);
#pragma unroll
    for (int step = 1; step < Block; step *= 2)
        peak = fmaxf(peak, __shfl_xor(peak, step, Block));
    const float scale = peak / 127.f;
    const int q = peak > 0.f ? __float2int_rn(x * (127.f / peak)) : 0;
    reinterpret_cast<int8_t*>(dst->codes)[i] = int8_t(q);
    if (lane == 0) dst->scales[i / Block] = bits(scale);
}

// Both KV writers have 256 threads and share the same row format.
__device__ __forceinline__ void store(uint16_t* dst, const float* src, int thread) {
    auto* row = reinterpret_cast<Row*>(dst);
    pack_block(row, src, thread);
    pack_block(row, src, thread + 256);
    if (thread < R) row->rope[thread] = bits(src[Kr + thread]);
}

// Pack the dot-product queries once per head/row, rather than once per key split.
[[maybe_unused]] static __global__ void pack_queries(const float* query, int stride, int heads, Row* out) {
    const int row = int(blockIdx.y), head = int(blockIdx.x), i = int(threadIdx.x);
    const float* src = query + size_t(row) * stride + head * Kr;
    Row* dst = out + size_t(row) * heads + head;
    pack_block(dst, src, i);
    pack_block(dst, src, i + 256);
}

template<bool Inverse>
static __global__ void rotate_heads(float* data, int stride) {
    float* src = data + size_t(blockIdx.y) * stride + blockIdx.x * Kr;
    const int i = int(threadIdx.x);
    const int lane = i % Block;
    src[i] = rotate<Inverse>(src[i], lane);
    src[i + 256] = rotate<Inverse>(src[i + 256], lane);
}

[[maybe_unused]] static __global__ void unpack_rows(const Row* src, uint16_t* dst) {
    const Row& row = src[blockIdx.x];
    dst += size_t(blockIdx.x) * Fp16Words;
    for (int i = int(threadIdx.x); i < Kr; i += 256) {
        const float x = float(reinterpret_cast<const int8_t*>(row.codes)[i]) * half(row.scales[i / Block]);
        dst[i] = bits(rotate<true>(x, i % Block));
    }
    if (threadIdx.x < R) dst[Kr + threadIdx.x] = row.rope[threadIdx.x];
}

} // namespace strata::hy4g::kv8
