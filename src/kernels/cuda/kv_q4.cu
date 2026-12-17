#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_q4: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__global__ void fwht256_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows, float scale) {
    constexpr int warp_size = 32;
    constexpr int N = 256;
    constexpr int el_w = N / warp_size;

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;

    const float* row_src = src + r * N;
    float* row_dst = dst + r * N;

    float reg[el_w];
    const int lane = threadIdx.x;

#pragma unroll
    for (int i = 0; i < el_w; ++i) reg[i] = row_src[i * warp_size + lane] * scale;

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < el_w; ++i) row_dst[i * warp_size + lane] = reg[i];
}

__device__ __forceinline__ uint16_t q4_group(float x, int lane, uint8_t& byte) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    int q = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = (uint8_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = (uint8_t) (qc | (qhi << 4));
    (void) lane;
    return f16_from_f32(d);
}

__device__ __forceinline__ void q4_store(uint8_t* pool, long long row, int b, int lane, uint16_t d, uint8_t byte) {
    block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * (long long) sizeof(block_q4_0) * 8) + b;
    if (lane == 0) blk->d = d;
    if (lane < 16) blk->qs[lane] = byte;
}

__global__ void kv_append_q4_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                    int step_stride, int planes,
                                    const float* __restrict__ kcur, const float* __restrict__ vcur,
                                    int kv_heads, int head_dim, int page_size, KvHostPools host) {
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    const bool is_v = (blockIdx.z % (unsigned) planes) == 1u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float x = (is_v ? vcur : kcur)[step_off + h * head_dim + b * QK4_0 + t];
    uint8_t byte;
    const uint16_t d = q4_group(x, t, byte);
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, t, d, byte);
    if (host.k_q4 != nullptr)
        q4_store(is_v ? host.v_q4 : host.k_q4, ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size), b, t,
                 d, byte);
}

__global__ void kv_append_q4_batch_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                          const int32_t* __restrict__ table, int64_t pos0,
                                          const float* __restrict__ K, const float* __restrict__ V,
                                          int kv_heads, int head_dim, int page_size, int is_v_grid, KvHostPools host,
                                          KvHostPools stage) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    const int h = blockIdx.y, b = blockIdx.z, th = threadIdx.x;
    const bool is_v = is_v_grid != 0;
    const float x = (is_v ? V : K)[t * (kv_heads * head_dim) + h * head_dim + b * QK4_0 + th];
    uint8_t byte;
    const uint16_t d = q4_group(x, th, byte);
    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, th, d, byte);
    if (host.k_q4 != nullptr) q4_store(is_v ? host.v_q4 : host.k_q4, row_id, b, th, d, byte);
    if (stage.k_q4 != nullptr) q4_store(is_v ? stage.v_q4 : stage.k_q4, row_id, b, th, d, byte);
}

__global__ void kv_gather_q4_kernel(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int blocks_per_head = head_dim / QK4_0;
    const int bytes_per_head = blocks_per_head * sizeof(block_q4_0);
    const long long total_blocks = n_ids * kv_heads * blocks_per_head;

    const long long blk_idx = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;

    const int t = threadIdx.x;
    const long long id = blk_idx / (kv_heads * blocks_per_head);
    const int rem = (int) (blk_idx % (kv_heads * blocks_per_head));
    const int h = rem / blocks_per_head;
    const int b = rem % blocks_per_head;

    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);

    const block_q4_0* k_blk = reinterpret_cast<const block_q4_0*>(k_q4 + row * bytes_per_head) + b;
    const block_q4_0* v_blk = reinterpret_cast<const block_q4_0*>(v_q4 + row * bytes_per_head) + b;
    const float kd = f32_from_f16(k_blk->d);
    const float vd = f32_from_f16(v_blk->d);
    const int j = t < 16 ? t : (t - 16);
    const uint8_t k_byte = k_blk->qs[j];
    const uint8_t v_byte = v_blk->qs[j];
    const int kq = (t < 16) ? ((k_byte & 0x0F) - 8) : ((k_byte >> 4) - 8);
    const int vq = (t < 16) ? ((v_byte & 0x0F) - 8) : ((v_byte >> 4) - 8);
    const long long dst_offset = ((id * kv_heads + h) * head_dim) + (b * QK4_0 + t);
    k_scratch[dst_offset] = f16_from_f32((float) kq * kd);
    v_scratch[dst_offset] = f16_from_f32((float) vq * vd);
}

struct QsaQ81 { half2 ds; int8_t qs[32]; };

template <int H>
__device__ __forceinline__ float fwht_xor32(float v) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    const int x = __float_as_int(v);
    if constexpr (H == 16)
        return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    else
        return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | H, 0xf, 0xf, false));
#else
    return __shfl_xor_sync(0xffffffffu, v, H, 32);
#endif
}

__device__ __forceinline__ float fwht_warp_sum32(float v) {
    v += fwht_xor32<16>(v);
    v += fwht_xor32<8>(v);
    v += fwht_xor32<4>(v);
    v += fwht_xor32<2>(v);
    v += fwht_xor32<1>(v);
    return v;
}

__device__ __forceinline__ void fwht256_regs(float (&reg)[8], int lane) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float val = reg[j], val2 = fwht_xor32<1>(val);
        reg[j] = (lane & 1) == 0 ? val + val2 : val2 - val;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float val = reg[j], val2 = fwht_xor32<2>(val);
        reg[j] = (lane & 2) == 0 ? val + val2 : val2 - val;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float val = reg[j], val2 = fwht_xor32<4>(val);
        reg[j] = (lane & 4) == 0 ? val + val2 : val2 - val;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float val = reg[j], val2 = fwht_xor32<8>(val);
        reg[j] = (lane & 8) == 0 ? val + val2 : val2 - val;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float val = reg[j], val2 = fwht_xor32<16>(val);
        reg[j] = (lane & 16) == 0 ? val + val2 : val2 - val;
    }
#pragma unroll
    for (int h = 32; h < 256; h *= 2) {
        const int step = h / 32;
#pragma unroll
        for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

__global__ void __launch_bounds__(128) qsa_q_norm_rope_fwht256_kernel(
        const float* __restrict__ qfull, int qfull_stride, const float* __restrict__ q_norm_w, float eps,
        const float* __restrict__ rope_cs, float* __restrict__ qcur, int n_rows, int n_head) {
    const int r = (int) (blockIdx.x * blockDim.y + threadIdx.y);
    if (r >= n_rows) return;
    const int lane = (int) threadIdx.x;
    const int tok = r / n_head;
    const float* src = qfull + (size_t) r * qfull_stride;
    float* dst = qcur + (size_t) r * 256;

    float reg[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = src[i * 32 + lane];
        reg[i] = v;
        ss += v * v;
    }
    ss = fwht_warp_sum32(ss);
    const float rms = rsqrtf(ss * (1.0f / 256.0f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] = reg[i] * rms * q_norm_w[i * 32 + lane];

    const float c = rope_cs[(size_t) tok * 128 + lane];
    const float sn = rope_cs[(size_t) tok * 128 + 32 + lane];
    const float x0 = reg[0], x1 = reg[1];
    reg[0] = x0 * c - x1 * sn;
    reg[1] = x0 * sn + x1 * c;

#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] *= (1.0f / 16.0f);
    fwht256_regs(reg, lane);
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i * 32 + lane] = reg[i];
}

__global__ void __launch_bounds__(32) kv_norm_rope_append_q8_fwht256_kernel(
        int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
        uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
        const int32_t* __restrict__ table, const int32_t* __restrict__ step, int step_stride,
        const float* __restrict__ kcur, const float* __restrict__ vcur, int cur_stride,
        const float* __restrict__ k_norm_w, float eps, const float* __restrict__ rope_cs,
        int kv_heads, int page_size, KvHostPools host) {
    const int h = (int) blockIdx.x;
    const int j = (int) (blockIdx.y >> 1);
    const bool is_v = (blockIdx.y & 1u) != 0u;
    const int lane = (int) threadIdx.x;
    const int32_t* st = step + (size_t) j * step_stride;
    const long long pos = (long long) __ldg(st + kStepPos);
    const float* src = (is_v ? vcur : kcur) + (size_t) j * cur_stride + (size_t) h * 256;

    float reg[8];
    if (!is_v) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = src[i * 32 + lane];
            reg[i] = v;
            ss += v * v;
        }
        ss = fwht_warp_sum32(ss);
        const float rms = rsqrtf(ss * (1.0f / 256.0f) + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) reg[i] = reg[i] * rms * k_norm_w[i * 32 + lane];
        const float c = rope_cs[(size_t) j * 128 + lane];
        const float sn = rope_cs[(size_t) j * 128 + 32 + lane];
        const float x0 = reg[0], x1 = reg[1];
        reg[0] = x0 * c - x1 * sn;
        reg[1] = x0 * sn + x1 * c;
#pragma unroll
        for (int i = 0; i < 8; ++i) reg[i] *= (1.0f / 16.0f);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) reg[i] = src[i * 32 + lane] * (1.0f / 16.0f);
    }
    fwht256_regs(reg, lane);

    const long long page = (long long) table[pos / page_size];
    const long long row_vram = (page >= 0) ? ((page * kv_heads + h) * page_size + (pos % page_size)) : -1;
    const long long row_host = (host.k_q != nullptr) ? (((pos / page_size) * kv_heads + h) * page_size + (pos % page_size)) : -1;
    int8_t* q_vram = row_vram >= 0 ? ((is_v ? v_q : k_q) + row_vram * 256) : nullptr;
    uint16_t* s_vram = row_vram >= 0 ? ((is_v ? v_scale : k_scale) + row_vram * 4) : nullptr;
    int8_t* q_host = row_host >= 0 ? ((is_v ? host.v_q : host.k_q) + row_host * 256) : nullptr;
    uint16_t* s_host = row_host >= 0 ? ((is_v ? host.v_scale : host.k_scale) + row_host * 4) : nullptr;

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float x0 = reg[2 * g], x1 = reg[2 * g + 1];
        float a = fmaxf(fabsf(x0), fabsf(x1));
        a = fmaxf(a, fwht_xor32<16>(a));
        a = fmaxf(a, fwht_xor32<8>(a));
        a = fmaxf(a, fwht_xor32<4>(a));
        a = fmaxf(a, fwht_xor32<2>(a));
        a = fmaxf(a, fwht_xor32<1>(a));
        const uint16_t sbits = f16_from_f32(a / 127.0f);
        const float sf = f32_from_f16(sbits);
        int q0 = 0, q1 = 0;
        if (sf > 0.0f) {
            q0 = __float2int_rn(x0 / sf);
            q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
            q1 = __float2int_rn(x1 / sf);
            q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        }
        const int off0 = g * 64 + lane, off1 = g * 64 + 32 + lane;
        if (q_vram != nullptr) {
            q_vram[off0] = (int8_t) q0;
            q_vram[off1] = (int8_t) q1;
            if (lane == 0) s_vram[g] = sbits;
        }
        if (q_host != nullptr) {
            q_host[off0] = (int8_t) q0;
            q_host[off1] = (int8_t) q1;
            if (lane == 0) s_host[g] = sbits;
        }
    }
}

__global__ void __launch_bounds__(32) kv_append_q8_fwht256_kernel(
        int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
        uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
        const int32_t* __restrict__ table, const int32_t* __restrict__ step, int step_stride,
        const float* __restrict__ kcur, const float* __restrict__ vcur, int cur_stride,
        int kv_heads, int page_size, KvHostPools host) {
    const int h = (int) blockIdx.x;
    const int j = (int) (blockIdx.y >> 1);
    const bool is_v = (blockIdx.y & 1u) != 0u;
    const int lane = (int) threadIdx.x;
    const int32_t* st = step + (size_t) j * step_stride;
    const long long pos = (long long) __ldg(st + kStepPos);
    const float* src = (is_v ? vcur : kcur) + (size_t) j * cur_stride + (size_t) h * 256;

    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] = src[i * 32 + lane] * (1.0f / 16.0f);
    fwht256_regs(reg, lane);

    const long long page = (long long) table[pos / page_size];
    const long long row_vram = (page >= 0) ? ((page * kv_heads + h) * page_size + (pos % page_size)) : -1;
    const long long row_host = (host.k_q != nullptr) ? (((pos / page_size) * kv_heads + h) * page_size + (pos % page_size)) : -1;
    int8_t* q_vram = row_vram >= 0 ? ((is_v ? v_q : k_q) + row_vram * 256) : nullptr;
    uint16_t* s_vram = row_vram >= 0 ? ((is_v ? v_scale : k_scale) + row_vram * 4) : nullptr;
    int8_t* q_host = row_host >= 0 ? ((is_v ? host.v_q : host.k_q) + row_host * 256) : nullptr;
    uint16_t* s_host = row_host >= 0 ? ((is_v ? host.v_scale : host.k_scale) + row_host * 4) : nullptr;

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float x0 = reg[2 * g], x1 = reg[2 * g + 1];
        float a = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o, 32));
        const uint16_t sbits = f16_from_f32(a / 127.0f);
        const float sf = f32_from_f16(sbits);
        int q0 = 0, q1 = 0;
        if (sf > 0.0f) {
            q0 = __float2int_rn(x0 / sf);
            q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
            q1 = __float2int_rn(x1 / sf);
            q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        }
        const int off0 = g * 64 + lane, off1 = g * 64 + 32 + lane;
        if (q_vram != nullptr) {
            q_vram[off0] = (int8_t) q0;
            q_vram[off1] = (int8_t) q1;
            if (lane == 0) s_vram[g] = sbits;
        }
        if (q_host != nullptr) {
            q_host[off0] = (int8_t) q0;
            q_host[off1] = (int8_t) q1;
            if (lane == 0) s_host[g] = sbits;
        }
    }
}

template <bool WRITE_Q8>
__global__ void __launch_bounds__(128) fwht256_gate_q8_1_kernel(
        const float* __restrict__ attn_in, const float* __restrict__ qfull,
        float* __restrict__ attn_out, QsaQ81* __restrict__ xq, int64_t n_rows) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    const int lane = (int) threadIdx.x;
    const float* src = attn_in + r * 256;
    const float* g_row = qfull + (2 * r + 1) * 256;
    float* dst = attn_out + r * 256;

    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] = src[i * 32 + lane] * (1.0f / 16.0f);
    fwht256_regs(reg, lane);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int ch = i * 32 + lane;
        const float raw_g = g_row[ch];
        const float val = reg[i] * (1.0f / (1.0f + expf(-raw_g)));
        dst[ch] = val;
        if constexpr (WRITE_Q8) {
#pragma clang fp contract(off)
            float amax = fabsf(val), sum = val;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 32));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o, 32);
            const float d = q8_1_finite(amax / 127.0f);
            QsaQ81& blk = xq[r * 8 + i];
            blk.qs[lane] = q8_1_quant(val, d, amax);
            if (lane == 0) blk.ds = q8_1_ds(d, sum);
        }
    }
}

void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256) {
        std::fprintf(stderr, "%s: head_dim must be 256 (the Hadamard transform's size)\n", what);
        std::exit(1);
    }
}

}

void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    const int rows_per_block = 4;
    const int64_t num_blocks = (n_rows + rows_per_block - 1) / rows_per_block;
    fwht256_kernel<<<dim3((unsigned) num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        src, dst, n_rows, 1.0f / 16.0f);
    check("fwht256 launch");
}

void kv_append_q8_fwht256_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                const int32_t* page_table, const int32_t* step, int step_stride,
                                const float* kcur, const float* vcur, int cur_stride, int n_tok,
                                const QsaShapes& s, void* stream, const KvHostPools* host) {
    if (n_tok <= 0) return;
    need_256(s, "kv_append_q8_fwht256");
    kv_append_q8_fwht256_kernel<<<dim3((unsigned) s.n_head_kv, (unsigned) (2 * n_tok)), 32, 0,
                                  (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, step_stride, kcur, vcur, cur_stride,
        (int) s.n_head_kv, (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_q8_fwht256 launch");
}

void qsa_q_norm_rope_fwht256_cuda(const float* qfull, int qfull_stride, const float* q_norm_w, float eps,
                                  const float* rope_cs, float* qcur, int n_tok, int n_head, void* stream) {
    const int n_rows = n_tok * n_head;
    if (n_rows <= 0) return;
    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((n_rows + rows_per_block - 1) / rows_per_block);
    qsa_q_norm_rope_fwht256_kernel<<<num_blocks, dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        qfull, qfull_stride, q_norm_w, eps, rope_cs, qcur, n_rows, n_head);
    check("qsa_q_norm_rope_fwht256 launch");
}

void kv_norm_rope_append_q8_fwht256_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                          const int32_t* page_table, const int32_t* step, int step_stride,
                                          const float* kcur, const float* vcur, int cur_stride,
                                          const float* k_norm_w, float eps, const float* rope_cs,
                                          int n_tok, const QsaShapes& s, void* stream, const KvHostPools* host) {
    if (n_tok <= 0) return;
    need_256(s, "kv_norm_rope_append_q8_fwht256");
    kv_norm_rope_append_q8_fwht256_kernel<<<dim3((unsigned) s.n_head_kv, (unsigned) (2 * n_tok)), 32, 0,
                                            (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, step_stride, kcur, vcur, cur_stride,
        k_norm_w, eps, rope_cs, (int) s.n_head_kv, (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_norm_rope_append_q8_fwht256 launch");
}

void fwht256_gate_q8_1_cuda(const float* attn_in, const float* qfull, float* attn_out,
                            void* xq_out, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((n_rows + rows_per_block - 1) / rows_per_block);
    if (xq_out != nullptr)
        fwht256_gate_q8_1_kernel<true><<<num_blocks, dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
            attn_in, qfull, attn_out, static_cast<QsaQ81*>(xq_out), n_rows);
    else
        fwht256_gate_q8_1_kernel<false><<<num_blocks, dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
            attn_in, qfull, attn_out, nullptr, n_rows);
    check("fwht256_gate_q8_1 launch");
}

void kv_append_q4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_q4");
    const int planes = (v_q4 == nullptr || (v_q4 == k_q4 && vcur == kcur)) ? 1 : 2;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) (n_steps * planes));
    kv_append_q4_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, step, step_stride, planes, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_q4 launch");
}

void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    kv_append_q4_steps(k_q4, v_q4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_q4");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0));
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{}, st = stage ? *stage : KvHostPools{};
    for (int is_v = 0; is_v < 2; ++is_v)
        kv_append_q4_batch_kernel<<<grid, 32, 0, cs>>>(k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv,
                                                       (int) s.head_dim, (int) s.page_size, is_v, h, st);
    check("kv_append_q4 batch launch");
}

void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    const int blocks_per_head = (int) (s.head_dim / QK4_0);
    const int64_t total_blocks = max_ids * s.n_head_kv * blocks_per_head;
    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((total_blocks + rows_per_block - 1) / rows_per_block);
    kv_gather_q4_kernel<<<dim3(num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
        v_scratch);
    check("kv_gather_q4 launch");
}

}
