#include "strata/kernels/s_gemv.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int QK_S2 = 64;
constexpr int MAX_SHARED_HALVES = 4096;

__constant__ float c_codes[256][4];

bool g_lut_ready[64] = {};

void ensure_lut() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    if (g_lut_ready[dev]) return;
    float host[256][4];
    for (int b = 0; b < 256; ++b) {
        for (int k = 0; k < 4; ++k) {
            host[b][k] = (float) (((b >> (2 * k)) & 3) - 1);
        }
    }
    const cudaError_t e = cudaMemcpyToSymbol(c_codes, host, sizeof(host));
    if (e != cudaSuccess) {
        std::fprintf(stderr, "s2_gemv_fast: cudaMemcpyToSymbol failed: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    g_lut_ready[dev] = true;
}

template <bool STAGE_X>
__global__ void s2_gemv_fast_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ codes,
                                    const float* __restrict__ scales, float* __restrict__ y, long long n_in,
                                    long long n_out, int threads_per_row) {
    extern __shared__ float smem[];
    __half* sx = reinterpret_cast<__half*>(smem);
    float* partial = smem + (STAGE_X ? (MAX_SHARED_HALVES / 2) : 0);

    const long long o = blockIdx.x;
    if (o >= n_out) return;
    const int tid = threadIdx.x;

    if (STAGE_X) {
        const __half* xh = reinterpret_cast<const __half*>(x);
        for (long long i = tid; i < n_in; i += threads_per_row) sx[i] = xh[i];
        __syncthreads();
    }

    const long long n_quads = n_in / 4;
    const uint8_t* c = codes + o * n_quads;
    const float* s = scales + o * (n_in / QK_S2);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (long long q = tid; q < n_quads; q += threads_per_row) {
        const uint8_t byte = c[q];
        const float d = s[q >> 4];
        const float4 cv = *reinterpret_cast<const float4*>(&c_codes[byte][0]);
        if (STAGE_X) {
            const __half2 h01 = *reinterpret_cast<const __half2*>(&sx[q * 4]);
            const __half2 h23 = *reinterpret_cast<const __half2*>(&sx[q * 4 + 2]);
            a0 += cv.x * d * __low2float(h01);
            a1 += cv.y * d * __high2float(h01);
            a2 += cv.z * d * __low2float(h23);
            a3 += cv.w * d * __high2float(h23);
        } else {
            const uint2 xw2 = *reinterpret_cast<const uint2*>(x + q * 4);
            const __half2 h01 = *reinterpret_cast<const __half2*>(&xw2.x);
            const __half2 h23 = *reinterpret_cast<const __half2*>(&xw2.y);
            a0 += cv.x * d * __low2float(h01);
            a1 += cv.y * d * __high2float(h01);
            a2 += cv.z * d * __low2float(h23);
            a3 += cv.w * d * __high2float(h23);
        }
    }
    partial[tid] = (a0 + a1) + (a2 + a3);
    __syncthreads();
    for (int step = threads_per_row / 2; step > 0; step >>= 1) {
        if (tid < step) partial[tid] += partial[tid + step];
        __syncthreads();
    }
    if (tid == 0) y[o] = partial[0];
}

}

void s2_gemv_fast(const uint16_t* x, const uint8_t* codes, const float* scales, float* y, int64_t n_in,
                  int64_t n_out, int threads_per_row, bool stage_x) {
    if (n_in <= 0 || n_out <= 0) return;
    if (n_in % 4 != 0 || n_in % QK_S2 != 0) {
        std::fprintf(stderr, "s2_gemv_fast: n_in %lld must be a multiple of %d\n", (long long) n_in, QK_S2);
        std::exit(1);
    }
    ensure_lut();
    if (stage_x && n_in > MAX_SHARED_HALVES) {
        std::fprintf(stderr, "s2_gemv_fast: n_in %lld exceeds the %d-half shared staging limit\n",
                     (long long) n_in, MAX_SHARED_HALVES);
        std::exit(1);
    }
    const size_t smem = (stage_x ? MAX_SHARED_HALVES * sizeof(__half) : 0) +
                        (size_t) threads_per_row * sizeof(float);
    if (stage_x) {
        s2_gemv_fast_kernel<true><<<(unsigned) n_out, threads_per_row, smem>>>(x, codes, scales, y, n_in, n_out,
                                                                             threads_per_row);
    } else {
        s2_gemv_fast_kernel<false><<<(unsigned) n_out, threads_per_row, smem>>>(x, codes, scales, y, n_in, n_out,
                                                                              threads_per_row);
    }
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "s2_gemv_fast: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}
