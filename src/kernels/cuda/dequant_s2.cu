#include "strata/kernels/dequant_s2.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int QK = 64;
constexpr int CODES_PER_BYTE = 4;

__global__ void dequant_s2_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                                  float* __restrict__ out, long long n_blocks) {
    const long long b = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float d = scales[b];
    const uint8_t* c = codes + b * (QK / CODES_PER_BYTE);
    float* y = out + b * QK;
    for (int j = 0; j < QK; ++j) {
        const int code = (c[j / CODES_PER_BYTE] >> ((j % CODES_PER_BYTE) * 2)) & 0x03;
        y[j] = (float)(code - 1) * d;
    }
}

}

void dequant_s2(const uint8_t* codes, const float* scales, float* out, int64_t n_blocks) {
    if (n_blocks <= 0) return;
    const int threads = 256;
    const long long blocks = (n_blocks + threads - 1) / threads;
    dequant_s2_kernel<<<(unsigned) blocks, threads>>>(codes, scales, out, n_blocks);
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dequant_s2: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}
