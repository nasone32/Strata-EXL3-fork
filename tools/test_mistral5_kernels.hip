#include "../src/mistral5/m5_fast_prefill.cuh"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

__device__ float f16_to_f32_d(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ uint16_t f32_to_f16_d(float x) { return __half_as_ushort(__float2half_rn(x)); }
__device__ float bf16_to_f32_d(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ float bf16_round_d(float x) { return strata::m5_pf::m5_bf16_round(x); }
__device__ __forceinline__ float sigmoid_d(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_d(float x) { return x * sigmoid_d(x); }
__device__ __forceinline__ float softplus_d(float x) { return x > 20.0f ? x : log1pf(__expf(x)); }
__device__ __forceinline__ void fwht128_smem(float* v, uint32_t tid) {
#pragma unroll
    for (int h = 1; h < 128; h <<= 1) {
        if (tid < 64u) {
            const int blk = (int)tid / h;
            const int rem = (int)tid % h;
            const int base = blk * (2 * h) + rem;
            const float a = v[base];
            const float b = v[base + h];
            v[base] = a + b;
            v[base + h] = a - b;
        }
        __syncthreads();
    }
    v[tid] = v[tid] * 0.08838834764831845f;
    __syncthreads();
}
__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < 8) ? smem[lane] : 0.0f;
        total += __shfl_xor_sync(0xffffffffu, total, 4);
        total += __shfl_xor_sync(0xffffffffu, total, 2);
        total += __shfl_xor_sync(0xffffffffu, total, 1);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}
__device__ __forceinline__ float post_out_value(float v, const uint16_t* svh_entry, bool clamp_relu2, float clamp_scale) {
    float x = bf16_round_d(v * f16_to_f32_d(*svh_entry));
    if (clamp_relu2) {
        const float c = clamp_scale * tanhf(x / clamp_scale);
        const float r = c > 0.0f ? c : 0.0f;
        x = bf16_round_d(r * r);
    }
    return x;
}
__device__ __forceinline__ uint32_t m5_extract_u32_msb(uint32_t w0, uint32_t w1, uint32_t w2, int d) {
    if (d == 0) return w0;
    if (d < 32) return __builtin_amdgcn_alignbit(w0, w1, 32 - d);
    if (d == 32) return w1;
    return __builtin_amdgcn_alignbit(w1, w2, 64 - d);
}
#include "../src/mistral5/m5_q8.cuh"
#include "../src/mistral5/m5_dense6.cuh"
#include "../src/mistral5/m5_moe_mr.cuh"
#include "../src/mistral5/m5_fusion.cuh"
#ifndef STRATA_WMMA_GFX11
#define STRATA_WMMA_GFX11 1
#endif
#include "../src/mistral5/m5_dsa_fast.cuh"
#include "../src/mistral5/m5_adaptive_mtp.hpp"

static void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
template<class T> struct Buffer {
    T* ptr = nullptr;
    std::vector<T> host;
    explicit Buffer(size_t n) : host(n) { check(hipMalloc(&ptr, n * sizeof(T))); }
    ~Buffer() { (void)hipFree(ptr); }
    void upload() { check(hipMemcpy(ptr, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice)); }
    void download() { check(hipMemcpy(host.data(), ptr, host.size() * sizeof(T), hipMemcpyDeviceToHost)); }
};

template<int W> int decode(const uint32_t* tile, int k, int n) {
    const int t = (k / 8) * 128 + n * 8 + k % 8;
    const int end = (t + 1) * W / 16;
    uint32_t state = 0;
    for (int i = end - 16; i < end; ++i) {
        int bit = (i + W * 16) % (W * 16);
        state = (state << 1) | ((tile[bit / 32] >> (31 - bit % 32)) & 1);
    }
    const uint32_t x = state * 0xDCD12Du;
    return (int((x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)) - 509) >> 2;
}

__global__ void dense6_states(int* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = m5_dense6_weight<true>(i | 0xabcd0000u);
}

static void check_dense6_states() {
    Buffer<int> out(65536);
    dense6_states<<<256, 256>>>(out.ptr);
    check(hipGetLastError());
    out.download();
    for (unsigned i = 0; i < 65536; ++i) {
        const uint32_t x = i * 0xDCD12Du;
        const int sum = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
        if (out.host[i] != ((sum - 509) >> 2)) throw std::runtime_error("dense6 state mismatch");
    }
}

template<int R, int Parts> void dense6() {
    constexpr int ki = 64, nj = Parts == 4 ? 104 : 16;
    Buffer<uint32_t> tr(ki * nj * 48);
    Buffer<float> x(R * ki * 16), y(R * nj * 16);
    std::mt19937 rng(1701 + R + Parts);
    for (auto& v : tr.host) v = rng();
    for (auto& v : x.host) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    tr.upload();
    x.upload();
    k_m5_dense6<R, Parts><<<nj, Parts * 32>>>(tr.ptr, x.ptr, y.ptr, ki, nj);
    check(hipGetLastError());
    y.download();
    for (int row = 0; row < R; ++row) for (int n = 0; n < nj * 16; ++n) {
        float sum = 0;
        for (int p = 0; p < Parts; ++p) {
            float acc[2] = {};
            for (int k = p * ki / Parts; k < (p + 1) * ki / Parts; ++k) {
                const auto* tile = tr.host.data() + (k * nj + n / 16) * 48;
                for (int i = 0; i < 16; ++i)
                    acc[i / 8] = std::fma(x.host[(row * ki + k) * 16 + i],
                                         float(decode<96>(tile, i, n % 16)), acc[i / 8]);
            }
            sum += acc[0] + acc[1];
        }
        if (sum != y.host[row * nj * 16 + n]) throw std::runtime_error("dense6 FP32 mismatch");
    }
    if constexpr (R == 3) {
        Buffer<float> native(y.host.size());
        k_m5_dense6<R, Parts, true><<<nj, Parts * 32>>>(tr.ptr, x.ptr, native.ptr, ki, nj);
        check(hipGetLastError());
        native.download();
        if (native.host != y.host) throw std::runtime_error("native dense6 FP32 mismatch");
    }
    if constexpr (R < 8) dense6<R + 1, Parts>();
}

template<int W, int Parts, int Tiles> void moe_mr_test() {
    using namespace strata::m5_pf;
    constexpr int ki = (Parts == 1) ? 16 : 32;
    constexpr int nj = (Parts == 1) ? 18 : 12;
    constexpr int n_exp = 5, R = 16, top_k = 4;
    const size_t exp_words = (size_t)ki * nj * (W / 2);
    Buffer<uint32_t> tr(n_exp * exp_words);
    Buffer<M5ExpertMatDev> mats(n_exp);
    Buffer<int32_t> ids(R), sb_e(R), sb_s(R), sb_r(R), sb_c(1), so_e(R), so_t(R), so_o(R);
    Buffer<float> x(R * ki * 16), y_t1(R * nj * 16), y_mr(R * nj * 16);
    std::mt19937 rng(2200 + W + Parts);
    for (auto& v : tr.host) v = rng();
    for (auto& v : x.host) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    for (int e = 0; e < n_exp; ++e)
        mats.host[e] = {tr.ptr + e * exp_words, nullptr, nullptr, ki, nj, W};

    ids.host = {2, -1, 0, 2,  4, 2, 1, 0,  2, 3, -1, 2,  3, 3, 4, 4};
    tr.upload(); mats.upload(); ids.upload(); x.upload();

    check(hipMemset(y_t1.ptr, 0, R * nj * 16 * sizeof(float)));
    k_m5_moe_t1_pf<M5ExpertMatDev, W, Parts, Tiles, 4><<<dim3((nj + Tiles - 1) / Tiles, R), Parts * Tiles * 32>>>(
        mats.ptr, ids.ptr, x.ptr, y_t1.ptr, ki * 16, nj * 16, nj);
    check(hipGetLastError());
    y_t1.download();

    auto ref_val = [&](int e, const float* xr, int n) {
        float sum = 0;
        for (int p = 0; p < Parts; ++p) {
            float acc[2] = {};
            for (int k = (ki * p) / Parts; k < (ki * (p + 1)) / Parts; ++k) {
                const auto* tile = tr.host.data() + e * exp_words + (k * nj + n / 16) * (W / 2);
                for (int i = 0; i < 16; ++i)
                    acc[i / 8] = std::fma(xr[k * 16 + i], float(decode<W>(tile, i, n % 16)), acc[i / 8]);
            }
            sum += acc[0] + acc[1];
        }
        return sum;
    };

    for (int r = 0; r < R; ++r) {
        const int e = ids.host[r];
        for (int n = 0; n < nj * 16; ++n) {
            const float exp_v = (e < 0) ? 0.0f : ref_val(e, &x.host[r * ki * 16], n);
            if (exp_v != y_t1.host[r * nj * 16 + n]) throw std::runtime_error("moe_t1_pf FP32 mismatch");
        }
    }

    k_m5_moe_plan_small<<<1, 128>>>(ids.ptr, R, top_k, sb_e.ptr, sb_s.ptr, sb_r.ptr, sb_c.ptr,
                                    so_e.ptr, so_t.ptr, so_o.ptr);
    check(hipGetLastError());
    sb_c.download(); so_e.download(); so_t.download(); so_o.download();
    Buffer<float> x_sorted(R * ki * 16);
    int valid = 0;
    while (valid < R && so_e.host[valid] >= 0) {
        const int orig = so_o.host[valid];
        if (so_e.host[valid] != ids.host[orig] || so_t.host[valid] != orig / top_k)
            throw std::runtime_error("moe_plan_small metadata mismatch");
        std::copy_n(&x.host[orig * ki * 16], ki * 16, &x_sorted.host[valid * ki * 16]);
        ++valid;
    }
    if (valid != 14 || sb_c.host[0] != 5) throw std::runtime_error("moe_plan_small count mismatch");
    x_sorted.upload();
    check(hipMemset(y_mr.ptr, 0, R * nj * 16 * sizeof(float)));
    k_m5_moe_grouped_mr4<M5ExpertMatDev, W, Parts, Tiles, 4><<<dim3((nj + Tiles - 1) / Tiles, R), Parts * Tiles * 32>>>(
        mats.ptr, sb_e.ptr, sb_s.ptr, sb_r.ptr, sb_c.ptr, x_sorted.ptr, y_mr.ptr, ki * 16, nj * 16, nj);
    check(hipGetLastError());
    y_mr.download();
    for (int p = 0; p < valid; ++p) {
        const int orig = so_o.host[p];
        for (int n = 0; n < nj * 16; ++n) {
            if (y_mr.host[p * nj * 16 + n] != y_t1.host[orig * nj * 16 + n])
                throw std::runtime_error("moe_grouped_mr4 FP32 mismatch");
        }
    }
}

template<int W> void projections() {
    using namespace strata::m5_pf;
    constexpr int M = 83, K = 128, N = 128, words = K * N / 256 * (W / 2);
    Buffer<uint32_t> tr(2 * words);
    Buffer<_Float16> x(M * K);
    Buffer<float> y(M * N);
    Buffer<M5ExpertMatDev> mats(2);
    Buffer<int> groups(7);
    std::mt19937 rng(W);
    for (auto& v : tr.host) v = rng();
    for (auto& v : x.host) v = int(rng() % 9) - 4;
    for (int e = 0; e < 2; ++e)
        mats.host[e] = {tr.ptr + e * words, nullptr, nullptr, K / 16, N / 16, W};
    groups.host = {1, 0, 0, 17, 17, M - 17, 2};
    groups.upload();
    mats.upload();
    tr.upload();
    x.upload();
    auto* a = reinterpret_cast<uint16_t*>(x.ptr);
    for (int mode = 0; mode < 4; ++mode) {
        check(hipMemset(y.ptr, 0xff, M * N * sizeof(float)));
        if (mode == 0)
            k_m5_exl3_wmma_direct<W, 64><<<dim3(N / 64, 2), 128>>>(tr.ptr, a, y.ptr, M, K, N, N / 16);
        else if (mode == 1)
            k_m5_exl3_wmma_direct<W, 32><<<dim3(N / 64, 3), 128>>>(tr.ptr, a, y.ptr, M, K, N, N / 16);
        else if (mode == 3)
            k_m5_wave_grouped<W><<<dim3(N / 64, 3), 128>>>(
                mats.ptr, groups.ptr, groups.ptr + 2, groups.ptr + 4, groups.ptr + 6, a, y.ptr, N / 16);
        else
            k_m5_exl3_grouped_wmma_direct<W, 32><<<dim3(N / 64, 3), 128>>>(
                mats.ptr, groups.ptr, groups.ptr + 2, groups.ptr + 4, groups.ptr + 6, a, y.ptr, K, N, N / 16);
        y.download();
        float max_error = 0;
        for (int m = 0; m < M; ++m) {
            const auto* base = tr.host.data() + (((mode == 2 || mode == 3) && m < 17) ? words : 0);
            for (int n = 0; n < N; ++n) {
                int sum = 0;
                for (int k = 0; k < K; ++k) {
                    auto* tile = base + (k / 16 * (N / 16) + n / 16) * (W / 2);
                    sum += int(x.host[m * K + k]) * decode<W>(tile, k % 16, n % 16);
                }
                const float delta = std::fabs(y.host[m * N + n] - sum);
                max_error = std::max(max_error, delta);

                if (!(delta < 0.01f)) {
                    std::fprintf(stderr, "W=%d mode=%d row=%d col=%d got=%.10g expected=%d\n",
                                 W, mode, m, n, y.host[m * N + n], sum);
                    throw std::runtime_error("WMMA projection mismatch");
                }
            }
        }
        std::printf("W=%d mode=%d max_abs=%g\n", W, mode, max_error);
    }
    std::printf("WMMA WORDS=%d dense 32/64 and grouped 17+66 rows OK\n", W);
}

static void check_index_append() {

    constexpr int rows = 33, offset = 7, groups = 2 * (rows + offset);
    Buffer<float> x(rows * 128), gamma(128), bias(128), normalized(rows * 128);
    Buffer<int> status(1), live(1);
    Buffer<M5Q8Group> expected(groups), actual(groups);
    live.host[0] = offset;
    for (int j = 0; j < 128; ++j) {
        gamma.host[j] = (j + 1) / 64.f;
        bias.host[j] = (j % 7) / 32.f;
        for (int r = 0; r < rows; ++r) {
            const int i = r * 128 + j;
            const float sign = ((r+j)&1) ? 1.f : -1.f;
            x.host[i] = r + sign;
            normalized.host[i] = sign * gamma.host[j] + bias.host[j];
        }
    }
    x.upload(); gamma.upload(); bias.upload(); normalized.upload();
    live.upload(); status.upload(); expected.upload(); actual.upload();
    k_m5_index_append<<<rows,256>>>(x.ptr, gamma.ptr, bias.ptr, 0.f, actual.ptr, status.ptr, live.ptr);
    k_m5_cache_q8<<<rows*2,32>>>(normalized.ptr, expected.ptr, status.ptr, live.ptr, 2);
    actual.download(); expected.download(); status.download();
    if (status.host[0] || __builtin_memcmp(actual.host.data(), expected.host.data(), groups*sizeof(M5Q8Group)))
        throw std::runtime_error("index append mismatch");
    std::puts("DSA fused index append exact Q8 OK");
}

static void q8() {
    constexpr int groups = 129;
    Buffer<float> x(64 * groups);
    Buffer<M5Q8Group> out(groups);
    Buffer<int> status(1);
    std::mt19937 rng(123);
    for (size_t i = 64; i < x.host.size(); ++i) x.host[i] = (int(rng() % 513) - 256) / 32.f;
    x.upload();
    status.upload();
    k_m5_cache_q8<<<groups, 32>>>(x.ptr, out.ptr, status.ptr);
    out.download();
    status.download();
    if (status.host[0]) throw std::runtime_error("unexpected Q8 error");
    for (int g = 0; g < groups; ++g) {
        float expected[64]{}, peak = 0;
        for (int i = 0; i < 64; ++i) {
            for (int j = 0; j < 64; ++j)
                expected[i] += (__builtin_parity(i & j) ? -1 : 1) * x.host[g * 64 + j] / 8;
            peak = std::max(peak, std::fabs(expected[i]));
        }
        const _Float16 scale = peak / 127.f;
        if (__builtin_bit_cast(uint16_t, scale) != out.host[g].scale) throw std::runtime_error("Q8 scale");
        for (int i = 0; i < 64; ++i) {
            float code = scale ? std::nearbyint(expected[i] / float(scale)) : 0;
            if (code != out.host[g].code[i]) throw std::runtime_error("Q8 code");
        }
    }
    const auto orig = x.host;
    k_m5_rotate64<false><<<groups, 32>>>(x.ptr);
    k_m5_rotate64<false><<<groups, 32>>>(x.ptr);
    x.download();
    if (orig != x.host) throw std::runtime_error("inverse Hadamard");
    x.host[0] = INFINITY;
    x.upload();
    k_m5_cache_q8<<<groups, 32>>>(x.ptr, out.ptr, status.ptr);
    status.download();
    if (!status.host[0]) throw std::runtime_error("missing nonfinite Q8 error");
    std::puts("Q8 scales, codes, inverse, zero and nonfinite inputs OK");
}

__global__ void __launch_bounds__(256) ref_wide_read_rms(
    const float* __restrict__ streams, const float* __restrict__ read_logit,
    const float* __restrict__ norm_w, float* __restrict__ out,
    int dim, int nstreams, float eps) {
    __shared__ float sred[8];
    __shared__ float sfac[8];
    const int row = blockIdx.x;
    if ((int)threadIdx.x < nstreams && threadIdx.x < 8) sfac[threadIdx.x] = sigmoid_d(read_logit[threadIdx.x]);
    __syncthreads();
    const float* row_s = streams + (size_t)row * nstreams * dim;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float mix = 0.0f;
        for (int s = 0; s < nstreams; ++s) mix += sfac[s] * row_s[(size_t)s * dim + d];
        const float x = bf16_round_d(mix);
        sq = fmaf(x, x, sq);
    }
    const float tot = block_sum_256(sq, sred);
    const float inv = rsqrtf(tot / (float)dim + eps);
    float* dst = out + (size_t)row * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float mix = 0.0f;
        for (int s = 0; s < nstreams; ++s) mix += sfac[s] * row_s[(size_t)s * dim + d];
        const float x = bf16_round_d(mix);
        dst[d] = bf16_round_d(x * inv * norm_w[d]);
    }
}

__global__ void __launch_bounds__(128) ref_rotate_input(
    const float* __restrict__ x, const uint16_t* __restrict__ suh, float* __restrict__ xrot,
    int Kpad, int x_stride) {
    const int g = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    __shared__ float v[128];
    const int col = g * 128 + tid;
    const float xv = (col < x_stride) ? x[(size_t)row * x_stride + col] : 0.0f;
    v[tid] = xv * f16_to_f32_d(suh[col]);
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    xrot[(size_t)row * Kpad + col] = v[tid];
}

__global__ void __launch_bounds__(128) ref_out_h128(
    const float* __restrict__ partial, const uint16_t* __restrict__ svh, float* __restrict__ y, int Npad) {
    const int g = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    __shared__ float v[128];
    const int col = g * 128 + tid;
    v[tid] = partial[(size_t)row * Npad + col] * kM5FuseGridStep;
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    y[(size_t)row * Npad + col] = bf16_round_d(v[tid] * f16_to_f32_d(svh[col]));
}

__global__ void __launch_bounds__(256) ref_clamped_relu2(float* __restrict__ x, int64_t n, float scale) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float c = scale * tanhf(x[i] / scale);
    const float r = c > 0.0f ? c : 0.0f;
    x[i] = bf16_round_d(r * r);
}

__global__ void __launch_bounds__(256) ref_wide_write(
    float* __restrict__ streams, const float* __restrict__ update, const float* __restrict__ extra_update,
    const float* __restrict__ write_logit, const float* __restrict__ retention_logit,
    float max_forget, int dim, int nstreams) {
    __shared__ float sw[8], sr[8];
    if ((int)threadIdx.x < nstreams && threadIdx.x < 8) {
        sw[threadIdx.x] = 2.0f * sigmoid_d(write_logit[threadIdx.x]);
        sr[threadIdx.x] = 1.0f - max_forget * sigmoid_d(-retention_logit[threadIdx.x]);
    }
    __syncthreads();
    const int row = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const size_t uidx = (size_t)row * dim + d;
    float u = update ? update[uidx] : 0.0f;
    if (extra_update) u = bf16_round_d(u + extra_update[uidx]);
    float* row_s = streams + (size_t)row * nstreams * dim;
    for (int s = 0; s < nstreams; ++s) {
        const size_t idx = (size_t)s * dim + d;
        row_s[idx] = row_s[idx] * sr[s] + u * sw[s];
    }
}

__global__ void __launch_bounds__(256) ref_combine_routes(
    const float* __restrict__ route_out, const float* __restrict__ weights,
    float* __restrict__ latent_acc, int topk, int dim) {
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int d = tid; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < topk; ++k)
            acc = fmaf(weights[(size_t)row * topk + k], route_out[((size_t)row * topk + k) * dim + d], acc);
        latent_acc[(size_t)row * dim + d] = bf16_round_d(acc);
    }
}

__global__ void __launch_bounds__(256) ref_rmsnorm_out(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int dim, float eps) {
    __shared__ float sred[8];
    const int row = blockIdx.x;
    const float* xr = x + (size_t)row * dim;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) sq = fmaf(xr[d], xr[d], sq);
    const float inv = rsqrtf(block_sum_256(sq, sred) / (float)dim + eps);
    float* yr = y + (size_t)row * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) yr[d] = bf16_round_d(xr[d] * inv * w[d]);
}

__global__ void __launch_bounds__(64) ref_gdp_onorm(
    const float* __restrict__ rec, const float* __restrict__ gate, const float* __restrict__ w,
    float* __restrict__ out, int heads, int dv, float eps) {
    const int row = blockIdx.y, head = blockIdx.x, tid = threadIdx.x;
    __shared__ float red[4];
    const size_t base = ((size_t)row * heads + head) * dv;
    float sq = 0.0f;
    if (tid < dv) {
        const float zv = rec[base + tid] * silu_d(gate[base + tid]);
        sq = zv * zv;
    }
    sq += __shfl_xor_sync(0xffffffffu, sq, 16);
    sq += __shfl_xor_sync(0xffffffffu, sq, 8);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1]) / (float)dv + eps);
    if (tid < dv) {
        const float zv = rec[base + tid] * silu_d(gate[base + tid]);
        out[base + tid] = bf16_round_d(zv * inv * w[head * dv + tid]);
    }
}

template <int BLOCK_SIZE, int NT>
__global__ void __launch_bounds__(BLOCK_SIZE) ref_bf16_mmvf(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, int n_in, int n_tok, bool bf16_out) {
    const int t = threadIdx.x;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(w + (size_t)blockIdx.x * n_in);
    __shared__ float partials[NT][32];
    if (t < 32) for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
    __syncthreads();
    float acc[NT]{};
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = __ldg(weights2 + pair);
        const float w0 = bf16_to_f32_d((uint16_t)weight), w1 = bf16_to_f32_d((uint16_t)(weight >> 16));
        for (int k = 0; k < NT; ++k) {
            if (k < n_tok) {
                const float2 in = __ldg(reinterpret_cast<const float2*>(x + (size_t)k * ldx) + pair);
                acc[k] = __fmaf_rn(w0, in.x, acc[k]);
                acc[k] = __fmaf_rn(w1, in.y, acc[k]);
            }
        }
    }
    for (int k = 0; k < NT; ++k) {
        for (int off = 16; off > 0; off >>= 1) acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], off, 32);
    }
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0) for (int k = 0; k < NT; ++k) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32) {
            for (int k = 0; k < NT; ++k) {
                float v = partials[k][t];
                for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 32);
                acc[k] = v;
            }
        }
    }
    if (t == 0) {
        for (int k = 0; k < NT; ++k)
            if (k < n_tok) y[(size_t)k * ldy + blockIdx.x] = bf16_out ? bf16_round_d(acc[k]) : acc[k];
    }
}

__global__ void __launch_bounds__(256) ref_conv_silu(
    float* __restrict__ hist, const float* __restrict__ x, const float* __restrict__ wconv,
    float* __restrict__ out, int rows, int channels, float* __restrict__ snap) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float w0 = wconv[c * 4 + 0], w1 = wconv[c * 4 + 1], w2 = wconv[c * 4 + 2], w3 = wconv[c * 4 + 3];
    float s0 = hist[c * 3 + 0], s1 = hist[c * 3 + 1], s2 = hist[c * 3 + 2];
    for (int t = 0; t < rows; ++t) {
        const float xv = x[(size_t)t * channels + c];
        float y = bf16_round_d(s0 * w0 + s1 * w1 + s2 * w2 + xv * w3);
        out[(size_t)t * channels + c] = bf16_round_d(silu_d(y));
        s0 = s1; s1 = s2; s2 = bf16_round_d(xv);
        if (snap) {
            float* sp = snap + (size_t)t * (channels * 3) + c * 3;
            sp[0] = s0; sp[1] = s1; sp[2] = s2;
        }
    }
    hist[c * 3 + 0] = s0; hist[c * 3 + 1] = s1; hist[c * 3 + 2] = s2;
}

__global__ void __launch_bounds__(256) ref_gdp_gates(
    const float* __restrict__ dlog, const float* __restrict__ blog,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float* __restrict__ logdec, float* __restrict__ beta, int rows, int heads, int nh) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * heads) return;
    const int h = i % heads;
    logdec[i] = -__expf(a_log[h]) * softplus_d(dlog[i] + dt_bias[h]);
    for (int u = 0; u < nh; ++u) beta[(size_t)i * nh + u] = sigmoid_d(blog[(size_t)i * nh + u]);
}

static void fusion_parity_test() {
    using namespace strata::m5_pf;
    constexpr int rows = 5, D = 3072, S = 3, LD = 768, topk = 10, heads = 24, dv = 64, Nff = 4096;
    std::mt19937 rng(4242);
    auto fill_f = [&](Buffer<float>& b, float lo = -1.5f, float hi = 1.5f) {
        std::uniform_real_distribution<float> dist(lo, hi);
        for (auto& v : b.host) v = dist(rng);
        b.upload();
    };
    auto fill_h = [&](Buffer<uint16_t>& b) {
        std::uniform_real_distribution<float> dist(0.5f, 1.5f);
        for (auto& v : b.host) { _Float16 h = (_Float16)dist(rng); v = __builtin_bit_cast(uint16_t, h); }
        b.upload();
    };
    auto fill_bf16 = [&](Buffer<uint16_t>& b) {
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (auto& v : b.host) { uint32_t u = __builtin_bit_cast(uint32_t, dist(rng)); v = (uint16_t)(u >> 16); }
        b.upload();
    };
    auto assert_eq = [](Buffer<float>& a, Buffer<float>& b, const char* what) {
        a.download(); b.download();
        for (size_t i = 0; i < a.host.size(); ++i) {
            if (__builtin_bit_cast(uint32_t, a.host[i]) != __builtin_bit_cast(uint32_t, b.host[i])) {
                std::fprintf(stderr, "MISMATCH %s at %zu: got=%.9g (0x%08x) ref=%.9g (0x%08x)\n",
                             what, i, a.host[i], __builtin_bit_cast(uint32_t, a.host[i]),
                             b.host[i], __builtin_bit_cast(uint32_t, b.host[i]));
                throw std::runtime_error(what);
            }
        }
    };

    Buffer<float> streams(rows * S * D), ra(S), rb(S), na(D), nb(D);
    Buffer<float> oa_ref(rows * D), ob_ref(rows * D), xr_ref(rows * D);
    Buffer<float> oa_fus(rows * D), ob_fus(rows * D), xr_fus(rows * D);
    Buffer<uint16_t> suh(D);
    fill_f(streams); fill_f(ra); fill_f(rb); fill_f(na); fill_f(nb); fill_h(suh);

    ref_wide_read_rms<<<rows, 256>>>(streams.ptr, ra.ptr, na.ptr, oa_ref.ptr, D, S, 1e-5f);
    ref_wide_read_rms<<<rows, 256>>>(streams.ptr, rb.ptr, nb.ptr, ob_ref.ptr, D, S, 1e-5f);
    ref_rotate_input<<<dim3(D / 128, rows), 128>>>(ob_ref.ptr, suh.ptr, xr_ref.ptr, D, D);

    k_m5_wide_read_rms_fast<<<rows, 256>>>(streams.ptr, rb.ptr, nb.ptr, ob_fus.ptr, D, S, 1e-5f, suh.ptr, xr_fus.ptr);
    assert_eq(ob_fus, ob_ref, "wide_read_rms_fast out");
    assert_eq(xr_fus, xr_ref, "wide_read_rms_fast xrot");

    k_m5_wide_read_rms_dual<<<rows, 256>>>(streams.ptr, ra.ptr, na.ptr, oa_fus.ptr, rb.ptr, nb.ptr, ob_fus.ptr, D, 1e-5f, suh.ptr, xr_fus.ptr);
    assert_eq(oa_fus, oa_ref, "wide_read_rms_dual out_a");
    assert_eq(ob_fus, ob_ref, "wide_read_rms_dual out_b");
    assert_eq(xr_fus, xr_ref, "wide_read_rms_dual xrot_b");

    Buffer<float> part(rows * Nff), mid_ref(rows * Nff), xr2_ref(rows * Nff), xr2_fus(rows * Nff);
    Buffer<uint16_t> svh1(Nff), suh2(Nff);
    fill_f(part, -80.0f, 80.0f); fill_h(svh1); fill_h(suh2);
    ref_out_h128<<<dim3(Nff / 128, rows), 128>>>(part.ptr, svh1.ptr, mid_ref.ptr, Nff);
    ref_clamped_relu2<<<(rows * Nff + 255) / 256, 256>>>(mid_ref.ptr, rows * Nff, 7.0f);
    ref_rotate_input<<<dim3(Nff / 128, rows), 128>>>(mid_ref.ptr, suh2.ptr, xr2_ref.ptr, Nff, Nff);
    k_m5_out_h128_act_rot<<<dim3(Nff / 128, rows), 128>>>(part.ptr, svh1.ptr, suh2.ptr, xr2_fus.ptr, Nff, 7.0f);
    assert_eq(xr2_fus, xr2_ref, "out_h128_act_rot");

    Buffer<float> part_d(rows * D), out_d(rows * D), extra_d(rows * D), st_ref(rows * S * D), st_fus(rows * S * D), wl(S), rl(S);
    Buffer<uint16_t> svh_d(D);
    fill_f(part_d, -40.0f, 40.0f); fill_f(extra_d); fill_f(wl); fill_f(rl); fill_h(svh_d);
    st_ref.host = streams.host; st_ref.upload();
    st_fus.host = streams.host; st_fus.upload();
    ref_out_h128<<<dim3(D / 128, rows), 128>>>(part_d.ptr, svh_d.ptr, out_d.ptr, D);
    ref_wide_write<<<dim3(D / 256, rows), 256>>>(st_ref.ptr, out_d.ptr, extra_d.ptr, wl.ptr, rl.ptr, 0.25f, D, S);
    k_m5_out_h128_wide_write<<<dim3(D / 128, rows), 128>>>(part_d.ptr, svh_d.ptr, extra_d.ptr, st_fus.ptr, wl.ptr, rl.ptr, 0.25f, D, S);
    assert_eq(st_fus, st_ref, "out_h128_wide_write");

    Buffer<float> rout(rows * topk * LD), rw(rows * topk), lnw(LD), lacc(rows * LD), lnorm_ref(rows * LD), lnorm_fus(rows * LD);
    fill_f(rout); fill_f(rw, 0.0f, 1.0f); fill_f(lnw);
    ref_combine_routes<<<rows, 256>>>(rout.ptr, rw.ptr, lacc.ptr, topk, LD);
    ref_rmsnorm_out<<<rows, 256>>>(lacc.ptr, lnw.ptr, lnorm_ref.ptr, LD, 1e-5f);
    k_m5_combine_rmsnorm<<<rows, 256>>>(rout.ptr, rw.ptr, lnw.ptr, lnorm_fus.ptr, topk, LD, 1e-5f);
    assert_eq(lnorm_fus, lnorm_ref, "combine_rmsnorm");

    Buffer<float> rec(rows * heads * dv), gate(rows * heads * dv), onw(heads * dv), on_ref(rows * heads * dv);
    Buffer<float> gxr_ref(rows * heads * dv), gxr_fus(rows * heads * dv);
    Buffer<uint16_t> wo_suh(heads * dv);
    fill_f(rec); fill_f(gate); fill_f(onw); fill_h(wo_suh);
    ref_gdp_onorm<<<dim3(heads, rows), 64>>>(rec.ptr, gate.ptr, onw.ptr, on_ref.ptr, heads, dv, 1e-5f);
    ref_rotate_input<<<dim3((heads * dv) / 128, rows), 128>>>(on_ref.ptr, wo_suh.ptr, gxr_ref.ptr, heads * dv, heads * dv);
    k_m5_gdp_onorm_rot<<<dim3(heads / 2, rows), 128>>>(rec.ptr, gate.ptr, onw.ptr, wo_suh.ptr, gxr_fus.ptr, heads, 1e-5f);
    assert_eq(gxr_fus, gxr_ref, "gdp_onorm_rot");

    constexpr int Na = 512, Nb = 768;
    Buffer<uint16_t> wa(Na * D), wb(Nb * D);
    Buffer<float> ya_ref(rows * Na), yb_ref(rows * Nb), ya_fus(rows * Na), yb_fus(rows * Nb), yb_rows(rows * Nb);
    fill_bf16(wa); fill_bf16(wb);
    ref_bf16_mmvf<256, 8><<<Na, 256>>>(oa_ref.ptr, D, wa.ptr, ya_ref.ptr, Na, D, rows, false);
    ref_bf16_mmvf<256, 8><<<Nb, 256>>>(oa_ref.ptr, D, wb.ptr, yb_ref.ptr, Nb, D, rows, true);
    k_m5_bf16_mmvf_rows<256, 8, 4, true><<<Nb / 4, 256>>>(oa_ref.ptr, D, wb.ptr, yb_rows.ptr, Nb, D, Nb, rows);
    k_m5_bf16_mmvf_dual<256, 8, 4><<<(Na + Nb) / 4, 256>>>(oa_ref.ptr, D, wa.ptr, ya_fus.ptr, Na, false, wb.ptr, yb_fus.ptr, Nb, true, D, rows);
    assert_eq(yb_rows, yb_ref, "bf16_mmvf_rows");
    assert_eq(ya_fus, ya_ref, "bf16_mmvf_dual A");
    assert_eq(yb_fus, yb_ref, "bf16_mmvf_dual B");

    Buffer<uint16_t> wd(heads * D), wbet(heads * 3 * D), suh_b(D), suh_c(D), suh_d(D);
    Buffer<float> alog(heads), dtb(heads), dlog_r(rows * heads), blog_r(rows * heads * 3);
    Buffer<float> ldec_ref(rows * heads), beta_ref(rows * heads * 3), ldec_fus(rows * heads), beta_fus(rows * heads * 3);
    fill_bf16(wd); fill_bf16(wbet); fill_f(alog, -2.0f, 1.0f); fill_f(dtb, -1.0f, 1.0f);
    fill_h(suh_b); fill_h(suh_c); fill_h(suh_d);
    ref_bf16_mmvf<256, 8><<<heads, 256>>>(oa_ref.ptr, D, wd.ptr, dlog_r.ptr, heads, D, rows, true);
    ref_bf16_mmvf<256, 8><<<heads * 3, 256>>>(oa_ref.ptr, D, wbet.ptr, blog_r.ptr, heads * 3, D, rows, true);
    ref_gdp_gates<<<1, 256>>>(dlog_r.ptr, blog_r.ptr, alog.ptr, dtb.ptr, ldec_ref.ptr, beta_ref.ptr, rows, heads, 3);
    k_m5_gdp_decay_beta_gates<256, 8><<<heads, 256>>>(oa_ref.ptr, D, wd.ptr, wbet.ptr, alog.ptr, dtb.ptr, ldec_fus.ptr, beta_fus.ptr, D, heads, rows);
    assert_eq(ldec_fus, ldec_ref, "gdp_decay_beta_gates logdec");
    assert_eq(beta_fus, beta_ref, "gdp_decay_beta_gates beta");

    Buffer<float> xrb_r(rows * D), xrc_r(rows * D), xrd_r(rows * D);
    Buffer<float> xra_f(rows * D), xrb_f(rows * D), xrc_f(rows * D), xrd_f(rows * D);
    ref_rotate_input<<<dim3(D / 128, rows), 128>>>(ob_ref.ptr, suh_b.ptr, xrb_r.ptr, D, D);
    ref_rotate_input<<<dim3(D / 128, rows), 128>>>(ob_ref.ptr, suh_c.ptr, xrc_r.ptr, D, D);
    ref_rotate_input<<<dim3(D / 128, rows), 128>>>(ob_ref.ptr, suh_d.ptr, xrd_r.ptr, D, D);
    k_m5_rotate_input_4<<<dim3(D / 128, rows), 128>>>(ob_ref.ptr, D, D, suh.ptr, xra_f.ptr, suh_b.ptr, xrb_f.ptr, suh_c.ptr, xrc_f.ptr, suh_d.ptr, xrd_f.ptr);
    assert_eq(xra_f, xr_ref, "rotate_input_4 0");
    assert_eq(xrb_f, xrb_r, "rotate_input_4 1");
    assert_eq(xrc_f, xrc_r, "rotate_input_4 2");
    assert_eq(xrd_f, xrd_r, "rotate_input_4 3");

    constexpr int qd = 256, kd = 768, vd = 384;
    Buffer<float> hq_r(qd * 3), hk_r(kd * 3), hv_r(vd * 3), hq_f(qd * 3), hk_f(kd * 3), hv_f(vd * 3);
    Buffer<float> xq(rows * qd), xk(rows * kd), xv(rows * vd), wq(qd * 4), wk(kd * 4), wv(vd * 4);
    Buffer<float> oq_r(rows * qd), ok_r(rows * kd), ov_r(rows * vd), oq_f(rows * qd), ok_f(rows * kd), ov_f(rows * vd);
    Buffer<float> sq_r(rows * qd * 3), sk_r(rows * kd * 3), sv_r(rows * vd * 3), sq_f(rows * qd * 3), sk_f(rows * kd * 3), sv_f(rows * vd * 3);
    fill_f(hq_r); fill_f(hk_r); fill_f(hv_r); fill_f(xq); fill_f(xk); fill_f(xv); fill_f(wq); fill_f(wk); fill_f(wv);
    hq_f.host = hq_r.host; hq_f.upload(); hk_f.host = hk_r.host; hk_f.upload(); hv_f.host = hv_r.host; hv_f.upload();
    ref_conv_silu<<<(qd + 255) / 256, 256>>>(hq_r.ptr, xq.ptr, wq.ptr, oq_r.ptr, rows, qd, sq_r.ptr);
    ref_conv_silu<<<(kd + 255) / 256, 256>>>(hk_r.ptr, xk.ptr, wk.ptr, ok_r.ptr, rows, kd, sk_r.ptr);
    ref_conv_silu<<<(vd + 255) / 256, 256>>>(hv_r.ptr, xv.ptr, wv.ptr, ov_r.ptr, rows, vd, sv_r.ptr);
    k_m5_gdp_conv_qkv<<<(qd + kd + vd + 255) / 256, 256>>>(
        hq_f.ptr, xq.ptr, wq.ptr, oq_f.ptr, sq_f.ptr,
        hk_f.ptr, xk.ptr, wk.ptr, ok_f.ptr, sk_f.ptr,
        hv_f.ptr, xv.ptr, wv.ptr, ov_f.ptr, sv_f.ptr, rows, qd, kd, vd);
    assert_eq(oq_f, oq_r, "gdp_conv_qkv oq"); assert_eq(ok_f, ok_r, "gdp_conv_qkv ok"); assert_eq(ov_f, ov_r, "gdp_conv_qkv ov");
    assert_eq(hq_f, hq_r, "gdp_conv_qkv hq"); assert_eq(hk_f, hk_r, "gdp_conv_qkv hk"); assert_eq(hv_f, hv_r, "gdp_conv_qkv hv");
    assert_eq(sq_f, sq_r, "gdp_conv_qkv sq"); assert_eq(sk_f, sk_r, "gdp_conv_qkv sk"); assert_eq(sv_f, sv_r, "gdp_conv_qkv sv");

    Buffer<float> ssm_f(512), snap_ssm(rows * 512);
    fill_f(snap_ssm);
    Buffer<M5GdpSnapPtrs> tbl(1);
    tbl.host[0] = {ssm_f.ptr, snap_ssm.ptr, hq_f.ptr, sq_f.ptr, hk_f.ptr, sk_f.ptr, hv_f.ptr, sv_f.ptr};
    tbl.upload();
    k_m5_commit_gdp_snaps<<<dim3((512 + qd * 3 + kd * 3 + vd * 3 + 255) / 256, 1), 256>>>(
        tbl.ptr, 2, 512, qd * 3, kd * 3, vd * 3);
    ssm_f.download(); hq_f.download();
    for (int i = 0; i < 512; ++i)
        if (ssm_f.host[i] != snap_ssm.host[2 * 512 + i]) throw std::runtime_error("commit_gdp_snaps ssm");
    for (int i = 0; i < qd * 3; ++i)
        if (hq_f.host[i] != sq_r.host[2 * qd * 3 + i]) throw std::runtime_error("commit_gdp_snaps cq");

    std::puts("P3 fused kernels exact bitwise FP32 parity OK");
}

__global__ void select_test(const float* scores, int* ids, int* counts, int n) {
    m5_select_keys(scores, ids, counts, blockIdx.x, n, 2048, n, true);
}

static void check_selection() {
    std::mt19937 rng(957);
    for (int n : {2048, 2049, 4097, 65537}) {
        Buffer<float> scores(3 * n);
        Buffer<int> ids(3 * 2048), counts(3);
        for (int i = 0; i < n; ++i) {
            scores.host[i] = 1;
            scores.host[n + i] = int(rng() % 100) - 50;
            scores.host[2 * n + i] = std::uniform_real_distribution<float>(-5, 5)(rng);
        }
        scores.upload();
        select_test<<<3, 256>>>(scores.ptr, ids.ptr, counts.ptr, n);
        ids.download(); counts.download();
        for (int r = 0; r < 3; ++r) {
            std::vector<int> ref(n);
            std::iota(ref.begin(), ref.end(), 0);
            std::stable_sort(ref.begin(), ref.end(), [&](int a, int b) {
                return scores.host[r*n+a] > scores.host[r*n+b];
            });
            ref.resize(2048);
            std::sort(ref.begin(), ref.end());
            if (counts.host[r] != 2048 || !std::equal(ref.begin(), ref.end(), ids.host.begin() + r * 2048))
                throw std::runtime_error("parallel DSA selection mismatch");
        }
    }
}

static void check_index() {
    constexpr int rows = 19, pos = 2077, stride = pos + rows;
    Buffer<float> q(rows * 512), w(rows * 4), scores(rows * stride);
    Buffer<M5Q8Group> keys(stride * 2);
    std::mt19937 rng(9571);
    for (auto& x : q.host) x = std::uniform_real_distribution<float>(-1, 1)(rng);
    for (auto& x : w.host) x = std::uniform_real_distribution<float>(-1, 1)(rng);
    for (auto& k : keys.host) {
        k.scale = 0x2400;
        for (auto& x : k.code) x = int(rng() % 255) - 127;
    }
    std::fill(scores.host.begin(), scores.host.end(), -999.f);
    q.upload(); w.upload(); scores.upload(); keys.upload();
    k_m5_index_tile<<<dim3((stride + 63) / 64, (rows + 15) / 16), 128>>>(
        q.ptr, w.ptr, keys.ptr, scores.ptr, rows, pos, stride);
    scores.download();
    double worst = 0;
    for (int r = 0; r < rows; ++r) for (int j = 0; j < stride; ++j) {
        double ref = 0;
        for (int h = 0; h < 4; ++h) {
            double dot = 0;
            for (int d = 0; d < 128; ++d)
                dot += q.host[r*512+h*128+d] * keys.host[j*2+d/64].code[d%64] / 64.;
            ref += w.host[r*4+h] * std::max(0., dot) / std::sqrt(512.);
        }
        const double err = std::abs(scores.host[r*stride+j] - (j <= pos+r ? ref : -999.));
        if (!(err < 0.001)) throw std::runtime_error("tiled index mismatch");
        worst = std::max(worst, err);
    }
    std::printf("DSA index vs CPU max error %.8f\n", worst);
}

static void check_attention() {
    constexpr int rows = 5, n = 2048;
    Buffer<int> ids(rows * n), counts(rows);
    counts.host = {1, 63, 64, 65, n};
    Buffer<M5Q8Group> k(n * 4), v(n * 4);
    Buffer<float> q(rows * 4096), out(rows * 4096);
    Buffer<M5AttnTile> tiles(rows * 16 * 32);
    std::mt19937 rng(124);
    for (auto& x : q.host) x = std::uniform_real_distribution<float>(-1, 1)(rng);
    for (auto* buf : {&k, &v}) {
        for (auto& g : buf->host) {
            g.scale = 0x2400;
            for (auto& x : g.code) x = int(rng() % 255) - 127;
        }
        buf->upload();
    }
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < n; ++j) ids.host[r*n+j] = (j * 37 + r) % n;
    ids.upload(); counts.upload(); q.upload();
    k_m5_attn_tile<<<dim3(32, rows), 256>>>(q.ptr, k.ptr, v.ptr, ids.ptr, counts.ptr, tiles.ptr,
        0, nullptr, nullptr, 0, 0, nullptr, rows, nullptr, nullptr, 0, 0);
    k_m5_attn_merge<<<rows*16, 256>>>(tiles.ptr, counts.ptr, out.ptr);
    out.download();
    double worst = 0;
    for (int r = 0; r < rows; ++r) for (int h = 0; h < 16; ++h) {
        const int base = (r*16+h)*256;
        double sum = 0, ref[256] = {};
        for (int i = 0; i < counts.host[r]; ++i) {
            const int j = ids.host[r*n+i];
            double dot = 0;
            for (int d = 0; d < 256; ++d)
                dot += q.host[base+d] * k.host[j*4+d/64].code[d%64] / 64.;
            const double w = std::exp(dot / 16.);
            sum += w;
            for (int d = 0; d < 256; ++d) ref[d] += w * v.host[j*4+d/64].code[d%64] / 64.;
        }
        for (int d = 0; d < 256; ++d) {
            const double err = std::abs(out.host[base+d] - ref[d] / sum);
            if (!(err < 0.001)) throw std::runtime_error("tiled attention mismatch");
            worst = std::max(worst, err);
        }
    }
    std::printf("DSA attention vs CPU max error %.8f\n", worst);
}

static void check_gdp_wave() {
    using namespace strata::m5_pf;
    constexpr int rows = 35, heads = 4, dk = 128, dv = 64, nh = 3;
    constexpr int qdim = heads * dk, kdim = qdim * nh, vdim = heads * dv * nh;
    std::mt19937 rng(7319);
    auto fill_bf = [&](Buffer<float>& b, float lo = -0.5f, float hi = 0.5f) {
        std::uniform_real_distribution<float> dist(lo, hi);
        for (auto& x : b.host) {
            uint32_t u = __builtin_bit_cast(uint32_t, dist(rng));
            u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
            x = __builtin_bit_cast(float, u);
        }
        b.upload();
    };
    auto fill_f = [&](Buffer<float>& b, float lo = -0.5f, float hi = 0.5f) {
        std::uniform_real_distribution<float> dist(lo, hi);
        for (auto& x : b.host) x = dist(rng);
        b.upload();
    };
    Buffer<float> xq(rows * qdim), xk(rows * kdim), xv(rows * vdim);
    Buffer<float> wq(qdim * 4), wk(kdim * 4), wv(vdim * 4);
    Buffer<float> hq_ref(qdim * 3), hk_ref(kdim * 3), hv_ref(vdim * 3);
    Buffer<float> hq_wav(qdim * 3), hk_wav(kdim * 3), hv_wav(vdim * 3);
    Buffer<float> q_ref(rows * qdim), k_ref(rows * kdim), v_ref(rows * vdim);
    Buffer<float> q_wav(rows * qdim), k_wav(rows * kdim), v_wav(rows * vdim);
    Buffer<float> ldec(rows * heads), beta(rows * heads * nh);
    Buffer<float> st_ref(heads * dv * dk), st_wav(heads * dv * dk);
    Buffer<float> out_ref(rows * heads * dv), out_wav(rows * heads * dv);
    fill_bf(xq); fill_bf(xk); fill_bf(xv);
    fill_f(wq); fill_f(wk); fill_f(wv);
    fill_bf(hq_ref); fill_bf(hk_ref); fill_bf(hv_ref);
    hq_wav.host = hq_ref.host; hq_wav.upload();
    hk_wav.host = hk_ref.host; hk_wav.upload();
    hv_wav.host = hv_ref.host; hv_wav.upload();
    fill_f(ldec, -1.0f, -0.02f); fill_f(beta, 0.05f, 0.5f);
    fill_f(st_ref, -0.2f, 0.2f);
    st_wav.host = st_ref.host; st_wav.upload();
    Buffer<float> st_wave2(heads * dv * dk), out_wave2(rows * heads * dv);
    st_wave2.host = st_ref.host; st_wave2.upload();
    Buffer<float> st_wy(heads * dv * dk), out_wy(rows * heads * dv);
    st_wy.host = st_ref.host; st_wy.upload();

    ref_conv_silu<<<(qdim + 255) / 256, 256>>>(hq_ref.ptr, xq.ptr, wq.ptr, q_ref.ptr, rows, qdim, nullptr);
    ref_conv_silu<<<(kdim + 255) / 256, 256>>>(hk_ref.ptr, xk.ptr, wk.ptr, k_ref.ptr, rows, kdim, nullptr);
    ref_conv_silu<<<(vdim + 255) / 256, 256>>>(hv_ref.ptr, xv.ptr, wv.ptr, v_ref.ptr, rows, vdim, nullptr);
    k_m5_gdp_recurrence_fast<dk, dv, nh><<<heads, 256>>>(
        q_ref.ptr, k_ref.ptr, v_ref.ptr, ldec.ptr, beta.ptr, st_ref.ptr, out_ref.ptr, rows, heads);

    k_m5_gdp_conv_tiles<<<dim3((qdim + 511) / 512, (rows + 7) / 8), 128>>>(
        hq_wav.ptr, xq.ptr, wq.ptr, q_wav.ptr, rows, qdim, 1, 1.0f / std::sqrt(128.0f));
    k_m5_gdp_conv_tiles<<<dim3((kdim + 511) / 512, (rows + 7) / 8), 128>>>(
        hk_wav.ptr, xk.ptr, wk.ptr, k_wav.ptr, rows, kdim, 1, 1.0f);
    k_m5_gdp_conv_tiles<<<dim3((vdim + 511) / 512, (rows + 7) / 8), 128>>>(
        hv_wav.ptr, xv.ptr, wv.ptr, v_wav.ptr, rows, vdim, 0, 1.0f);
    k_m5_gdp_wave<4><<<dim3(heads, 4), 128>>>(
        q_wav.ptr, k_wav.ptr, v_wav.ptr, ldec.ptr, beta.ptr, st_wav.ptr, out_wav.ptr, rows, heads);
    k_m5_gdp_wave<2><<<dim3(heads, 8), 128>>>(
        q_wav.ptr, k_wav.ptr, v_wav.ptr, ldec.ptr, beta.ptr, st_wave2.ptr, out_wave2.ptr, rows, heads);

    hq_ref.download(); hq_wav.download();
    hk_ref.download(); hk_wav.download();
    hv_ref.download(); hv_wav.download();
    out_ref.download(); out_wav.download();
    st_ref.download(); st_wav.download();
    st_wave2.download(); out_wave2.download();
    if (out_wave2.host != out_wav.host || st_wave2.host != st_wav.host)
        throw std::runtime_error("GDP wave2 output or recurrent state mismatch");
    for (size_t i = 0; i < hq_ref.host.size(); ++i)
        if (hq_ref.host[i] != hq_wav.host[i]) throw std::runtime_error("gdp conv hist q mismatch");
    for (size_t i = 0; i < hk_ref.host.size(); ++i)
        if (hk_ref.host[i] != hk_wav.host[i]) throw std::runtime_error("gdp conv hist k mismatch");
    for (size_t i = 0; i < hv_ref.host.size(); ++i)
        if (hv_ref.host[i] != hv_wav.host[i]) throw std::runtime_error("gdp conv hist v mismatch");
    double worst_out = 0, worst_st = 0;
    for (size_t i = 0; i < out_ref.host.size(); ++i) {
        double e = std::abs(out_ref.host[i] - out_wav.host[i]);
        if (!(e < 0.02)) throw std::runtime_error("gdp wave out mismatch");
        worst_out = std::max(worst_out, e);
    }
    for (size_t i = 0; i < st_ref.host.size(); ++i) {
        double e = std::abs(st_ref.host[i] - st_wav.host[i]);
        if (!(e < 0.01)) throw std::runtime_error("gdp wave state mismatch");
        worst_st = std::max(worst_st, e);
    }
    std::printf("GDP conv_tiles + wave vs fast_reg max_out=%.6f max_state=%.6f\n", worst_out, worst_st);
    k_m5_gdp_gram<<<dim3(heads,(rows+1)/2),128>>>(k_wav.ptr,xq.ptr,rows,heads);
    k_m5_gdp_wy<<<dim3(heads,8),128>>>(q_wav.ptr,k_wav.ptr,v_wav.ptr,ldec.ptr,beta.ptr,
                                      st_wy.ptr,out_wy.ptr,rows,heads,xq.ptr);
    st_wy.download(); out_wy.download();
    float ds=0, dy=0;
    for (size_t i=0;i<st_wy.host.size();++i) {
        float e=std::abs(st_wy.host[i]-st_wav.host[i]);
        if (!(e<1.e-5f)) throw std::runtime_error("WY state mismatch");
        ds=std::max(ds,e);
    }
    for (size_t i=0;i<out_wy.host.size();++i) {
        float e=std::abs(out_wy.host[i]-out_wav.host[i]);
        if (!(e<1.e-3f)) throw std::runtime_error("WY output mismatch");
        dy=std::max(dy,e);
    }
    std::printf("GDP WY vs wave max_out=%g max_state=%g\n",dy,ds);
}

static void check_adaptation() {
    for (int cap : {1, 2, 3}) {
        strata::mistral5::AdaptiveMtp policy(true, cap);
        for (bool accept : {true, false, true}) {
            for (int i = 0; i < 128; ++i) {
                const int d = policy.begin(cap);
                if (d < 1 || d > cap) throw std::runtime_error("MTP cap exceeded");
                policy.observe(d, accept ? d : 0, 12. + d*2.);
            }
            if (policy.begin(cap) != (accept ? cap : 1)) throw std::runtime_error("MTP adaptation failed");
        }
    }
}

int main() try {
    check_adaptation();
    check_selection();
    check_gdp_wave();
    check_dense6_states();
    dense6<1, 4>();
    dense6<1, 8>();
    std::puts("Dense6 rows 1..8, split-K 4/8 exact FP32 OK");
    moe_mr_test<48, 1, 4>();
    moe_mr_test<56, 8, 1>();
    moe_mr_test<96, 8, 1>();
    std::puts("MoE plan + T1/MR4 W=48,56,96 exact FP32 OK");
    q8();
    check_index_append();
    fusion_parity_test();
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (strata::kernels::gfx_arch_is_rdna34_wmma(prop.gcnArchName)) {
        check_index();
        check_attention();
        projections<48>();
        projections<56>();
        projections<96>();
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
