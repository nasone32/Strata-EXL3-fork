// Arithmetic adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp and ggml-cuda/{reduce_rows.cuh,sumrows.cu,unary.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_ple_postops.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/ngram.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
constexpr int N = (int) strata::core::kCompiledGeometry.n_embd,
              H = (int) strata::core::kCompiledGeometry.hc, D = N * H, HISTORY = 9;
static_assert(N == strata::core::kCompiledGeometry.n_embd && H == strata::core::kCompiledGeometry.hc, "native_ple_postops is compiled for core/geometry.hpp");
__device__ float warp_sum(float x) {
    for (int offset = 16; offset; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
__global__ void gate_kernel(const float* key, const float* query, float* gate, float scale) {
    float sums[8] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = threadIdx.x + j * 512;
        const float p = d < N ? __fmul_rn(key[blockIdx.x * N + d], query[blockIdx.x * N + d]) : 0.0f;
        sums[j] += p;
    }
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += sums[j];
    __shared__ float partials[32];
    sum = warp_sum(sum);
    const int lane = threadIdx.x % 32;
    if (!lane) partials[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = lane < 16 ? partials[lane] : 0.0f;
    sum = warp_sum(sum);
    if (threadIdx.x == 0) {
        const float s = __fmaf_rn(scale, sum, 0.0f);
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = float((s > 0.0f) - (s < 0.0f));
        gate[blockIdx.x] = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
    }
}
__global__ void broadcast_kernel(const float* value, const float* gate, float* gated) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) gated[i] = __fmul_rn(value[i % N], gate[i / N]);
}
__global__ void conv_residual_kernel(const float* history, const float* normalized,
                                    const uint16_t* weights, const float* hidden,
                                    const float* gated, float* conv, float* result) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = k == 3 ? normalized[c] : history[c * HISTORY + 3 * k];
        const float w = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, w);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    conv[c] = activation;
    result[c] = __fadd_rn(hidden[c], __fadd_rn(gated[c], activation));
}
__device__ float norm_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
__global__ void rms_rep_kernel(const float* __restrict__ input, const float* __restrict__ gamma,
                               float* __restrict__ output) {
    constexpr int BlockSize = 1024;
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * N;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * N;
    float partial = 0.0f;
    for (int col = tid; col < N; col += BlockSize) {
        const float value = input[col];
        partial += value * value;
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / N;
    const float scale = rsqrtf(mean + NG_RMS_EPS);
    for (int col = tid; col < N; col += BlockSize) output[col] = scale * input[col] * gamma[col];
}
__global__ void rms_rep_rt_kernel(const float* __restrict__ input, const float* __restrict__ gamma,
                                  float* __restrict__ output, int n_cols, float epsilon) {
    constexpr int BlockSize = 1024;
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * n_cols;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * n_cols;
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += BlockSize) {
        const float value = input[col];
        partial += value * value;
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + epsilon);
    for (int col = tid; col < n_cols; col += BlockSize) output[col] = scale * input[col] * gamma[col];
}
__global__ void broadcast_batch_kernel(const float* value, const float* gate, float* gated, int T) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const size_t t = i / D, d = i % D;
    gated[i] = __fmul_rn(value[t * N + d % N], gate[t * H + d / N]);
}
__global__ void conv_residual_batch_kernel(const float* history, const float* normalized, const uint16_t* weights,
                                           float* hidden, const float* gated, int T) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const int t = int(i / D), c = int(i % D);
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = t - 9 + 3 * k;
        const float x = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (9 + p)];
        const float wk = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, wk);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated[i], activation));
}
__global__ void history_batch_kernel(float* history, const float* normalized, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = T - HISTORY + r;
        h[r] = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (T + r)];
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) history[size_t(c) * HISTORY + r] = h[r];
}

__global__ void history_batch_snap_kernel(float* history, const float* normalized, int T, float* snap) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h0[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) h0[r] = history[size_t(c) * HISTORY + r];
    for (int t = 0; t < T; ++t) {
        float* out = snap + size_t(t) * HISTORY * D + size_t(c) * HISTORY;
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) {
            const int p = r + t + 1 - HISTORY;
            out[r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + t + 1];
        }
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = r + T - HISTORY;
        history[size_t(c) * HISTORY + r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + T];
    }
}

struct Span { const void* p; size_t bytes; size_t alignment; };
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return x < y + b.bytes && y < x + a.bytes;
}
void validate(Span span) {
    const auto p = reinterpret_cast<uintptr_t>(span.p);
    if (!p || p % span.alignment || p > std::numeric_limits<uintptr_t>::max() - span.bytes)
        throw std::invalid_argument("native PLE postops require nonnull aligned bounded spans");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("native PLE postops launch: ") + cudaGetErrorString(error));
}
}

__global__ void __launch_bounds__(512) ple_decode_fused_kernel(
        const float* __restrict__ projected_key, const float* __restrict__ hidden,
        const float* __restrict__ value, const float* __restrict__ history,
        const float* __restrict__ w_norm_key, const float* __restrict__ w_norm_query,
        const float* __restrict__ w_norm_conv, const uint16_t* __restrict__ w_conv1d_f16,
        float* __restrict__ out_gate, float* __restrict__ out_gated,
        float* __restrict__ out_normalized, float* __restrict__ out_conv,
        float* __restrict__ out_result) {
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const size_t base = (size_t) h * N;

    float sk2 = 0.0f, sq2 = 0.0f, skq = 0.0f, sv2 = 0.0f;
    for (int d = tid; d < N; d += 512) {
        const size_t c = base + d;
        const float k = projected_key[c];
        const float q = hidden[c];
        const float v = value[d];
        sk2 += k * k;
        sq2 += q * q;
        skq += (k * w_norm_key[c]) * (q * w_norm_query[c]);
        sv2 += v * v;
    }
    sk2 = warp_sum(sk2);
    sq2 = warp_sum(sq2);
    skq = warp_sum(skq);
    sv2 = warp_sum(sv2);

    __shared__ float r_k2[16], r_q2[16], r_kq[16], r_v2[16];
    __shared__ float sh_gate, sh_rmf_g;
    if (lane == 0) {
        r_k2[warp] = sk2;
        r_q2[warp] = sq2;
        r_kq[warp] = skq;
        r_v2[warp] = sv2;
    }
    __syncthreads();
    if (warp == 0) {
        float a = lane < 16 ? r_k2[lane] : 0.0f;
        float b = lane < 16 ? r_q2[lane] : 0.0f;
        float c = lane < 16 ? r_kq[lane] : 0.0f;
        float d = lane < 16 ? r_v2[lane] : 0.0f;
        a = warp_sum(a); b = warp_sum(b); c = warp_sum(c); d = warp_sum(d);
        if (lane == 0) {
            const float rmf_k = rsqrtf(a / float(N) + NG_RMS_EPS);
            const float rmf_q = rsqrtf(b / float(N) + NG_RMS_EPS);
            const float s = (rmf_k * rmf_q * c) * rsqrtf(float(N));
            const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float sign = float((s > 0.0f) - (s < 0.0f));
            const float g = 1.0f / (1.0f + expf(-sign * mag));
            sh_gate = g;
            sh_rmf_g = rsqrtf((g * g * d) / float(N) + NG_RMS_EPS);
            out_gate[h] = g;
        }
    }
    __syncthreads();
    const float g = sh_gate;
    const float rmf_g = sh_rmf_g;
    for (int d = tid; d < N; d += 512) {
        const size_t c = base + d;
        const float gated = value[d] * g;
        const float norm = gated * rmf_g * w_norm_conv[c];
        out_gated[c] = gated;
        out_normalized[c] = norm;
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float x = (k == 3) ? norm : history[c * HISTORY + 3 * k];
            const float wk = __half2float(__ushort_as_half(w_conv1d_f16[c * 4 + k]));
            sum += x * wk;
        }
        const float act = sum / (1.0f + expf(-sum));
        out_conv[c] = act;
        out_result[c] = hidden[c] + gated + act;
    }
}

__global__ void __launch_bounds__(512) ple_decode_fused_window_kernel(
        const float* __restrict__ projected_key, float* __restrict__ hidden,
        const float* __restrict__ value, float* __restrict__ history,
        const float* __restrict__ w_norm_key, const float* __restrict__ w_norm_query,
        const float* __restrict__ w_norm_conv, const uint16_t* __restrict__ w_conv1d_f16,
        int T, float* __restrict__ snap) {
    constexpr int EPT = (N + 511) / 512;
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const size_t base = (size_t) h * N;

    float wnk[EPT], wnq[EPT], wnc[EPT];
    float wc[EPT][4];
    float hist_r[EPT][HISTORY];
#pragma unroll
    for (int j = 0; j < EPT; ++j) {
        const int d = tid + j * 512;
        if (d < N) {
            const size_t c = base + d;
            wnk[j] = w_norm_key[c];
            wnq[j] = w_norm_query[c];
            wnc[j] = w_norm_conv[c];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                wc[j][k] = __half2float(__ushort_as_half(w_conv1d_f16[c * 4 + k]));
#pragma unroll
            for (int r = 0; r < HISTORY; ++r)
                hist_r[j][r] = history[c * HISTORY + r];
        } else {
            wnk[j] = wnq[j] = wnc[j] = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) wc[j][k] = 0.0f;
#pragma unroll
            for (int r = 0; r < HISTORY; ++r) hist_r[j][r] = 0.0f;
        }
    }

    __shared__ float r_k2[16], r_q2[16], r_kq[16], r_v2[16];
    __shared__ float sh_gate, sh_rmf_g;

    for (int t = 0; t < T; ++t) {
        const float* pk_t = projected_key + (size_t) t * D;
        float* hid_t = hidden + (size_t) t * D;
        const float* val_t = value + (size_t) t * N;
        float* snap_t = snap + (size_t) t * HISTORY * D;

        float k_r[EPT], q_r[EPT], v_r[EPT];
        float sk2 = 0.0f, sq2 = 0.0f, skq = 0.0f, sv2 = 0.0f;
#pragma unroll
        for (int j = 0; j < EPT; ++j) {
            const int d = tid + j * 512;
            if (d < N) {
                const size_t c = base + d;
                const float k = pk_t[c];
                const float q = hid_t[c];
                const float v = val_t[d];
                k_r[j] = k;
                q_r[j] = q;
                v_r[j] = v;
                sk2 += k * k;
                sq2 += q * q;
                skq += (k * wnk[j]) * (q * wnq[j]);
                sv2 += v * v;
            } else {
                k_r[j] = q_r[j] = v_r[j] = 0.0f;
            }
        }
        sk2 = warp_sum(sk2);
        sq2 = warp_sum(sq2);
        skq = warp_sum(skq);
        sv2 = warp_sum(sv2);

        if (lane == 0) {
            r_k2[warp] = sk2;
            r_q2[warp] = sq2;
            r_kq[warp] = skq;
            r_v2[warp] = sv2;
        }
        __syncthreads();
        if (warp == 0) {
            float a = lane < 16 ? r_k2[lane] : 0.0f;
            float b = lane < 16 ? r_q2[lane] : 0.0f;
            float c = lane < 16 ? r_kq[lane] : 0.0f;
            float d = lane < 16 ? r_v2[lane] : 0.0f;
            a = warp_sum(a); b = warp_sum(b); c = warp_sum(c); d = warp_sum(d);
            if (lane == 0) {
                const float rmf_k = rsqrtf(a / float(N) + NG_RMS_EPS);
                const float rmf_q = rsqrtf(b / float(N) + NG_RMS_EPS);
                const float s = (rmf_k * rmf_q * c) * rsqrtf(float(N));
                const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                const float sign = float((s > 0.0f) - (s < 0.0f));
                const float g = 1.0f / (1.0f + expf(-sign * mag));
                sh_gate = g;
                sh_rmf_g = rsqrtf((g * g * d) / float(N) + NG_RMS_EPS);
            }
        }
        __syncthreads();
        const float g = sh_gate;
        const float rmf_g = sh_rmf_g;
#pragma unroll
        for (int j = 0; j < EPT; ++j) {
            const int d = tid + j * 512;
            if (d < N) {
                const size_t c = base + d;
                const float gated = v_r[j] * g;
                const float norm = gated * rmf_g * wnc[j];
                float sum = 0.0f;
                sum += hist_r[j][0] * wc[j][0];
                sum += hist_r[j][3] * wc[j][1];
                sum += hist_r[j][6] * wc[j][2];
                sum += norm * wc[j][3];
                const float act = sum / (1.0f + expf(-sum));
                hid_t[c] = q_r[j] + gated + act;
#pragma unroll
                for (int r = 0; r < HISTORY - 1; ++r) hist_r[j][r] = hist_r[j][r + 1];
                hist_r[j][HISTORY - 1] = norm;
                float* sp = snap_t + c * HISTORY;
#pragma unroll
                for (int r = 0; r < HISTORY; ++r) sp[r] = hist_r[j][r];
            }
        }
    }

#pragma unroll
    for (int j = 0; j < EPT; ++j) {
        const int d = tid + j * 512;
        if (d < N) {
            const size_t c = base + d;
            float* hp = history + c * HISTORY;
#pragma unroll
            for (int r = 0; r < HISTORY; ++r) hp[r] = hist_r[j][r];
        }
    }
}

void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    if (!stream) throw std::invalid_argument("native PLE postops require an explicit stream");
    const Span inputs[] = {{projected_key,D*4,4}, {hidden,D*4,4}, {value,N*4,4},
        {history,HISTORY*D*4,4}, {w.norm_key,D*4,4}, {w.norm_query,D*4,4},
        {w.norm_conv,D*4,4}, {w.conv1d_f16,4*D*2,2}};
    const Span outputs[] = {{b.key,D*4,4}, {b.query,D*4,4}, {b.gate,H*4,4},
        {b.gated,D*4,4}, {b.normalized,D*4,4}, {b.conv,D*4,4}, {b.result,D*4,4}};
    for (const auto& span : inputs) validate(span);
    for (const auto& span : outputs) validate(span);
    for (size_t i = 0; i < 7; ++i) {
        for (size_t j = 0; j < 8; ++j)
            if (!(i == 6 && j == 1 && b.result == hidden) && overlaps(outputs[i], inputs[j]))
                throw std::invalid_argument("native PLE postops output overlaps an input or weight");
        for (size_t j = i + 1; j < 7; ++j)
            if (!(i == 1 && j == 4 && b.query == b.normalized) && overlaps(outputs[i], outputs[j]))
                throw std::invalid_argument("native PLE postops writable spans overlap");
    }
    auto st = static_cast<cudaStream_t>(stream);
    static const bool ple_fused = [] {
        const char* e = std::getenv("STRATA_PLE_FUSED");
        return !e || !*e || std::atoi(e) != 0;
    }();
    if (ple_fused) {
        ple_decode_fused_kernel<<<H, 512, 0, st>>>(
            projected_key, hidden, value, history,
            w.norm_key, w.norm_query, w.norm_conv, w.conv1d_f16,
            b.gate, b.gated, b.normalized, b.conv, b.result);
        launch_check();
        return;
    }
    native_gr_rms_norm_weighted(projected_key,w.norm_key,b.key,N,H,NG_RMS_EPS,stream);
    native_gr_rms_norm_weighted(hidden,w.norm_query,b.query,N,H,NG_RMS_EPS,stream);
    gate_kernel<<<H,512,0,st>>>(b.key,b.query,b.gate,1.0f / std::sqrt(float(N)));
    broadcast_kernel<<<D/256,256,0,st>>>(value,b.gate,b.gated);
    launch_check();
    native_gr_rms_norm_weighted(b.gated,w.norm_conv,b.normalized,N,H,NG_RMS_EPS,stream);
    conv_residual_kernel<<<D/256,256,0,st>>>(history,b.normalized,w.conv1d_f16,hidden,b.gated,b.conv,b.result);
    launch_check();
}

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate)
        throw std::invalid_argument("native PLE postops batch: null input or empty batch");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key);
    rms_rep_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    rms_rep_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm);
    conv_residual_batch_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    history_batch_kernel<<<D / 256, 256, 0, st>>>(history, query_norm, T);
    launch_check();
}

void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate || !snap)
        throw std::invalid_argument("native PLE postops batch (snapshots): null input or empty batch");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key, N, NG_RMS_EPS);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
    conv_residual_batch_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    history_batch_snap_kernel<<<D / 256, 256, 0, st>>>(history, query_norm, T, snap);
    launch_check();
}

void native_ple_postops_window(const float* projected_key, float* hidden, const float* value, float* history,
                               const PleWeights& w, int T, float* snap, void* stream) {
    if (!stream || T <= 0 || !projected_key || !hidden || !value || !history || !snap ||
        !w.norm_key || !w.norm_query || !w.norm_conv || !w.conv1d_f16)
        throw std::invalid_argument("native PLE postops window: null input or empty batch");
    auto st = static_cast<cudaStream_t>(stream);
    ple_decode_fused_window_kernel<<<H, 512, 0, st>>>(
        projected_key, hidden, value, history,
        w.norm_key, w.norm_query, w.norm_conv, w.conv1d_f16,
        T, snap);
    launch_check();
}
}
