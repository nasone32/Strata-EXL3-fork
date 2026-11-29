#include "hy4_hip.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "strata/hip_compat/intrinsics.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/q8_0_pack.hpp"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <cstring>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace strata::hy4 {
namespace {
constexpr int Wave = 32, Lanes = 8, Rows = 16;
constexpr size_t MiB = 1u << 20;
// Activation and output scratch. y must hold a MaxCols-wide vocab head pass
// (8 x 120832 floats) for the batched speculative verify.
constexpr size_t ScratchX = MiB, ScratchY = 4*MiB;
constexpr int F = 1536, Top = 16, NB = F / 256;
constexpr int MaxCols = 8, MaxRoutes = Top*MaxCols, MaxBundle = 8;

using Clock = std::chrono::steady_clock;
int64_t since_ns(Clock::time_point from) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - from).count();
}
int64_t between_ns(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count();
}

void check(hipError_t code, const char* op) {
    if (code != hipSuccess) throw std::runtime_error(std::string("Hy4 HIP: ") + op + ": " + hipGetErrorString(code));
}

__device__ inline int packed4(const uint8_t* p) {
    // Q8_0 blocks have a two-byte scale and a 34-byte stride.
    const auto* s = reinterpret_cast<const uint16_t*>(p);
    return int(uint32_t(s[0]) | (uint32_t(s[1]) << 16));
}

// Type 8: Strata's two-plane packed Q8_0 weights with Q8_0 activation blocks.
// Type 30: BF16 weights, FP32 activations. Type 0: FP32 both.
template<int Type, int Batch>
__global__ void dense(const uint8_t* w, const uint8_t* x, float* out, int cols, int rows, int tokens) {
    const int r = int(blockIdx.x)*Rows + int(threadIdx.x)/Lanes;
    const int h = int(blockIdx.y);
    if (r >= rows) return;
    const int lane = int(threadIdx.x) % Lanes;
    const size_t index = size_t(h)*rows + r;
    float acc[Batch]{};
    const size_t matrix_rows = size_t(gridDim.y)*rows;
    if constexpr (Type == 8) {
        const int nb = cols / 32, stride = nb*34;
        const auto* wr = reinterpret_cast<const int32_t*>(w + index*cols);
        const auto* scales = reinterpret_cast<const __half*>(w + matrix_rows*cols) + index*nb;
        const size_t t_stride = size_t(gridDim.y)*stride;
        const auto* xr = x + size_t(h)*stride;
        for (int b = 0; b < nb; ++b) {
            const int wp = wr[b*8+lane];
            const float wd = __half2float(scales[b]);
            #pragma unroll
            for (int t = 0; t < Batch; ++t) if (t < tokens) {
                const auto* xb = xr + t*t_stride + 34*b;
                const float s = wd * __half2float(*reinterpret_cast<const __half*>(xb));
                acc[t] = fmaf(s, float(__dp4a(wp, packed4(xb+2+4*lane), 0)), acc[t]);
            }
        }
    } else {
        const auto* xr = reinterpret_cast<const float*>(x) + size_t(h)*cols;
        const size_t t_stride = size_t(gridDim.y)*cols;
        if constexpr (Type == 30) {
            const auto* wr = reinterpret_cast<const uint16_t*>(w) + index*cols;
            for (int c = lane; c < cols; c += Lanes) {
                const float wf = __uint_as_float(uint32_t(wr[c]) << 16);
                #pragma unroll
                for (int t = 0; t < Batch; ++t) if (t < tokens) acc[t] = fmaf(wf,xr[t*t_stride+c],acc[t]);
            }
        } else {
            const auto* wr = reinterpret_cast<const float*>(w) + index*cols;
            for (int c = lane; c < cols; c += Lanes) {
                #pragma unroll
                for (int t = 0; t < Batch; ++t) if (t < tokens) acc[t] = fmaf(wr[c],xr[t*t_stride+c],acc[t]);
            }
        }
    }
    // Preserve Strata's AVX2 grouping and summation order so a backend switch
    // does not perturb the next activation quantization or the MoE routes.
    #pragma unroll
    for (int t = 0; t < Batch; ++t) if (t < tokens) {
        for (int shift = Lanes/2; shift; shift >>= 1) acc[t] += __shfl_down(acc[t], shift, Lanes);
        if (lane == 0) out[t*matrix_rows+index] = acc[t];
    }
}

// gate and up stacked into one launch; row r < inter reads gate, the rest up.
// The inner loop is the dense<Type 8, Batch 1> arithmetic verbatim.
__global__ void ffn_gate_up(const uint8_t* gate, const uint8_t* up, const uint8_t* x, float* out,
                            int cols, int inter) {
    const int r = int(blockIdx.x)*Rows + int(threadIdx.x)/Lanes;
    if (r >= 2*inter) return;
    const int lane = int(threadIdx.x) % Lanes;
    const uint8_t* w = r < inter ? gate : up;
    const size_t index = size_t(r % inter);
    const int nb = cols / 32;
    const auto* wr = reinterpret_cast<const int32_t*>(w + index*cols);
    const auto* scales = reinterpret_cast<const __half*>(w + size_t(inter)*cols) + index*nb;
    float acc = 0;
    for (int b = 0; b < nb; ++b) {
        const int wp = wr[b*8+lane];
        const float s = __half2float(scales[b]) * __half2float(*reinterpret_cast<const __half*>(x + 34*b));
        acc = fmaf(s, float(__dp4a(wp, packed4(x + 34*b + 2 + 4*lane), 0)), acc);
    }
    for (int shift = Lanes/2; shift; shift >>= 1) acc += __shfl_down(acc, shift, Lanes);
    if (!lane) out[r] = acc;
}

// clamped/unclamped SwiGLU followed by the Q8_0 activation quantizer. The
// rounding mirrors the host AVX2 quantizer: truncate, then round away from
// zero on a .5 fraction, sign from signbit.
__global__ void swiglu_quant(const float* gu, block_q8_0* out, int inter, float clamp) {
    const int b = int(blockIdx.x)*blockDim.x + int(threadIdx.x);
    if (b >= inter/32) return;
    const float* g = gu + size_t(b)*32;
    const float* u = gu + inter + size_t(b)*32;
    float v[32], amax = 0;
    for (int j = 0; j < 32; ++j) {
        const float a = fminf(clamp, g[j]);
        const float ub = fmaxf(-clamp, fminf(clamp, u[j]));
        v[j] = (a / (1.f + expf(-a))) * ub;
        amax = fmaxf(amax, fabsf(v[j]));
    }
    const float scale = amax / 127.f;
    const float inv = scale ? 1.f / scale : 0.f;
    const __half d = __float2half_rn(scale);
    out[b].d = *reinterpret_cast<const uint16_t*>(&d);
    for (int j = 0; j < 32; ++j) {
        const float p = v[j]*inv, a = fabsf(p);
        const int mag = __float2int_rz(a);
        const int code = mag + (a - float(mag) >= 0.5f ? 1 : 0);
        out[b].qs[j] = int8_t(signbit(p) ? -code : code);
    }
}

__device__ inline float q4k(const block_q4_K* w, const block_q8_K* a, int lane) {
    float sum = 0, mins = 0;
    for (int b = 0; b < NB; ++b) {
        const auto* sc = w[b].scales;
        int accum = 0, min_accum = 0;
        for (int g = 0; g < 8; ++g) {
            const int d = g < 4 ? sc[g] & 63 : (sc[g+4] & 15) | ((sc[g-4] >> 6) << 4);
            const uint32_t pack = reinterpret_cast<const uint32_t*>(w[b].qs)[g/2*8+lane];
            const int codes = int((pack >> (4*(g%2))) & 0x0f0f0f0fu);
            const int x = reinterpret_cast<const int32_t*>(a[b].qs)[g*8+lane];
            accum += d * __dp4a(codes, x, 0);
            if (g/2 == lane) {
                const int m = g < 4 ? sc[g+4] & 63 : (sc[g+4] >> 4) | ((sc[g] >> 6) << 4);
                min_accum += m * (a[b].bsums[2*g] + a[b].bsums[2*g+1]);
            }
        }
        const auto* dm = reinterpret_cast<const __half*>(&w[b]);
        const float d = __half2float(dm[0]);
        const float m = __half2float(dm[1]);
        sum = fmaf(a[b].d * d, float(accum), sum);
        mins = fmaf(-a[b].d * m, float(min_accum), mins);
    }
    for (int s = 4; s; s /= 2) sum += __shfl_down(sum, s, 8);
    mins += __shfl_down(mins, 2, 8);
    mins += __shfl_down(mins, 1, 8);
    return sum + mins;
}

__global__ void expert_up(const ExpertWeights* weights, const block_q8_K* x, float* act) {
    const int r = int(blockIdx.x)*Rows + int(threadIdx.x)/Lanes;
    const int e = int(blockIdx.y), lane = int(threadIdx.x)%Lanes;
    const auto w = weights[e];
    const float g = q4k(reinterpret_cast<const block_q4_K*>(w.gate) + r*NB, x, lane);
    const float u = q4k(reinterpret_cast<const block_q4_K*>(w.up) + r*NB, x, lane);
    if (!lane) {
        act[e*2*F+r] = g;
        act[e*2*F+F+r] = u;
    }
}

__global__ void expert_down(const ExpertWeights* weights, const block_q8_K* x, float* out) {
    const int r = int(blockIdx.x)*Rows + int(threadIdx.x)/Lanes;
    const int e = int(blockIdx.y), lane = int(threadIdx.x)%Lanes;
    const float y = q4k(reinterpret_cast<const block_q4_K*>(weights[e].down) + r*NB, x + e*NB, lane);
    if (!lane) out[e*F+r] = y;
}

size_t activation_bytes(const GemvReq& r) {
    return size_t(r.tokens)*r.heads*(r.type == 8 ? size_t(r.cols/32)*34 : size_t(r.cols)*sizeof(float));
}
size_t output_bytes(const GemvReq& r) {
    return size_t(r.tokens)*r.heads*r.rows*sizeof(float);
}

template<class Type>
void launch_dense(const GemvReq& r, uint8_t* x, float* y, hipStream_t stream) {
    const dim3 grid((r.rows + Rows - 1)/Rows, r.heads);
    const dim3 threads(Lanes * Rows);
    auto launch = [&](auto batch) {
        dense<Type::value,decltype(batch)::value><<<grid, threads, 0, stream>>>(
            static_cast<const uint8_t*>(r.weights), x, y, r.cols, r.rows, r.tokens);
    };
    if (r.tokens == 1) launch(std::integral_constant<int,1>{});
    else if (r.tokens <= 2) launch(std::integral_constant<int,2>{});
    else if (r.tokens <= 4) launch(std::integral_constant<int,4>{});
    else launch(std::integral_constant<int,8>{});
    check(hipGetLastError(), "launch dense projection");
}

void dispatch_by_type(const GemvReq& r, uint8_t* x, float* y, hipStream_t stream) {
    if (r.type == 8) launch_dense<std::integral_constant<int,8>>(r, x, y, stream);
    else if (r.type == 30) launch_dense<std::integral_constant<int,30>>(r, x, y, stream);
    else if (r.type == 0) launch_dense<std::integral_constant<int,0>>(r, x, y, stream);
    else throw std::runtime_error("Hy4 HIP: unsupported dense weight type " + std::to_string(r.type));
}

uint16_t f16_rn(float x) {
    // Round-to-nearest-even converter for the self test's normal-range scales.
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof b);
    const uint32_t sign = (b >> 16) & 0x8000u;
    int32_t exp = int32_t((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (b >> 13) & 0x3FFu;
    const uint32_t rem = b & 0x1FFFu;
    if (exp <= 0) return uint16_t(sign);
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        if (++mant == 0x400u) { mant = 0; ++exp; }
    }
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | mant);
}
} // namespace

struct HipDense::Impl {
    int dev = -1;
    hipStream_t stream = nullptr;
    uint8_t* x = nullptr;
    float* y = nullptr;
    ExpertWeights* descriptors = nullptr;
    block_q8_K* mid_q = nullptr;
    GemvStats dummy_stats;
    GemvStats* expert_stats = nullptr;
    GemvStats& pick(GemvStats* stats) { return stats ? *stats : (expert_stats ? *expert_stats : dummy_stats); }
    struct Staging {
        ExpertWeights descriptors[Top];
        block_q8_K act[NB];
        block_q8_K mid[Top*NB];
        float up[2*F*Top];
        float out[F*Top];
    };
    Staging* stage = nullptr;
    struct FastMeta {
        unsigned long long ptr[MaxRoutes];
        int32_t start[MaxRoutes+1], dst[MaxRoutes], tok[MaxRoutes], groups;
    };
    struct FastStaging {
        FastMeta meta;
        float x[F*MaxCols];
        float out[F*MaxRoutes];
    };
    FastStaging* fast = nullptr;
    FastMeta* fast_meta = nullptr;
    void* fast_scratch = nullptr;
    void* fast_q8 = nullptr;
    std::vector<void*> weights;
    ~Impl() {
        if (dev < 0) return;
        (void)hipSetDevice(dev);
        if (stream) (void)hipStreamSynchronize(stream);
        for (auto* w : weights) if (w) (void)hipFree(w);
        if (x) (void)hipFree(x);
        if (y) (void)hipFree(y);
        if (descriptors) (void)hipFree(descriptors);
        if (mid_q) (void)hipFree(mid_q);
        if (stage) (void)hipHostFree(stage);
        if (fast) (void)hipHostFree(fast);
        if (fast_meta) (void)hipFree(fast_meta);
        if (fast_scratch) (void)hipFree(fast_scratch);
        if (fast_q8) (void)hipFree(fast_q8);
        if (stream) (void)hipStreamDestroy(stream);
    }
};

HipDense::HipDense(int device, size_t weight_bytes) : impl(std::make_unique<Impl>()) {
    check(hipSetDevice(device), "select device");
    impl->dev = device;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, device), "device properties");
    if (prop.warpSize != Wave) throw std::runtime_error("Hy4 HIP: the dense kernel requires a wave32 device");
    size_t free = 0, total = 0;
    check(hipMemGetInfo(&free, &total), "VRAM query");
    if (weight_bytes + 2050*MiB > free)
        throw std::runtime_error("Hy4 HIP: not enough free VRAM for dense weights plus the 2048 MiB reserve");
    std::cerr << "Hy4 HIP: device " << device << " (PCI " << std::hex << prop.pciBusID << std::dec
              << "), reserved weight upload " << weight_bytes / MiB << " MiB\n";
    check(hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking), "create stream");
    check(hipMalloc(&impl->x, ScratchX), "allocate activation");
    check(hipMalloc(&impl->y, ScratchY), "allocate output");
}

HipDense::~HipDense() = default;

void HipDense::set_expert_stats(GemvStats* stats) { impl->expert_stats = stats; }

size_t HipDense::free_bytes() const {
    size_t free = 0, total = 0;
    if (hipSetDevice(impl->dev) != hipSuccess || hipMemGetInfo(&free, &total) != hipSuccess) return 0;
    return free;
}

const void* HipDense::upload(const uint8_t* w, size_t bytes) {
    check(hipSetDevice(impl->dev), "select upload device");
    impl->weights.push_back(nullptr);
    auto& p = impl->weights.back();
    size_t free = 0, total = 0;
    check(hipMemGetInfo(&free, &total), "VRAM query before upload");
    if (bytes + 2048*MiB > free)
        throw std::runtime_error("Hy4 HIP: available VRAM fell below reserve while uploading dense weights");
    check(hipMalloc(&p, bytes), "allocate weights");
    check(hipMemcpy(p, w, bytes, hipMemcpyHostToDevice), "upload weights");
    return p;
}

void HipDense::gemv(const void* w, int type, int cols, int rows, int heads, const void* activation, float* out,
                   int tokens, GemvStats* stats) {
    check(hipSetDevice(impl->dev), "select dense device");
    if (tokens <= 0 || tokens > MaxCols) throw std::runtime_error("Hy4 HIP: invalid dense batch size");
    const size_t nx = size_t(tokens)*heads * (type == 8 ? size_t(cols / 32)*34 : size_t(cols)*sizeof(float));
    const size_t ny = size_t(tokens)*heads*rows*sizeof(float);
    if (nx > ScratchX || ny > ScratchY)
        throw std::runtime_error("Hy4 HIP: projection exceeds scratch capacity");
    auto& s = impl->pick(stats);
    const auto t0 = Clock::now();
    check(hipMemcpyAsync(impl->x, activation, nx, hipMemcpyHostToDevice, impl->stream), "copy activation");
    dispatch_by_type({w, type, cols, rows, heads, activation, out, tokens}, impl->x, impl->y, impl->stream);
    check(hipMemcpyAsync(out, impl->y, ny, hipMemcpyDeviceToHost, impl->stream), "copy result");
    const auto t1 = Clock::now();
    check(hipStreamSynchronize(impl->stream), "complete dense projection");
    s.dispatch.fetch_add(since_ns(t0), std::memory_order_relaxed);
    s.wait.fetch_add(since_ns(t1), std::memory_order_relaxed);
    s.calls.fetch_add(1, std::memory_order_relaxed);
}

void HipDense::gemv_multi(const GemvReq* requests, int count, GemvStats* stats) {
    check(hipSetDevice(impl->dev), "select dense device");
    if (count <= 0 || count > MaxBundle) throw std::runtime_error("Hy4 HIP: invalid dense bundle size");
    std::array<size_t,MaxBundle> x_off{}, y_off{};
    size_t x_cursor = 0, y_cursor = 0;
    for (int i = 0; i < count; ++i) {
        const auto& r = requests[i];
        if (r.tokens <= 0 || r.tokens > MaxCols || r.rows <= 0 || r.heads <= 0)
            throw std::runtime_error("Hy4 HIP: invalid dense bundle request");
        bool shared = false;
        for (int j = 0; j < i; ++j)
            if (requests[j].activation == r.activation) { x_off[i] = x_off[j]; shared = true; break; }
        if (!shared) {
            const size_t nx = activation_bytes(r);
            if (x_cursor+nx > ScratchX) throw std::runtime_error("Hy4 HIP: dense bundle exceeds scratch capacity");
            x_off[i] = x_cursor;
            x_cursor += (nx + 255) & ~size_t(255);
        }
        const size_t ny = output_bytes(r);
        if (y_cursor+ny > ScratchY) throw std::runtime_error("Hy4 HIP: dense bundle exceeds scratch capacity");
        y_off[i] = y_cursor;
        y_cursor += ny;
    }
    auto& s = impl->pick(stats);
    const auto t0 = Clock::now();
    for (int i = 0; i < count; ++i) {
        bool shared = false;
        for (int j = 0; j < i; ++j)
            if (requests[j].activation == requests[i].activation) { shared = true; break; }
        if (!shared)
            check(hipMemcpyAsync(impl->x + x_off[i], requests[i].activation, activation_bytes(requests[i]),
                                 hipMemcpyHostToDevice, impl->stream), "copy activation");
        dispatch_by_type(requests[i], impl->x + x_off[i], impl->y + y_off[i], impl->stream);
    }
    for (int i = 0; i < count; ++i)
        check(hipMemcpyAsync(requests[i].out, impl->y + y_off[i], output_bytes(requests[i]),
                             hipMemcpyDeviceToHost, impl->stream), "copy result");
    const auto t1 = Clock::now();
    check(hipStreamSynchronize(impl->stream), "complete dense projection");
    s.dispatch.fetch_add(since_ns(t0), std::memory_order_relaxed);
    s.wait.fetch_add(since_ns(t1), std::memory_order_relaxed);
    s.calls.fetch_add(count, std::memory_order_relaxed);
}

void HipDense::ffn_chain(const void* gate, const void* up, const void* down, int cols, int inter,
                         const void* x_q8, float* y, float clamp, GemvStats* stats) {
    check(hipSetDevice(impl->dev), "select FFN device");
    if (cols <= 0 || cols % 32 || inter <= 0 || inter % 32 ||
        2*size_t(inter)*sizeof(float) > ScratchY || size_t(inter/32)*34 > ScratchX ||
        size_t(cols)*sizeof(float) > ScratchY)
        throw std::runtime_error("Hy4 HIP: unsupported FFN chain geometry");
    auto& s = impl->pick(stats);
    const auto t0 = Clock::now();
    check(hipMemcpyAsync(impl->x, x_q8, size_t(cols/32)*34, hipMemcpyHostToDevice, impl->stream),
          "copy FFN activation");
    ffn_gate_up<<<dim3((2*inter + Rows - 1)/Rows), dim3(Lanes*Rows), 0, impl->stream>>>(
        static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), impl->x, impl->y, cols, inter);
    check(hipGetLastError(), "launch FFN gate/up");
    swiglu_quant<<<dim3((inter/32 + 255)/256), 256, 0, impl->stream>>>(
        impl->y, reinterpret_cast<block_q8_0*>(impl->x), inter, clamp);
    check(hipGetLastError(), "launch FFN SwiGLU quantizer");
    dense<8,1><<<dim3((cols + Rows - 1)/Rows), dim3(Lanes*Rows), 0, impl->stream>>>(
        static_cast<const uint8_t*>(down), impl->x, impl->y, inter, cols, 1);
    check(hipGetLastError(), "launch FFN down");
    check(hipMemcpyAsync(y, impl->y, size_t(cols)*sizeof(float), hipMemcpyDeviceToHost, impl->stream),
          "copy FFN result");
    const auto t1 = Clock::now();
    check(hipStreamSynchronize(impl->stream), "complete FFN chain");
    s.dispatch.fetch_add(since_ns(t0), std::memory_order_relaxed);
    s.wait.fetch_add(since_ns(t1), std::memory_order_relaxed);
    s.calls.fetch_add(1, std::memory_order_relaxed);
}

void HipDense::experts_begin(const ExpertWeights* weights, int count, const void* input) {
    if (count <= 0 || count > Top) throw std::runtime_error("Hy4 HIP: invalid expert batch size");
    auto& d = *impl;
    auto& s = d.pick(nullptr);
    check(hipSetDevice(d.dev), "select expert device");
    if (!d.stage) {
        check(hipMalloc(&d.descriptors, Top*sizeof(ExpertWeights)), "allocate expert descriptors");
        check(hipMalloc(&d.mid_q, Top*NB*sizeof(block_q8_K)), "allocate quantized expert activations");
        check(hipHostMalloc(&d.stage, sizeof(Impl::Staging), hipHostMallocPortable), "allocate host expert staging");
    }
    const auto t0 = Clock::now();
    std::memcpy(d.stage->descriptors, weights, count*sizeof(ExpertWeights));
    std::memcpy(d.stage->act, input, sizeof(d.stage->act));
    check(hipMemcpyAsync(d.descriptors, d.stage->descriptors, count*sizeof(ExpertWeights), hipMemcpyHostToDevice,
                         d.stream), "copy expert descriptors");
    check(hipMemcpyAsync(d.x, d.stage->act, sizeof(d.stage->act), hipMemcpyHostToDevice, d.stream),
          "copy expert activation");
    const dim3 grid(F/Rows, count);
    expert_up<<<grid, Lanes*Rows, 0, d.stream>>>(d.descriptors, reinterpret_cast<const block_q8_K*>(d.x), d.y);
    check(hipGetLastError(), "launch Q4_K expert gate/up");
    check(hipMemcpyAsync(d.stage->up, d.y, count*2*F*sizeof(float), hipMemcpyDeviceToHost, d.stream),
          "read expert gate/up");
    const auto t1 = Clock::now();
    s.dispatch.fetch_add(between_ns(t0, t1), std::memory_order_relaxed);
    s.calls.fetch_add(1, std::memory_order_relaxed);
}

const float* HipDense::experts_gate_up() {
    check(hipSetDevice(impl->dev), "select expert gate/up result device");
    auto& s = impl->pick(nullptr);
    const auto t0 = Clock::now();
    check(hipStreamSynchronize(impl->stream), "complete expert gate/up");
    s.wait.fetch_add(since_ns(t0), std::memory_order_relaxed);
    return impl->stage->up;
}

void HipDense::experts_down(const void* intermediates, int count) {
    auto& d = *impl;
    auto& s = d.pick(nullptr);
    check(hipSetDevice(d.dev), "select expert down device");
    const size_t bytes = count*NB*sizeof(block_q8_K);
    const auto t0 = Clock::now();
    std::memcpy(d.stage->mid, intermediates, bytes);
    check(hipMemcpyAsync(d.mid_q, d.stage->mid, bytes, hipMemcpyHostToDevice, d.stream),
          "copy expert intermediate activations");
    const dim3 grid(F/Rows, count);
    expert_down<<<grid, Lanes*Rows, 0, d.stream>>>(d.descriptors, d.mid_q, d.y);
    check(hipGetLastError(), "launch Q4_K expert down");
    check(hipMemcpyAsync(d.stage->out, d.y, count*F*sizeof(float), hipMemcpyDeviceToHost, d.stream),
          "read expert results");
    const auto t1 = Clock::now();
    s.dispatch.fetch_add(between_ns(t0, t1), std::memory_order_relaxed);
    s.calls.fetch_add(1, std::memory_order_relaxed);
}

const float* HipDense::experts_finish() {
    check(hipSetDevice(impl->dev), "select expert result device");
    auto& s = impl->pick(nullptr);
    const auto t0 = Clock::now();
    check(hipStreamSynchronize(impl->stream), "complete routed experts");
    s.wait.fetch_add(since_ns(t0), std::memory_order_relaxed);
    return impl->stage->out;
}

void HipDense::fast_experts_begin(const ExpertRoute* routes, int count, const float* x, int tokens, float clamp) {
    if (count <= 0 || count > MaxRoutes || tokens <= 0 || tokens > MaxCols)
        throw std::runtime_error("Hy4 HIP: invalid grouped expert batch");
    auto& d = *impl;
    auto& s = d.pick(nullptr);
    check(hipSetDevice(d.dev), "select grouped expert device");
    if (!d.fast) {
        check(hipMalloc(&d.fast_meta,sizeof(Impl::FastMeta)), "allocate grouped descriptors");
        check(hipMalloc(&d.fast_scratch,kernels::native_expert_scratch_bytes(MaxRoutes,F)), "allocate grouped scratch");
        check(hipMalloc(&d.fast_q8,MaxCols*(F/32)*36), "allocate grouped activations");
        check(hipHostMalloc(&d.fast,sizeof(Impl::FastStaging),hipHostMallocPortable), "allocate grouped staging");
        d.fast->meta = {};
    }
    auto& m = d.fast->meta;
    std::array<int,MaxRoutes> order;
    std::iota(order.begin(),order.begin()+count,0);
    std::sort(order.begin(),order.begin()+count,[&](int a,int b) {
        return uintptr_t(routes[a].blob)<uintptr_t(routes[b].blob);
    });
    m.groups = 0;
    for (int j = 0; j < count; ++j) {
        const auto r = routes[order[j]];
        const auto address = reinterpret_cast<unsigned long long>(r.blob);
        if (!m.groups || address != m.ptr[m.groups-1]) {
            m.start[m.groups] = j;
            m.ptr[m.groups++] = address;
        }
        m.dst[j] = order[j];
        m.tok[j] = r.token;
    }
    m.start[m.groups] = count;
    const size_t bytes = size_t(tokens)*F*sizeof(float);
    const auto t0 = Clock::now();
    std::memcpy(d.fast->x,x,bytes);
    check(hipMemcpyAsync(d.fast_meta,&m,sizeof(m),hipMemcpyHostToDevice,d.stream),"copy grouped descriptors");
    check(hipMemcpyAsync(d.x,d.fast->x,bytes,hipMemcpyHostToDevice,d.stream),"copy grouped activations");
    kernels::quantize_q8_1_rows(reinterpret_cast<const float*>(d.x),tokens,F,d.fast_q8,d.stream);
    const auto layout = kernels::native_expert_layout(12,12,F,F);
    const auto* p = d.fast_meta;
    kernels::native_q4k_grouped_clamped(layout,p->ptr,p->start,&p->groups,p->dst,p->tok,m.groups,count,
                                       d.fast_q8,d.fast_scratch,d.y,clamp,d.stream);
    check(hipMemcpyAsync(d.fast->out,d.y,size_t(count)*F*sizeof(float),hipMemcpyDeviceToHost,d.stream),
          "read grouped expert results");
    const auto t1 = Clock::now();
    s.dispatch.fetch_add(between_ns(t0, t1), std::memory_order_relaxed);
    s.calls.fetch_add(1, std::memory_order_relaxed);
}

const float* HipDense::fast_experts_finish() {
    check(hipSetDevice(impl->dev),"select grouped result device");
    auto& s = impl->pick(nullptr);
    const auto t0 = Clock::now();
    check(hipStreamSynchronize(impl->stream),"complete grouped experts");
    s.wait.fetch_add(since_ns(t0), std::memory_order_relaxed);
    return impl->fast->out;
}

bool hip_self_test(int device) {
    try {
        HipDense hip(device, 0);
        constexpr int C = 512, I = 1024;
        std::vector<block_q8_0> gate(I*(C/32)), up(I*(C/32)), down(C*(I/32));
        uint64_t seed = 0x9E3779B97F4A7C15ULL;
        const auto bits = [&]() { seed = seed*6364136223846793005ULL + 1442695040888963407ULL; return seed >> 33; };
        const auto fill = [&](std::vector<block_q8_0>& w) {
            for (auto& b : w) {
                b.d = uint16_t((int(bits() % 8) + 3) << 10);  // dyadic scale 2^-12 .. 2^-5
                for (auto& q : b.qs) q = int8_t(bits() % 255 - 127);
            }
        };
        fill(gate), fill(up), fill(down);
        std::vector<uint8_t> packed_gate(gate.size()*34), packed_up(up.size()*34), packed_down(down.size()*34);
        kernels::pack_q8_0_planes(gate.data(),packed_gate.data(),C,I);
        kernels::pack_q8_0_planes(up.data(),packed_up.data(),C,I);
        kernels::pack_q8_0_planes(down.data(),packed_down.data(),I,C);
        const auto* dev_gate = static_cast<const uint8_t*>(hip.upload(packed_gate.data(),packed_gate.size()));
        const auto* dev_up = static_cast<const uint8_t*>(hip.upload(packed_up.data(),packed_up.size()));
        const auto* dev_down = static_cast<const uint8_t*>(hip.upload(packed_down.data(),packed_down.size()));
        std::vector<float> x(C);
        for (int j = 0; j < C; ++j) x[j] = float(int(bits() % 2001) - 1000) / 97.f;
        std::vector<block_q8_0> xq(C/32);
        const auto quantize = [&](const float* v, int n, block_q8_0* dst) {
            for (int i = 0; i < n; i += 32, ++dst) {
                float amax = 0;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(v[i+j]));
                const float scale = amax/127.f, inv = scale ? 1.f/scale : 0.f;
                dst->d = f16_rn(scale);
                for (int j = 0; j < 32; ++j)
                    dst->qs[j] = int8_t(std::round(v[i+j]*inv));  // half away from zero, as the AVX2 path
            }
        };
        quantize(x.data(), C, xq.data());
        // The bundled path must reproduce the single-matrix calls bit for bit.
        std::vector<float> g1(I), g2(I), u1(I), u2(I);
        hip.gemv(dev_gate, 8, C, I, 1, xq.data(), g1.data());
        hip.gemv(dev_up, 8, C, I, 1, xq.data(), u1.data());
        const GemvReq bundle[2] = {{dev_gate,8,C,I,1,xq.data(),g2.data(),1},
                                   {dev_up,8,C,I,1,xq.data(),u2.data(),1}};
        hip.gemv_multi(bundle, 2);
        if (g1 != g2 || u1 != u2) throw std::runtime_error("bundled dense projections diverged");
        // Full chain against the host SwiGLU + quantizer over the same gate/up.
        const auto chain = [&](float clamp, std::vector<float>& ref) {
            std::vector<float> act(I);
            std::vector<block_q8_0> mid(I/32);
            for (int j = 0; j < I; ++j) {
                const float g = std::min(clamp, g1[j]);
                act[j] = (g / (1.f + std::exp(-g))) * std::clamp(u1[j], -clamp, clamp);
            }
            quantize(act.data(), I, mid.data());
            ref.resize(C);
            hip.gemv(dev_down, 8, I, C, 1, mid.data(), ref.data());
        };
        std::vector<float> y(C), ref;
        for (const float clamp : {std::numeric_limits<float>::infinity(), 0.75f}) {
            hip.ffn_chain(dev_gate, dev_up, dev_down, C, I, xq.data(), y.data(), clamp);
            chain(clamp, ref);
            float delta = 0, peak = 0;
            int diffs = 0;
            for (int j = 0; j < C; ++j) {
                if (!std::isfinite(y[j])) throw std::runtime_error("non-finite FFN chain output");
                if (y[j] != ref[j]) { ++diffs; delta = std::max(delta, std::abs(y[j]-ref[j])); }
                peak = std::max(peak, std::abs(ref[j]));
            }
            if (diffs > C/8 || delta > 0.01f*(peak+1.f))
                throw std::runtime_error("FFN chain diverged from the host reference");
            std::cout << "Hy4 HIP self-test: FFN chain clamp " << clamp << ": " << diffs << " of " << C
                      << " outputs differ (reference peak " << peak << "), max |delta| " << delta << '\n';
        }
        // F32 dense branch sanity against a host reference dot product.
        {
            constexpr int R = 64;
            std::vector<float> fw(size_t(R)*C), xf(C), got(R), want(R);
            for (auto& v : fw) v = float(int(bits() % 2001) - 1000) / 311.f;
            for (auto& v : xf) v = float(int(bits() % 2001) - 1000) / 57.f;
            const auto* dev_fw = static_cast<const uint8_t*>(hip.upload(
                reinterpret_cast<const uint8_t*>(fw.data()), fw.size()*sizeof(float)));
            hip.gemv(dev_fw, 0, C, R, 1, xf.data(), got.data());
            float worst = 0;
            for (int r = 0; r < R; ++r) {
                double acc = 0;
                for (int c = 0; c < C; ++c) acc += double(fw[size_t(r)*C+c]) * xf[c];
                want[r] = float(acc);
                if (!std::isfinite(got[r])) throw std::runtime_error("non-finite F32 dense output");
                worst = std::max(worst, std::abs(got[r]-want[r]) / std::max(1.f, std::abs(want[r])));
            }
            if (worst > 1e-5f) throw std::runtime_error("F32 dense projection diverged");
            std::cout << "Hy4 HIP self-test: F32 dense max relative error " << worst << '\n';
        }
        std::cout << "Hy4 HIP self-test: bundle, FFN chain and F32 checks passed\n";
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Hy4 HIP self-test: " << e.what() << '\n';
        return false;
    }
}

} // namespace strata::hy4
