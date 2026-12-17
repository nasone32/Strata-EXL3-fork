#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef STRATA_HY4_HIP
#include "hy4_hip.hpp"
#endif
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
#include "hy4_exl3_hip.hpp"
#endif
#if defined(STRATA_HY4_EXL3)
#include "strata/kernels/cpu/exl3_moe.hpp"
#endif

namespace strata::hy4 {
using Vec = std::vector<float>;
using Batch = std::vector<Vec>;
constexpr int MaxBatch = 8;
constexpr int H = 3072, HC = 4, Qr = 1024, Kr = 512, R = 64, NoR = 192, V = 256,
              I = 128, IH = 16, Group = 4, Window = 512, F = 1536, E = 512, Top = 16,
              EH = 96, EN = 16, NL = 42, Vocab = 120832;

constexpr int kExl3 = 100, kExl3Ring = 101;

struct TrellisLinear {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int ki = 0, nj = 0, bits = 0;
    int cb = 2;
    int out = 0;
    int frac = 0;
    bool avx2_swz2 = false;
    int words() const { return 16 * bits + 8 * frac; }
    int in() const { return ki * 16; }
};

struct Exl3Ring {
    const uint16_t* table = nullptr;
    int words = 0;
    int K = 0;
    int dim = 96;
    size_t rows = 0;
    const uint64_t* offsets = nullptr;
    const float* head_bias = nullptr;
};

struct Tensor {
    const uint8_t* data = nullptr;
    int cols = 0, rows = 0, type = 0;
    size_t stride = 0;
#ifdef STRATA_HY4_HIP
    hy4::HipDense* hip = nullptr;
    const uint8_t* device = nullptr;
#endif
    const TrellisLinear* exl = nullptr;
    const Exl3Ring* ring = nullptr;
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
    const hy4x::DeviceLinear* exl_device = nullptr;
    hy4x::HipExl3* exl_runtime = nullptr;
#endif
    Tensor slice(int i, int n) const { return {data + i * stride, cols, n, type, stride}; }
    const float* as_f32() const { return reinterpret_cast<const float*>(data); }
    void row(size_t r, float* out) const;
};

inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

struct Mix {
    Tensor fn, base, scale;
    Vec reduce(const Vec& x, float eps, float hc_eps, float magnitude, float* post) const;
    static void add(Vec& streams, const Vec& y, const float* post) {
        for (int k = 0; k < HC; ++k)
            for (int j = 0; j < H; ++j) streams[k*H + j] += post[k] * y[j];
    }
};

struct Ffn {
    Tensor gate, up, down;
    static void activation(float* a, const float* b, int n, float clamp) {
        for (int j = 0; j < n; ++j) {
            const float g = std::min(clamp, a[j]);
            a[j] = (g * sigmoid(g)) * std::clamp(b[j], -clamp, clamp);
        }
    }
    Vec run(const Vec& x) const;
    Batch run_batch(const Batch& x) const;
#ifdef STRATA_HY4_HIP
    Vec run_fused(const Vec& x, float clamp) const;
#endif
};

struct Layer {
    int heads = 0, engram = -1;
    bool sliding = false;
    float clamp = 0;
    Mix attn_mix, ffn_mix;
    Tensor an, q_a, q_n, q_b, kv_a, kv_n, k_b, v_b, gate, out, sinks, an_post, fn, fn_post;
    Tensor ik, ikn, iq, iw, iv, ig, iape, ipn;
    Tensor ekv, ekvb, eg, eln, epg, ehs;
    Tensor router, bias, latent_down, latent_up;
    Ffn dense, experts;
#ifdef STRATA_HY4_HIP
    struct Cached {
        hy4::ExpertWeights weights{};
        uint8_t tier = 0;
    };
    std::array<Cached,E> cache{};
#endif
    Vec kv, pooled;
    std::array<float, Group*I> index_v{}, index_g{};
    Tensor engram_table;
#ifdef STRATA_HY4_EXL3
    kernels::cpu::Exl3CpuMoe* experts_cpu = nullptr;
    int experts_layer = -1;
#endif
};
}
