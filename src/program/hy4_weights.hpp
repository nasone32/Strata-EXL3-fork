// Weight containers of the native Hy4 Flash text runner (hy4.cpp), shared with the EXL3 checkpoint
// loader (hy4_exl3.cpp).  The arithmetic that reads them stays in hy4.cpp.
//
// A `Tensor` is one weight in the layout the runner's math expects, whatever container it came from:
// `rows` rows of `cols` values at `stride` bytes.  The split GGUF stores them in GGML types (0 F32,
// 8 Q8_0, 12 Q4_K, 20 IQ4_NL, 30 BF16; a 3-D GGUF tensor is `heads` stacked matrices of
// rows / heads rows).  The EXL3 checkpoint adds two kinds the GGUF never holds,
//   kExl3      a trellis-quantized linear (trellis, suh, svh; `rows` is its LOGICAL output count,
//              smaller than nj*16 where the pack padded a projection to 128 outputs)
//   kExl3Ring  the Engram lookup table: one tail-biting mul1 ring plus an fp16 scale per row
// and keeps its unquantized weights as F32 or BF16 rows of the same shapes.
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

// EXL3 checkpoint tensors (see the file comment).  The values sit above every GGML type id.
constexpr int kExl3 = 100, kExl3Ring = 101;

// One trellis-quantized linear in the safetensors order: trellis [ki, nj, 16*K] uint16 words,
// tile (kt, nt) at (kt * nj + nt) * 16*K; suh and svh are fp16 bit patterns, ki*16 and nj*16 long.
// cb is the codebook (0 3inst, 1 mcg, 2 mul1), read from the pack's marker tensor.
struct TrellisLinear {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int ki = 0, nj = 0, bits = 0;
    int cb = 2;
    int out = 0;        // logical outputs, <= nj * 16
    int frac = 0;       // half-integer bitrate: 8 extra words per tile
    bool avx2_swz2 = false; // true when trellis is stored in AVX2 group-2 + planar-dword arena order
    int words() const { return 16 * bits + 8 * frac; }
    int in() const { return ki * 16; }
};

// The Engram table of one Engram module (engram.layers.<idx>.safetensors, format exl3_ngram_trellis):
// `words` uint16 a row, word 0 the fp16 row scale and then a tail-biting mul1 ring of `dim` values;
// row[i] = decode_mul1(state_i) * scale + head_bias[head][i].
struct Exl3Ring {
    const uint16_t* table = nullptr;
    int words = 0;                                   // uint16 words per row (1 + dim * K / 16)
    int K = 0;                                       // bits a value
    int dim = 96;                                    // values a row
    size_t rows = 0;
    const uint64_t* offsets = nullptr;               // EN ascending first rows of the heads' ranges
    const float* head_bias = nullptr;                // [EN][dim], the pack's F16 bias as F32
};

struct Tensor {
    const uint8_t* data = nullptr;
    int cols = 0, rows = 0, type = 0;
    size_t stride = 0;
#ifdef STRATA_HY4_HIP
    hy4::HipDense* hip = nullptr;
    const uint8_t* device = nullptr;
#endif
    const TrellisLinear* exl = nullptr;                        // type == kExl3: the host (mmap) pointers
    const Exl3Ring* ring = nullptr;                         // type == kExl3Ring
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
    const hy4x::DeviceLinear* exl_device = nullptr;         // type == kExl3: the uploaded copy
    hy4x::HipExl3* exl_runtime = nullptr;                   // ... and the model-owned object that holds it
#endif
    Tensor slice(int i, int n) const { return {data + i * stride, cols, n, type, stride}; }
    const float* as_f32() const { return reinterpret_cast<const float*>(data); }
    void row(size_t r, float* out) const;                   // hy4.cpp
};

inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

struct Mix {
    Tensor fn, base, scale;
    Vec reduce(const Vec& x, float eps, float hc_eps, float magnitude, float* post) const;   // hy4.cpp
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
    Vec run(const Vec& x) const;                             // hy4.cpp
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
    // EXL3 checkpoint directory only.
    Tensor engram_table;                                     // this layer's ring table
#ifdef STRATA_HY4_EXL3
    kernels::cpu::Exl3CpuMoe* experts_cpu = nullptr;       // the routed experts' CPU tier
    int experts_layer = -1;                                  // its layer index
#endif
};
} // namespace strata::hy4
