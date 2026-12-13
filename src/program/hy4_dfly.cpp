// src/program/hy4_dfly.cpp - the official Hy4 Flash DFly2 drafter, CPU/reference edition.
//
// Source of truth (the SGLang hy4_flash_squash branch, PR #51159 "introduce hy v4 flash", commit
// ccb8d9c): hunyuan_v4_flash_dfly.py (the block, the slot0 fusion, the hidden correction, the greedy
// walk), dfly_utils.py (what each draft row attends to: the target's valid top-k entries packed
// first, then the block's own slots 0..j), dfly_worker_v2.py (which hidden is captured: the last
// accepted row's post-final-norm hidden), configs/hy_v4_flash.py (parse_dfly_config's rules) and
// hunyuan_v4.py / triton_sparse_mla.py (the gated MLA: absorbed scores (q_nope W_kc^T).c_kv +
// q_rope.k_rope scaled by qk_head_dim^-0.5, the learnable sink as an extra softmax-denominator
// entry in natural-log units, the sigmoid output gate before o_proj).
//
// The checkpoint is the official BF16 sidecar shard model-00148-of-00148.safetensors of
// tencent/Hy4-flash - the only shard with DFly tensors: 87 BF16 tensors, 1,691,383,434 bytes.  The
// loader validates the exact official names, dtypes and shapes (kSpecs below mirrors that header);
// confidence_head.* is skipped the way the official loader skips it.  Upstream fuses q_a_proj with
// kv_a_proj_with_mqa (torch.cat along the output rows) and gate with up - both are arithmetically
// identical to keeping them apart, so this loader keeps the checkpoint-native tensors.
//
// The same arithmetic serves a second weight source (hy4_dfly.hpp): load_exl3() binds the DFly2
// tensors of the Hy4 Flash EXL3 checkpoint directory, reconstructed once at load into an fp16
// arena in the sidecar's [out][in] layout (hy4_dfly_exl3.hpp).  A Mat only says whether its words
// are BF16 or fp16; both widen exactly, one value at a time.
//
// Scheduling: every projection of a phase is one batched pass over its weight matrix, all block
// rows at once (one weight read per round instead of one per row), row-parallel over the outputs.
// Each output element is the dot product it always was - the same FMA chain in the same order -
// so the BF16 sidecar's results are bit for bit what the row-at-a-time schedule gave, and never
// depend on the thread count (tools/tests/hy4_dfly_exl3 pins both).
//
// The rope is the sparse-layer rope the draft layers inherit (rope_for_layer_type of
// deepseek_sparse_attention): theta 1e7 over 32 interleaved pairs of the 64-dim tail; mrope_section
// [12,10,10] collapses to plain rope because every section carries the same text position.
//
// Layer math (HYV4FlashDFlyLayer.forward), with A the incoming hidden and B the returned residual:
//   s = A + B (B = 0 before the first layer)  -> x = input_layernorm(s) -> gated MLA -> o
//   B = s + o (the layer's `residual = hidden; hidden = x + residual`)  -> A = mlp(post_ln(B))
// and the block ends with final_norm(A + B).  The MLP output is A alone: the next layer's add
// recombines it with B (upstream passes (mlp_out, B) out and adds them on the way in).
#include "hy4_dfly.hpp"
#include "hy4_platform.hpp"

#include "strata/artifact/safetensors.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#ifdef STRATA_HY4_EXL3
#include "hy4_dfly_exl3.hpp"
#endif

#ifdef STRATA_HY4_DFLY_HIP
#include "hy4_dfly_hip.hpp"
#endif

#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

// The kernels use AVX2 for the BF16 widen and FMA for the accumulations (this file builds with the
// engine's -mavx2;-mfma;-mf16c; without either flag a scalar path with the same semantics is used).
#if defined(__AVX2__) && defined(__FMA__)
#define HY4DFLY_VEC 1
#endif

namespace strata::hy4dfly {
namespace {

#ifdef HY4DFLY_TRACE_HOOK
// Fixture hook (tools/tests/hy4_dfly_exl3, compiled with -DHY4DFLY_TRACE_HOOK): FNV-1a over a
// stage's f32 values, one line per call to the file the HY4DFLY_TRACE environment variable names.
// Compiled out of every other build.
void trace(const char* name, int a, int b, const float* p, size_t n) {
    static FILE* file = [] {
        const char* path = std::getenv("HY4DFLY_TRACE");
        return path && *path ? std::fopen(path, "a") : nullptr;
    }();
    if (!file) return;
    uint64_t h = 1469598103934665603ull;
    const auto* bytes = reinterpret_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n * 4; ++i) {
        h ^= bytes[i];
        h *= 1099511628211ull;
    }
    std::fprintf(file, "%s %d %d %016llx\n", name, a, b, (unsigned long long)h);
}
#define HY4DFLY_TRACE(name, a, b, p, n) (trace(name, a, b, p, n))
#else
#define HY4DFLY_TRACE(name, a, b, p, n) ((void)0)
#endif

// ---------------------------------------------------------------- numeric kernels

// How a weight matrix's uint16 words widen to f32: the sidecar's BF16 (a bit shift) or the
// checkpoint's reconstructed fp16.  Both are exact, one value at a time.
enum class MatKind : uint8_t { BF16 = 0, F16 = 1 };

// A 16-bit weight matrix, row-major [rows][cols] (= [out][in]): the sidecar's mmap'd BF16 or the
// checkpoint's reconstructed fp16 arena.  Named here, outside the private Impl, so the kernels
// below can take one.
struct WeightMat {
    const uint16_t* w = nullptr;
    int rows = 0, cols = 0;
    MatKind kind = MatKind::BF16;
};
struct WeightLayer {
    WeightMat q_a, q_b, kv_a, kv_b, o_proj, gate, mlp_gate, mlp_up, mlp_down;
    std::vector<float> input_ln, post_ln, q_ln, kv_ln, post_proj_norm, sinks;
};
// Every weight of the drafter, by role.  Drafter::Impl derives from it, so bind_weights() can
// fill it without naming the private Impl.
struct WeightSet {
    std::vector<WeightLayer> layers;
    WeightMat eh_proj, hc_gate, hc_up, hc_down;
    std::vector<float> final_norm, enorm, hnorm, mtp_gate, hc_hidden_norm, hc_embed_norm;
};

inline float bf16_f32(uint16_t v) {
    uint32_t b = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

// IEEE binary16 -> float, every value exactly: normals, subnormals, signed zeros, inf and nan
// (the same construction as the reference decode's h2f in src/kernels/cpu/exl3.cpp).
inline float f16_f32(uint16_t v) {
    const uint32_t sign = uint32_t(v >> 15) << 31;
    const uint32_t exp = (v >> 10) & 0x1Fu;
    uint32_t man = v & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {  // subnormal half -> a normal float
            uint32_t e = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --e;
            }
            man &= 0x3FFu;
            bits = sign | (e << 23) | (man << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);  // inf / nan
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

template <MatKind K>
inline float w_f32(uint16_t v) {
    return K == MatKind::BF16 ? bf16_f32(v) : f16_f32(v);
}

void widen(const uint8_t* src, float* dst, size_t n) {  // BF16 -> F32, exact
    const auto* w = reinterpret_cast<const uint16_t*>(src);
#if defined(__AVX2__)
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
        _mm256_storeu_ps(dst + i,
                         _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16)));
    }
    for (; i < n; ++i) dst[i] = bf16_f32(w[i]);
#else
    for (size_t i = 0; i < n; ++i) dst[i] = bf16_f32(w[i]);
#endif
}

#if defined(HY4DFLY_VEC)
// Eight uint16 words (128 bits) as eight exact floats.
template <MatKind K>
inline __m256 widen8(const uint16_t* p) {
    const __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    if constexpr (K == MatKind::BF16) {
        return _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
    } else {
        // Three cases by the 5-bit exponent.  Normal (1..30): (v & 0x7fff) << 13 plus the bias
        // 0x38000000.  inf / nan (31): that once more, which lands on the f32 exponent 255 with
        // the mantissa kept.  Zero and subnormal (0): the mantissa as an integer times 2^-24.
        // Integer work except an exact int->float and an exact power-of-two product, so no
        // conversion instruction and no flush-to-zero setting of the host can read a small
        // weight as zero.
        const __m256i sign = _mm256_slli_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0x8000)), 16);
        const __m256i exp = _mm256_and_si256(_mm256_srli_epi32(v, 10), _mm256_set1_epi32(0x1F));
        const __m256i low = _mm256_and_si256(v, _mm256_set1_epi32(0x7FFF));
        const __m256i bias = _mm256_set1_epi32(int32_t(0x38000000));
        const __m256i normal = _mm256_add_epi32(_mm256_slli_epi32(low, 13), bias);
        const __m256i infnan = _mm256_blendv_epi8(normal, _mm256_add_epi32(normal, bias),
                                                  _mm256_cmpeq_epi32(exp, _mm256_set1_epi32(31)));
        const __m256 small = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(low, _mm256_set1_epi32(0x3FF))),
                                           _mm256_set1_ps(5.9604644775390625e-8f));
        const __m256 magnitude = _mm256_blendv_ps(_mm256_castsi256_ps(infnan), small,
                                                  _mm256_castsi256_ps(_mm256_cmpeq_epi32(exp, _mm256_setzero_si256())));
        return _mm256_or_ps(magnitude, _mm256_castsi256_ps(sign));
    }
}
#endif

float dot_f32(const float* a, const float* b, int n) {
#if defined(HY4DFLY_VEC)
    __m256 s = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s);
    alignas(32) float t[8];
    _mm256_store_ps(t, s);
    float acc = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
#else
    float acc = 0.f;
    for (int i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

// x *= rsqrt(mean(x^2) + eps) * gamma, in place (SGLang RMSNorm: fp32 variance, no mean removal).
void rmsnorm(float* x, int n, const float* gamma) {
    const float d = 1.f / std::sqrt(dot_f32(x, x, n) / float(n) + kEps);
    for (int i = 0; i < n; ++i) x[i] *= d * gamma[i];
}

// The sparse-layer rope: angle pos * theta^(-j/32) reduced in double (a large position keeps its
// precision; dflash2's rope tables are double for the same reason).
struct RopePair {
    float cs[kRope / 2], sn[kRope / 2];
    explicit RopePair(int64_t pos) {
        for (int j = 0; j < kRope / 2; ++j) {
            const double t = double(pos) * std::pow(double(kTheta), -double(j) / double(kRope / 2));
            cs[j] = float(std::cos(t));
            sn[j] = float(std::sin(t));
        }
    }
    void apply(float* x) const {  // (a, b) -> (a cos - b sin, b cos + a sin), adjacent pairs
        for (int j = 0; j < kRope / 2; ++j) {
            const float a = x[2 * j], b = x[2 * j + 1];
            x[2 * j] = a * cs[j] - b * sn[j];
            x[2 * j + 1] = b * cs[j] + a * sn[j];
        }
    }
};

inline float silu(float x) { return x / (1.f + std::exp(-x)); }

// ---------------------------------------------------------------- checkpoint map

// Every official DFly tensor of the sidecar: the name leaf after "model.dfly_layers." (a {n} takes
// each of 0..count-1) and the exact shape read from the real header.  cols == 1 means a 1-D tensor.
struct TensorSpec {
    const char* leaf;
    int rows, cols, count;
};

constexpr TensorSpec kSpecs[] = {
    {"{n}.input_layernorm.weight", kHidden, 1, kLayers},
    {"{n}.post_attention_layernorm.weight", kHidden, 1, kLayers},
    {"{n}.self_attn.q_a_proj.weight", kQLora, kHidden, kLayers},
    {"{n}.self_attn.q_a_layernorm.weight", kQLora, 1, kLayers},
    {"{n}.self_attn.q_b_proj.weight", kHeads * kQHead, kQLora, kLayers},
    {"{n}.self_attn.kv_a_proj_with_mqa.weight", kLatent, kHidden, kLayers},
    {"{n}.self_attn.kv_a_layernorm.weight", kVLora, 1, kLayers},
    {"{n}.self_attn.kv_b_proj.weight", kHeads * (kNope + kV), kVLora, kLayers},
    {"{n}.self_attn.o_proj.weight", kHidden, kHeadsV, kLayers},
    {"{n}.self_attn.linear_gate.weight", kHeadsV, kHidden, kLayers},
    {"{n}.self_attn.learnable_sink_param", kHeads, 1, kLayers},
    {"{n}.self_attn.post_proj_norm.weight", kHidden, 1, kLayers},
    {"{n}.mlp.gate_proj.weight", kFfn, kHidden, kLayers},
    {"{n}.mlp.up_proj.weight", kFfn, kHidden, kLayers},
    {"{n}.mlp.down_proj.weight", kHidden, kFfn, kLayers},
    {"final_norm.weight", kHidden, 1, 1},
    {"mtp_fusion.enorm.weight", kHidden, 1, 1},
    {"mtp_fusion.hnorm.weight", kHidden, 1, 1},
    {"mtp_fusion.eh_proj.weight", kHidden, 2 * kHidden, 1},
    {"mtp_fusion.gate", kHidden, 1, 1},
    {"hidden_correction.hidden_norm.weight", kHidden, 1, 1},
    {"hidden_correction.embed_norm.weight", kHidden, 1, 1},
    {"hidden_correction.gate_proj.weight", kCorrection, 2 * kHidden, 1},
    {"hidden_correction.up_proj.weight", kCorrection, 2 * kHidden, 1},
    {"hidden_correction.down_proj.weight", kHidden, kCorrection, 1},
};

// Skipped exactly as upstream: "if name.startswith('confidence_head.'): continue".
constexpr const char* kSkipped[] = {"confidence_head.proj.weight", "confidence_head.proj.bias"};
constexpr const char* kPrefix = "model.dfly_layers.";

std::string spec_name(const char* leaf, int i) {
    std::string l = leaf;
    if (const auto p = l.find("{n}"); p != std::string::npos) l.replace(p, 3, std::to_string(i));
    return std::string(kPrefix) + l;
}

}  // namespace

// -------------------------------------------------------------------- the drafter

// The absorbed query latent, shared by both weight kinds: q_lat[h] = W_k[h]^T q_nope[h] with
// W_k[h] = kv_b rows [h*448, +192).  Per (row, head) parallel; identical arithmetic everywhere.
template <MatKind K>
void absorb_q(const uint16_t* kv_b, const float* q, float* dst, int width, int nt) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int j = 0; j < width; ++j) {
        const float* qj = q + size_t(j) * kHeads * kQHead;
        float* out = dst + size_t(j) * kHeads * kVLora;
        for (int h = 0; h < kHeads; ++h) {
            const uint16_t* wk = kv_b + size_t(h) * (kNope + kV) * kVLora;
            const float* qn = qj + size_t(h) * kQHead;
            float* d = out + size_t(h) * kVLora;
            std::fill_n(d, kVLora, 0.f);
            for (int r = 0; r < kNope; ++r) {
                const float qr = qn[r];
                const uint16_t* wr = wk + size_t(r) * kVLora;
                for (int c = 0; c < kVLora; ++c) d[c] += w_f32<K>(wr[c]) * qr;
            }
        }
    }
}

// One layer's attention block, shared by both weight kinds: softmax over the target's
// selected rows plus each row's own causal slots 0..j (build_draft_topk's order: history first,
// own slots appended), the learnable sink in the denominator only, values from the absorbed v
// half.  AL holds the absorbed queries [width][kHeads*kVLora], Q the roped q_b output
// [width][kHeads*kQHead], V receives [width][kHeadsV].
template <MatKind K>
void attend_block(const uint16_t* kv_b, const float* sinks, const LayerKV& tkv, const float* own,
                  const float* AL, const float* Q, float* V, int width, int nt) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int jh = 0; jh < width * kHeads; ++jh) {
        const int j = jh / kHeads, h = jh % kHeads;
        const float* qh = AL + (size_t(j) * kHeads + size_t(h)) * kVLora;
        const float* qr = Q + size_t(j) * kHeads * kQHead + size_t(h) * kQHead + kNope;
        auto kv_at = [&](int t) -> const float* {
            return t < tkv.count ? tkv.rows + size_t(t) * kLatent
                                 : own + size_t(t - tkv.count) * kLatent;
        };
        const int n = tkv.count + j + 1;
        const float sink = sinks[h];
        std::vector<float> slocal((size_t(n)), 0.f);
        float hi = sink;
        for (int t = 0; t < n; ++t) {
            const float* kv = kv_at(t);
            slocal[size_t(t)] =
                (dot_f32(qh, kv, kVLora) + dot_f32(qr, kv + kVLora, kRope)) * 0.0625f;
            hi = std::max(hi, slocal[size_t(t)]);
        }
        float denom = std::exp(sink - hi);
        float u[kVLora];
        std::memset(u, 0, sizeof(u));
        for (int t = 0; t < n; ++t) {
            const float p = std::exp(slocal[size_t(t)] - hi);
            denom += p;
            const float* kv = kv_at(t);
            for (int c = 0; c < kVLora; ++c) u[c] += p * kv[c];
        }
        const float inv = 1.f / denom;
        for (int c = 0; c < kVLora; ++c) u[c] *= inv;
        // per-head values from the absorbed v half: W_v[h] = kv_b rows [h*448 + 192, +256)
        const uint16_t* wv = kv_b + (size_t(h) * (kNope + kV) + kNope) * kVLora;
        float* v = V + size_t(j) * kHeadsV + size_t(h) * kV;
        for (int r = 0; r < kV; ++r) {
            const uint16_t* wr = wv + size_t(r) * kVLora;
            float s = 0.f;
            for (int c = 0; c < kVLora; ++c) s += w_f32<K>(wr[c]) * u[c];
            v[r] = s;
        }
    }
}

struct Drafter::Impl : WeightSet {
    using Mat = WeightMat;      // a 16-bit matrix, row-major [rows][cols] (= [out][in])
    using Layer = WeightLayer;
    // Filled through accessors by both loaders (one table, two sources); the scratch is per-round.
    template <class MatFn, class VecFn>
    static void bind_weights(Impl& m, MatFn mat, VecFn vec);
    static void alloc_scratch(Impl& impl);
    // The weights (WeightSet) are the sidecar's mapping, or the checkpoint's reconstructed arena
    // (never both).
    std::unique_ptr<SafetensorsFile> file;
    std::unique_ptr<uint16_t[]> arena;
    Drafter::Source source = Drafter::Source::none;
    uint64_t tensor_bytes = 0;   // the DFly2 tensors as stored
    uint64_t arena_bytes = 0;
    int attention_bits = 0, mlp_bits = 0;  // checkpoint only: quantization_config's declared rates
    double reconstruct_seconds = 0;
    int nt = 1;
#ifdef STRATA_HY4_DFLY_HIP
    // The opt-in accelerator (Options::hip_device >= 0): persistent device arena for the 26
    // major BF16 matrices, one batched group per projection cluster of a round.  kv_b stays on
    // the host (its absorbed per-head use is not a [rows,cols] x [cols,batch] GEMM); the
    // hidden-correction tail reads the mmap (no host clone).
    std::unique_ptr<HipProjections> hip;
    struct HipMats {
        const void *q_a = nullptr, *q_b = nullptr, *kv_a = nullptr, *o_proj = nullptr,
                   *gate = nullptr, *mlp_gate = nullptr, *mlp_up = nullptr, *mlp_down = nullptr;
    };
    std::vector<HipMats> dm;
    const void* d_eh_proj = nullptr;
    mutable std::vector<float> hip_ffn;  // [2][kMaxBlock][kFfn]: gate|up staging, then the
                                         // combined activations overwrite the gate half in place
    /// The accelerator round: the same block math as Drafter::propose with every major
    /// projection routed through the device arena in batched groups.  No fallback.
    bool propose_hip(const DraftInputs& in, const TargetIO& io, int64_t mask_token,
                     int64_t* out_drafts, int width, std::string& err);
#endif

    // Per-round scratch.  propose() is const and every round re-drafts the block from the anchor,
    // so none of this carries information between rounds; the causal draft slots (draft_kv) are
    // this drafter's only "state", and they are rebuilt each round by design.
    mutable std::vector<float> a, b;        // [kMaxBlock][kHidden]: hidden A, residual B (both raw)
    mutable std::vector<float> x, xn;       // [kMaxBlock][kHidden]: the raw sum s = A + B, its norm
    mutable std::vector<float> qlat;         // [kMaxBlock][kQLora]
    mutable std::vector<float> qout;         // [kMaxBlock][kHeads * kQHead]
    mutable std::vector<float> alat;         // [kMaxBlock][kHeads * kVLora] absorbed queries
    mutable std::vector<float> vals, gates;  // [kMaxBlock][kHeadsV]
    mutable std::vector<float> out;          // [kMaxBlock][kHidden]
    mutable std::vector<float> ffn;          // [kMaxBlock][2 * kFfn] gate|up per row
    mutable std::vector<float> hc;           // [2 * kCorrection] gate|up
    mutable std::vector<float> stage;        // [3 * kHidden] fusion / correction staging
    mutable std::vector<float> draft_kv;     // [kLayers][kMaxBlock][kLatent]
};

Drafter::Drafter() = default;
Drafter::Drafter(const Options& options) : options_(options) {}
Drafter::~Drafter() { delete impl_; }

uint64_t Drafter::weight_bytes() const {
    if (!impl_) return 0;
    // The sidecar's file size, as before; the checkpoint's DFly2 payload.
    return impl_->file ? uint64_t(impl_->file->size()) : impl_->tensor_bytes;
}

uint64_t Drafter::reconstructed_bytes() const { return impl_ ? impl_->arena_bytes : 0; }

Drafter::Source Drafter::source() const { return loaded_ ? impl_->source : Drafter::Source::none; }

std::string Drafter::describe() const {
    if (!loaded_) return "not loaded";
    if (impl_->source == Drafter::Source::checkpoint_exl3) {
        // The bitrates are the checkpoint's own declaration (0 when it makes none).
        return "EXL3 checkpoint DFly2: 49 mul1 trellis linears (attention K" + std::to_string(impl_->attention_bits) +
               ", MLPs K" + std::to_string(impl_->mlp_bits) + "), " + std::to_string(impl_->tensor_bytes) +
               " bytes as stored, reconstructed to " + std::to_string(impl_->arena_bytes) + " bytes of fp16 in " +
               std::to_string(impl_->reconstruct_seconds) + " s";
    }
    return "BF16 sidecar, " + std::to_string(weight_bytes()) + " bytes";
}

bool Drafter::hip_active() const {
#ifdef STRATA_HY4_DFLY_HIP
    return impl_ && impl_->hip != nullptr;
#else
    return false;
#endif
}

uint64_t Drafter::hip_weight_bytes() const {
#ifdef STRATA_HY4_DFLY_HIP
    return impl_ && impl_->hip ? impl_->hip->weight_bytes() : 0;
#else
    return 0;
#endif
}

namespace {

// The option checks both loaders share.
bool check_options(const Drafter::Options& options, std::string& err) {
    if (options.block < kMinBlock || options.block > kMaxBlock) {
        err = "Hy4 DFly2: block size " + std::to_string(options.block) +
              " outside the official 2..17 (parse_dfly_config)";
        return false;
    }
    if (options.mask_token < 0 || options.mask_token >= kVocab) {
        err = "Hy4 DFly2: mask token outside the vocabulary (dfly_mask_token_id)";
        return false;
    }
#ifndef STRATA_HY4_DFLY_HIP
    if (options.hip_device >= 0) {
        // Refuse loudly rather than quietly drafting on the CPU: the opt-in asked for HIP.
        err = "Hy4 DFly2: Options::hip_device >= 0 needs a build with -DSTRATA_HY4_DFLY_HIP";
        return false;
    }
#endif
    return true;
}

#if defined(HY4DFLY_VEC)
// One output row of a matrix against one activation row: 8 FMA lanes over 16 weights a step,
// the lanes summed in order.  The only place a matrix product's summation order is defined.
template <MatKind K>
inline float row_dot(const uint16_t* wr, int cols, const float* x) {
    __m256 s = _mm256_setzero_ps();
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        const __m256 w0 = widen8<K>(wr + c);
        const __m256 w1 = widen8<K>(wr + c + 8);
        s = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + c), s);
        s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + c + 8), s);
    }
    alignas(32) float t[8];
    _mm256_store_ps(t, s);
    float acc = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
    for (; c < cols; ++c) acc += w_f32<K>(wr[c]) * x[c];
    return acc;
}
#else
template <MatKind K>
inline float row_dot(const uint16_t* wr, int cols, const float* x) {
    float acc = 0.f;
    for (int c = 0; c < cols; ++c) acc += w_f32<K>(wr[c]) * x[c];
    return acc;
}
#endif

// `nr` activation rows at stride xs through the matrix, outputs at stride ys: for each output
// row r, y[t][r] = sum_c w[r][c] * x[t][c].  Row-parallel over r, with the accumulation order of
// row_dot for every (r, t) - so one weight read serves every row and no result depends on the
// thread count or on how many rows ride along.
template <MatKind K>
void gemv_batch_impl(const WeightMat& m, const float* x, size_t xs, float* y, size_t ys, int nr, int nt) {
    (void)nt;  // only the OpenMP pragma consumes it
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int r = 0; r < m.rows; ++r) {
        const uint16_t* wr = m.w + size_t(r) * m.cols;
        for (int t = 0; t < nr; ++t) y[size_t(t) * ys + size_t(r)] = row_dot<K>(wr, m.cols, x + size_t(t) * xs);
    }
}

// The batched product through whichever kind of words the matrix holds.
void gemv_batch(const WeightMat& m, const float* x, size_t xs, float* y, size_t ys, int nr, int nt) {
    if (m.kind == MatKind::BF16) gemv_batch_impl<MatKind::BF16>(m, x, xs, y, ys, nr, nt);
    else gemv_batch_impl<MatKind::F16>(m, x, xs, y, ys, nr, nt);
}

// One activation row: y[r] = sum_c w[r][c] * x[c] (a batch of one).
void gemv_rows(const WeightMat& m, const float* x, float* y, int nt) {
    gemv_batch(m, x, 0, y, 0, 1, nt);
}

// The absorbed per-head products of one layer's kv_b (absorb_q above).
void absorb(const WeightMat& kv_b, const float* q, float* dst, int width, int nt) {
    if (kv_b.kind == MatKind::BF16) absorb_q<MatKind::BF16>(kv_b.w, q, dst, width, nt);
    else absorb_q<MatKind::F16>(kv_b.w, q, dst, width, nt);
}

// One layer's attention block over the selected rows (attend_block above).
void attend(const WeightMat& kv_b, const float* sinks, const LayerKV& tkv, const float* own,
            const float* al, const float* q, float* v, int width, int nt) {
    if (kv_b.kind == MatKind::BF16)
        attend_block<MatKind::BF16>(kv_b.w, sinks, tkv, own, al, q, v, width, nt);
    else
        attend_block<MatKind::F16>(kv_b.w, sinks, tkv, own, al, q, v, width, nt);
}

}  // namespace

void Drafter::Impl::alloc_scratch(Impl& impl) {
    const size_t rows = size_t(kMaxBlock);
    impl.a.assign(rows * kHidden, 0.f);
    impl.b.assign(rows * kHidden, 0.f);
    impl.x.assign(rows * kHidden, 0.f);
    impl.xn.assign(rows * kHidden, 0.f);
    impl.qlat.assign(rows * kQLora, 0.f);
    impl.qout.assign(rows * kHeads * kQHead, 0.f);
    impl.alat.assign(rows * kHeads * kVLora, 0.f);
    impl.vals.assign(rows * kHeadsV, 0.f);
    impl.gates.assign(rows * kHeadsV, 0.f);
    impl.out.assign(rows * kHidden, 0.f);
    impl.ffn.assign(rows * 2 * kFfn, 0.f);
    impl.hc.assign(2 * kCorrection, 0.f);
    impl.stage.assign(3 * kHidden, 0.f);
    impl.draft_kv.assign(size_t(kLayers) * kMaxBlock * kLatent, 0.f);
}

// Binds the drafter's weights through two accessors over the official table: mat() for a
// [rows][cols] matrix and vec() for an n-vector, each by the sidecar's leaf name and its layer
// index.  One table serves both sources, so neither can map a weight the other does not.
// (A member of Impl: it names the private Impl, like alloc_scratch.)
template <class MatFn, class VecFn>
void Drafter::Impl::bind_weights(Impl& m, MatFn mat, VecFn vec) {
    m.layers.resize(kLayers);
    for (int i = 0; i < kLayers; ++i) {
        Impl::Layer& l = m.layers[size_t(i)];
        const auto L = [&](const char* leaf, int r, int c) { return mat(leaf, i, r, c); };
        l.q_a = L("{n}.self_attn.q_a_proj.weight", kQLora, kHidden);
        l.q_b = L("{n}.self_attn.q_b_proj.weight", kHeads * kQHead, kQLora);
        l.kv_a = L("{n}.self_attn.kv_a_proj_with_mqa.weight", kLatent, kHidden);
        l.kv_b = L("{n}.self_attn.kv_b_proj.weight", kHeads * (kNope + kV), kVLora);
        l.o_proj = L("{n}.self_attn.o_proj.weight", kHidden, kHeadsV);
        l.gate = L("{n}.self_attn.linear_gate.weight", kHeadsV, kHidden);
        l.mlp_gate = L("{n}.mlp.gate_proj.weight", kFfn, kHidden);
        l.mlp_up = L("{n}.mlp.up_proj.weight", kFfn, kHidden);
        l.mlp_down = L("{n}.mlp.down_proj.weight", kHidden, kFfn);
        l.input_ln = vec("{n}.input_layernorm.weight", i, kHidden);
        l.post_ln = vec("{n}.post_attention_layernorm.weight", i, kHidden);
        l.q_ln = vec("{n}.self_attn.q_a_layernorm.weight", i, kQLora);
        l.kv_ln = vec("{n}.self_attn.kv_a_layernorm.weight", i, kVLora);
        l.post_proj_norm = vec("{n}.self_attn.post_proj_norm.weight", i, kHidden);
        l.sinks = vec("{n}.self_attn.learnable_sink_param", i, kHeads);
    }
    const auto G = [&](const char* leaf, int r, int c) { return mat(leaf, 0, r, c); };
    m.eh_proj = G("mtp_fusion.eh_proj.weight", kHidden, 2 * kHidden);
    m.hc_gate = G("hidden_correction.gate_proj.weight", kCorrection, 2 * kHidden);
    m.hc_up = G("hidden_correction.up_proj.weight", kCorrection, 2 * kHidden);
    m.hc_down = G("hidden_correction.down_proj.weight", kHidden, kCorrection);
    m.final_norm = vec("final_norm.weight", 0, kHidden);
    m.enorm = vec("mtp_fusion.enorm.weight", 0, kHidden);
    m.hnorm = vec("mtp_fusion.hnorm.weight", 0, kHidden);
    m.mtp_gate = vec("mtp_fusion.gate", 0, kHidden);
    m.hc_hidden_norm = vec("hidden_correction.hidden_norm.weight", 0, kHidden);
    m.hc_embed_norm = vec("hidden_correction.embed_norm.weight", 0, kHidden);
}

bool Drafter::load(const std::string& path, std::string& err) {
    if (!check_options(options_, err)) return false;
    try {
        auto file = std::make_unique<SafetensorsFile>(path);
        // Unknown tensors are refused (upstream raises on an unexpected DFly weight); every known
        // tensor must be BF16 with the official shape.
        std::map<std::string, std::pair<int, int>> expected;
        for (const auto& s : kSpecs)
            for (int i = 0; i < s.count; ++i)
                expected[spec_name(s.leaf, i)] = {s.rows, s.cols};
        for (const char* skip : kSkipped) expected[kPrefix + std::string(skip)] = {0, 0};
        for (const auto& item : file->tensors()) {
            const std::string& name = item.first;
            const StTensor& t = item.second;
            const auto it = expected.find(name);
            if (it == expected.end()) {
                err = "Hy4 DFly2: unexpected tensor in " + path + ": " + name;
                return false;
            }
            if (t.dtype != "BF16") {
                err = "Hy4 DFly2: " + name + " is " + t.dtype + ", the official sidecar is BF16";
                return false;
            }
            const auto [er, ec] = it->second;
            if (er != 0) {  // the skipped confidence_head tensors carry no shape contract
                const std::vector<int64_t> want =
                    ec == 1 ? std::vector<int64_t>{er} : std::vector<int64_t>{er, ec};
                if (t.shape != want) {
                    err = "Hy4 DFly2: " + name + " has a wrong shape for the official sidecar";
                    return false;
                }
            }
        }
        auto impl = std::unique_ptr<Impl>(new Impl());
        impl->file = std::move(file);
        auto mat = [&](const char* leaf, int i, int rows, int cols) -> Impl::Mat {
            const std::string name = spec_name(leaf, i);
            const StTensor* t = impl->file->find(name);
            if (!t) throw std::runtime_error("Hy4 DFly2: missing tensor " + name);
            if (t->nbytes() != size_t(rows) * size_t(cols) * 2)
                throw std::runtime_error("Hy4 DFly2: " + name + " has an unexpected payload size");
            return {reinterpret_cast<const uint16_t*>(impl->file->data(*t)), rows, cols, MatKind::BF16};
        };
        auto vec = [&](const char* leaf, int i, int n) -> std::vector<float> {
            const std::string name = spec_name(leaf, i);
            const StTensor* t = impl->file->find(name);
            if (!t) throw std::runtime_error("Hy4 DFly2: missing tensor " + name);
            std::vector<float> v(size_t(n), 0.f);
            widen(impl->file->data(*t), v.data(), size_t(n));
            return v;
        };
        Impl::bind_weights(*impl, mat, vec);
        impl->source = Drafter::Source::sidecar_bf16;
#if defined(_OPENMP)
        impl->nt = options_.threads > 0 ? options_.threads : omp_get_max_threads();
#endif
        Impl::alloc_scratch(*impl);
#ifdef STRATA_HY4_DFLY_HIP
        if (options_.hip_device >= 0) {
            auto hip = std::make_unique<HipProjections>();
            std::vector<HipProjections::Upload> up = {
                {"mtp_fusion.eh_proj", impl->eh_proj.w, size_t(kHidden), size_t(2 * kHidden)}};
            impl->dm.resize(kLayers);
            for (int i = 0; i < kLayers; ++i) {
                const Impl::Layer& l = impl->layers[i];
                const auto add = [&up](const char* name, const Impl::Mat& m) {
                    up.push_back({name, m.w, size_t(m.rows), size_t(m.cols)});
                };
                add("q_a_proj", l.q_a);
                add("q_b_proj", l.q_b);
                add("kv_a_proj_with_mqa", l.kv_a);
                add("o_proj", l.o_proj);
                add("linear_gate", l.gate);
                add("mlp.gate_proj", l.mlp_gate);
                add("mlp.up_proj", l.mlp_up);
                add("mlp.down_proj", l.mlp_down);
            }
            if (!hip->setup(options_.hip_device, up.data(), int(up.size()),
                            uint64_t(options_.hip_vram_reserve_mib) << 20, err))
                return false;
            int at = 0;
            impl->d_eh_proj = hip->handle(at++);
            for (int i = 0; i < kLayers; ++i) {
                Impl::HipMats& h = impl->dm[i];
                h.q_a = hip->handle(at++);
                h.q_b = hip->handle(at++);
                h.kv_a = hip->handle(at++);
                h.o_proj = hip->handle(at++);
                h.gate = hip->handle(at++);
                h.mlp_gate = hip->handle(at++);
                h.mlp_up = hip->handle(at++);
                h.mlp_down = hip->handle(at++);
            }
            impl->hip = std::move(hip);
            impl->hip_ffn.assign(2 * size_t(kMaxBlock) * kFfn, 0.f);
        }
#endif
        delete impl_;
        impl_ = impl.release();
        block_ = options_.block;
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Drafter::load_exl3(const std::string& dir, std::string& err) {
    if (!check_options(options_, err)) return false;
#ifndef STRATA_HY4_EXL3
    (void)dir;
    err = "Hy4 DFly2: the EXL3 checkpoint loader needs a build with STRATA_HY4_EXL3";
    return false;
#else
    if (options_.hip_device >= 0) {
        // The HIP projections (hy4_dfly_hip.*) upload the sidecar's BF16 rows; the checkpoint
        // reconstructs to fp16 and has no device path.  Refused, never silently on the CPU.
        err = "Hy4 DFly2: the EXL3 checkpoint has no HIP path (its reconstruction is fp16, the "
              "accelerator uploads BF16 rows); use the CPU reference";
        return false;
    }
    try {
        exl3::Options options;
        options.mask_token = options_.mask_token;
        options.max_reconstructed_bytes = options_.max_reconstructed_bytes;
        int threads = options_.threads;
#if defined(_OPENMP)
        if (threads <= 0) threads = omp_get_max_threads();
#endif
        if (threads < 1) threads = 1;
        options.threads = threads;
        exl3::Weights w;
        if (!exl3::read(dir, options, w, err)) return false;
        auto impl = std::unique_ptr<Impl>(new Impl());
        std::map<std::string, const exl3::Linear*> linears;
        for (const exl3::Linear& L : w.linears) linears[L.name] = &L;
        // The sidecar's leaf without ".weight" is the exllamav3 base name of the quantized linear.
        const auto base_name = [](const char* leaf, int i) {
            return exl3::spec_name(std::string(leaf, 0, std::strlen(leaf) - std::strlen(".weight")).c_str(), i);
        };
        auto mat = [&](const char* leaf, int i, int rows, int cols) -> Impl::Mat {
            const std::string name = base_name(leaf, i);
            const auto it = linears.find(name);
            if (it == linears.end() || !it->second->w16)
                throw std::runtime_error("Hy4 DFly2 EXL3: missing linear " + name);
            const exl3::Linear& L = *it->second;
            if (L.out != rows || L.in != cols)
                throw std::runtime_error("Hy4 DFly2 EXL3: " + name + " is " + std::to_string(L.out) + " x " +
                                         std::to_string(L.in) + ", the drafter binds a " + std::to_string(rows) +
                                         " x " + std::to_string(cols) + " weight");
            return {L.w16, rows, cols, MatKind::F16};
        };
        auto vec = [&](const char* leaf, int i, int n) -> std::vector<float> {
            const std::string name = leaf;
            const exl3::LayerVectors& v = w.layer[size_t(i)];
            const auto pick = [&](const std::vector<float>& values) -> std::vector<float> {
                if (int(values.size()) != n)
                    throw std::runtime_error("Hy4 DFly2 EXL3: " + base_name(leaf, i) + " has the wrong length");
                return values;
            };
            if (name == "{n}.input_layernorm.weight") return pick(v.input_ln);
            if (name == "{n}.post_attention_layernorm.weight") return pick(v.post_ln);
            if (name == "{n}.self_attn.q_a_layernorm.weight") return pick(v.q_ln);
            if (name == "{n}.self_attn.kv_a_layernorm.weight") return pick(v.kv_ln);
            if (name == "{n}.self_attn.post_proj_norm.weight") return pick(v.post_proj_norm);
            if (name == "{n}.self_attn.learnable_sink_param") return pick(v.sinks);
            if (name == "final_norm.weight") return pick(w.final_norm);
            if (name == "mtp_fusion.enorm.weight") return pick(w.enorm);
            if (name == "mtp_fusion.hnorm.weight") return pick(w.hnorm);
            if (name == "mtp_fusion.gate") return pick(w.mtp_gate);
            if (name == "hidden_correction.hidden_norm.weight") return pick(w.hc_hidden_norm);
            if (name == "hidden_correction.embed_norm.weight") return pick(w.hc_embed_norm);
            throw std::runtime_error("Hy4 DFly2 EXL3: no vector for " + std::string(leaf));
        };
        Impl::bind_weights(*impl, mat, vec);
        impl->source = Drafter::Source::checkpoint_exl3;
        impl->arena = std::move(w.arena);
        impl->tensor_bytes = w.tensor_bytes;
        impl->arena_bytes = w.arena_bytes;
        impl->attention_bits = w.head_bits;
        impl->mlp_bits = w.mtp_bits;
        impl->reconstruct_seconds = w.seconds;
        impl->nt = threads;
        Impl::alloc_scratch(*impl);
        options_.mask_token = w.mask_token;  // the checkpoint's dfly_mask_token_id
        delete impl_;
        impl_ = impl.release();
        block_ = options_.block;
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
#endif
}

bool Drafter::load_auto(const std::string& path, std::string& err) {
    const auto type = hy4_platform::path_type(path.c_str());
    if (type == hy4_platform::PathType::Missing) {
        err = "Hy4 DFly2: cannot open " + path + ": " + std::strerror(errno);
        return false;
    }
    if (type == hy4_platform::PathType::Directory) return load_exl3(path, err);
    return load(path, err);
}

bool Drafter::propose(const DraftInputs& in, const TargetIO& io, int64_t* out_drafts,
                      std::string& err) const {
    return propose_width(in, io, block_, out_drafts, err);
}

bool Drafter::propose_width(const DraftInputs& in, const TargetIO& io, int width, int64_t* out_drafts,
                            std::string& err) const {
    if (!loaded_) {
        err = "Hy4 DFly2: propose() before a successful load()";
        return false;
    }
    if (width < kMinBlock || width > block_) {
        err = "Hy4 DFly2: width " + std::to_string(width) + " outside 2.." + std::to_string(block_);
        return false;
    }
    if (!io.embed || !io.greedy || !in.target_hidden) {
        err = "Hy4 DFly2: propose() needs the embed and greedy callbacks and a target hidden";
        return false;
    }
    for (int i = 0; i < kLayers; ++i)
        if (in.kv[i].count < 0 || in.kv[i].count > kTargetTopk ||
            (in.kv[i].count > 0 && !in.kv[i].rows)) {
            err = "Hy4 DFly2: layer " + std::to_string(i) + " target KV selection out of range";
            return false;
        }
#ifdef STRATA_HY4_DFLY_HIP
    if (impl_->hip)  // the explicit opt-in: propose() always accelerates once set up
        return impl_->propose_hip(in, io, options_.mask_token, out_drafts, width, err);
#endif
    Impl& m = *impl_;
    const int nt = m.nt;
    float* A = m.a.data();        // [width][kHidden] the residual stream's A side
    float* B = m.b.data();        // [width][kHidden] the residual stream's B side
    float* S1 = m.x.data();       // [width][kHidden] the raw sum s = A + B
    float* XN = m.xn.data();      // [width][kHidden] input_layernorm(s): attention and gate only
    float* QL = m.qlat.data();    // [width][kQLora]
    float* Q = m.qout.data();     // [width][kHeads * kQHead]
    float* AL = m.alat.data();    // [width][kHeads * kVLora]
    float* V = m.vals.data();     // [width][kHeadsV]
    float* GA = m.gates.data();   // [width][kHeadsV]
    float* O = m.out.data();      // [width][kHidden]
    float* F = m.ffn.data();      // [width][2 * kFfn]
    float* S = m.stage.data();    // [3 * kHidden]
    std::fill_n(B, size_t(width) * kHidden, 0.f);

    // ---- the block: target embeddings, then the slot0-only fusion with the last accepted hidden.
    io.embed(io.ctx, in.anchor_token, A);
    if (width > 1) {
        io.embed(io.ctx, options_.mask_token, S + 2 * kHidden);
        for (int j = 1; j < width; ++j) std::copy_n(S + 2 * kHidden, kHidden, A + size_t(j) * kHidden);
    }
    {
        float* cat = S;  // [enorm(anchor) | hnorm(target_hidden)], fused into S + 2 * kHidden
        std::copy_n(in.target_hidden, kHidden, cat + kHidden);
        rmsnorm(cat + kHidden, kHidden, m.hnorm.data());
        std::copy_n(A, kHidden, cat);
        rmsnorm(cat, kHidden, m.enorm.data());
        gemv_rows(m.eh_proj, cat, S + 2 * kHidden, nt);
        const float* fused = S + 2 * kHidden;
        for (int i = 0; i < kHidden; ++i) A[i] += m.mtp_gate[i] * fused[i];
    }
    HY4DFLY_TRACE("embed", 0, 0, A, size_t(width) * kHidden);

    // ---- five gated-MLA + dense-MLP layers.
    for (int il = 0; il < kLayers; ++il) {
        const Impl::Layer& l = m.layers[il];
        // Phase A: the raw sum s = A + B per row and its norm - attention's input, and the output
        // gate's later.  The residual keeps s, never norm(s).
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int j = 0; j < width; ++j) {
            float* s = S1 + size_t(j) * kHidden;
            float* xn = XN + size_t(j) * kHidden;
            const float* a = A + size_t(j) * kHidden;
            const float* b = B + size_t(j) * kHidden;
            for (int i = 0; i < kHidden; ++i) s[i] = a[i] + b[i];
            std::copy_n(s, kHidden, xn);
            rmsnorm(xn, kHidden, l.input_ln.data());
        }
        HY4DFLY_TRACE("xn", il, 0, XN, size_t(width) * kHidden);
        // The block's own latent KV into the local causal slots, and the query latent: one pass
        // over each weight for the whole block.
        float* dkv = m.draft_kv.data() + size_t(il) * kMaxBlock * kLatent;
        gemv_batch(l.kv_a, XN, kHidden, dkv, kLatent, width, nt);
        gemv_batch(l.q_a, XN, kHidden, QL, kQLora, width, nt);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int j = 0; j < width; ++j) {
            float* kv = dkv + size_t(j) * kLatent;
            rmsnorm(kv, kVLora, l.kv_ln.data());
            RopePair(int64_t(in.pos0 + j)).apply(kv + kVLora);
            rmsnorm(QL + size_t(j) * kQLora, kQLora, l.q_ln.data());
        }
        gemv_batch(l.q_b, QL, kQLora, Q, kHeads * kQHead, width, nt);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int j = 0; j < width; ++j) {
            const RopePair rope(int64_t(in.pos0 + j));
            float* q = Q + size_t(j) * kHeads * kQHead;
            for (int h = 0; h < kHeads; ++h) rope.apply(q + size_t(h) * kQHead + kNope);
        }
        HY4DFLY_TRACE("dkv", il, 0, dkv, size_t(width) * kLatent);
        HY4DFLY_TRACE("q", il, 0, Q, size_t(width) * kHeads * kQHead);
        HY4DFLY_TRACE("ql", il, 0, QL, size_t(width) * kQLora);
        absorb(l.kv_b, Q, AL, width, nt);
        // Phase B per (row, head): softmax over the target's selected rows plus this row's own
        // causal slots 0..j (build_draft_topk: history first, own slots appended), with the
        // learnable sink in the denominator only, in natural-log units.
        const LayerKV& tkv = in.kv[il];
        attend(l.kv_b, l.sinks.data(), tkv, dkv, AL, Q, V, width, nt);
        HY4DFLY_TRACE("al", il, 0, AL, size_t(width) * kHeads * kVLora);
        // Phase C: the sigmoid output gate, o_proj, post_proj_norm, then B = s + attn (the RAW
        // sum skips around attention - upstream's `hidden = x + residual` with `residual = hidden`
        // set before the layernorm) and A = dense SwiGLU MLP(post_attention_layernorm(B)).
        gemv_batch(l.gate, XN, kHidden, GA, kHeadsV, width, nt);
        for (int j = 0; j < width; ++j) HY4DFLY_TRACE("gate", il, j, GA + size_t(j) * kHeadsV, kHeadsV);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int j = 0; j < width; ++j) {
            const float* g = GA + size_t(j) * kHeadsV;
            float* v = V + size_t(j) * kHeadsV;
            for (int i = 0; i < kHeadsV; ++i) v[i] *= 1.f / (1.f + std::exp(-g[i]));
        }
        gemv_batch(l.o_proj, V, kHeadsV, O, kHidden, width, nt);
        for (int j = 0; j < width; ++j) HY4DFLY_TRACE("o", il, j, O + size_t(j) * kHidden, kHidden);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int j = 0; j < width; ++j) {
            // xn, the gate's input, stays in scope here on purpose: the residual-skip mutation
            // check of tools/test_hy4_dfly.py rewrites s[i] to xn[i] on the line below.
            const float* xn = XN + size_t(j) * kHidden;
            (void)xn;
            float* o = O + size_t(j) * kHidden;
            rmsnorm(o, kHidden, l.post_proj_norm.data());
            float* b = B + size_t(j) * kHidden;
            const float* s = S1 + size_t(j) * kHidden;
            // hy4-dfly residual skip: the raw pre-norm sum, never the normed input
            for (int i = 0; i < kHidden; ++i) b[i] = s[i] + o[i];
            std::copy_n(b, kHidden, o);  // o becomes the MLP staging row
            rmsnorm(o, kHidden, l.post_ln.data());
        }
        gemv_batch(l.mlp_gate, O, kHidden, F, 2 * kFfn, width, nt);
        gemv_batch(l.mlp_up, O, kHidden, F + kFfn, 2 * kFfn, width, nt);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int j = 0; j < width; ++j) {
            float* f = F + size_t(j) * 2 * kFfn;
            for (int i = 0; i < kFfn; ++i) f[i] = silu(f[i]) * f[kFfn + i];
        }
        gemv_batch(l.mlp_down, F, 2 * kFfn, A, kHidden, width, nt);
        HY4DFLY_TRACE("v", il, 0, V, size_t(width) * kHeadsV);
        HY4DFLY_TRACE("mlpin", il, 0, O, size_t(width) * kHidden);
        HY4DFLY_TRACE("ffn", il, 0, F, size_t(width) * kFfn);
        HY4DFLY_TRACE("A", il, 0, A, size_t(width) * kHidden);
        HY4DFLY_TRACE("B", il, 0, B, size_t(width) * kHidden);
        HY4DFLY_TRACE("S1", il, 0, S1, size_t(width) * kHidden);
    }

    // ---- final norm, then the left-to-right greedy walk with the previous-token correction.
    for (int j = 0; j < width; ++j) {
        float* a = A + size_t(j) * kHidden;
        const float* b = B + size_t(j) * kHidden;
        for (int i = 0; i < kHidden; ++i) a[i] += b[i];
        rmsnorm(a, kHidden, m.final_norm.data());
    }
    HY4DFLY_TRACE("hidden", 0, 0, A, size_t(width) * kHidden);
    for (int step = 0; step < width - 1; ++step) {
        float* h = A + size_t(step + 1) * kHidden;  // final-normed hidden of row step+1
        io.embed(io.ctx, step == 0 ? in.anchor_token : out_drafts[step - 1], S + kHidden);
        rmsnorm(S + kHidden, kHidden, m.hc_embed_norm.data());
        std::copy_n(h, kHidden, S);
        rmsnorm(S, kHidden, m.hc_hidden_norm.data());
        gemv_rows(m.hc_gate, S, m.hc.data(), nt);
        gemv_rows(m.hc_up, S, m.hc.data() + kCorrection, nt);
        float* act = m.hc.data();
        const float* up = m.hc.data() + kCorrection;
        for (int i = 0; i < kCorrection; ++i) act[i] = silu(act[i]) * up[i];
        gemv_rows(m.hc_down, act, S + 2 * kHidden, nt);
        for (int i = 0; i < kHidden; ++i) h[i] += S[2 * kHidden + i];
        HY4DFLY_TRACE("corr", step, 0, h, kHidden);
        out_drafts[step] = io.greedy(io.ctx, h);
    }
    return true;
}

bool numeric_selftest(std::string* report) {
    std::string out;
    bool ok = true;
    const auto note = [&](const std::string& what, size_t bad) {
        out += what + (bad == 0 ? ": ok" : ": FAILED") + " (" + std::to_string(bad) + " mismatches)\n";
        ok &= bad == 0;
    };
    const auto bits = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return u;
    };
    const auto from_bits = [](uint32_t u) {
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    uint64_t seed = 0x243F6A8885A308D3ull;
    const auto next = [&] {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return uint16_t(seed >> 33);
    };

    // Every 16-bit pattern, through the scalar widening and through the vector lanes, against the
    // repo's own converters.
    size_t bad_scalar[2] = {0, 0}, bad_lanes[2] = {0, 0};
    for (uint32_t v = 0; v < (1u << 16); ++v) {
        const uint16_t h = uint16_t(v);
        bad_scalar[0] += bits(bf16_f32(h)) != bits(kernels::f32_from_bf16(h));
        bad_scalar[1] += bits(f16_f32(h)) != bits(kernels::f32_from_f16(h));
#if defined(HY4DFLY_VEC)
        const uint16_t eight[8] = {h, h, h, h, h, h, h, h};
        alignas(32) float lane[8];
        _mm256_store_ps(lane, widen8<MatKind::BF16>(eight));
        for (int i = 0; i < 8; ++i) bad_lanes[0] += bits(lane[i]) != bits(kernels::f32_from_bf16(h));
        _mm256_store_ps(lane, widen8<MatKind::F16>(eight));
        for (int i = 0; i < 8; ++i) bad_lanes[1] += bits(lane[i]) != bits(kernels::f32_from_f16(h));
#endif
    }
    note("BF16 scalar widening over all 65536 patterns against kernels::f32_from_bf16", bad_scalar[0]);
    note("fp16 scalar widening over all 65536 patterns against kernels::f32_from_f16", bad_scalar[1]);
    note("BF16 vector lanes over all 65536 patterns", bad_lanes[0]);
    note("fp16 vector lanes over all 65536 patterns", bad_lanes[1]);

    // The batched product against one row at a time, both kinds.  2057 columns is not a multiple
    // of 16, so row_dot's scalar tail is exercised next to its FMA steps.
    for (int kind = 0; kind < 2; ++kind) {
        const int rows = 1000, cols = 2057, nr = 5;
        std::vector<uint16_t> w(size_t(rows) * cols);
        for (auto& value : w) value = kind == 0 ? next() : uint16_t(next() & 0x7BFF);  // fp16: finite
        std::vector<float> x(size_t(nr) * cols);
        for (auto& value : x) value = float(int(next() % 513) - 256) / 16.f;
        const WeightMat m{w.data(), rows, cols, kind == 0 ? MatKind::BF16 : MatKind::F16};
        std::vector<float> batched(size_t(nr) * rows, -1.f), single(size_t(nr) * rows, -2.f);
        gemv_batch(m, x.data(), cols, batched.data(), rows, nr, 7);
        for (int t = 0; t < nr; ++t) gemv_rows(m, x.data() + size_t(t) * cols, single.data() + size_t(t) * rows, 3);
        size_t bad = 0;
        for (size_t i = 0; i < batched.size(); ++i) bad += bits(batched[i]) != bits(single[i]);
        note(std::string(kind == 0 ? "BF16" : "fp16") +
                 " batched product (5 rows, 7 threads) against one row at a time (3 threads)", bad);
    }
#ifdef STRATA_HY4_EXL3
    // The reconstruction's float -> fp16 rounding (exl3::f2h) against the repo's converter, on the
    // hardest inputs: every finite fp16 value, the midpoint to its neighbour (an exact tie), and
    // the floats on either side of that midpoint; then special values and a spread of magnitudes.
    size_t bad = 0, tested = 0;
    const auto check = [&](float f) {
        ++tested;
        bad += exl3::f2h(f) != kernels::f16_from_f32(f);
    };
    for (uint32_t v = 0; v < (1u << 16) - 1; ++v) {
        const uint16_t h = uint16_t(v);
        if ((h & 0x7C00u) == 0x7C00u) continue;  // inf / nan: below
        const float a = kernels::f32_from_f16(h), b = kernels::f32_from_f16(uint16_t(h + 1));
        const float mid = (a + b) / 2;  // exact in f32
        check(a);
        check(mid);
        check(std::nextafter(mid, a));
        check(std::nextafter(mid, b));
        check(-a);
        check(-mid);
    }
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    for (float f : {0.f, -0.f, 5.9604644775390625e-8f, 2.9802322387695312e-8f, 1.4901161193847656e-8f, 65504.f,
                    65519.9f, 65520.f, 65520.01f, 65536.f, -65520.f, 1e-5f, 1e30f, inf, -inf, nan, -nan})
        check(f);
    for (int i = 0; i < 200000; ++i) {
        const float magnitude = from_bits(uint32_t(seed >> 32) & 0x7F7FFFFFu);
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        check((seed >> 63) ? -magnitude : magnitude);
    }
    note("float->fp16 rounding against kernels::f16_from_f32 over " + std::to_string(tested) + " values", bad);
#else
    (void)from_bits;
#endif
    if (report) *report = out;
    return ok;
}

}  // namespace strata::hy4dfly
