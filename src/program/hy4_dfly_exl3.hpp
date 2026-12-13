// src/program/hy4_dfly_exl3.hpp - the DFly2 tensors bundled in the Hy4 Flash EXL3 checkpoint
// directory (hy4_dfly.hpp's Drafter::load_exl3).  Compiled only with STRATA_HY4_EXL3, and only from
// hy4_dfly.cpp: a header because the runner's CMake target lists no other DFly source.
//
// WHAT THE PACK HOLDS.  The exllamav3 1.6.7 Hy4-flash patch that made this checkpoint
// (<checkpoint>/convert/exllamav3-1.6.7-hy4-flash.patch, HyV4FlashDFlyModel) treats the DFly2
// layers as a "side" model over the SAME tensors as the BF16 sidecar shard
// (model-00148-of-00148.safetensors, 87 BF16 tensors), with every linear quantized:
//
//   model.dfly_layers.<name>.trellis  I16 [in/16, out/16, 16*K]   the native EXL3 tile order
//   model.dfly_layers.<name>.suh      F16 [in]                   input scales
//   model.dfly_layers.<name>.svh      F16 [out]                  output scales
//   model.dfly_layers.<name>.mul1     I32 []                     the codebook marker, 0x83DCD12D
//
// and the norm, sink and gate vectors kept as stored (BF16).  K is 5 for the six attention
// projections of each layer (exllamav3's high-quality attention bits, quantization_config
// .head_bits) and 3 for the MLPs, the fusion and the hidden correction (quantization_config
// .mtp_bits).  One linear is padded to whole 128-wide tiles: kv_a_proj_with_mqa stores 640 outputs
// for 576 logical ones, and only the first 576 are ever read.  The table kLinears below is the
// official layout; it is read from the real index and shard header and equals the pack's own
// audit (quality/audit.json) and the BF16 header it came from.
//
// WHAT IS BUILT.  W = diag(suh) . H128 . What . H128 . diag(svh): the original-basis weight of each
// linear, as fp16 [out][in] - the row-major shape the sidecar has, so Drafter::propose runs the
// same kernels over it.  The 49 linears go into ONE host arena of 2 bytes per stored weight
// (1,693,188,096 bytes for the official geometry: the sidecar's own size), reconstructed in
// bounded 128 x 128 panels per thread; the trellis mapping is released afterwards.
//
// EXACTNESS.  Every fp16 value is bit for bit kernels::cpu::exl3_reconstruct_weight's value
// (src/kernels/cpu/exl3.cpp, the twin of the numpy specification tools/exl3/reconstruct.py): the
// tiles are decoded by the reference's own exl3_decode_tile, and the two Hadamards keep the
// reference's operation order - for each output element a sequential sum over j of
// fl(h[i][j] * m[j]), multiply then add, never contracted into an FMA - vectorized only ACROSS
// output elements, where nothing is summed.  Sample column blocks are re-derived with the scalar
// reference at every load and compared bitwise; a toolchain that rounds differently is refused
// instead of serving another model's weights.  No product semantics of the pack are interpreted
// beyond that: the drafter's arithmetic stays hy4_dfly.cpp's.
#pragma once

#if defined(STRATA_HY4_EXL3)

#include "hy4_dfly.hpp"

#include "strata/artifact/exl3_model.hpp"  // exl3_detail::parse_weight_map (the index reader)
#include "strata/artifact/safetensors.hpp"
#include "strata/kernels/cpu/exl3.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define HY4DFLY_X3_VEC 1
#endif

namespace strata::hy4dfly::exl3 {

// ------------------------------------------------------------------ the official layout

// A trellis linear: the leaf after "model.dfly_layers." (a {n} takes each of 0..count-1), its
// LOGICAL outputs and inputs, and whether it is an attention projection (the K class).
struct LinearSpec {
    const char* leaf;
    int out, in, count;
    bool attention;
};

// 49 linears: 9 per layer and 4 shared.  (out, in) are the BF16 sidecar's shapes.
constexpr LinearSpec kLinears[] = {
    {"{n}.self_attn.q_a_proj", kQLora, kHidden, kLayers, true},                 // 1024 x 3072, K5
    {"{n}.self_attn.q_b_proj", kHeads * kQHead, kQLora, kLayers, true},         // 8192 x 1024, K5
    {"{n}.self_attn.kv_a_proj_with_mqa", kLatent, kHidden, kLayers, true},      // 576 x 3072, K5, 640 stored
    {"{n}.self_attn.kv_b_proj", kHeads * (kNope + kV), kVLora, kLayers, true},  // 14336 x 512, K5
    {"{n}.self_attn.o_proj", kHidden, kHeadsV, kLayers, true},                  // 3072 x 8192, K5
    {"{n}.self_attn.linear_gate", kHeadsV, kHidden, kLayers, true},             // 8192 x 3072, K5
    {"{n}.mlp.gate_proj", kFfn, kHidden, kLayers, false},                       // 9216 x 3072, K3
    {"{n}.mlp.up_proj", kFfn, kHidden, kLayers, false},                         // 9216 x 3072, K3
    {"{n}.mlp.down_proj", kHidden, kFfn, kLayers, false},                       // 3072 x 9216, K3
    {"mtp_fusion.eh_proj", kHidden, 2 * kHidden, 1, false},                     // 3072 x 6144, K3
    {"hidden_correction.gate_proj", kCorrection, 2 * kHidden, 1, false},        // 3072 x 6144, K3
    {"hidden_correction.up_proj", kCorrection, 2 * kHidden, 1, false},          // 3072 x 6144, K3
    {"hidden_correction.down_proj", kHidden, kCorrection, 1, false},            // 3072 x 3072, K3
};
constexpr int kLinearCount = 49;

// The unquantized vectors (kept as stored in the pack), the sidecar's shapes.
struct VectorSpec {
    const char* leaf;
    int n, count;
};
constexpr VectorSpec kVectors[] = {
    {"{n}.input_layernorm.weight", kHidden, kLayers},
    {"{n}.post_attention_layernorm.weight", kHidden, kLayers},
    {"{n}.self_attn.q_a_layernorm.weight", kQLora, kLayers},
    {"{n}.self_attn.kv_a_layernorm.weight", kVLora, kLayers},
    {"{n}.self_attn.post_proj_norm.weight", kHidden, kLayers},
    {"{n}.self_attn.learnable_sink_param", kHeads, kLayers},
    {"final_norm.weight", kHidden, 1},
    {"mtp_fusion.enorm.weight", kHidden, 1},
    {"mtp_fusion.hnorm.weight", kHidden, 1},
    {"mtp_fusion.gate", kHidden, 1},
    {"hidden_correction.hidden_norm.weight", kHidden, 1},
    {"hidden_correction.embed_norm.weight", kHidden, 1},
};

// Skipped exactly as upstream ("if name.startswith('confidence_head.'): continue") and as the
// sidecar loader does; they must still be present, so that the checkpoint is the official layout.
constexpr const char* kSkipped[] = {"confidence_head.proj.weight", "confidence_head.proj.bias"};
constexpr const char* kPrefix = "model.dfly_layers.";

// The codebook marker every linear carries: the mul1 multiplier as an int32.
constexpr int32_t kMul1Marker = INT32_C(-2082680531);  // 0x83DCD12D

inline std::string spec_name(const char* leaf, int i) {
    std::string l = leaf;
    if (const auto p = l.find("{n}"); p != std::string::npos) l.replace(p, 3, std::to_string(i));
    return std::string(kPrefix) + l;
}

// Stored outputs of a linear: whole 128-wide tiles, at least the logical count.
inline int stored_outputs(int out) { return out % 128 == 0 ? out : out + 128 - out % 128; }

// Host bytes of the arena the official geometry needs: 2 per stored weight.
inline uint64_t arena_bytes_of() {
    uint64_t n = 0;
    for (const LinearSpec& s : kLinears) n += uint64_t(s.count) * stored_outputs(s.out) * uint64_t(s.in);
    return n * 2;
}

// ------------------------------------------------------------------ JSON (config.json)

struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool boolean = false;
    double number = 0;
    std::string text;
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> members;
    const Json* find(const char* key) const {
        for (const auto& kv : members)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

// Enough of JSON for config.json: objects, arrays, strings, numbers, the two literals and null; a
// trailing comma or trailing data is refused.
class JsonParser {
public:
    explicit JsonParser(const std::string& text) : p_(text.data()), end_(text.data() + text.size()) {}
    Json parse() {
        Json v = value();
        space();
        if (p_ != end_) fail("trailing data after the JSON value");
        return v;
    }

private:
    const char* p_;
    const char* end_;

    [[noreturn]] void fail(const std::string& what) const { throw std::runtime_error("JSON: " + what); }
    void space() {
        while (p_ != end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }
    char peek() const {
        if (p_ == end_) fail("unexpected end of input");
        return *p_;
    }
    void expect(char c) {
        if (peek() != c) fail(std::string("expected '") + c + "'");
        ++p_;
    }
    bool literal(const char* word) {
        const size_t n = std::strlen(word);
        if (size_t(end_ - p_) < n || std::memcmp(p_, word, n) != 0) return false;
        p_ += n;
        return true;
    }
    std::string string() {
        expect('"');
        std::string s;
        for (;;) {
            if (p_ == end_) fail("unterminated string");
            const char c = *p_++;
            if (c == '"') break;
            if (c != '\\') {
                s.push_back(c);
                continue;
            }
            if (p_ == end_) fail("unterminated escape");
            const char e = *p_++;
            switch (e) {
                case '"': s.push_back('"'); break;
                case '\\': s.push_back('\\'); break;
                case '/': s.push_back('/'); break;
                case 'b': s.push_back('\b'); break;
                case 'f': s.push_back('\f'); break;
                case 'n': s.push_back('\n'); break;
                case 'r': s.push_back('\r'); break;
                case 't': s.push_back('\t'); break;
                default: fail("unsupported escape");
            }
        }
        return s;
    }
    Json value() {
        space();
        Json v;
        const char c = peek();
        if (c == '{') {
            ++p_;
            v.kind = Json::Object;
            space();
            if (peek() == '}') {
                ++p_;
                return v;
            }
            for (;;) {
                space();
                std::string key = string();
                space();
                expect(':');
                v.members.emplace_back(std::move(key), value());
                space();
                const char d = peek();
                ++p_;
                if (d == '}') break;
                if (d != ',') fail("expected ',' or '}'");
                space();
                if (peek() == '}') fail("trailing comma in an object");
            }
        } else if (c == '[') {
            ++p_;
            v.kind = Json::Array;
            space();
            if (peek() == ']') {
                ++p_;
                return v;
            }
            for (;;) {
                v.items.push_back(value());
                space();
                const char d = peek();
                ++p_;
                if (d == ']') break;
                if (d != ',') fail("expected ',' or ']'");
                space();
                if (peek() == ']') fail("trailing comma in an array");
            }
        } else if (c == '"') {
            v.kind = Json::String;
            v.text = string();
        } else if (literal("null")) {
            v.kind = Json::Null;
        } else if (literal("true")) {
            v.kind = Json::Bool;
            v.boolean = true;
        } else if (literal("false")) {
            v.kind = Json::Bool;
        } else {
            v.kind = Json::Number;
            const char* begin = p_;
            if (peek() == '-') ++p_;
            while (p_ != end_ && std::strchr("0123456789+-.eE", *p_) != nullptr) ++p_;
            if (p_ == begin) fail("bad value");
            const std::string text(begin, p_);
            char* stop = nullptr;
            errno = 0;
            v.number = std::strtod(text.c_str(), &stop);
            if (stop != text.c_str() + text.size() || !std::isfinite(v.number)) fail("bad number " + text);
        }
        return v;
    }
};

inline std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::ostringstream text;
    text << in.rdbuf();
    if (!text) throw std::runtime_error("cannot read " + path);
    return text.str();
}

inline const Json& member(const Json& object, const char* key, const std::string& where) {
    const Json* v = object.find(key);
    if (!v) throw std::runtime_error(where + ": missing key " + key);
    return *v;
}
inline int integer(const Json& object, const char* key, const std::string& where) {
    const Json& v = member(object, key, where);
    if (v.kind != Json::Number || v.number != std::floor(v.number) || std::abs(v.number) > 1e15)
        throw std::runtime_error(where + ": " + key + " is not an integer");
    return int(v.number);
}
inline std::string text_of(const Json& object, const char* key, const std::string& where) {
    const Json& v = member(object, key, where);
    if (v.kind != Json::String) throw std::runtime_error(where + ": " + key + " is not a string");
    return v.text;
}

// What config.json has to say about the drafter.
struct Config {
    int64_t mask_token = 0;
    int head_bits = 0, mtp_bits = 0;  // 0: the key is absent
};

// config.json against the drafter's constants.  Anything else is refused, not approximated: the
// DFly2 keys sit at the root, the target geometry under text_config.
inline Config read_config(const std::string& dir) {
    const std::string w = "config.json", t = w + " text_config";
    const Json root = JsonParser(read_file(dir + "/config.json")).parse();
    const auto need_value = [](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error("config.json: " + what + " differs from what this drafter is written for");
    };
    const auto is = [&](const Json& object, const char* key, int want, const std::string& where) {
        const int got = integer(object, key, where);
        if (got != want)
            throw std::runtime_error(where + "." + key + " is " + std::to_string(got) +
                                     ", this drafter is written for " + std::to_string(want));
    };
    need_value(text_of(root, "model_type", w) == "hy_v4_flash", "model_type (not a hy_v4_flash model)");
    const Json& q = member(root, "quantization_config", w);
    need_value(text_of(q, "quant_method", w) == "exl3", "quantization_config.quant_method (not EXL3)");
    if (q.find("codebook")) need_value(text_of(q, "codebook", w) == "mul1", "quantization_config.codebook (not mul1)");
    const Json& text = member(root, "text_config", w);
    is(text, "hidden_size", kHidden, t);
    is(text, "q_lora_rank", kQLora, t);
    is(text, "kv_lora_rank", kVLora, t);
    is(text, "qk_rope_head_dim", kRope, t);
    is(text, "qk_nope_head_dim", kNope, t);
    is(text, "v_head_dim", kV, t);
    is(text, "num_attention_heads", kHeads, t);
    is(text, "vocab_size", kVocab, t);
    need_value(member(text, "rms_norm_eps", t).kind == Json::Number &&
                   float(member(text, "rms_norm_eps", t).number) == kEps,
               "text_config.rms_norm_eps");
    const Json* theta = member(text, "rope_parameters", t).find("deepseek_sparse_attention");
    need_value(theta && float(member(*theta, "rope_theta", t).number) == kTheta,
               "text_config.rope_parameters.deepseek_sparse_attention.rope_theta");
    is(root, "dfly_num_hidden_layers", kLayers, w);
    is(root, "dfly_target_index_topk", kTargetTopk, w);
    const Json& layers = member(root, "dfly_target_kv_layers", w);
    need_value(layers.kind == Json::Array && layers.items.size() == size_t(kLayers), "dfly_target_kv_layers");
    for (int i = 0; i < kLayers; ++i)
        need_value(layers.items[size_t(i)].kind == Json::Number && layers.items[size_t(i)].number == kTargetLayers[i],
                   "dfly_target_kv_layers");
    need_value(text_of(root, "dfly_mtp_fusion", w) == "slot0", "dfly_mtp_fusion (only the slot0 fusion)");
    const Json& correction = member(root, "dfly_enable_hidden_correction", w);
    need_value(correction.kind == Json::Bool && correction.boolean, "dfly_enable_hidden_correction");
    const Json* window = root.find("dfly_context_local_window");
    need_value(!window || window->kind == Json::Null, "dfly_context_local_window (a local window is not supported)");
    const int64_t mask = integer(root, "dfly_mask_token_id", w);
    need_value(mask >= 0 && mask < kVocab, "dfly_mask_token_id (outside the vocabulary)");
    Config c;
    c.mask_token = mask;
    if (q.find("head_bits")) c.head_bits = integer(q, "head_bits", w + " quantization_config");
    if (q.find("mtp_bits")) c.mtp_bits = integer(q, "mtp_bits", w + " quantization_config");
    return c;
}

// ------------------------------------------------------------------ numeric kernels

// fp16 bit pattern -> float, exact (the reference's h2f).
inline float h2f(uint16_t h) {
    const uint32_t sign = uint32_t(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign;
        } else {  // subnormal half -> normal float
            uint32_t e = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --e;
            }
            man &= 0x3FFu;
            f = sign | (e << 23) | (man << 13);
        }
    } else if (exp == 0x1F) {
        f = sign | 0x7F800000u | (man << 13);  // inf / nan
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// float -> fp16 bit pattern, round to nearest even (the reference's f2h: integer only, so no
// rounding mode or flush setting of the host can change it).
inline uint16_t f2h(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t absu = u & 0x7FFFFFFFu;
    if (absu >= 0x7F800000u) return uint16_t(sign | (absu > 0x7F800000u ? 0x7E00u : 0x7C00u));
    int e = int((u >> 23) & 0xFF) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e >= 0x1F) return uint16_t(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        m |= 0x800000u;
        const uint32_t shift = 14 - uint32_t(e);
        const uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        return uint16_t(sign | ((rem > half || (rem == half && (h & 1))) ? h + 1 : h));
    }
    uint32_t h = (uint32_t(e) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
    return uint16_t(sign | h);
}

inline uint64_t fnv1a(const void* data, size_t bytes) {
    uint64_t h = 1469598103934665603ull;
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// The natural-order Sylvester Hadamard of 128, scaled 1/sqrt(128), built with the reference's
// expression so every entry is the same float.  A function-local static: C++11 initializes it
// exactly once, before any thread reads it.
inline const float (*hadamard())[128] {
    static const auto h = [] {
        auto* table = new float[128][128];
        for (int i = 0; i < 128; ++i)
            for (int j = 0; j < 128; ++j)
                table[i][j] = ((__builtin_popcount(unsigned(i & j)) & 1) ? -1.0f : 1.0f) / std::sqrt(128.0f);
        return table;
    }();
    return h;
}

inline const uint16_t* mul1_lut() {
    static const std::vector<uint16_t> lut = [] {
        std::vector<uint16_t> table(1u << 16);
        kernels::cpu::exl3_codebook_lut(kernels::cpu::Exl3Codebook::Mul1, table.data());
        return table;
    }();
    return lut.data();
}

#if defined(__GNUC__) && !defined(__clang__)
// The scalar panel below must stay multiply-then-add: the reference cannot contract (it is built
// without an FMA ISA), so neither may this build.
#define HY4DFLY_X3_NOCONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define HY4DFLY_X3_NOCONTRACT
#endif

// One 128 x 128 panel of a linear's decoded matrix, row stride 128: B = H . A (the reference's
// had_rows: B[i][c] = sum_j h[i][j] * A[j][c], summed over j in order), then A = B . H (had_cols:
// A[r][j] = sum_k B[r][k] * h[k][j], summed over k in order).  Only output elements are lane
// parallel, so every sum keeps the reference's order and its two roundings a term.
HY4DFLY_X3_NOCONTRACT
inline void hadamard_panel(const float* a_in, float* b, float* a_out) {
    const float(*h)[128] = hadamard();
#if defined(HY4DFLY_X3_VEC)
    const __m256 zero = _mm256_setzero_ps();
    for (int i = 0; i < 128; ++i) {
        const float* hi = h[i];
        for (int c = 0; c < 128; c += 32) {
            __m256 a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (int j = 0; j < 128; ++j) {
                const __m256 bc = _mm256_set1_ps(hi[j]);
                const float* row = a_in + j * 128 + c;
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(bc, _mm256_loadu_ps(row)));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(bc, _mm256_loadu_ps(row + 8)));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(bc, _mm256_loadu_ps(row + 16)));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(bc, _mm256_loadu_ps(row + 24)));
            }
            _mm256_storeu_ps(b + i * 128 + c, a0);
            _mm256_storeu_ps(b + i * 128 + c + 8, a1);
            _mm256_storeu_ps(b + i * 128 + c + 16, a2);
            _mm256_storeu_ps(b + i * 128 + c + 24, a3);
        }
    }
    for (int r = 0; r < 128; ++r) {
        float row[128];
        std::memcpy(row, b + r * 128, sizeof row);
        for (int j = 0; j < 128; j += 32) {
            __m256 a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (int k = 0; k < 128; ++k) {
                const __m256 bc = _mm256_set1_ps(row[k]);
                const float* hk = h[k] + j;
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(bc, _mm256_loadu_ps(hk)));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(bc, _mm256_loadu_ps(hk + 8)));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(bc, _mm256_loadu_ps(hk + 16)));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(bc, _mm256_loadu_ps(hk + 24)));
            }
            _mm256_storeu_ps(a_out + r * 128 + j, a0);
            _mm256_storeu_ps(a_out + r * 128 + j + 8, a1);
            _mm256_storeu_ps(a_out + r * 128 + j + 16, a2);
            _mm256_storeu_ps(a_out + r * 128 + j + 24, a3);
        }
    }
#else
    for (int i = 0; i < 128; ++i)
        for (int c = 0; c < 128; ++c) {
            float acc = 0.f;
            for (int j = 0; j < 128; ++j) acc += h[i][j] * a_in[j * 128 + c];
            b[i * 128 + c] = acc;
        }
    for (int r = 0; r < 128; ++r) {
        float tmp[128];
        for (int j = 0; j < 128; ++j) {
            float acc = 0.f;
            for (int k = 0; k < 128; ++k) acc += b[r * 128 + k] * h[k][j];
            tmp[j] = acc;
        }
        std::memcpy(a_out + r * 128, tmp, sizeof tmp);
    }
#endif
}

// ------------------------------------------------------------------ what the reader produces

struct Options {
    /// 0: OpenMP's default; N >= 1: reconstruct with N threads.
    int threads = 0;
    /// The mask token the drafter will use: kMaskToken (the default) adopts the checkpoint's
    /// dfly_mask_token_id; any other value must equal it.
    int64_t mask_token = kMaskToken;
    /// Refuse a reconstruction above this many host bytes (0: no limit beyond arena_bytes_of()).
    uint64_t max_reconstructed_bytes = 0;
};

// One reconstructed linear: fp16, row-major [out][in] like the sidecar, `stored` rows of `in` in
// the arena (the extra rows are the pack's tile padding; only `out` are ever read).
struct Linear {
    std::string name;  // the exllamav3 base, e.g. model.dfly_layers.0.self_attn.q_a_proj
    const uint16_t* w16 = nullptr;
    int out = 0, in = 0, stored = 0, bits = 0;
};

struct LayerVectors {
    std::vector<float> input_ln, post_ln, q_ln, kv_ln, post_proj_norm, sinks;
};

struct Weights {
    std::unique_ptr<uint16_t[]> arena;  // the linears, kLinears order
    std::vector<Linear> linears;        // kLinearCount entries, kLinears order
    std::array<LayerVectors, kLayers> layer;
    std::vector<float> final_norm, enorm, hnorm, mtp_gate, hc_hidden_norm, hc_embed_norm;
    int64_t mask_token = kMaskToken;  // the checkpoint's dfly_mask_token_id
    int head_bits = 0, mtp_bits = 0;  // 0: absent from quantization_config
    uint64_t arena_bytes = 0;     // host bytes held
    uint64_t tensor_bytes = 0;    // payload bytes of the DFly2 tensors as stored
    uint64_t checked_values = 0;  // weights the load-time comparison with the reference covered
    double seconds = 0;           // the reconstruction's wall time
};

// ------------------------------------------------------------------ the reader

namespace detail {

[[noreturn]] inline void fail(const std::string& what) { throw std::runtime_error("Hy4 DFly2 EXL3: " + what); }
inline void need(bool ok, const std::string& what) {
    if (!ok) fail(what);
}

inline std::string shape_text(const std::vector<int64_t>& shape) {
    std::string out = "[";
    for (size_t i = 0; i < shape.size(); ++i) out += (i ? ", " : "") + std::to_string(shape[i]);
    return out + "]";
}

// The shards, opened once each and released together.
class Shards {
public:
    explicit Shards(std::string dir) : dir_(std::move(dir)) {}

    // A tensor's descriptor, opening its shard the first time one of its tensors is asked for.
    const StTensor& find(const std::map<std::string, std::string>& index, const std::string& name) {
        const auto it = index.find(name);
        need(it != index.end(), "no tensor " + name + " in model.safetensors.index.json");
        // The index names a file relative to the checkpoint directory, never a path out of it.
        need(!it->second.empty() && it->second.front() != '/' && it->second.find("..") == std::string::npos,
             "tensor " + name + " names a path outside the checkpoint: " + it->second);
        auto file = files_.find(it->second);
        if (file == files_.end())
            file = files_.emplace(it->second, std::make_unique<SafetensorsFile>(dir_ + "/" + it->second)).first;
        const StTensor* t = file->second->find(name);
        need(t != nullptr, "tensor " + name + " is indexed to " + it->second + " but not in that file");
        owner_[name] = file->second.get();
        return *t;
    }
    const uint8_t* data(const StTensor& t) const { return owner_.at(t.name)->data(t); }
    void release() {
        owner_.clear();
        files_.clear();
    }

private:
    std::string dir_;
    std::map<std::string, std::unique_ptr<SafetensorsFile>> files_;
    std::map<std::string, SafetensorsFile*> owner_;
};

// A linear's stored tensors, before reconstruction.
struct Raw {
    const uint16_t *trellis = nullptr, *suh = nullptr, *svh = nullptr;
    int in = 0, out = 0, stored = 0, bits = 0;
    size_t nj = 0, offset = 0;  // tiles across, and the arena offset in uint16
    bool attention = false;
    std::string name;
};

// One output block of 128 (eight tiles) of one linear: every 128-row panel decoded by the
// reference's tile decoder, transformed, scaled and written to the arena as [out][in].
struct Task {
    int linear, block;
};

struct Scratch {
    std::vector<float> a, b, su;
};

inline void reconstruct_block(const Raw& L, uint16_t* arena, int block, Scratch& s) {
    const int in = L.in, words = 16 * L.bits, nt0 = block * 8;
    const uint16_t* lut = mul1_lut();
    s.a.resize(size_t(128) * 128);
    s.b.resize(size_t(128) * 128);
    s.su.resize(128);
    uint16_t tile[256];
    for (int rb = 0; rb < in; rb += 128) {
        float* a = s.a.data();
        for (int kt = 0; kt < 8; ++kt)
            for (int nt = 0; nt < 8; ++nt) {
                kernels::cpu::exl3_decode_tile(L.trellis + (size_t(rb / 16 + kt) * L.nj + size_t(nt0 + nt)) * words,
                                               L.bits, lut, tile);
                float* p = a + size_t(kt) * 16 * 128 + size_t(nt) * 16;
                for (int r = 0; r < 16; ++r)
                    for (int c = 0; c < 16; ++c) p[size_t(r) * 128 + c] = h2f(tile[r * 16 + c]);
            }
        hadamard_panel(a, s.b.data(), a);
        for (int i = 0; i < 128; ++i) s.su[size_t(i)] = h2f(L.suh[rb + i]);
        for (int j = 0; j < 128; ++j) {
            const float sv = h2f(L.svh[size_t(nt0) * 16 + j]);
            uint16_t* dst = arena + size_t(block * 128 + j) * in + rb;
            for (int i = 0; i < 128; ++i) dst[i] = f2h((a[size_t(i) * 128 + j] * s.su[size_t(i)]) * sv);
        }
    }
}

// The load-time check: output block `block` (of `stored` / 128) of `L` through the scalar reference,
// bitwise.
inline bool block_matches_reference(const Raw& L, int block, const uint16_t* arena) {
    const int ki = L.in / 16, words = 16 * L.bits;
    std::vector<uint16_t> tiles(size_t(ki) * 8 * words), part(size_t(L.in) * 128);
    for (int kt = 0; kt < ki; ++kt)
        std::memcpy(tiles.data() + size_t(kt) * 8 * words, L.trellis + (size_t(kt) * L.nj + size_t(block) * 8) * words,
                    size_t(8) * words * 2);
    kernels::cpu::exl3_reconstruct_weight(tiles.data(), ki, 8, L.bits, kernels::cpu::Exl3Codebook::Mul1, L.suh,
                                          L.svh + size_t(block) * 128, part.data());
    for (int j = 0; j < 128; ++j)
        for (int i = 0; i < L.in; ++i)
            if (part[size_t(i) * 128 + j] != arena[size_t(block * 128 + j) * L.in + i]) return false;
    return true;
}

// A stored BF16 / F16 / F32 vector as exact f32.
inline std::vector<float> widen_vector(Shards& shards, const std::map<std::string, std::string>& index,
                                       const std::string& name, int n, uint64_t* bytes) {
    const StTensor& t = shards.find(index, name);
    need(t.shape == std::vector<int64_t>{int64_t(n)} && (t.dtype == "BF16" || t.dtype == "F16" || t.dtype == "F32"),
         name + " is " + t.dtype + " of shape " + shape_text(t.shape) + ", expected a BF16, F16 or F32 vector of " +
             std::to_string(n) + " values");
    const uint8_t* data = shards.data(t);
    std::vector<float> out;
    out.resize(size_t(n));
    for (int i = 0; i < n; ++i) {
        if (t.dtype == "F32") {
            std::memcpy(&out[size_t(i)], data + size_t(i) * 4, 4);
        } else {
            uint16_t h;
            std::memcpy(&h, data + size_t(i) * 2, 2);
            if (t.dtype == "BF16") {  // the high 16 bits of an f32
                const uint32_t f = uint32_t(h) << 16;
                std::memcpy(&out[size_t(i)], &f, 4);
            } else {
                out[size_t(i)] = h2f(h);
            }
        }
    }
    *bytes += t.nbytes();
    return out;
}

}  // namespace detail

// Reads the DFly2 tensors of the EXL3 checkpoint directory `dir` into `out` (hy4_dfly.hpp's
// Drafter::load_exl3).  False with the reason in `err` for anything that is not the official
// layout; `out` then holds nothing.  On success the arena is the only memory held: the shards
// are unmapped before returning.
inline bool read(const std::string& dir, const Options& options, Weights& out, std::string& err) {
    namespace d = detail;
    Weights w;  // built whole, moved out only on success
    try {
        struct stat sb {};
#if defined(_WIN32)
        d::need(::stat(dir.c_str(), &sb) == 0 && (sb.st_mode & _S_IFMT) == _S_IFDIR,
#else
        d::need(::stat(dir.c_str(), &sb) == 0 && S_ISDIR(sb.st_mode),
#endif
                dir + " is not a directory (the EXL3 checkpoint's directory, not a shard)");
        const Config config = read_config(dir);
        d::need(options.mask_token == kMaskToken || options.mask_token == config.mask_token,
                "mask token " + std::to_string(options.mask_token) + " is not the checkpoint's dfly_mask_token_id " +
                std::to_string(config.mask_token));
        const uint64_t arena_bytes = arena_bytes_of();
        d::need(options.max_reconstructed_bytes == 0 || arena_bytes <= options.max_reconstructed_bytes,
                "the reconstruction needs " + std::to_string(arena_bytes) + " bytes, above the limit of " +
                std::to_string(options.max_reconstructed_bytes));

        // Every DFly2 tensor of the index, and only those: four per linear, the vectors, the skipped.
        const std::map<std::string, std::string> index =
            exl3_detail::parse_weight_map(read_file(dir + "/model.safetensors.index.json"));
        std::map<std::string, int> expected;  // tensor name -> its linear in kLinears order, else -1
        std::vector<d::Raw> raw;
        raw.resize(size_t(kLinearCount));
        {
            int at = 0;
            uint64_t offset = 0;
            for (const LinearSpec& s : kLinears)
                for (int i = 0; i < s.count; ++i, ++at) {
                    for (const char* part : {".trellis", ".suh", ".svh", ".mul1"})
                        expected[spec_name(s.leaf, i) + part] = at;
                    d::Raw& L = raw[size_t(at)];
                    L.name = spec_name(s.leaf, i);
                    L.in = s.in;
                    L.out = s.out;
                    L.stored = stored_outputs(s.out);
                    L.nj = size_t(L.stored / 16);
                    L.offset = offset;
                    L.attention = s.attention;
                    offset += uint64_t(L.stored) * uint64_t(L.in);
                }
            d::need(at == kLinearCount && offset * 2 == arena_bytes, "the layout table does not add up to its arena");
        }
        for (const VectorSpec& s : kVectors)
            for (int i = 0; i < s.count; ++i) expected[spec_name(s.leaf, i)] = -1;
        for (const char* leaf : kSkipped) expected[std::string(kPrefix) + leaf] = -1;
        size_t seen = 0;
        for (auto it = index.lower_bound(kPrefix);
             it != index.end() && it->first.compare(0, std::strlen(kPrefix), kPrefix) == 0; ++it, ++seen)
            d::need(expected.count(it->first) != 0, "unexpected tensor in the index: " + it->first);
        d::need(seen == expected.size(), "the index lists " + std::to_string(seen) +
                " DFly2 tensors where the official layout has " + std::to_string(expected.size()));

        // The linears as stored.
        d::Shards shards(dir);
        uint64_t tensor_bytes = 0;
        for (d::Raw& L : raw) {
            const StTensor& trellis = shards.find(index, L.name + ".trellis");
            const StTensor& suh = shards.find(index, L.name + ".suh");
            const StTensor& svh = shards.find(index, L.name + ".svh");
            const StTensor& marker = shards.find(index, L.name + ".mul1");
            d::need(!index.count(L.name + ".mcg") && !index.count(L.name + ".bias"), L.name + ": an mcg or biased linear");
            d::need(trellis.dtype == "I16" && trellis.shape.size() == 3,
                    L.name + ".trellis is " + trellis.dtype + " of shape " + d::shape_text(trellis.shape) +
                        ", expected I16 [in/16, out/16, 16*K]");
            d::need(trellis.shape[0] == L.in / 16 && trellis.shape[1] == int64_t(L.nj) && trellis.shape[2] % 16 == 0 &&
                    trellis.shape[2] >= 16 && trellis.shape[2] <= 128,
                    L.name + ".trellis is " + d::shape_text(trellis.shape) + ", expected [" + std::to_string(L.in / 16) +
                        ", " + std::to_string(L.nj) + ", 16*K] for a " + std::to_string(L.out) + " x " + std::to_string(L.in) +
                        " linear with K = 1..8");
            L.bits = int(trellis.shape[2] / 16);
            const int declared = L.attention ? config.head_bits : config.mtp_bits;
            d::need(declared == 0 || L.bits == declared, L.name + " is stored at K" + std::to_string(L.bits) +
                    " where quantization_config declares " +
                    std::to_string(declared));
            d::need(suh.dtype == "F16" && suh.shape == std::vector<int64_t>{L.in},
                    L.name + ".suh is " + suh.dtype + " of shape " + d::shape_text(suh.shape) + ", expected F16 [" +
                    std::to_string(L.in) + "]");
            d::need(svh.dtype == "F16" && svh.shape == std::vector<int64_t>{L.stored},
                    L.name + ".svh is " + svh.dtype + " of shape " + d::shape_text(svh.shape) + ", expected F16 [" +
                    std::to_string(L.stored) + "]");
            d::need(marker.dtype == "I32" && marker.shape.empty() && marker.nbytes() == 4,
                    L.name + ".mul1 is " + marker.dtype + " of shape " + d::shape_text(marker.shape) +
                    ", expected the I32 codebook marker");
            int32_t marker_value = 0;
            std::memcpy(&marker_value, shards.data(marker), 4);
            d::need(marker_value == kMul1Marker, L.name + ".mul1 is " + std::to_string(marker_value) +
                    ", not the mul1 codebook's multiplier 0x83DCD12D");
            L.trellis = reinterpret_cast<const uint16_t*>(shards.data(trellis));
            L.suh = reinterpret_cast<const uint16_t*>(shards.data(suh));
            L.svh = reinterpret_cast<const uint16_t*>(shards.data(svh));
            tensor_bytes += trellis.nbytes() + suh.nbytes() + svh.nbytes() + marker.nbytes();
        }

        // The reconstruction: one task per output block of 128, every thread on its own panels.
        w.arena.reset(new uint16_t[size_t(arena_bytes / 2)]);
        std::vector<d::Task> tasks;
        for (int i = 0; i < kLinearCount; ++i)
            for (int block = 0; block < raw[size_t(i)].stored / 128; ++block) tasks.push_back({i, block});
        int nt = options.threads;
#if defined(_OPENMP)
        if (nt <= 0) nt = omp_get_max_threads();
#endif
        if (nt < 1) nt = 1;
        const auto t0 = std::chrono::steady_clock::now();
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
#endif
        for (int t = 0; t < int(tasks.size()); ++t) {
            thread_local d::Scratch scratch;
            const d::Raw& L = raw[size_t(tasks[size_t(t)].linear)];
            d::reconstruct_block(L, w.arena.get() + L.offset, tasks[size_t(t)].block, scratch);
        }
        const auto t1 = std::chrono::steady_clock::now();

        // Sample blocks through the scalar reference: this build rounds as the reference does.
        // One attention linear at the widest and at the narrowest input, one MLP linear at the
        // widest, and the fusion; the middle 128-wide output block of each.  Nothing in the parallel
        // loop may throw: the checks it needs are made here, before it.
        const auto at = [&raw](const char* name) {
            for (size_t i = 0; i < raw.size(); ++i)
                if (raw[i].name == name) return int(i);
            d::fail(std::string("the layout has no linear ") + name);
        };
        const int samples[] = {at("model.dfly_layers.0.self_attn.q_a_proj"),
                               at("model.dfly_layers.0.self_attn.kv_b_proj"),
                               at("model.dfly_layers.4.mlp.down_proj"), at("model.dfly_layers.mtp_fusion.eh_proj")};
        for (int i : samples)
            d::need(raw[size_t(i)].stored / 128 >= 1, raw[size_t(i)].name + ": narrower than one output block");
        std::vector<int> agree(std::size(samples), 0);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(int(std::size(samples)))
#endif
        for (int s = 0; s < int(std::size(samples)); ++s) {
            const d::Raw& L = raw[size_t(samples[s])];
            agree[size_t(s)] = d::block_matches_reference(L, L.stored / 128 / 2, w.arena.get() + L.offset) ? 1 : 0;
        }
        for (size_t s = 0; s < std::size(samples); ++s) {
            const d::Raw& L = raw[size_t(samples[s])];
            w.checked_values += uint64_t(L.in) * 128;
            d::need(agree[s] != 0,
                    L.name + ": its reconstruction of output block " + std::to_string(L.stored / 128 / 2) +
                        " differs from the scalar reference on this build; refusing to load");
        }

        // The vectors, widened exactly; the skipped confidence head only checked to be present.
        const auto vec = [&](const std::string& name, int n) {
            return d::widen_vector(shards, index, name, n, &tensor_bytes);
        };
        for (int i = 0; i < kLayers; ++i) {
            LayerVectors& v = w.layer[size_t(i)];
            v.input_ln = vec(spec_name("{n}.input_layernorm.weight", i), kHidden);
            v.post_ln = vec(spec_name("{n}.post_attention_layernorm.weight", i), kHidden);
            v.q_ln = vec(spec_name("{n}.self_attn.q_a_layernorm.weight", i), kQLora);
            v.kv_ln = vec(spec_name("{n}.self_attn.kv_a_layernorm.weight", i), kVLora);
            v.post_proj_norm = vec(spec_name("{n}.self_attn.post_proj_norm.weight", i), kHidden);
            v.sinks = vec(spec_name("{n}.self_attn.learnable_sink_param", i), kHeads);
        }
        w.final_norm = vec(std::string(kPrefix) + "final_norm.weight", kHidden);
        w.enorm = vec(std::string(kPrefix) + "mtp_fusion.enorm.weight", kHidden);
        w.hnorm = vec(std::string(kPrefix) + "mtp_fusion.hnorm.weight", kHidden);
        w.mtp_gate = vec(std::string(kPrefix) + "mtp_fusion.gate", kHidden);
        w.hc_hidden_norm = vec(std::string(kPrefix) + "hidden_correction.hidden_norm.weight", kHidden);
        w.hc_embed_norm = vec(std::string(kPrefix) + "hidden_correction.embed_norm.weight", kHidden);
        for (const char* leaf : kSkipped) {
            const std::string name = std::string(kPrefix) + leaf;
            const StTensor& t = shards.find(index, name);
            d::need(t.dtype == "BF16", name + " is " + t.dtype + ", the official layout keeps it in BF16");
        }

        w.linears.resize(size_t(kLinearCount));
        for (int i = 0; i < kLinearCount; ++i) {
            const d::Raw& L = raw[size_t(i)];
            w.linears[size_t(i)] = {L.name, w.arena.get() + L.offset, L.out, L.in, L.stored, L.bits};
        }
        shards.release();
        w.mask_token = config.mask_token;
        w.head_bits = config.head_bits;
        w.mtp_bits = config.mtp_bits;
        w.arena_bytes = arena_bytes;
        w.tensor_bytes = tensor_bytes;
        w.seconds = std::chrono::duration<double>(t1 - t0).count();
        out = std::move(w);
        return true;
    } catch (const std::bad_alloc&) {
        err = "Hy4 DFly2 EXL3: cannot hold the " + std::to_string(arena_bytes_of()) +
              "-byte reconstruction arena and its scratch in host memory";
        return false;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// Native EXL3 DFly2 load for the GPU-resident drafter: validates the exact official checkpoint
// layout, passes the 44 non-kv_b mul1 trellis linears straight from the mapped shards to `on_linear`
// without allocating the 1.69 GB host FP16 arena, and reconstructs only the 5 kv_b_proj matrices
// ([14336, 512], 70 MiB total) so the caller can split and transpose them into planar Q8_0 k_b/v_b.
struct NativeWeights {
    std::unique_ptr<uint16_t[]> kv_b_arena;          // [kLayers][14336][512] fp16
    std::array<const uint16_t*, kLayers> kv_b{};
    std::array<LayerVectors, kLayers> layer;
    std::vector<float> final_norm, enorm, hnorm, mtp_gate, hc_hidden_norm, hc_embed_norm;
    int64_t mask_token = kMaskToken;
    int head_bits = 0, mtp_bits = 0;
    uint64_t tensor_bytes = 0;
    uint64_t kv_b_arena_bytes = 0;
    double seconds = 0;
};

template <class LinearFn>
inline bool read_native(const std::string& dir, int threads, NativeWeights& out, LinearFn&& on_linear,
                        std::string& err) {
    namespace d = detail;
    NativeWeights w;
    try {
        struct stat sb {};
#if defined(_WIN32)
        d::need(::stat(dir.c_str(), &sb) == 0 && (sb.st_mode & _S_IFMT) == _S_IFDIR,
#else
        d::need(::stat(dir.c_str(), &sb) == 0 && S_ISDIR(sb.st_mode),
#endif
                dir + " is not a directory (the EXL3 checkpoint's directory, not a shard)");
        const Config config = read_config(dir);
        const std::map<std::string, std::string> index =
            exl3_detail::parse_weight_map(read_file(dir + "/model.safetensors.index.json"));
        std::map<std::string, int> expected;
        std::vector<d::Raw> raw;
        raw.resize(size_t(kLinearCount));
        {
            int at = 0;
            for (const LinearSpec& s : kLinears)
                for (int i = 0; i < s.count; ++i, ++at) {
                    for (const char* part : {".trellis", ".suh", ".svh", ".mul1"})
                        expected[spec_name(s.leaf, i) + part] = at;
                    d::Raw& L = raw[size_t(at)];
                    L.name = spec_name(s.leaf, i);
                    L.in = s.in;
                    L.out = s.out;
                    L.stored = stored_outputs(s.out);
                    L.nj = size_t(L.stored / 16);
                    L.attention = s.attention;
                }
            d::need(at == kLinearCount, "the layout table does not match kLinearCount");
        }
        for (const VectorSpec& s : kVectors)
            for (int i = 0; i < s.count; ++i) expected[spec_name(s.leaf, i)] = -1;
        for (const char* leaf : kSkipped) expected[std::string(kPrefix) + leaf] = -1;
        size_t seen = 0;
        for (auto it = index.lower_bound(kPrefix);
             it != index.end() && it->first.compare(0, std::strlen(kPrefix), kPrefix) == 0; ++it, ++seen)
            d::need(expected.count(it->first) != 0, "unexpected tensor in the index: " + it->first);
        d::need(seen == expected.size(), "the index lists " + std::to_string(seen) +
                " DFly2 tensors where the official layout has " + std::to_string(expected.size()));

        d::Shards shards(dir);
        uint64_t tensor_bytes = 0;
        for (d::Raw& L : raw) {
            const StTensor& trellis = shards.find(index, L.name + ".trellis");
            const StTensor& suh = shards.find(index, L.name + ".suh");
            const StTensor& svh = shards.find(index, L.name + ".svh");
            const StTensor& marker = shards.find(index, L.name + ".mul1");
            d::need(!index.count(L.name + ".mcg") && !index.count(L.name + ".bias"), L.name + ": an mcg or biased linear");
            d::need(trellis.dtype == "I16" && trellis.shape.size() == 3,
                    L.name + ".trellis is " + trellis.dtype + " of shape " + d::shape_text(trellis.shape) +
                        ", expected I16 [in/16, out/16, 16*K]");
            d::need(trellis.shape[0] == L.in / 16 && trellis.shape[1] == int64_t(L.nj) && trellis.shape[2] % 16 == 0 &&
                    trellis.shape[2] >= 16 && trellis.shape[2] <= 128,
                    L.name + ".trellis shape mismatch");
            L.bits = int(trellis.shape[2] / 16);
            const int declared = L.attention ? config.head_bits : config.mtp_bits;
            d::need(declared == 0 || L.bits == declared, L.name + " bitrate differs from quantization_config");
            d::need(suh.dtype == "F16" && suh.shape == std::vector<int64_t>{L.in}, L.name + ".suh shape/dtype mismatch");
            d::need(svh.dtype == "F16" && svh.shape == std::vector<int64_t>{L.stored}, L.name + ".svh shape/dtype mismatch");
            d::need(marker.dtype == "I32" && marker.shape.empty() && marker.nbytes() == 4, L.name + ".mul1 mismatch");
            int32_t marker_value = 0;
            std::memcpy(&marker_value, shards.data(marker), 4);
            d::need(marker_value == kMul1Marker, L.name + ".mul1 is not 0x83DCD12D");
            L.trellis = reinterpret_cast<const uint16_t*>(shards.data(trellis));
            L.suh = reinterpret_cast<const uint16_t*>(shards.data(suh));
            L.svh = reinterpret_cast<const uint16_t*>(shards.data(svh));
            tensor_bytes += trellis.nbytes() + suh.nbytes() + svh.nbytes() + marker.nbytes();
        }

        const auto t0 = std::chrono::steady_clock::now();
        constexpr size_t kvb_elems = size_t(kHeads * (kNope + kV)) * size_t(kVLora);
        w.kv_b_arena_bytes = uint64_t(kLayers) * kvb_elems * sizeof(uint16_t);
        w.kv_b_arena.reset(new uint16_t[size_t(kLayers) * kvb_elems]);
        std::array<int, kLayers> kvb_raw_idx{};
        kvb_raw_idx.fill(-1);
        for (int i = 0; i < kLinearCount; ++i) {
            const d::Raw& L = raw[size_t(i)];
            bool is_kvb = false;
            for (int l = 0; l < kLayers; ++l) {
                if (L.name == spec_name("{n}.self_attn.kv_b_proj", l)) {
                    kvb_raw_idx[size_t(l)] = i;
                    is_kvb = true;
                    break;
                }
            }
            if (!is_kvb) {
                on_linear(L.name, L.trellis, L.suh, L.svh, L.in / 16, int(L.nj), L.bits, L.out);
            }
        }
        std::vector<d::Task> tasks;
        for (int l = 0; l < kLayers; ++l) {
            d::need(kvb_raw_idx[size_t(l)] >= 0, "missing kv_b_proj for layer " + std::to_string(l));
            w.kv_b[size_t(l)] = w.kv_b_arena.get() + size_t(l) * kvb_elems;
            const int blocks = raw[size_t(kvb_raw_idx[size_t(l)])].stored / 128;
            for (int b = 0; b < blocks; ++b) tasks.push_back({l, b});
        }
        int nt = threads;
#if defined(_OPENMP)
        if (nt <= 0) nt = omp_get_max_threads();
#endif
        if (nt < 1) nt = 1;
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
#endif
        for (int t = 0; t < int(tasks.size()); ++t) {
            thread_local d::Scratch scratch;
            const int l = tasks[size_t(t)].linear;
            const d::Raw& L = raw[size_t(kvb_raw_idx[size_t(l)])];
            d::reconstruct_block(L, w.kv_b_arena.get() + size_t(l) * kvb_elems, tasks[size_t(t)].block, scratch);
        }
        {
            const d::Raw& L0 = raw[size_t(kvb_raw_idx[0])];
            d::need(d::block_matches_reference(L0, L0.stored / 128 / 2, w.kv_b_arena.get()),
                    L0.name + ": reconstruction differs from the scalar reference");
        }
        const auto vec = [&](const std::string& name, int n) {
            return d::widen_vector(shards, index, name, n, &tensor_bytes);
        };
        for (int i = 0; i < kLayers; ++i) {
            LayerVectors& v = w.layer[size_t(i)];
            v.input_ln = vec(spec_name("{n}.input_layernorm.weight", i), kHidden);
            v.post_ln = vec(spec_name("{n}.post_attention_layernorm.weight", i), kHidden);
            v.q_ln = vec(spec_name("{n}.self_attn.q_a_layernorm.weight", i), kQLora);
            v.kv_ln = vec(spec_name("{n}.self_attn.kv_a_layernorm.weight", i), kVLora);
            v.post_proj_norm = vec(spec_name("{n}.self_attn.post_proj_norm.weight", i), kHidden);
            v.sinks = vec(spec_name("{n}.self_attn.learnable_sink_param", i), kHeads);
        }
        w.final_norm = vec(std::string(kPrefix) + "final_norm.weight", kHidden);
        w.enorm = vec(std::string(kPrefix) + "mtp_fusion.enorm.weight", kHidden);
        w.hnorm = vec(std::string(kPrefix) + "mtp_fusion.hnorm.weight", kHidden);
        w.mtp_gate = vec(std::string(kPrefix) + "mtp_fusion.gate", kHidden);
        w.hc_hidden_norm = vec(std::string(kPrefix) + "hidden_correction.hidden_norm.weight", kHidden);
        w.hc_embed_norm = vec(std::string(kPrefix) + "hidden_correction.embed_norm.weight", kHidden);
        for (const char* leaf : kSkipped) {
            const std::string name = std::string(kPrefix) + leaf;
            const StTensor& t = shards.find(index, name);
            d::need(t.dtype == "BF16", name + " is " + t.dtype + ", expected BF16");
        }
        shards.release();
        const auto t1 = std::chrono::steady_clock::now();
        w.mask_token = config.mask_token;
        w.head_bits = config.head_bits;
        w.mtp_bits = config.mtp_bits;
        w.tensor_bytes = tensor_bytes;
        w.seconds = std::chrono::duration<double>(t1 - t0).count();
        out = std::move(w);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace strata::hy4dfly::exl3

#endif  // STRATA_HY4_EXL3
