// src/core/dflash2.cpp - see include/strata/core/dflash2.hpp.
//
// Ported from upstream Strata v0.2.13 (engine 0.1.59, src/core/dflash2.cpp; Apache-2.0, Niko1221's DFlash2
// work) and adapted for this fork's direct-compressed EXL3 drafter: the DF2P pack reader, the Q8/Q4 weight
// tiling and the planar-quantized activation chain are gone; the loader reads the HF model directory
// (config.json + model.safetensors, the fork's own safetensors reader), the 36 quantized linears run through
// the EXL3 trellis GEMV with f32 activations, the raw F16 projections through the direct F16 GEMV, and the
// head is whichever form the target already holds (the borrowed Q8_0 native head or the trellis head).
#include "strata/core/dflash2.hpp"

#include "strata/artifact/safetensors.hpp"
#include "strata/core/mimo_geometry.hpp"   // mimo_json, the tiny config reader
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/exl3.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// STRATA_DF2_SKIP=attn,head,ctx,mlp,qkvo,tiny,sel (diagnostics): leaves those parts out of the round, the
// upstream debugging switch - a crash or nonsense isolates to the stage that was left in
static bool skip_part(const char* what) {
    static const std::string list = [] { const char* e = std::getenv("STRATA_DF2_SKIP"); return std::string(e ? e : ""); }();
    return !list.empty() && list.find(what) != std::string::npos;
}

bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

float bf16_to_f32(uint16_t h) { uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }
float f16_to_f32(uint16_t h) {
    // the exact widening (round to nearest even cannot occur: f16 -> f32 is exact)
    uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1F, m = h & 0x3FF, u;
    if (e == 0) {
        if (m == 0) { u = sign; }
        else {
            e = 127 - 15 + 1;
            while (!(m & 0x400)) { m <<= 1; --e; }
            m &= 0x3FF;
            u = sign | (e << 23) | (m << 13);
        }
    } else if (e == 0x1F) {
        u = sign | 0x7F800000u | (m << 13);
    } else {
        u = sign | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// The whole dflash_config block + the model dims the drafter needs, from the directory's config.json.
struct Cfg {
    int hidden = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0, inter = 0, window = 0, vocab = 0;
    int conv_group = 0, conv_kernel = 0, mask_token = 0, rank = 0, top_k = 0, block = 0;
    float theta = 10000.0f, eps = 1e-6f;
    std::vector<int> taps;
};

Cfg read_cfg(const std::string& dir) {
    std::ifstream in(dir + "/config.json", std::ios::binary);
    if (!in) throw std::runtime_error("dflash2: cannot open " + dir + "/config.json");
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();   // Parser holds a reference: the string must outlive it
    mimo_json::Parser p(text);
    std::shared_ptr<mimo_json::Value> doc = p.document();
    if (!doc || doc->type != mimo_json::Value::Type::Object) throw std::runtime_error("dflash2: config.json is not an object");
    Cfg c;
    int64_t i = 0;
    double num = 0.0;
    auto int_of = [&](const char* key, int& out) { if (mimo_json::get_int(doc.get(), key, i)) out = (int) i; };
    int_of("hidden_size", c.hidden);
    int_of("num_hidden_layers", c.layers);
    int_of("num_attention_heads", c.heads);
    int_of("num_key_value_heads", c.kv_heads);
    int_of("head_dim", c.head_dim);
    int_of("intermediate_size", c.inter);
    int_of("sliding_window", c.window);
    int_of("vocab_size", c.vocab);
    if (mimo_json::get_number(doc.get(), "rms_norm_eps", num)) c.eps = (float) num;
    if (const mimo_json::Value* rp = doc->find("rope_parameters"); rp != nullptr)
        if (mimo_json::get_number(rp, "rope_theta", num)) c.theta = (float) num;
    const mimo_json::Value* dc = doc->find("dflash_config");
    if (dc == nullptr) throw std::runtime_error("dflash2: config.json has no dflash_config block (this is not a DFlash2 drafter)");
    auto dcfg_of = [&](const char* key, int& out) { if (mimo_json::get_int(dc, key, i)) out = (int) i; };
    dcfg_of("block_size", c.block);
    dcfg_of("conv_group_size", c.conv_group);
    dcfg_of("conv_kernel_size", c.conv_kernel);
    dcfg_of("mask_token_id", c.mask_token);
    dcfg_of("selector_rank", c.rank);
    dcfg_of("selector_top_k", c.top_k);
    if (const mimo_json::Value* tl = dc->find("target_layer_ids"); tl != nullptr && tl->type == mimo_json::Value::Type::Array) {
        for (const auto& e : tl->arr) {
            if (e->type != mimo_json::Value::Type::Number) throw std::runtime_error("dflash2: dflash_config.target_layer_ids is not ints");
            c.taps.push_back((int) std::llround(e->num));
        }
    }
    return c;
}

std::string layer_tensor(int l, const char* suffix) { return "layers." + std::to_string(l) + "." + suffix; }

}  // namespace

Dflash2Drafter::~Dflash2Drafter() {
    if (device_ < 0) return;
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    for (cudaGraphExec_t& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    auto fr = [](void* p) { if (p) cudaFree(p); };
    fr(blob_);
    fr(tag_); fr(d_meta_); fr(xq_); fr(xil_); fr(rt_ctx_); fr(rope_inv_);
    for (int l = 0; l < 8; ++l) { fr(kring_[l]); fr(vring_[l]); }
    fr(fcy_); fr(hctx_); fr(kc_); fr(vc_); fr(h_); fr(xn_); fr(xc_); fr(dyn_); fr(q_); fr(qn_); fr(k_); fr(v_); fr(kblk_);
    fr(ao_); fr(o_); fr(gate_); fr(up_); fr(mlp_); fr(part_); fr(fn_);
    fr(logits_); fr(topval_); fr(hsel_); fr(toptok_); fr(topscratch_);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_out_) cudaFreeHost(h_out_);
    if (cs_) cudaStreamDestroy(cs_);
}

const Dflash2Drafter::Linear& Dflash2Drafter::lin(const std::string& name) const {
    for (size_t i = 0; i < names_.size(); ++i)
        if (names_[i] == name) return linears_[i];
    throw std::runtime_error("dflash2: tensor " + name + " is missing from the drafter");
}

const Dflash2Drafter::Raw16& Dflash2Drafter::raw16(const std::string& name) const {
    for (size_t i = 0; i < raw_names_.size(); ++i)
        if (raw_names_[i] == name) return raws_[i];
    throw std::runtime_error("dflash2: tensor " + name + " is missing from the drafter");
}

const float* Dflash2Drafter::f32(const std::string& name) const {
    // every widened (f32) tensor sits in the blob at its recorded offset
    for (size_t i = 0; i < raw_names_.size(); ++i)
        if (raw_names_[i] == name) return reinterpret_cast<const float*>(raws_[i].w);
    throw std::runtime_error("dflash2: tensor " + name + " is missing from the drafter");
}

bool Dflash2Drafter::make_streams(std::string& err) {
    // upstream's HIP choice: the default priority (its measured win), a non-blocking stream of our own
    if (cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "dflash2: stream";
        return false;
    }
    return true;
}

bool Dflash2Drafter::alloc(std::string& err) {
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, n * sizeof(T)) != cudaSuccess) return false;
        vram_ += n * sizeof(T);
        return true;
    };
    const size_t B = kRows;
    bool ok = dev(&d_meta_, 32) && dev(&rt_ctx_, 2 * B * 128) && dev(&rope_inv_, 64) &&
              dev(&fcy_, B * N_) && dev(&hctx_, B * N_) && dev(&kc_, B * NKV_ * HD_) && dev(&vc_, B * NKV_ * HD_) &&
              dev(&h_, B * N_) && dev(&xn_, B * N_) && dev(&xc_, B * N_) && dev(&dyn_, B * 640) &&
              dev(&q_, B * NH_ * HD_) && dev(&qn_, B * NH_ * HD_) && dev(&k_, B * NKV_ * HD_) && dev(&v_, B * NKV_ * HD_) &&
              dev(&kblk_, B * NKV_ * HD_) && dev(&ao_, B * NH_ * HD_) && dev(&o_, B * N_) && dev(&gate_, B * I_) && dev(&up_, B * I_) &&
              dev(&mlp_, B * N_) && dev(&part_, (size_t) kernels::kDf2MaxChunks * 8 * 32 * 130) && dev(&fn_, B * N_) &&
              dev(&topval_, kDrafts * kernels::kDf2TopK) && dev(&toptok_, kDrafts * kernels::kDf2TopK) &&
              dev(&hsel_, kDrafts * rank_) && dev(&topscratch_, (size_t) kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2);
    ok = ok && dev(&tag_, (size_t) kRing);
    for (int l = 0; ok && l < L_; ++l) ok = dev(&kring_[l], (size_t) kRing * NKV_ * HD_) && dev(&vring_[l], (size_t) kRing * NKV_ * HD_);
    if (!ok) { err = "dflash2: the drafter's buffers do not fit in VRAM"; return false; }
    void* hd = nullptr;
    void* dd = nullptr;
    if (!mapped(32 * 4, &hd, &dd)) { err = "dflash2: mapped staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    if (!mapped(64 * 4, &hd, &dd)) { err = "dflash2: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    out_tok_ = (int32_t*) dd;            // the select kernel writes the 7 picks here (host-visible) ...
    out_prob_ = (float*) dd + 16;        // ... and their probabilities at +16 ints
    rt_blk_ = rt_ctx_ + B * 128;
    cudaMemset(rt_ctx_, 0, 2 * B * 128 * 4);
    kernels::df2_rope_inv(theta_, rope_inv_, nullptr);
    cudaMemset(tag_, 0xff, (size_t) kRing * 8);   // -1: no slot holds a context row yet
    for (int l = 0; l < L_; ++l) { cudaMemset(kring_[l], 0, (size_t) kRing * NKV_ * HD_ * 4); cudaMemset(vring_[l], 0, (size_t) kRing * NKV_ * HD_ * 4); }
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool Dflash2Drafter::load(const std::string& dir, int device, std::string& err) {
    device_ = device;
    const OnDevice on_device(device_);
    // the geometry and the DFlash2 block config
    Cfg cfg;
    try {
        cfg = read_cfg(dir);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    N_ = cfg.hidden; L_ = cfg.layers; NH_ = cfg.heads; NKV_ = cfg.kv_heads; HD_ = cfg.head_dim; I_ = cfg.inter;
    window_ = cfg.window; group_ = cfg.conv_group; rank_ = cfg.rank; mask_token_ = cfg.mask_token;
    theta_ = cfg.theta; eps_ = cfg.eps; vocab_ = cfg.vocab; taps_ = cfg.taps;
    if (NH_ != 32 || NKV_ != 8 || HD_ != 128 || rank_ != 256 || N_ != 2560 || L_ != 5 || I_ != 7680 ||
        cfg.conv_kernel != 2 || cfg.block != 8 || cfg.top_k != kernels::kDf2TopK || taps_.size() != 5 ||
        window_ + 16 > kRing) {
        err = "dflash2: the checkpoint's shape is not the Flash-Next drafter this engine was written for";
        return false;
    }
    if (!strata::kernels::exl3_dense_mr_available()) {
        err = "dflash2: this build has no gfx11 EXL3 dense GEMV (the compressed drafter needs it; build for gfx1100-class HIP)";
        return false;
    }
    // the weights: one safetensors file, three storage forms
    std::unique_ptr<strata::SafetensorsFile> st;
    try {
        st = std::make_unique<strata::SafetensorsFile>(dir + "/model.safetensors");
    } catch (const std::exception& e) {
        err = std::string("dflash2: ") + e.what();
        return false;
    }
    struct Want {
        std::string name;
        int kind;   // 0 = EXL3 group, 1 = raw F16 kept native, 2 = widened to f32 (norms, conv base kernels)
    };
    std::vector<Want> wants;
    wants.push_back({"fc", 0});
    for (int l = 0; l < L_; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        for (const char* n : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                              "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"})
            wants.push_back({p + n, 0});
        for (const char* n : {"attention_conv.kernel_projection", "mlp_conv.kernel_projection"})
            wants.push_back({p + n + std::string(".weight"), 1});
        for (const char* n : {"input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"})
            wants.push_back({p + n + std::string(".weight"), 2});
        wants.push_back({p + "attention_conv.base_kernel", 2});
        wants.push_back({p + "mlp_conv.base_kernel", 2});
    }
    wants.push_back({"candidate_selector.hidden_projection.weight", 1});
    wants.push_back({"candidate_selector.predecessor_codebook.weight", 1});
    wants.push_back({"candidate_selector.successor_codebook.weight", 1});
    wants.push_back({"hidden_norm.weight", 2});
    wants.push_back({"norm.weight", 2});

    // ---- the checkpoint contract, checked BEFORE anything is uploaded: this engine runs exactly the
    // Flash-Next DFlash2 drafter's shapes (the geometry asserts above fix the model dims, so the per-tensor
    // expectations below are numbers, not guesses).  A tensor that exists but does not match its role's
    // shape/dtype is refused - a name match alone would stage bytes the kernels would read wrongly.
    {
        auto want_shape = [&](const std::string& name, const std::vector<int64_t>& dims, const char* dtype,
                              std::string& why) -> bool {
            const strata::StTensor* t = st->find(name);
            if (t == nullptr) { why = name + " is missing"; return false; }
            if (t->dtype != dtype || t->shape != dims) {
                why = name + " must be " + dtype + " [" + [&] {
                    std::string s;
                    for (size_t i = 0; i < dims.size(); ++i) s += std::to_string(dims[i]) + (i + 1 < dims.size() ? "," : "");
                    return s;
                }() + "], found " + t->dtype + " [" + [&] {
                    std::string s;
                    for (size_t i = 0; i < t->shape.size(); ++i) s += std::to_string(t->shape[i]) + (i + 1 < t->shape.size() ? "," : "");
                    return s;
                }() + "]";
                return false;
            }
            return true;
        };
        // the config's own facts: the exact tap set, the exact window and group, a mask token inside the
        // vocabulary and the Flash-Next vocabulary size
        const std::vector<int> want_taps = {5, 15, 25, 35, 45};
        if (taps_ != want_taps) { err = "dflash2: dflash_config.target_layer_ids must be 5,15,25,35,45 (the Flash-Next drafter's taps)"; return false; }
        if (window_ != 2048) { err = "dflash2: sliding_window must be 2048"; return false; }
        if (group_ != 16) { err = "dflash2: dflash_config.conv_group_size must be 16"; return false; }
        if (mask_token_ < 0 || (int64_t) mask_token_ >= vocab_) { err = "dflash2: dflash_config.mask_token_id is outside the vocabulary"; return false; }
        if (vocab_ != 248320) { err = "dflash2: vocab_size must be 248320 (Qwen3.8-Flash-Next)"; return false; }
        // every linear's trellis must be exactly its role's [in/16, out/16, 16*K] with integer K = 1..8 and
        // F16 suh[in] / svh[out]; the mul1 marker selects the codebook the kernels hard-code
        auto want_linear = [&](const std::string& base, int64_t n_in, int64_t n_out) -> bool {
            const strata::StTensor* tr = st->find(base + ".trellis");
            if (tr == nullptr || tr->shape.size() != 3 || tr->dtype != "I16" || tr->shape[0] != n_in / 16 ||
                tr->shape[1] != n_out / 16 || tr->shape[2] % 16 != 0 || tr->shape[2] < 16 || tr->shape[2] > 128) {
                err = "dflash2: " + base + ".trellis must be I16 [" + std::to_string(n_in / 16) + "," +
                      std::to_string(n_out / 16) + ",16*K] with integer K = 1..8";
                return false;
            }
            const strata::StTensor* su = st->find(base + ".suh");
            const strata::StTensor* sv = st->find(base + ".svh");
            if (su == nullptr || su->dtype != "F16" || su->shape != std::vector<int64_t>{n_in} ||
                sv == nullptr || sv->dtype != "F16" || sv->shape != std::vector<int64_t>{n_out}) {
                err = "dflash2: " + base + " needs F16 suh[" + std::to_string(n_in) + "] and svh[" + std::to_string(n_out) + "]";
                return false;
            }
            if (st->find(base + ".mul1") == nullptr) { err = "dflash2: " + base + ".mul1 (the codebook marker) is missing"; return false; }
            return true;
        };
        const int64_t qo = (int64_t) NH_ * HD_, kv = (int64_t) NKV_ * HD_;
        if (!want_linear("fc", (int64_t) taps_.size() * N_, N_)) return false;
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            if (!want_linear(p + "self_attn.q_proj", N_, qo) || !want_linear(p + "self_attn.k_proj", N_, kv) ||
                !want_linear(p + "self_attn.v_proj", N_, kv) || !want_linear(p + "self_attn.o_proj", qo, N_) ||
                !want_linear(p + "mlp.gate_proj", N_, I_) || !want_linear(p + "mlp.up_proj", N_, I_) ||
                !want_linear(p + "mlp.down_proj", I_, N_))
                return false;
            // the raw tensors: the convs' dynamic-kernel projections (640 = 2 convs x 2 taps x 160 groups),
            // the base kernels ([prepare|finish][tap][channel]), the norms
            if (!want_shape(p + "attention_conv.kernel_projection.weight", {2 * 2 * (N_ / group_), N_}, "F16", err) ||
                !want_shape(p + "mlp_conv.kernel_projection.weight", {2 * 2 * (N_ / group_), N_}, "F16", err))
                return false;
            if (!want_shape(p + "attention_conv.base_kernel", {2, 2, N_}, "F16", err) ||
                !want_shape(p + "mlp_conv.base_kernel", {2, 2, N_}, "F16", err))
                return false;
            if (!want_shape(p + "input_layernorm.weight", {N_}, "BF16", err) ||
                !want_shape(p + "post_attention_layernorm.weight", {N_}, "BF16", err) ||
                !want_shape(p + "self_attn.q_norm.weight", {HD_}, "BF16", err) ||
                !want_shape(p + "self_attn.k_norm.weight", {HD_}, "BF16", err))
                return false;
        }
        if (!want_shape("candidate_selector.hidden_projection.weight", {(int64_t) rank_, N_}, "F16", err) ||
            !want_shape("candidate_selector.predecessor_codebook.weight", {vocab_, (int64_t) rank_}, "F16", err) ||
            !want_shape("candidate_selector.successor_codebook.weight", {vocab_, (int64_t) rank_}, "F16", err))
            return false;
        if (!want_shape("hidden_norm.weight", {N_}, "BF16", err) || !want_shape("norm.weight", {N_}, "BF16", err)) return false;
    }

    // the arena layout: every piece 256-byte aligned
    struct Piece {
        const strata::StTensor* t;
        int kind;
        uint64_t off;
        uint64_t bytes;
        std::string name;
    };
    std::vector<Piece> pieces;
    uint64_t total = 0;
    for (const Want& w : wants) {
        if (w.kind == 0) {
            for (const char* s : {".trellis", ".suh", ".svh", ".mul1"}) {
                const strata::StTensor* t = st->find(w.name + s);
                if (t == nullptr) { err = "dflash2: " + w.name + s + " is missing"; return false; }
                const uint64_t b = (t->nbytes() + 255) & ~(uint64_t) 255;
                pieces.push_back({t, 0, total, b, w.name + s});
                total += b;
            }
        } else {
            const strata::StTensor* t = st->find(w.name);
            if (t == nullptr) { err = "dflash2: " + w.name + " is missing"; return false; }
            const uint64_t b = ((w.kind == 2 ? t->nbytes() * 2 : t->nbytes()) + 255) & ~(uint64_t) 255;
            pieces.push_back({t, w.kind, total, b, w.name});
            total += b;
        }
    }
    if (cudaMalloc((void**) &blob_, total) != cudaSuccess) {
        err = "dflash2: the drafter's weights do not fit in VRAM (" + std::to_string(total >> 20) + " MiB)";
        return false;
    }
    vram_ += total;
    blob_bytes_ = total;
    // upload: EXL3 and raw F16 straight through, the f32 tensors widened on the host first (bf16 by the exact
    // shift, f16 by the exact widening - the checkpoint's values, only wider storage)
    std::vector<float> widen;
    for (const Piece& p : pieces) {
        if (p.kind == 2) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(st->data(*p.t));
            const bool is_bf16 = p.t->dtype == "BF16";
            if (p.t->dtype != "BF16" && p.t->dtype != "F16") { err = "dflash2: " + p.name + " is not 16-bit"; return false; }
            widen.resize(p.t->nelem());
            for (size_t i = 0; i < widen.size(); ++i) widen[i] = is_bf16 ? bf16_to_f32(src[i]) : f16_to_f32(src[i]);
            if (cudaMemcpy(blob_ + p.off, widen.data(), p.t->nelem() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: weight upload failed";
                return false;
            }
        } else if (cudaMemcpy(blob_ + p.off, st->data(*p.t), p.t->nbytes(), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: weight upload failed";
            return false;
        }
    }
    // record the tensors in the lookup form the forward uses
    auto piece_off = [&](const std::string& name) -> const Piece* {
        for (const Piece& p : pieces)
            if (p.name == name) return &p;
        return nullptr;
    };
    for (const Want& w : wants) {
        if (w.kind != 0) continue;
        Linear lg;
        const Piece* tr = piece_off(w.name + ".trellis");
        const Piece* su = piece_off(w.name + ".suh");
        const Piece* sv = piece_off(w.name + ".svh");
        if (tr->t->shape.size() != 3 || tr->t->dtype != "I16") { err = "dflash2: " + w.name + ".trellis is not I16 [in/16,out/16,16*K]"; return false; }
        lg.trellis = reinterpret_cast<const uint16_t*>(blob_ + tr->off);
        lg.suh = reinterpret_cast<const uint16_t*>(blob_ + su->off);
        lg.svh = reinterpret_cast<const uint16_t*>(blob_ + sv->off);
        lg.ki = (int) tr->t->shape[0];
        lg.nj = (int) tr->t->shape[1];
        const int words = (int) tr->t->shape[2];
        if (words % 16 != 0 || words / 16 < 1 || words / 16 > 8) {
            err = "dflash2: " + w.name + " is not an integer-K trellis (K = 1..8; the multirow decode core has no half-integer expression)";
            return false;
        }
        if (su->t->dtype != "F16" || sv->t->dtype != "F16" || (int64_t) su->t->shape[0] != (int64_t) lg.ki * 16 ||
            (int64_t) sv->t->shape[0] != (int64_t) lg.nj * 16) {
            err = "dflash2: " + w.name + " needs F16 suh[in] and svh[out]";
            return false;
        }
        const strata::StTensor* mk = st->find(w.name + ".mul1");
        if (mk == nullptr) { err = "dflash2: " + w.name + ".mul1 (the codebook marker) is missing"; return false; }
        linears_.push_back(lg);
        names_.push_back(w.name);
        lin_bits_.push_back(words / 16);
    }
    for (const Want& w : wants) {
        if (w.kind == 0) continue;
        Raw16 r;
        const Piece* p = piece_off(w.name);
        r.w = reinterpret_cast<const uint16_t*>(blob_ + p->off);
        r.rows = w.kind == 2 ? (int64_t) p->t->nelem() : p->t->shape.front();
        r.cols = w.kind == 2 ? 1 : p->t->shape.back();
        raws_.push_back(r);
        raw_names_.push_back(w.name);
    }
    if (std::getenv("STRATA_DF2_DEBUG") != nullptr) {   // diagnostics: the staged pointers, against the blob's bounds
        for (size_t i = 0; i < raw_names_.size(); ++i)
            std::fprintf(stderr, "df2 raw %-52s w=%p rows %lld cols %lld (end %p, blob %p..%p)\n", raw_names_[i].c_str(),
                         (void*) raws_[i].w, (long long) raws_[i].rows, (long long) raws_[i].cols,
                         (void*) (raws_[i].w + (size_t) raws_[i].rows * (size_t) (raws_[i].cols == 1 ? 1 : raws_[i].cols)),
                         (void*) blob_, (void*) (blob_ + blob_bytes_));
        for (size_t i = 0; i < names_.size(); ++i)
            std::fprintf(stderr, "df2 lin %-52s trellis=%p ki %d nj %d bits %d\n", names_[i].c_str(), (void*) linears_[i].trellis,
                         linears_[i].ki, linears_[i].nj, lin_bits_[i]);
    }
    // the EXL3 workspaces this drafter's shapes need, BEFORE any graph capture (a lazy cudaMalloc inside a
    // capture is fatal; generate.cpp does the same for the target's shapes)
    for (size_t i = 0; i < linears_.size(); ++i) {
        strata::kernels::exl3_gemv_reserve((int64_t) linears_[i].ki * 16, (int64_t) linears_[i].nj * 16);
        strata::kernels::exl3_dense_mr_reserve_pair_shape(head_exl3_slot_, linears_[i].ki, linears_[i].nj, 64);
    }
    if (!make_streams(err)) return false;
    const auto t0 = Clock::now();
    if (!alloc(err)) return false;
    std::fprintf(stderr, "strata dflash2: drafter loaded from %s: %lld MiB of weights (%d EXL3 linears, direct "
                         "trellis decode), buffers %.0f MiB, in %.1f s\n", dir.c_str(), (long long) (total >> 20),
                 (int) linears_.size(), (double) (vram_ - total) / 1048576.0, ms_since(t0) / 1000.0);
    return true;
}

bool Dflash2Drafter::bind(const WeightTable& wt, const NativeHead* head, std::string& err) {
    const OnDevice on_device(device_);
    // the embedding: the target's own table, gathered row by row (the EXL3 target stages it dense 16-bit)
    const WeightRef* we = wt.find("token_embd.weight");
    if (we == nullptr || we->data == nullptr || (we->kind != WeightKind::Bf16InF32 && we->kind != WeightKind::F16InF32)) {
        err = "dflash2: the target's token_embd.weight is missing or not a 16-bit table";
        return false;
    }
    embd_ = (const uint16_t*) we->data;
    embd_vocab_ = we->ne1;
    embd_bf16_ = we->kind == WeightKind::Bf16InF32;
    if ((int64_t) we->ne0 != N_) { err = "dflash2: the target's embedding width differs from the drafter's"; return false; }
    // the embedding must cover everything the drafter gathers: the block's anchor rows (any committed
    // token the engine feeds) and the 7 mask rows (mask_token_).  The top-k's head rows cover the rest.
    if (embd_vocab_ < vocab_ || (int64_t) mask_token_ >= embd_vocab_) {
        err = "dflash2: the target's embedding covers " + std::to_string(embd_vocab_) + " rows, the drafter needs " +
              std::to_string(vocab_) + " (including its mask token)";
        return false;
    }
    // the head, exactly as the engine already holds it: the borrowed Q8_0 native head, or the trellis head
    if (head != nullptr && head->loaded()) {
        head_ = head;
        n_dvocab_ = (int64_t) (head->weight_bytes() / (uint64_t) head->row_bytes());
    } else {
        const WeightRef* wo = wt.find("output.weight");
        if (wo == nullptr || wo->exl3 == nullptr) {
            err = "dflash2: the target has neither a native output head nor an EXL3 output.weight to share";
            return false;
        }
        head_exl3_ = wo->exl3;
        const auto* m = (const strata::kernels::Exl3Mat*) head_exl3_;
        n_dvocab_ = (int64_t) m->nj * 16;
        strata::kernels::exl3_gemv_reserve((int64_t) m->ki * 16, (int64_t) m->nj * 16);
        strata::kernels::exl3_dense_mr_reserve_shape(head_exl3_slot_, m->ki, m->nj);
    }
    if (n_dvocab_ != vocab_) {
        err = "dflash2: the target's head has " + std::to_string(n_dvocab_) + " rows, the drafter expects " + std::to_string(vocab_);
        return false;
    }
    if ((n_dvocab_ + kernels::kDf2TopBlocks - 1) / kernels::kDf2TopBlocks > 4096) { err = "dflash2: the head has too many rows for the top-k"; return false; }
    if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "dflash2: the draft logits do not fit"; return false; }
    vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
    if (head_ != nullptr) {
        if (cudaMalloc((void**) &xq_, strata::kernels::native_q8_1_bytes(N_, kDrafts) + 4096) != cudaSuccess ||
            cudaMalloc((void**) &xil_, strata::kernels::native_q8_1_il_bytes(N_, kDrafts) + 4096) != cudaSuccess) {
            err = "dflash2: the head's activation scratch does not fit";
            return false;
        }
        vram_ += 2 * (strata::kernels::native_q8_1_bytes(N_, kDrafts) + 4096);
    }
    bound_ = true;
    std::fprintf(stderr, "strata dflash2: bound to the target's embedding and %s (%lld rows, shared, no copy); "
                         "drafter %.0f MiB of VRAM total\n", head_ != nullptr ? "native output head" : "EXL3 trellis head",
                 (long long) n_dvocab_, (double) vram_ / 1048576.0);
    return true;
}

void Dflash2Drafter::gemv_exl3(const Linear& m, const float* x, float* y, int rows, cudaStream_t cs) {
    const int bits = lin_bits_[&m - linears_.data()];
    strata::kernels::exl3_dense_gemv_multi(head_exl3_slot_, x, (long) m.ki * 16, m.trellis, m.suh, m.svh, m.ki, m.nj,
                                           bits, 2 /* mul1 */, rows, y, (long) m.nj * 16, cs, 0);
}

void Dflash2Drafter::gemv_exl3_pair(const Linear& a, const Linear& b, const float* x, float* ya, float* yb,
                                    int rows, cudaStream_t cs, bool fuse_swiglu) {
    const int bits_a = lin_bits_[&a - linears_.data()];
    const int bits_b = lin_bits_[&b - linears_.data()];
    if (bits_a == bits_b && a.ki == b.ki && a.nj == b.nj) {
        strata::kernels::exl3_dense_gemv_pair_multi(
            head_exl3_slot_, x, (long) a.ki * 16,
            a.trellis, a.suh, a.svh, b.trellis, b.suh, b.svh,
            a.ki, a.nj, bits_a, 2 /* mul1 */, rows,
            ya, (long) a.nj * 16, yb, (long) b.nj * 16, cs, fuse_swiglu, 0);
        return;
    }
    gemv_exl3(a, x, ya, rows, cs);
    gemv_exl3(b, x, yb, rows, cs);
    if (fuse_swiglu) kernels::df2_swiglu(ya, yb, ya, rows, a.nj * 16, cs);
}

bool Dflash2Drafter::record_kv(int n, cudaStream_t cs, const float* hctx, const int32_t* pos, std::string& err) {
    using namespace kernels;
    try {
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            gemv_exl3_pair(lin(p + "self_attn.k_proj"), lin(p + "self_attn.v_proj"), hctx, kc_, vc_, n, cs);
            df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, kring_[l], vring_[l], kRing, n, NKV_, eps_, cs,
                        tag_, d_meta_ + 18);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_context(const float* taps, int n, cudaStream_t cs, std::string& err) {
    using namespace kernels;
    if (skip_part("ctx")) return true;
    try {
        const int tap_n = (int) taps_.size() * N_;
        df2_rope_table_inv(d_meta_ + 0, n, rope_inv_, rt_ctx_, cs);
        gemv_exl3(lin("fc"), taps, fcy_, n, cs);   // taps rows are 5 * n_embd wide, fc's input width
        df2_rms(fcy_, f32("hidden_norm.weight"), hctx_, n, N_, eps_, cs);
        if (!record_kv(n, cs, hctx_, d_meta_ + 0, err)) return false;
        (void) tap_n;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_block(cudaStream_t cs, std::string& err) {
    using namespace kernels;
    try {
        const int B = kRows;
        df2_rope_table_inv(d_meta_ + 8, B, rope_inv_, rt_blk_, cs);
        strata::kernels::exl3_embed_gather_rows(embd_, N_, embd_vocab_, embd_bf16_, d_meta_ + 24, B, h_, cs);
        df2_rms(h_, f32("layers.0.input_layernorm.weight"), xn_, B, N_, eps_, cs);
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const Raw16& akp = raw16(p + "attention_conv.kernel_projection.weight");
            const Raw16& mkp = raw16(p + "mlp_conv.kernel_projection.weight");
            if (!skip_part("tiny")) df2_f16_gemv(xn_, N_, akp.w, dyn_, 640, (int) akp.cols, (int) akp.rows, B, cs);   // the attention convs' dynamic kernels (rows = the 640 outputs)
            if (!skip_part("small")) df2_conv(xn_, dyn_, 640, base_a, nullptr, xc_, B, N_, group_, cs);
            if (!skip_part("qkvo")) {
                gemv_exl3(lin(p + "self_attn.q_proj"), xc_, q_, B, cs);
                gemv_exl3_pair(lin(p + "self_attn.k_proj"), lin(p + "self_attn.v_proj"), xc_, k_, v_, B, cs);
            }
            if (!skip_part("small")) df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_, kblk_, B,
                             NH_, NKV_, eps_, cs);
            if (!skip_part("attn")) df2_attention(qn_, kring_[l], vring_[l], kblk_, v_, d_meta_ + 17, kRing, window_, part_, ao_, cs, tag_, d_meta_ + 18);
            if (!skip_part("qkvo")) gemv_exl3(lin(p + "self_attn.o_proj"), ao_, o_, B, cs);
            if (!skip_part("small")) df2_conv_rms(o_, dyn_ + 320, 640, base_a + 2 * N_, h_, f32(p + "post_attention_layernorm.weight"), xn_, B, N_, group_,
                         eps_, cs);
            if (!skip_part("tiny")) df2_f16_gemv(xn_, N_, mkp.w, dyn_, 640, (int) mkp.cols, (int) mkp.rows, B, cs);   // the mlp convs' dynamic kernels
            if (!skip_part("small")) df2_conv(xn_, dyn_, 640, base_m, nullptr, xc_, B, N_, group_, cs);
            if (!skip_part("mlp")) {
                if (!skip_part("small")) {
                    gemv_exl3_pair(lin(p + "mlp.gate_proj"), lin(p + "mlp.up_proj"), xc_, gate_, up_, B, cs, /*fuse_swiglu=*/true);
                } else {
                    gemv_exl3_pair(lin(p + "mlp.gate_proj"), lin(p + "mlp.up_proj"), xc_, gate_, up_, B, cs, false);
                }
            } else if (!skip_part("small")) {
                df2_swiglu(gate_, up_, gate_, B, I_, cs);   // elementwise: safe in place
            }
            if (!skip_part("mlp")) gemv_exl3(lin(p + "mlp.down_proj"), gate_, mlp_, B, cs);
            // the next layer's input norm, or after the last layer the final norm (-> fn_, the head and selector read rows 1..7)
            const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            df2_conv_rms(mlp_, dyn_ + 320, 640, base_m + 2 * N_, h_, f32(next_gamma), l + 1 < L_ ? xn_ : fn_, B, N_, group_, eps_, cs);
        }
        // the selector's projection (raw F16) and the head over the whole vocabulary, both on rows 1..7
        if (!skip_part("sel")) {
            const Raw16& hp = raw16("candidate_selector.hidden_projection.weight");
            df2_f16_gemv(fn_ + N_, N_, hp.w, hsel_, rank_, (int) hp.cols, (int) hp.rows, ndraft_, cs);
        }
        if (skip_part("headgemv")) {
        } else if (head_ != nullptr) {
            // upstream's head path: the target's own native head, q8_1 activations of the drafter's rows
            static const bool il_on = [] { const char* e = std::getenv("STRATA_DF2_HEAD_IL"); return !(e && e[0] == '0'); }();
            strata::kernels::native_quantize_q8_1(fn_ + N_, xq_, N_, ndraft_, cs);
            if (il_on && strata::kernels::native_mmvq_il_supported(head_->type(), ndraft_, (int) n_dvocab_)) {
                strata::kernels::native_q8_1_interleave(xq_, xil_, N_, ndraft_, cs);
                strata::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, logits_, N_, (int) n_dvocab_, ndraft_, cs);
            } else {
                strata::kernels::native_mmvq(head_->type(), head_->weights(), xq_, logits_, N_, (int) n_dvocab_, ndraft_, cs);
            }
        } else {
            const auto* m = (const strata::kernels::Exl3Mat*) head_exl3_;
            strata::kernels::exl3_dense_gemv_multi(head_exl3_slot_, fn_ + N_, N_, m->trellis, m->suh, m->svh, m->ki, m->nj,
                                                   m->bits, m->cb, ndraft_, logits_, (long) n_dvocab_, cs, m->frac);
        }
        if (!skip_part("head")) {
            df2_topk(logits_, (int) n_dvocab_, nullptr, ndraft_, topscratch_, topval_, toptok_, cs);
            df2_select(hsel_, topval_, toptok_, raw16("candidate_selector.predecessor_codebook.weight").w,
                       raw16("candidate_selector.successor_codebook.weight").w, rank_, ndraft_, d_meta_ + 16, out_tok_, out_prob_, cs);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::capture(int n, const float* taps, std::string& err) {
    if (exec_[n]) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2: begin capture"; return false; }
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    kernels::df2_rope_table_inv(d_meta_, 16, rope_inv_, rt_ctx_, cs_);   // the context rows' and the block rows' tables in one launch
    bool ok = record_context(taps, n, cs_, err);
    if (ok) ok = record_block(cs_, err);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    if (ce != cudaSuccess || cudaGraphInstantiate(&exec_[n], graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("dflash2: capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    cudaGraphUpload(exec_[n], cs_);
    cudaStreamSynchronize(cs_);
    return true;
}

bool Dflash2Drafter::prepare(const float* taps, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (int i = 0; i < 8; ++i) h_meta_[i] = i;
    for (int n = 1; n <= kRows; ++n)
        if (!capture(n, taps, err)) return false;
    graph_taps_ = taps;
    std::fprintf(stderr, "strata dflash2: graphs captured in %.0f ms\n", ms_since(t0));
    return true;
}

void Dflash2Drafter::set_max_drafts(int n) {
    n = std::max(1, std::min(n, (int) kDrafts));
    if (n == ndraft_) return;
    const OnDevice on_device(device_);
    cudaDeviceSynchronize();
    for (auto& e : exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    graph_taps_ = nullptr;
    ndraft_ = n;
}

void Dflash2Drafter::invalidate_ring() {
    ++epoch_;
    ring_hi_ = 0;
}

void Dflash2Drafter::reset() {
    hist_.clear();
    invalidate_ring();
}

bool Dflash2Drafter::begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold) {
    // upstream's pre-log rule, EXTENDED one line for the no-ring-log first cut: the ring starts over
    // whenever THIS request does not continue exactly where the recorded history ends - a new
    // unrelated conversation (an empty or divergent prefix over a nonempty ring), a rewind, or a
    // resumed prefix the history no longer covers.  The drafts are then poor until the window
    // refills, never wrong (the target's verify window decides every token).
    //
    // Why an invalidated ring cannot leak a row of another conversation: invalidate_ring() bumps the
    // epoch, and the attention's tag check masks every slot whose stamp is not (current epoch,
    // expected position).  The prompt path feeds taps for [max(0, n - 2047), n) (the on_taps filter
    // in generate.cpp; a short new part read through windows instead is fed row by row by each
    // draft round's context update), so every window position the first drafts read is either
    // written this request or masked; rows at positions >= s are never read as context (the block's
    // own keys live outside the ring).
    resume = std::max<int64_t>(0, std::min(resume, n));
    if (cold) *cold = false;
    int64_t lcp = 0;
    const int64_t lim = std::min<int64_t>((int64_t) hist_.size(), resume);
    while (lcp < lim && hist_[(size_t) lcp] == ids[lcp]) ++lcp;
    const bool stale = ring_hi_ > 0 && (lcp < resume || lcp < (int64_t) hist_.size());
    if (stale) invalidate_ring();
    if (cold) *cold = stale;
    hist_.assign(ids, ids + resume);
    return true;
}

void Dflash2Drafter::note_rows(const int32_t* toks, int64_t n, int64_t pos0) {
    if (pos0 < 0) return;
    if ((int64_t) hist_.size() > pos0) hist_.resize((size_t) pos0);
    if ((int64_t) hist_.size() < pos0) return;   // a gap: the history stops being a prefix (begin_request starts over)
    hist_.insert(hist_.end(), toks, toks + n);
}

bool Dflash2Drafter::context(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    if (n <= 0) return true;
    const OnDevice on_device(device_);
    const int tap_n = (int) taps_.size() * N_;
    if (skip_part("ctx")) {
        ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
        return true;
    }
    // Alias idle `logits_` ([kDrafts * n_dvocab_] >= 1.73M floats) as a 64-row WMMA context scratch
    // (0 extra VRAM bytes) and enqueue all batches asynchronously with a single stream sync at the end.
    const size_t logits_cap = (size_t) kDrafts * (size_t) n_dvocab_;
    constexpr int kCtxBatch = 64;
    const size_t need_64 = (size_t) kCtxBatch * (2 * (size_t) N_ + 2 * (size_t) (NKV_ * HD_) + 128);
    if (logits_ != nullptr && logits_cap >= need_64) {
        float* fcy_b = logits_;
        float* hctx_b = fcy_b + (size_t) kCtxBatch * N_;
        float* kc_b = hctx_b + (size_t) kCtxBatch * N_;
        float* vc_b = kc_b + (size_t) kCtxBatch * NKV_ * HD_;
        float* rt_b = vc_b + (size_t) kCtxBatch * NKV_ * HD_;
        try {
            for (int64_t r0 = 0; r0 < n; r0 += kCtxBatch) {
                const int m = (int) std::min<int64_t>(kCtxBatch, n - r0);
                const int32_t base_pos = (int32_t) (pos0 + r0);
                kernels::df2_rope_table_inv_range(base_pos, m, rope_inv_, rt_b, cs_);
                gemv_exl3(lin("fc"), taps + (size_t) r0 * (size_t) tap_n, fcy_b, m, cs_);
                kernels::df2_rms(fcy_b, f32("hidden_norm.weight"), hctx_b, m, N_, eps_, cs_);
                for (int l = 0; l < L_; ++l) {
                    const std::string p = "layers." + std::to_string(l) + ".";
                    gemv_exl3_pair(lin(p + "self_attn.k_proj"), lin(p + "self_attn.v_proj"), hctx_b, kc_b, vc_b, m, cs_);
                    kernels::df2_kv_ring_range(kc_b, vc_b, f32(p + "self_attn.k_norm.weight"), base_pos, rt_b,
                                               kring_[l], vring_[l], kRing, m, NKV_, eps_, cs_, tag_, epoch_);
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
        return true;
    }

    for (int64_t r0 = 0; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t) (pos0 + r0 + i);
        h_meta_[18] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        if (!record_context(taps + (size_t) r0 * (size_t) tap_n, m, cs_, err)) return false;
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    }
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool Dflash2Drafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (n_new < 1 || n_new > kRows) { err = "dflash2: draft rows out of range"; return false; }
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    if (graph_taps_ != nullptr && graph_taps_ != taps) { err = "dflash2: the taps buffer moved after capture"; return false; }
    if (!exec_[n_new]) {
        // the staging must hold valid positions while the capture runs the (empty) kernels' parameter checks
        for (int i = 0; i < 8; ++i) h_meta_[i] = (int32_t) (pos0 + i);
        if (!capture(n_new, taps, err)) return false;
        graph_taps_ = taps;
    }
    static const bool no_graph = std::getenv("STRATA_DF2_NOGRAPH") != nullptr;   // diagnostics: the round without its graph
    if (!no_graph && !exec_[n_new]) { err = "dflash2: the round graph is missing"; return false; }
    const int64_t s = pos0 + n_new;
    for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + std::min(i, n_new - 1)); h_meta_[8 + i] = (int32_t) (s + i); }
    h_meta_[16] = anchor;
    h_meta_[18] = epoch_;
    h_meta_[17] = (int32_t) s;
    h_meta_[24] = anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = mask_token_;
    for (int i = 0; i < kDrafts; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (no_graph) {
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        if (!record_context(taps, n_new, cs_, err) || !record_block(cs_, err)) return false;
    } else if (cudaGraphLaunch(exec_[n_new], cs_) != cudaSuccess) {
        err = std::string("dflash2 draft: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2 draft: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int i = 0; i < ndraft_; ++i) {
        drafts[i] = ((volatile int32_t*) h_out_)[i];
        if (probs) probs[i] = ((volatile float*) h_out_)[16 + i];
    }
    static const bool dbg = std::getenv("STRATA_DF2_DEBUG") != nullptr;   // diagnostics: the round's pieces
    if (dbg) {
        std::vector<float> tap((size_t) n_new * taps_.size() * N_);
        cudaMemcpy(tap.data(), taps, tap.size() * 4, cudaMemcpyDeviceToHost);
        double tmax = 0;
        for (float v : tap) tmax = std::max<double>(tmax, std::fabs((double) v));
        std::vector<float> fin((size_t) kRows * N_);
        cudaMemcpy(fin.data(), fn_, fin.size() * 4, cudaMemcpyDeviceToHost);
        double fmax = 0;
        for (float v : fin) fmax = std::max<double>(fmax, std::fabs((double) v));
        std::vector<float> topv(kDrafts * kernels::kDf2TopK);
        std::vector<int32_t> topt(kDrafts * kernels::kDf2TopK);
        cudaMemcpy(topv.data(), topval_, topv.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(topt.data(), toptok_, topt.size() * 4, cudaMemcpyDeviceToHost);
        std::fprintf(stderr, "df2 dbg round %lld pos %lld n_new %d anchor %d: |taps| max %.4f |fn| max %.4f top0",
                     (long long) rounds, (long long) pos0, n_new, anchor, tmax, fmax);
        for (int i = 0; i < std::min(3, ndraft_); ++i)
            std::fprintf(stderr, " [%d %.4f]", topt[(size_t) i * kernels::kDf2TopK], topv[(size_t) i * kernels::kDf2TopK]);
        std::fprintf(stderr, " picks");
        for (int i = 0; i < std::min(3, ndraft_); ++i) std::fprintf(stderr, " %d", drafts[i]);
        std::fprintf(stderr, "\n");
    }
    ring_hi_ = std::max<int64_t>(ring_hi_, s);
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

}  // namespace strata::core
