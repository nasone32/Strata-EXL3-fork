#include "strata/artifact/exl3_band8_store.hpp"
#include "strata/artifact/exl3_resident.hpp"
#include "strata/kernels/exl3_peer_adapt.hpp"
#include "strata/artifact/exl3_model.hpp"
#include "strata/artifact/mimo_pack.hpp"
#include "strata/kernels/cpu/exl3_moe.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/exl3_experts.hpp"
#include "strata/kernels/exl3_peer.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/mimo/engine.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace k = strata::kernels;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (ok) { std::printf("PASS %s\n", what); return; }
    ++g_failures;
    std::printf("FAIL %s\n", what);
}

struct Tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

class Fixture {
public:
    fs::path dir;
    std::map<std::string, Tensor> tensors;
    uint32_t seed = 1;
    double wscale = 0.22;

    explicit Fixture(const fs::path& d) : dir(d) {}
    uint32_t rnd() { seed = seed * 1664525u + 1013904223u; return seed >> 8; }
    uint16_t rnd16() { return (uint16_t)(rnd() >> 8); }

    void bytes16(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
                 const std::vector<uint16_t>& v) {
        Tensor& t = tensors[name];
        t.dtype = dtype;
        t.shape = shape;
        t.bytes.resize(v.size() * 2);
        std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
    }
    void exl3(const std::string& base, int ki, int nj, int k2) {
        const int words = 8 * k2;
        std::vector<uint16_t> tr((size_t)ki * nj * words);
        for (auto& w : tr) w = rnd16();
        bytes16(base + ".trellis", "I16", {ki, nj, words}, tr);
        std::vector<uint16_t> suh((size_t)ki * 16), svh((size_t)nj * 16);
        for (auto& s : suh) s = k::f16_from_f32((float)(wscale * (0.5 + (rnd() % 1000) / 2000.0)));
        for (auto& s : svh) s = k::f16_from_f32((float)(wscale * (0.5 + (rnd() % 1000) / 2000.0)));
        bytes16(base + ".suh", "F16", {ki * 16}, suh);
        bytes16(base + ".svh", "F16", {nj * 16}, svh);
        Tensor& m = tensors[base + ".mul1"];
        m.dtype = "I8";
        m.shape = {1};
        m.bytes = {1};
    }
    void f32(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& v) {
        Tensor& t = tensors[name];
        t.dtype = "F32";
        t.shape = shape;
        t.bytes.resize(v.size() * 4);
        std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
    }

    void write() const {
        fs::create_directories(dir);
        const std::string shard = "model-00001-of-00001.safetensors";
        std::string body;
        std::string header = "{";
        bool first = true;
        for (const auto& [name, t] : tensors) {
            const size_t begin = body.size(), end = begin + t.bytes.size();
            std::string shape = "[";
            for (size_t d = 0; d < t.shape.size(); ++d)
                shape += (d ? "," : "") + std::to_string(t.shape[d]);
            shape += "]";
            if (!first) header += ",";
            first = false;
            header += "\"" + name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":" + shape +
                      ",\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(end) + "]}";
            body.append((const char*)t.bytes.data(), t.bytes.size());
        }
        header += "}";
        {
            std::ofstream out((dir / shard).string(), std::ios::binary);
            uint64_t n = header.size();
            out.write((const char*)&n, 8);
            out.write(header.data(), (std::streamsize)n);
            out.write(body.data(), (std::streamsize)body.size());
        }
        std::string map;
        size_t i = 0;
        for (const auto& [name, t] : tensors) {
            (void)t;
            map += std::string(i ? "," : "") + "\"" + name + "\":\"" + shard + "\"";
            ++i;
        }
        std::ofstream out((dir / "model.safetensors.index.json").string());
        out << "{\"metadata\":{\"total_size\":0},\"weight_map\":{" << map << "}}\n";
    }
};

std::string mini_config() {
    return "{\"model_type\":\"mimo_v2\",\"hidden_size\":128,\"num_hidden_layers\":2,\"vocab_size\":256,"
           "\"layernorm_epsilon\":1e-6,\"num_attention_heads\":8,\"head_dim\":32,\"v_head_dim\":32,"
           "\"partial_rotary_factor\":0.5,\"num_key_value_heads\":4,\"swa_num_key_value_heads\":8,"
           "\"sliding_window\":8,\"rope_theta\":1e7,\"swa_rope_theta\":1e4,\"attention_value_scale\":0.707,"
           "\"n_routed_experts\":4,\"num_experts_per_tok\":2,\"moe_intermediate_size\":128,"
           "\"intermediate_size\":128,\"routed_scaling_factor\":1.0,\"norm_topk_prob\":true,"
           "\"scoring_func\":\"sigmoid\",\"topk_method\":\"noaux_tc\",\"num_nextn_predict_layers\":1,"
           "\"hybrid_layer_pattern\":[0,1],\"moe_layer_freq\":[0,1]}";
}

void build_fixture(const fs::path& dir, double wscale) {
    Fixture fx(dir);
    fx.wscale = wscale;
    const int E = 128, QK = 256, KV0 = 4 * 32, KV1 = 8 * 32, VD = 8 * 32;
    {
        std::vector<uint16_t> emb((size_t)256 * E);
        for (auto& e : emb) e = (uint16_t)(0x3f80 ^ (fx.rnd() & 0xff));
        fx.bytes16("model.embed_tokens.weight", "BF16", {256, E}, emb);
        fx.exl3("lm_head", E / 16, 256 / 16, 8);
        std::vector<float> norm(E);
        for (auto& n : norm) n = 0.9f + (fx.rnd() % 100) / 1000.0f;
        fx.f32("model.norm.weight", {E}, norm);
    }
    {
        const std::string p = "model.layers.0.";
        fx.exl3(p + "self_attn.q_proj", E / 16, QK / 16, 5);
        fx.exl3(p + "self_attn.k_proj", E / 16, KV0 / 16, 5);
        fx.exl3(p + "self_attn.v_proj", E / 16, KV0 / 16, 5);
        fx.exl3(p + "self_attn.o_proj", VD / 16, E / 16, 5);
        std::vector<float> norm(E);
        for (auto& n : norm) n = 1.0f + (fx.rnd() % 100) / 1000.0f;
        fx.f32(p + "input_layernorm.weight", {E}, norm);
        for (auto& n : norm) n = 1.0f + (fx.rnd() % 100) / 1000.0f;
        fx.f32(p + "post_attention_layernorm.weight", {E}, norm);
        fx.exl3(p + "mlp.gate_proj", E / 16, 128 / 16, 8);
        fx.exl3(p + "mlp.up_proj", E / 16, 128 / 16, 8);
        fx.exl3(p + "mlp.down_proj", 128 / 16, E / 16, 8);
    }
    {
        const std::string p = "model.layers.1.";
        fx.exl3(p + "self_attn.q_proj", E / 16, QK / 16, 5);
        fx.exl3(p + "self_attn.k_proj", E / 16, KV1 / 16, 5);
        fx.exl3(p + "self_attn.v_proj", E / 16, KV1 / 16, 5);
        fx.exl3(p + "self_attn.o_proj", VD / 16, E / 16, 5);
        std::vector<uint16_t> sink(8);
        for (auto& s : sink) s = k::f16_from_f32(-2.0f + 4.0f * (fx.rnd() % 1000) / 1000.0f);
        fx.bytes16(p + "self_attn.attention_sink_bias", "F16", {8}, sink);
        std::vector<float> norm(E);
        for (auto& n : norm) n = 1.0f + (fx.rnd() % 100) / 1000.0f;
        fx.f32(p + "input_layernorm.weight", {E}, norm);
        for (auto& n : norm) n = 1.0f + (fx.rnd() % 100) / 1000.0f;
        fx.f32(p + "post_attention_layernorm.weight", {E}, norm);
        std::vector<uint16_t> gate((size_t)4 * E);
        for (auto& g : gate) g = k::f16_from_f32(-0.5f + (fx.rnd() % 1000) / 1000.0f);
        fx.bytes16(p + "mlp.gate.weight", "F16", {4, E}, gate);
        std::vector<float> bias(4);
        for (auto& b : bias) b = 0.1f * (int)(fx.rnd() % 10);
        fx.f32(p + "mlp.gate.e_score_correction_bias", {4}, bias);
        for (int e = 0; e < 4; ++e)
            for (const char* proj : {"gate", "up", "down"})
                fx.exl3(strata::mimo_expert_tensor(1, e, proj), E / 16, 128 / 16, 5);
    }
    {
        const std::string p = "model.mtp.layers.0.";
        fx.exl3(p + "eh_proj", (2 * E) / 16, E / 16, 8);
        fx.exl3(p + "self_attn.q_proj", E / 16, QK / 16, 5);
        fx.exl3(p + "self_attn.k_proj", E / 16, 8 * 32 / 16, 5);
        fx.exl3(p + "self_attn.v_proj", E / 16, 8 * 32 / 16, 5);
        fx.exl3(p + "self_attn.o_proj", VD / 16, E / 16, 5);
        std::vector<uint16_t> sink(8);
        for (auto& s : sink) s = k::f16_from_f32(-2.0f + 4.0f * (fx.rnd() % 1000) / 1000.0f);
        fx.bytes16(p + "self_attn.attention_sink_bias", "F16", {8}, sink);
        std::vector<float> norm(E);
        for (const char* n : {"hnorm.weight", "enorm.weight", "input_layernorm.weight",
                              "pre_mlp_layernorm.weight", "final_layernorm.weight"}) {
            for (auto& v : norm) v = 1.0f + (fx.rnd() % 100) / 1000.0f;
            fx.f32(p + n, {E}, norm);
        }
        fx.exl3(p + "mlp.gate_proj", E / 16, 128 / 16, 8);
        fx.exl3(p + "mlp.up_proj", E / 16, 128 / 16, 8);
        fx.exl3(p + "mlp.down_proj", 128 / 16, E / 16, 8);
    }
    fx.write();
    { std::ofstream out((dir / "config.json").string()); out << mini_config(); }
}

std::string geo_config() {
    return "{\"model_type\":\"mimo_v2\",\"hidden_size\":4096,\"num_hidden_layers\":2,\"vocab_size\":256,"
           "\"layernorm_epsilon\":1e-6,\"num_attention_heads\":128,\"head_dim\":32,\"v_head_dim\":32,"
           "\"partial_rotary_factor\":0.5,\"num_key_value_heads\":8,\"swa_num_key_value_heads\":8,"
           "\"sliding_window\":8,\"rope_theta\":1e7,\"swa_rope_theta\":1e4,\"attention_value_scale\":0.707,"
           "\"n_routed_experts\":4,\"num_experts_per_tok\":2,\"moe_intermediate_size\":2048,"
           "\"intermediate_size\":2048,\"routed_scaling_factor\":1.0,\"norm_topk_prob\":true,"
           "\"scoring_func\":\"sigmoid\",\"topk_method\":\"noaux_tc\",\"num_nextn_predict_layers\":1,"
           "\"hybrid_layer_pattern\":[0,1],\"moe_layer_freq\":[0,1]}";
}

void build_fixture_geo(const fs::path& dir, double wscale, bool mixed_rates = false) {
    Fixture fx(dir);
    fx.wscale = wscale;
    const int E = 4096, FF = 2048, QK = 128 * 32, KV0 = 8 * 32, KV1 = 8 * 32,
          VD = 128 * 32;
    {
        std::vector<uint16_t> emb((size_t)256 * E);
        for (auto& e : emb) e = (uint16_t)(0x3f80 ^ (fx.rnd() & 0xff));
        fx.bytes16("model.embed_tokens.weight", "BF16", {256, E}, emb);
        fx.exl3("lm_head", E / 16, 256 / 16, 8);
        std::vector<float> norm(E);
        for (auto& n : norm) n = 0.9f + (fx.rnd() % 100) / 1000.0f;
        fx.f32("model.norm.weight", {E}, norm);
    }
    {
        const std::string p = "model.layers.0.";
        fx.exl3(p + "self_attn.q_proj", E / 16, QK / 16, 8);
        fx.exl3(p + "self_attn.k_proj", E / 16, KV0 / 16, 8);
        fx.exl3(p + "self_attn.v_proj", E / 16, KV0 / 16, 8);
        fx.exl3(p + "self_attn.o_proj", VD / 16, E / 16, 8);
        std::vector<float> norm(E);
        for (auto& n : norm) n = 1.0f + (fx.rnd() % 100) / 1000.0f;
        fx.f32(p + "input_layernorm.weight", {E}, norm);
        for (auto& n : norm) n = 1.0f + (fx.rnd() % 100) / 1000.0f;
        fx.f32(p + "post_attention_layernorm.weight", {E}, norm);
        fx.exl3(p + "mlp.gate_proj", E / 16, FF / 16, 8);
        fx.exl3(p + "mlp.up_proj", E / 16, FF / 16, 8);
        fx.exl3(p + "mlp.down_proj", FF / 16, E / 16, 8);
    }
    {
        const std::string p = "model.layers.1.";
        fx.exl3(p + "self_attn.q_proj", E / 16, QK / 16, 8);
        fx.exl3(p + "self_attn.k_proj", E / 16, KV1 / 16, 8);
        fx.exl3(p + "self_attn.v_proj", E / 16, KV1 / 16, 8);
        fx.exl3(p + "self_attn.o_proj", VD / 16, E / 16, 8);
        std::vector<uint16_t> sink(128);
        for (auto& s : sink) s = k::f16_from_f32(-2.0f + 4.0f * (fx.rnd() % 1000) / 1000.0f);
        fx.bytes16(p + "self_attn.attention_sink_bias", "F16", {128}, sink);
        std::vector<float> norm(E);
        for (auto& n : norm) n = 1.0f + (fx.rnd() % 100) / 1000.0f;
        fx.f32(p + "input_layernorm.weight", {E}, norm);
        for (auto& n : norm) n = 1.0f + (fx.rnd() % 100) / 1000.0f;
        fx.f32(p + "post_attention_layernorm.weight", {E}, norm);
        std::vector<uint16_t> gate((size_t)4 * E);
        for (auto& g : gate) g = k::f16_from_f32(-0.5f + (fx.rnd() % 1000) / 1000.0f);
        fx.bytes16(p + "mlp.gate.weight", "F16", {4, E}, gate);
        std::vector<float> bias(4);
        for (auto& b : bias) b = 0.1f * (int)(fx.rnd() % 10);
        fx.f32(p + "mlp.gate.e_score_correction_bias", {4}, bias);
        for (int e = 0; e < 4; ++e)
            for (const char* proj : {"gate", "up", "down"})
                fx.exl3(strata::mimo_expert_tensor(1, e, proj), proj == std::string("down") ? FF / 16 : E / 16,
                        proj == std::string("down") ? E / 16 : FF / 16,
                        mixed_rates ? (e < 2 ? 5 : 6) : 5);
    }
    {
        const std::string p = "model.mtp.layers.0.";
        fx.exl3(p + "eh_proj", (2 * E) / 16, E / 16, 8);
        fx.exl3(p + "self_attn.q_proj", E / 16, QK / 16, 8);
        fx.exl3(p + "self_attn.k_proj", E / 16, KV1 / 16, 8);
        fx.exl3(p + "self_attn.v_proj", E / 16, KV1 / 16, 8);
        fx.exl3(p + "self_attn.o_proj", VD / 16, E / 16, 8);
        std::vector<uint16_t> sink(128);
        for (auto& s : sink) s = k::f16_from_f32(-2.0f + 4.0f * (fx.rnd() % 1000) / 1000.0f);
        fx.bytes16(p + "self_attn.attention_sink_bias", "F16", {128}, sink);
        std::vector<float> norm(E);
        for (const char* n : {"hnorm.weight", "enorm.weight", "input_layernorm.weight",
                              "pre_mlp_layernorm.weight", "final_layernorm.weight"}) {
            for (auto& v : norm) v = 1.0f + (fx.rnd() % 100) / 1000.0f;
            fx.f32(p + n, {E}, norm);
        }
        fx.exl3(p + "mlp.gate_proj", E / 16, FF / 16, 8);
        fx.exl3(p + "mlp.up_proj", E / 16, FF / 16, 8);
        fx.exl3(p + "mlp.down_proj", FF / 16, E / 16, 8);
    }
    fx.write();
    { std::ofstream out((dir / "config.json").string()); out << geo_config(); }
}

struct ScopedEnv {
    const char* key;
    bool present;
    std::string saved;
    explicit ScopedEnv(const char* name, const char* value) : key(name), present(std::getenv(name) != nullptr),
        saved(present ? std::getenv(name) : "") { setenv(key, value, 1); }
    ~ScopedEnv() { if (present) setenv(key, saved.c_str(), 1); else unsetenv(key); }
};

}

int run_child(const std::string& exe, const std::string& base, const char* tier, const char* isa,
              const std::string& tag, std::string& cache_out) {
    cache_out = base + "/child-cache-" + tag;
    std::string cmd = "STRATA_MIMO_BAND8=1 STRATA_EXL3_BAND8_CACHE='" + cache_out +
                      "' STRATA_EXL3_CPU_TIER=" + std::string(tier);
    if (std::strcmp(isa, "-") != 0) cmd += " STRATA_EXL3_CPU_MAX_ISA=" + std::string(isa);
    cmd += " '" + exe + "' --child " + tier + " " + isa + " > '" + base + "/child-" + tag + ".out' 2>&1";
    const int rc = std::system(cmd.c_str());
    return rc == -1 ? -1 : WEXITSTATUS(rc);
}

int child_main(int argc, char** argv, const std::string& base) {
    const fs::path dir = fs::path(base) / "fixture";
    const char* tier = argc > 2 ? argv[2] : "1";
    const char* isa = argc > 3 ? argv[3] : "-";
    if (std::strcmp(isa, "-") != 0) setenv("STRATA_EXL3_CPU_MAX_ISA", isa, 1);
    setenv("STRATA_EXL3_CPU_TIER", tier, 1);
    setenv("STRATA_MIMO_BAND8", "1", 1);
    const std::string cache = base + "/child-cache-tier" + tier + "-isa" +
                              (std::strcmp(isa, "-") ? std::string(isa) : std::string("none"));
    setenv("STRATA_EXL3_BAND8_CACHE", cache.c_str(), 1);
    std::vector<float> lg;
    std::string err;
    const int rc = strata::mimo::run_verify_logits(dir.string().c_str(), {1, 2}, lg, err);
    if (rc == 0) { std::printf("CHILD_OK\n"); return 0; }
    std::printf("CHILD_REFUSED: %s\n", err.c_str());
    return 2;
}

std::string self_exe() {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    return n > 0 ? std::string(buf, (size_t) n) : std::string();
}

void resident_exchange_check(const fs::path& geo_dir,
                             std::shared_ptr<const strata::Exl3Band8Store> geo_store) {
    constexpr int EMB = 4096;
    std::vector<float> x(EMB);
    for (int i = 0; i < EMB; ++i) x[i] = 0.02f * std::sin((float)i);
    strata::Exl3Model geo_packed(geo_dir.string(),geo_store);
    auto entry_of = [](const strata::Exl3Model& model,int e) {
        k::Exl3Peer::Entry en; en.layer = 1; en.expert = e;
        auto mat = [&](const char* proj) {
            auto l = model.linear(strata::mimo_expert_tensor(1,e,proj));
            return k::Exl3Mat{l.trellis,l.suh,l.svh,l.ki,l.nj,l.bits,l.cb,l.frac,l.layout};
        };
        en.g=mat("gate"); en.u=mat("up"); en.d=mat("down"); return en;
    };
    std::vector<strata::Exl3ResidentBacking::Group> groups;
    for (int e = 0; e < 4; ++e)
        groups.push_back({1,e,{strata::mimo_expert_tensor(1,e,"gate"),
                              strata::mimo_expert_tensor(1,e,"up"),
                              strata::mimo_expert_tensor(1,e,"down")}});
    auto ram = strata::Exl3ResidentBacking::create(geo_dir.string(),groups,geo_store);
    strata::Exl3Model model(geo_dir.string(),ram);
    k::Exl3ExpertStream primary(geo_dir.string(),EMB,2,0,nullptr,0,(size_t)512<<20,1,2,8,"model.layers.",ram);
    k::Exl3ExpertStream control(geo_dir.string(),EMB,2,0,nullptr,0,(size_t)512<<20,1,2,8,"model.layers.",geo_store);
    std::vector<k::Exl3Peer::Entry> subset;
    for (int e = 0; e < 3; ++e) subset.push_back(entry_of(geo_packed,e));
    k::Exl3Peer tier;
    std::string error;
    const bool opened = tier.open(0,EMB,subset,8,3,error);
    check(opened,"resident exchange peer opened at real geometry");
    if (!opened) return;
    strata::Exl3ResidentBacking::Options opts;
    opts.available_bytes = 1ull<<32; opts.headroom_bytes = 0;
    opts.lock = [](void* p,size_t n,std::string& err) {
        const auto rc = cudaHostRegister(p,n,cudaHostRegisterPortable);
        if (rc == cudaSuccess) return true;
        err = cudaGetErrorString(rc); (void)cudaGetLastError(); return false;
    };
    opts.unlock = [](void* p,size_t) { (void)cudaHostUnregister(p); };
    ram->activate({{1,0},{1,1},{1,2}},opts);
    const auto before = ram->stats();
    const auto stable = model.linear(groups[0].projections[0]).trellis;
    std::vector<uint8_t> owned(8,0);
    for (int e = 0; e < 3; ++e) owned[4+e] = 1;
    primary.set_owned_elsewhere(owned.data(),2,4);
    k::Exl3PeerAdapt::Options opt;
    opt.every = 1; opt.max_swaps = 1; opt.min_gain = 0;
    opt.expert_prefix = "model.layers."; opt.expert_backing = ram;
    opt.resident_exchange = ram; opt.external_observer = true;
    k::Exl3PeerAdapt adapt(tier,primary,geo_dir.string(),2,4,owned,opt);
    int32_t incoming = 3;
    adapt.observe(1,&incoming,1,100);
    check(adapt.before_window(error) && adapt.before_window(error),"resident adapter submitted first swap");
    check(ram->resident(1,0) && ram->resident(1,3) && owned[4] == 0 &&
          primary.excluded_elsewhere(1,3),"copy-back precedes withdrawal; pending incoming RAM retained");
    bool bytes = true;
    for (const auto& base : groups[0].projections) {
        auto a = model.linear(base), b = geo_packed.linear(base);
        bytes &= std::memcmp(a.trellis,b.trellis,(size_t)b.ki*b.nj*b.words()*2) == 0;
        bytes &= std::memcmp(a.suh,b.suh,(size_t)b.in()*2) == 0;
        bytes &= std::memcmp(a.svh,b.svh,(size_t)b.out()*2) == 0;
    }
    check(bytes,"GPU->RAM returned all nine compressed planes byte-exact");
    std::vector<float> got(EMB), want(EMB);
    check(primary.run_multi(1,x.data(),&incoming,1,1,got.data(),nullptr) &&
          control.run_multi(1,x.data(),&incoming,1,1,want.data(),nullptr) && got == want,
          "pending incoming scratch reads live RAM; rows bitwise the mapped source");
    check(adapt.drain(error) && tier.has(1,3) && !tier.has(1,0) &&
          !ram->resident(1,3) && ram->resident(1,0),"publication releases incoming RAM, keeps outgoing resident");
    int32_t outgoing = 0;
    check(primary.run_multi(1,x.data(),&outgoing,1,1,got.data(),nullptr) &&
          control.run_multi(1,x.data(),&outgoing,1,1,want.data(),nullptr) && got == want,
          "evicted expert runs from returned RAM, byte-exact GPU rows");
    check(model.linear(groups[0].projections[0]).trellis == stable &&
          ram->stats().returned == 1 && ram->stats().released == 1 &&
          ram->stats().file_reads == before.file_reads,"stable CPU pointer and zero file reads through exchange");
    const auto locked = ram->stats().locked_bytes;
    adapt.observe(1,&outgoing,1,200);
    {
        ScopedEnv fail("STRATA_EXL3_PEER_FAULT_COPYBACK","4");
        check(!adapt.before_window(error) && tier.has(1,1) && !tier.has(1,0) &&
              !ram->resident(1,1) && ram->resident(1,0) && ram->stats().locked_bytes == locked,
              "partial copy-back fault drains before cancel; GPU owner and incoming RAM retained");
    }
    check(adapt.before_window(error) && adapt.drain(error) && tier.has(1,0) &&
          ram->resident(1,1) && !ram->resident(1,0),"copy-back fault can retry without file fallback");
    tier.close();
    check(!adapt.before_window(error) && error.find("GPU-only") != std::string::npos,
          "lost GPU-only peer refuses zero-page/file fallback");
}

void resident_direct_dma_check(const fs::path& geo_dir,
                               std::shared_ptr<const strata::Exl3Band8Store> geo_store) {
    constexpr int EMB = 4096, EXPERTS = 4, LAYER = 1;
    auto rows_equal = [](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size()) return false;
        for (float f : a) if (!std::isfinite(f)) return false;
        for (float f : b) if (!std::isfinite(f)) return false;
        return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    std::vector<float> x1((size_t) EMB);
    std::vector<float> x4((size_t) 4 * EMB);
    for (int i = 0; i < EMB; ++i) x1[(size_t) i] = 0.02f * std::sin((float) i);
    for (int t = 0; t < 4; ++t)
        for (int i = 0; i < EMB; ++i)
            x4[(size_t) t * EMB + i] = 0.02f * std::sin((float) i + 0.5f * (float) t);
    std::vector<strata::Exl3ResidentBacking::Group> groups;
    for (int e = 0; e < EXPERTS; ++e)
        groups.push_back({LAYER,e,{strata::mimo_expert_tensor(LAYER,e,"gate"),
                              strata::mimo_expert_tensor(LAYER,e,"up"),
                              strata::mimo_expert_tensor(LAYER,e,"down")}});
    strata::Exl3ResidentBacking::Options opts;
    opts.available_bytes = 1ull<<32; opts.headroom_bytes = 0;
    opts.lock = [](void* p,size_t n,std::string& err) {
        const auto rc = cudaHostRegister(p,n,cudaHostRegisterPortable);
        if (rc == cudaSuccess) return true;
        err = cudaGetErrorString(rc); (void)cudaGetLastError(); return false;
    };
    opts.unlock = [](void* p,size_t) { (void)cudaHostUnregister(p); };
    opts.gpu_registered = true;
    strata::Exl3ResidentBacking::Options fake = opts;
    fake.lock = [](void*,size_t,std::string&) { return true; };
    fake.unlock = [](void*,size_t) {};
    fake.gpu_registered = false;
    const std::vector<int> rotation = {0,1,2,3,0,1,2,3};
    auto make_stream = [&](std::shared_ptr<const strata::Exl3ExpertBacking> backing) {
        return std::make_unique<k::Exl3ExpertStream>(geo_dir.string(),EMB,2,2,nullptr,0,
                                                     (size_t)512<<20,LAYER,LAYER+1,8,"model.layers.",backing);
    };
    auto run_one = [&](k::Exl3ExpertStream& stream, int id, std::vector<float>& out) {
        out.assign(EMB, 0.0f);
        int32_t expert = id;
        return stream.run_multi(LAYER, x1.data(), &expert, 1, 1, out.data(), nullptr);
    };
    unsetenv("STRATA_EXL3_RESIDENT_DIRECT_DMA");
    ScopedEnv cache_stats_on("STRATA_EXL3_CACHE_STATS","1");
    {
        auto ram = strata::Exl3ResidentBacking::create(geo_dir.string(),groups,geo_store);
        strata::Exl3Model model(geo_dir.string(),ram);
        ram->activate({},opts);
        const auto plane = model.linear(groups[0].projections[0]);
        size_t whole = 0;
        for (const auto& base : groups[0].projections) {
            const auto L = model.linear(base);
            whole += (size_t)L.ki*L.nj*L.words()*2 + (size_t)L.in()*2 + (size_t)L.out()*2;
        }
        check(ram->direct_dma_pinned(plane.trellis, whole),
              "full arena declares its first expert's nine-plane span GPU-registered");
        auto control = make_stream(ram);
        std::vector<std::vector<float>> gather_rows;
        bool ok = true;
        for (int id : rotation) {
            std::vector<float> row;
            ok = run_one(*control, id, row) && ok;
            gather_rows.push_back(row);
        }
        const auto control_stats = control->cache_stats();
        long long jobs0 = -1, bytes0 = -1, fb0 = -1; bool on0 = true;
        control->resident_direct_dma_debug(&jobs0,&bytes0,&fb0,&on0);
        check(ok && !on0 && jobs0 == 0 && bytes0 == 0 && fb0 == 0,
              "flag-off (unset) stream runs the rotation and never classifies a job as direct");
        const std::vector<int32_t> window_ids = {0,1, 2,3, 0,1, 2,3};
        std::vector<float> window_gather((size_t) 8 * EMB, 0.0f);
        ok = control->run_multi(LAYER, x4.data(), window_ids.data(), 4, 2,
                                window_gather.data(), nullptr);
        check(ok, "flag-off window-shaped call runs (gather, worker-pool staging)");
        const auto control_after_window = control->cache_stats();
        ScopedEnv on("STRATA_EXL3_RESIDENT_DIRECT_DMA","1");
        auto fast = make_stream(ram);
        std::vector<std::vector<float>> direct_rows;
        ok = true;
        for (int id : rotation) {
            std::vector<float> row;
            ok = run_one(*fast, id, row) && ok;
            direct_rows.push_back(row);
        }
        const auto fast_stats = fast->cache_stats();
        bool each = ok && direct_rows.size() == gather_rows.size();
        for (size_t c = 0; each && c < gather_rows.size(); ++c)
            each = rows_equal(gather_rows[c], direct_rows[c]);
        check(each, "every rotation call's rows BITWISE identical direct vs gather "
                    "(evictions included)");
        std::vector<float> window_direct((size_t) 8 * EMB, 0.0f);
        ok = fast->run_multi(LAYER, x4.data(), window_ids.data(), 4, 2,
                             window_direct.data(), nullptr);
        check(ok && rows_equal(window_gather, window_direct),
              "window rows BITWISE identical direct vs gather (worker-pool staging)");
        const auto fast_after_window = fast->cache_stats();
        long long jobs1 = 0, bytes1 = 0, fb1 = 0; bool on1 = false;
        fast->resident_direct_dma_debug(&jobs1,&bytes1,&fb1,&on1);
        const uint64_t staged1 = fast_after_window.staged_experts;
        const uint64_t staged_window1 = fast_after_window.staged_experts - fast_stats.staged_experts;
        std::printf("resident direct DMA: jobs=%lld bytes=%.2f MiB fallback=%lld "
                    "(%llu staged experts: %llu rotation + %llu window)\n",
                    jobs1, (double) bytes1 / 1048576.0, fb1, (unsigned long long) staged1,
                    (unsigned long long) (staged1 - staged_window1),
                    (unsigned long long) staged_window1);
        check(on1 && jobs1 > 0 && fb1 == 0 && staged1 > 0,
              "every staged expert took ONE direct arena DMA (fast path not vacuous)");
        check((uint64_t) jobs1 == staged1 && staged_window1 > 0,
              "one direct job per staged expert, the worker-pool wave included");
        check(bytes1 == (long long) whole * jobs1, "avoided gather bytes equal every direct job's span");
        check(control_stats.staged_experts == fast_stats.staged_experts &&
                  control_stats.staged_bytes == fast_stats.staged_bytes &&
                  control_after_window.staged_experts - control_stats.staged_experts ==
                      fast_after_window.staged_experts - fast_stats.staged_experts,
              "work parity: both arms staged the same experts and bytes (rotation + window)");
        ScopedEnv off("STRATA_EXL3_RESIDENT_DIRECT_DMA","0");
        auto zero = make_stream(ram);
        std::vector<std::vector<float>> zero_rows;
        bool zok = true;
        for (int id : rotation) {
            std::vector<float> row;
            zok = run_one(*zero, id, row) && zok;
            zero_rows.push_back(row);
        }
        long long jobs2 = 1, bytes2 = 1, fb2 = 0; bool enabled2 = true;
        zero->resident_direct_dma_debug(&jobs2,&bytes2,&fb2,&enabled2);
        each = zok && zero_rows.size() == gather_rows.size();
        for (size_t c = 0; each && c < gather_rows.size(); ++c)
            each = rows_equal(gather_rows[c], zero_rows[c]);
        check(each && !enabled2 && jobs2 == 0 && fb2 == 0,
              "explicit \"0\" is the unset arm: no direct jobs, rows bitwise identical");
    }
    {
        ScopedEnv on("STRATA_EXL3_RESIDENT_DIRECT_DMA","1");
        auto plain = strata::Exl3ResidentBacking::create(geo_dir.string(),groups,geo_store);
        plain->activate({},fake);
        check(!plain->direct_dma_pinned(nullptr, 1) , "null is never a range");
        auto stream = make_stream(plain);
        std::vector<float> row, ref;
        check(run_one(*stream, 1, row) && run_one(*make_stream(geo_store), 1, ref) &&
                  rows_equal(row, ref),
              "unpinned-fake arena keeps the gather path, rows bitwise");
        long long jobs = 1, bytes = 1, fb = 0; bool enabled = false;
        stream->resident_direct_dma_debug(&jobs,&bytes,&fb,&enabled);
        check(enabled && jobs == 0,
              "no direct DMA without the registrar's declaration");
        auto store_stream = make_stream(geo_store);
        std::vector<float> store_row;
        check(run_one(*store_stream, 1, store_row) && rows_equal(store_row, ref),
              "packed-store (mmap) source keeps the gather path, rows bitwise");
        store_stream->resident_direct_dma_debug(&jobs,&bytes,&fb,&enabled);
        check(enabled && jobs == 0, "no direct DMA from an unregistered (mmap) backing");
        auto native = make_stream(nullptr);
        std::vector<float> mmap_row;
        check(run_one(*native, 1, mmap_row) && rows_equal(mmap_row, ref),
              "no-backing source keeps the gather path, rows bitwise");
        native->resident_direct_dma_debug(&jobs,&bytes,&fb,&enabled);
        check(enabled && jobs == 0, "no direct DMA without a backing");
    }
    {
        auto ram = strata::Exl3ResidentBacking::create(geo_dir.string(),groups,geo_store);
        ram->activate({{LAYER,0}},opts);
        ScopedEnv on("STRATA_EXL3_RESIDENT_DIRECT_DMA","1");
        auto stream = make_stream(ram);
        bool ok = true;
        std::vector<float> row;
        for (int id : {1,2,3,1,2,3,1,2}) ok = run_one(*stream, id, row) && ok;
        check(ok, "peer-complement stream runs its RAM-resident experts");
        long long jobs = 1, bytes = 1, fb = 0; bool enabled = false;
        stream->resident_direct_dma_debug(&jobs,&bytes,&fb,&enabled);
        check(enabled && jobs == 0 && fb > 0,
              "peer-complement arena keeps the gather path with the flag armed");
    }
}

void resident_direct_dma_mixed_check(const fs::path& base) {
    constexpr int EMB = 4096, LAYER = 1;
    const fs::path dir = base / "fixture-geo-mixed", cache = base / "cache-geo-mixed";
    if (!fs::exists(dir / "config.json")) build_fixture_geo(dir, 0.22 / std::sqrt(32.0), true);
    std::vector<std::string> prefixes;
    for (int e = 0; e < 4; ++e) for (const char* p : {"gate","up","down"})
        prefixes.push_back(strata::mimo_expert_tensor(LAYER,e,p));
    auto store = strata::Exl3Band8Store::build_or_open(dir.string(),cache.string(),prefixes);
    std::vector<strata::Exl3ResidentBacking::Group> groups;
    for (int e = 0; e < 4; ++e)
        groups.push_back({LAYER,e,{strata::mimo_expert_tensor(LAYER,e,"gate"),
                              strata::mimo_expert_tensor(LAYER,e,"up"),
                              strata::mimo_expert_tensor(LAYER,e,"down")}});
    strata::Exl3ResidentBacking::Options opts;
    opts.available_bytes = 1ull<<32; opts.headroom_bytes = 0;
    opts.lock = [](void* p,size_t n,std::string& err) {
        const auto rc = cudaHostRegister(p,n,cudaHostRegisterPortable);
        if (rc == cudaSuccess) return true;
        err = cudaGetErrorString(rc); (void)cudaGetLastError(); return false;
    };
    opts.unlock = [](void* p,size_t) { (void)cudaHostUnregister(p); };
    opts.gpu_registered = true;
    auto ram = strata::Exl3ResidentBacking::create(dir.string(),groups,store);
    ram->activate({},opts);
    ScopedEnv var("STRATA_EXL3_VARIABLE_EXPERT_BITS","1");
    std::vector<float> x((size_t) EMB);
    for (int i = 0; i < EMB; ++i) x[(size_t) i] = 0.02f * std::sin((float) i);
    auto make = [&]() {
        return std::make_unique<k::Exl3ExpertStream>(dir.string(),EMB,2,2,nullptr,0,
                                                     (size_t)512<<20,LAYER,LAYER+1,8,"model.layers.",ram);
    };
    auto runit = [&](k::Exl3ExpertStream& s, int id, std::vector<float>& out) {
        out.assign(EMB, 0.0f);
        int32_t expert = id;
        return s.run_multi(LAYER, x.data(), &expert, 1, 1, out.data(), nullptr);
    };
    unsetenv("STRATA_EXL3_RESIDENT_DIRECT_DMA");
    ScopedEnv cache_stats_on("STRATA_EXL3_CACHE_STATS","1");
    std::vector<std::vector<float>> gather_rows;
    uint64_t staged_off = 0;
    {
        auto control = make();
        bool ok = true;
        for (int id : {0,1,2,3,0,1,2,3}) {
            std::vector<float> row;
            ok = runit(*control, id, row) && ok;
            gather_rows.push_back(row);
        }
        staged_off = control->cache_stats().staged_experts;
        check(ok && staged_off == 8,
              "mixed-bit layer stages all 8 scheduled visits (2-slot cache, all misses)");
    }
    ScopedEnv on("STRATA_EXL3_RESIDENT_DIRECT_DMA","1");
    {
        auto fast = make();
        std::vector<std::vector<float>> direct_rows;
        bool ok = true;
        for (int id : {0,1,2,3,0,1,2,3}) {
            std::vector<float> row;
            ok = runit(*fast, id, row) && ok;
            direct_rows.push_back(row);
        }
        long long jobs = 1, bytes = 1, fb = 0; bool enabled = false;
        fast->resident_direct_dma_debug(&jobs,&bytes,&fb,&enabled);
        const uint64_t staged_on = fast->cache_stats().staged_experts;
        std::printf("mixed-bit: staged=%llu direct=%lld fallback=%lld "
                    "(experts 2,3 are capacity-sized: 4 of 8 visits can coalesce)\n",
                    (unsigned long long) staged_on, jobs, fb);
        check(ok && enabled && staged_on == 8 && jobs == 4 && fb == 0,
              "mixed-bit: ONLY the capacity-sized experts coalesce (4 direct of 8 stagings; "
              "the smaller experts' destinations are capacity-strided and keep the per-plane jobs)");
        bool each = direct_rows.size() == gather_rows.size();
        for (size_t c = 0; each && c < gather_rows.size(); ++c)
            each = std::memcmp(gather_rows[c].data(), direct_rows[c].data(),
                               gather_rows[c].size() * sizeof(float)) == 0;
        check(each, "mixed-bit rows bitwise identical flag-off vs flag-on");
    }
}

int main(int argc, char** argv) {
    fs::path base = fs::temp_directory_path() / ("strata-mimo-band8-parity-" + std::to_string(::getpid()));
    if (const char* t = std::getenv("STRATA_BAND8_PARITY_TMP"); t && *t) base = t;
    else setenv("STRATA_BAND8_PARITY_TMP", base.c_str(), 1);
    if (argc > 2 && std::strcmp(argv[1], "--child") == 0) return child_main(argc, argv, base.string());
    std::setvbuf(stdout,nullptr,_IONBF,0);
    if (argc == 2 && std::strcmp(argv[1],"--resident-logits") == 0) {
        const auto fixture = base / "fixture", cache = base / "cache";
        if (!fs::exists(fixture / "config.json")) build_fixture(fixture,0.22);
        ScopedEnv tier("STRATA_EXL3_CPU_TIER","1"), cachezero("STRATA_EXL3_CPU_CACHE_MIB","0"),
                  primaryzero("STRATA_MIMO_TEST_EXPERT_CACHE_ZERO","1"),
                  handoff("STRATA_MIMO_WINDOW_HANDOFF","1"), decode("STRATA_MIMO_DECODE_HANDOFF","1"),
                  hostcpu("STRATA_MIMO_HANDOFF_CPU","1"), pread("STRATA_EXL3_NO_PREAD","0");
        for (const char* cpu : {"0","1"}) {
            ScopedEnv window("STRATA_MIMO_WINDOW_CPU",cpu);
            std::vector<float> ref, store_ram, runtime_ram;
            std::string e_native, e_store, e_runtime;
            int a = 0, b = 0, c = 0;
            {
                ScopedEnv off("STRATA_MIMO_BAND8","0"), nocache("STRATA_EXL3_BAND8_CACHE",""),
                          res("STRATA_EXL3_RESIDENT","0");
                a = strata::mimo::run_verify_logits(fixture.c_str(),{1,2,4,8},ref,e_native);
            }
            {
                ScopedEnv on("STRATA_MIMO_BAND8","1"), root("STRATA_EXL3_BAND8_CACHE",cache.c_str()),
                          res("STRATA_EXL3_RESIDENT","all");
                b = strata::mimo::run_verify_logits(fixture.c_str(),{1,2,4,8},store_ram,e_store);
            }
            {
                ScopedEnv mem("STRATA_MIMO_BAND8","memory"), nocache("STRATA_EXL3_BAND8_CACHE",""),
                          res("STRATA_EXL3_RESIDENT","all");
                c = strata::mimo::run_verify_logits(fixture.c_str(),{1,2,4,8},runtime_ram,e_runtime);
            }
            std::printf("resident logits native/store/runtime window_cpu=%s errors='%s' '%s' '%s'\n",
                        cpu,e_native.c_str(),e_store.c_str(),e_runtime.c_str());
            check(a == 0 && b == 0 && c == 0 && !ref.empty() && ref.size() == store_ram.size() &&
                      store_ram.size() == runtime_ram.size() &&
                      std::memcmp(ref.data(),store_ram.data(),ref.size()*sizeof(float)) == 0 &&
                      std::memcmp(ref.data(),runtime_ram.data(),ref.size()*sizeof(float)) == 0,
                  "resident logits bitwise equal: native vs packed store vs RUNTIME repack, "
                  "widths 1/2/4/8");
        }
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::strcmp(argv[1],"--exchange-only") == 0) {
        const auto geo_dir = base / "fixture-geo", geo_cache = base / "cache-geo";
        if (!fs::exists(geo_dir / "config.json")) build_fixture_geo(geo_dir,0.22/std::sqrt(32.0));
        std::vector<std::string> prefixes;
        for (int e = 0; e < 4; ++e) for (const char* p : {"gate","up","down"})
            prefixes.push_back(strata::mimo_expert_tensor(1,e,p));
        auto store = strata::Exl3Band8Store::build_or_open(geo_dir.string(),geo_cache.string(),prefixes);
        resident_exchange_check(geo_dir,store);
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::strcmp(argv[1],"--direct-dma-only") == 0) {
        const auto geo_dir = base / "fixture-geo", geo_cache = base / "cache-geo";
        if (!fs::exists(geo_dir / "config.json")) build_fixture_geo(geo_dir,0.22/std::sqrt(32.0));
        std::vector<std::string> prefixes;
        for (int e = 0; e < 4; ++e) for (const char* p : {"gate","up","down"})
            prefixes.push_back(strata::mimo_expert_tensor(1,e,p));
        auto store = strata::Exl3Band8Store::build_or_open(geo_dir.string(),geo_cache.string(),prefixes);
        resident_direct_dma_check(geo_dir,store);
        resident_direct_dma_mixed_check(base);
        return g_failures ? 1 : 0;
    }
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base);
    const fs::path dir = base / "fixture", cache = base / "cache";
    build_fixture(dir, 0.22);
    std::printf("fixture: %s\n", dir.string().c_str());

    unsetenv("STRATA_MIMO_BAND8");
    unsetenv("STRATA_EXL3_BAND8_CACHE");

    const std::vector<int> widths = {1, 2, 3, 4, 8};
    std::vector<float> lg_native, lg_band8;
    std::string err;
    int rc = strata::mimo::run_verify_logits(dir.string().c_str(), widths, lg_native, err);
    check(rc == 0, "native verify-logits run");
    if (rc != 0) { std::printf("error: %s\n", err.c_str()); return 1; }
    {
        ScopedEnv on("STRATA_MIMO_BAND8", "1"), root("STRATA_EXL3_BAND8_CACHE", cache.string().c_str());
        err.clear();
        rc = strata::mimo::run_verify_logits(dir.string().c_str(), widths, lg_band8, err);
        check(rc == 0, "band8 verify-logits run (tiny packed cache under the scratch root)");
        if (rc != 0) { std::printf("error: %s\n", err.c_str()); return 1; }
    }
    check(lg_native.size() == lg_band8.size() && !lg_native.empty(), "both runs returned logits");
    size_t diff = 0, first_at = 0;
    for (size_t i = 0; i < std::min(lg_native.size(), lg_band8.size()); ++i)
        if (std::memcmp(&lg_native[i], &lg_band8[i], 4) != 0) { ++diff; if (!first_at) first_at = i; }
    check(diff == 0, "teacher-forced per-row logits bitwise identical native vs band8 (T1..T8 windows)");
    if (diff) std::printf("  %zu of %zu floats differ, first at %zu\n", diff, lg_native.size(), first_at);

    {
        ScopedEnv window("STRATA_MIMO_WINDOW_HANDOFF", "1"), cpu("STRATA_MIMO_WINDOW_CPU", "1"),
                  tier("STRATA_EXL3_CPU_TIER", "1"), threads("STRATA_MIMO_CPU_WORKERS", "8"),
                  stats("STRATA_MIMO_WINDOW_CPU_STATS", "1"), cache0("STRATA_EXL3_CPU_CACHE_MIB", "0"),
                  zero("STRATA_MIMO_TEST_EXPERT_CACHE_ZERO", "1"),
                  rows("STRATA_MIMO_TEST_WINDOW_CPU_ROWS", "2");
        for (const char* cap : {"0", "1", "2"}) {
            ScopedEnv groups("STRATA_MIMO_WINDOW_CPU_MAX_GROUPS", cap),
                      expect("STRATA_MIMO_TEST_WINDOW_CPU_EXPECT", cap[0] == '0' ? "zero" : "jobs");
            std::vector<float> native, packed;
            err.clear();
            const int a = strata::mimo::run_verify_logits(dir.string().c_str(), {2,4,8}, native, err);
            if (a) std::printf("window cap %s native error: %s\n", cap, err.c_str());
            int b;
            {
                ScopedEnv on("STRATA_MIMO_BAND8", "1"), root("STRATA_EXL3_BAND8_CACHE", cache.string().c_str());
                b = strata::mimo::run_verify_logits(dir.string().c_str(), {2,4,8}, packed, err);
            }
            if (b) std::printf("window cap %s packed error: %s\n", cap, err.c_str());
            check(a == 0 && b == 0 && native.size() == 14*256 && native.size() == packed.size() &&
                  std::memcmp(native.data(), packed.data(), native.size()*sizeof(float)) == 0,
                  (std::string("window CPU native/Band8 logits bitwise T2/4/8 cap=") + cap).c_str());
        }
        {
            ScopedEnv groups("STRATA_MIMO_WINDOW_CPU_MAX_GROUPS", "2"),
                      fault("STRATA_MIMO_TEST_WINDOW_CPU_FAULT", "submit"),
                      expect("STRATA_MIMO_TEST_WINDOW_CPU_EXPECT", "zero");
            std::vector<float> fallback, baseline;
            int a = strata::mimo::run_verify_logits(dir.string().c_str(), {2,4,8}, fallback, err);
            ScopedEnv off("STRATA_MIMO_WINDOW_CPU", "0");
            int b = strata::mimo::run_verify_logits(dir.string().c_str(), {2,4,8}, baseline, err);
            check(a == 0 && b == 0 && fallback.size() == baseline.size() && !fallback.empty() &&
                  std::memcmp(fallback.data(), baseline.data(), fallback.size()*sizeof(float)) == 0,
                  "CPU submit-before-publish fault retains all GPU rows, bitwise logits");
        }
        {
            ScopedEnv groups("STRATA_MIMO_WINDOW_CPU_MAX_GROUPS", "2"),
                      fault("STRATA_MIMO_TEST_WINDOW_CPU_FAULT", "gpu");
            std::vector<float> unused;
            err.clear();
            const int failed = strata::mimo::run_verify_logits(dir.string().c_str(), {8}, unused, err);
            check(failed != 0 && err.find("after CPU publish") != std::string::npos,
                  "GPU-after-publish fault returns through CPU join and frame abort without hanging");
        }
        {
            ScopedEnv handoff("STRATA_MIMO_WINDOW_HANDOFF", "1"),
                      decode("STRATA_MIMO_DECODE_HANDOFF", "1"), hostcpu("STRATA_MIMO_HANDOFF_CPU", "1");
            for (const char* slots_s : {"4", "1"}) {
                ScopedEnv pin("STRATA_MIMO_TEST_EXPERT_SLOTS", slots_s),
                          expect("STRATA_MIMO_TEST_WINDOW_GPU_HITS_EXPECT", slots_s[0] == '4' ? "hits" : "zero");
                std::vector<float> base_native, base_packed, hit_native, hit_packed;
                err.clear();
                int a = strata::mimo::run_verify_logits(dir.string().c_str(), {1, 2, 4, 8}, base_native, err);
                if (a) std::printf("window hits slots=%s baseline native error: %s\n", slots_s, err.c_str());
                {
                    ScopedEnv on("STRATA_MIMO_WINDOW_GPU_HITS", "1");
                    err.clear();
                    int b = strata::mimo::run_verify_logits(dir.string().c_str(), {1, 2, 4, 8}, hit_native, err);
                    if (b) std::printf("window hits slots=%s hit native error: %s\n", slots_s, err.c_str());
                    a = a || b;
                    ScopedEnv band8("STRATA_MIMO_BAND8", "1"),
                              root("STRATA_EXL3_BAND8_CACHE", cache.string().c_str());
                    err.clear();
                    b = strata::mimo::run_verify_logits(dir.string().c_str(), {1, 2, 4, 8}, hit_packed, err);
                    if (b) std::printf("window hits slots=%s hit packed error: %s\n", slots_s, err.c_str());
                    a = a || b;
                }
                {
                    ScopedEnv band8("STRATA_MIMO_BAND8", "1"),
                              root("STRATA_EXL3_BAND8_CACHE", cache.string().c_str());
                    err.clear();
                    const int b = strata::mimo::run_verify_logits(dir.string().c_str(), {1, 2, 4, 8}, base_packed, err);
                    if (b) std::printf("window hits slots=%s baseline packed error: %s\n", slots_s, err.c_str());
                    a = a || b;
                }
                const auto bitwise = [](const std::vector<float>& x, const std::vector<float>& y) {
                    return !x.empty() && x.size() == y.size() &&
                           std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
                };
                check(a == 0 && bitwise(base_native, hit_native),
                      (std::string("window GPU hits slots=") + slots_s + ": hits-on logits BITWISE the hits-off native windows").c_str());
                check(a == 0 && bitwise(base_packed, hit_packed),
                      (std::string("window GPU hits slots=") + slots_s + ": hits-on BITWISE hits-off on Band8 storage").c_str());
                check(a == 0 && bitwise(hit_native, hit_packed),
                      (std::string("window GPU hits slots=") + slots_s + ": native BITWISE Band8 with hits on").c_str());
            }
        }
        {
            ScopedEnv handoff("STRATA_MIMO_WINDOW_HANDOFF", "1"),
                      decode("STRATA_MIMO_DECODE_HANDOFF", "1"), hostcpu("STRATA_MIMO_HANDOFF_CPU", "1"),
                      expect("STRATA_MIMO_TEST_WINDOW_ROUTER_SPLIT_EXPECT", "used");
            std::vector<float> base_native, base_packed, split_native, split_packed;
            err.clear();
            int a = strata::mimo::run_verify_logits(dir.string().c_str(), {1, 2, 4, 8}, base_native, err);
            if (a) std::printf("router split baseline native error: %s\n", err.c_str());
            {
                ScopedEnv on("STRATA_MIMO_WINDOW_ROUTER_SPLIT", "1");
                err.clear();
                int b = strata::mimo::run_verify_logits(dir.string().c_str(), {1, 2, 4, 8}, split_native, err);
                if (b) std::printf("router split native error: %s\n", err.c_str());
                a = a || b;
            }
            {
                ScopedEnv band8("STRATA_MIMO_BAND8", "1"),
                          root("STRATA_EXL3_BAND8_CACHE", cache.string().c_str());
                err.clear();
                int b = strata::mimo::run_verify_logits(dir.string().c_str(), {1, 2, 4, 8}, base_packed, err);
                if (b) std::printf("router split baseline packed error: %s\n", err.c_str());
                a = a || b;
                ScopedEnv on("STRATA_MIMO_WINDOW_ROUTER_SPLIT", "1");
                err.clear();
                b = strata::mimo::run_verify_logits(dir.string().c_str(), {1, 2, 4, 8}, split_packed, err);
                if (b) std::printf("router split packed error: %s\n", err.c_str());
                a = a || b;
            }
            const auto bitwise = [](const std::vector<float>& x, const std::vector<float>& y) {
                return !x.empty() && x.size() == y.size() &&
                       std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
            };
            check(a == 0 && bitwise(base_native, split_native),
                  "window router split: split-on logits BITWISE the split-off native windows");
            check(a == 0 && bitwise(base_packed, split_packed),
                  "window router split: split-on BITWISE split-off on Band8 storage");
            check(a == 0 && bitwise(split_native, split_packed),
                  "window router split: native BITWISE Band8 with the split on");
        }
        {
            ScopedEnv handoff("STRATA_MIMO_WINDOW_HANDOFF", "1"),
                      decode("STRATA_MIMO_DECODE_HANDOFF", "1"), hostcpu("STRATA_MIMO_HANDOFF_CPU", "1"),
                      cpuoff("STRATA_MIMO_WINDOW_CPU", "0"),
                      hits("STRATA_MIMO_WINDOW_GPU_HITS", "1"),
                      pin("STRATA_MIMO_TEST_EXPERT_SLOTS", "4"),
                      expect_hits("STRATA_MIMO_TEST_WINDOW_GPU_HITS_EXPECT", "hits");
            for (int storage = 0; storage < 2; ++storage) {
                const char* label = storage ? "Band8" : "native";
                std::vector<float> base, pend;
                err.clear();
                int rc = 0;
                if (storage) {
                    ScopedEnv band8("STRATA_MIMO_BAND8", "1"),
                              root("STRATA_EXL3_BAND8_CACHE", cache.string().c_str());
                    rc = strata::mimo::run_verify_logits(dir.string().c_str(), {2, 2, 4, 8}, base, err);
                    if (rc) std::printf("pending-hits %s baseline error: %s\n", label, err.c_str());
                    ScopedEnv one("STRATA_MIMO_TEST_PENDING_INCOMING", "one");
                    err.clear();
                    const int r2 = strata::mimo::run_verify_logits(dir.string().c_str(), {2, 2, 4, 8}, pend, err);
                    if (r2) std::printf("pending-hits %s pending error: %s\n", label, err.c_str());
                    rc = rc || r2;
                } else {
                    rc = strata::mimo::run_verify_logits(dir.string().c_str(), {2, 2, 4, 8}, base, err);
                    if (rc) std::printf("pending-hits %s baseline error: %s\n", label, err.c_str());
                    ScopedEnv one("STRATA_MIMO_TEST_PENDING_INCOMING", "one");
                    err.clear();
                    const int r2 = strata::mimo::run_verify_logits(dir.string().c_str(), {2, 2, 4, 8}, pend, err);
                    if (r2) std::printf("pending-hits %s pending error: %s\n", label, err.c_str());
                    rc = rc || r2;
                }
                check(rc == 0 && !base.empty() && base.size() == pend.size() &&
                          std::memcmp(base.data(), pend.data(), base.size() * sizeof(float)) == 0,
                      (std::string("pending-incoming x window hits (CPU off, ") + label +
                       "): logits BITWISE the no-pending baseline (pending = GPU scratch, never a hit)").c_str());
            }
        }
        {
            ScopedEnv handoff("STRATA_MIMO_WINDOW_HANDOFF", "1"),
                      decode("STRATA_MIMO_DECODE_HANDOFF", "1"), hostcpu("STRATA_MIMO_HANDOFF_CPU", "1"),
                      window_cpu("STRATA_MIMO_WINDOW_CPU", "1"),
                      groups("STRATA_MIMO_WINDOW_CPU_MAX_GROUPS", "1"),
                      tier("STRATA_EXL3_CPU_TIER", "1"), threads("STRATA_MIMO_CPU_WORKERS", "8"),
                      cache0("STRATA_EXL3_CPU_CACHE_MIB", "0"),
                      hits("STRATA_MIMO_WINDOW_GPU_HITS", "1"),
                      pin("STRATA_MIMO_TEST_EXPERT_SLOTS", "16"),
                      expect_hits("STRATA_MIMO_TEST_WINDOW_GPU_HITS_EXPECT", "simul"),
                      expect_jobs("STRATA_MIMO_TEST_WINDOW_CPU_EXPECT", "jobs"),
                      pend("STRATA_MIMO_TEST_PENDING_INCOMING", "one");
            std::vector<float> pend_native, pend_packed;
            err.clear();
            int rc = strata::mimo::run_verify_logits(dir.string().c_str(), {8, 8, 8}, pend_native, err);
            if (rc) std::printf("pending-hits CPU-on native error: %s\n", err.c_str());
            ScopedEnv band8("STRATA_MIMO_BAND8", "1"),
                      root("STRATA_EXL3_BAND8_CACHE", cache.string().c_str());
            err.clear();
            const int r2 = strata::mimo::run_verify_logits(dir.string().c_str(), {8, 8, 8}, pend_packed, err);
            if (r2) std::printf("pending-hits CPU-on packed error: %s\n", err.c_str());
            rc = rc || r2;
            check(rc == 0 && !pend_native.empty() && pend_native.size() == pend_packed.size() &&
                      std::memcmp(pend_native.data(), pend_packed.data(), pend_native.size() * sizeof(float)) == 0,
                  "pending-incoming x window hits x CPU jobs (STORAGE gate: native BITWISE "
                  "Band8 under the full combo; hits-on-vs-off is gated separately above)");
        }
        {
            ScopedEnv handoff("STRATA_MIMO_WINDOW_HANDOFF", "1"),
                      decode("STRATA_MIMO_DECODE_HANDOFF", "1"), hostcpu("STRATA_MIMO_HANDOFF_CPU", "1"),
                      window_cpu("STRATA_MIMO_WINDOW_CPU", "1"),
                      groups("STRATA_MIMO_WINDOW_CPU_MAX_GROUPS", "1"),
                      tier("STRATA_EXL3_CPU_TIER", "1"), threads("STRATA_MIMO_CPU_WORKERS", "8"),
                      cache0("STRATA_EXL3_CPU_CACHE_MIB", "0"),
                      hits("STRATA_MIMO_WINDOW_GPU_HITS", "1"),
                      pin("STRATA_MIMO_TEST_EXPERT_SLOTS", "16"),
                      fault("STRATA_MIMO_TEST_WINDOW_CPU_FAULT", "gpu-hits");
            std::vector<float> unused;
            err.clear();
            const int failed = strata::mimo::run_verify_logits(dir.string().c_str(), {8, 8, 8}, unused, err);
            if (failed) std::printf("fault-with-hits message: %s\n", err.c_str());
            check(failed != 0 && err.find("after CPU publish") != std::string::npos &&
                      err.find("window hits active") != std::string::npos,
                  "GPU-after-publish fault fires on a window with ACTUAL inline hits beside "
                  "the CPU job (counts in the message), returns through CPU join, abort and "
                  "host-bracket recovery without hanging");
        }
        for (const char* bad : {"2foo", "", " 2", "-1", "5", "99999999999999999999999999999"}) {
            ScopedEnv groups("STRATA_MIMO_WINDOW_CPU_MAX_GROUPS", bad);
            std::vector<float> unused;
            err.clear();
            check(strata::mimo::run_verify_logits(dir.string().c_str(), {2}, unused, err) != 0 &&
                  err.find("STRATA_MIMO_WINDOW_CPU_MAX_GROUPS") != std::string::npos,
                  "strict whole-integer group cap refusal");
        }
        for (const char* key : {"STRATA_MIMO_TIME", "STRATA_MIMO_HANDOFF_EAGER"}) {
            ScopedEnv bad(key, "1");
            std::vector<float> unused;
            err.clear();
            check(strata::mimo::run_verify_logits(dir.string().c_str(), {2}, unused, err) != 0 &&
                  err.find("async mapped") != std::string::npos, "unsupported mapped fallback refused explicitly");
        }
        {
            ScopedEnv tieroff("STRATA_EXL3_CPU_TIER", "0");
            std::vector<float> unused;
            err.clear();
            check(strata::mimo::run_verify_logits(dir.string().c_str(), {2}, unused, err) != 0 &&
                  err.find("needs the CPU tier") != std::string::npos, "missing CPU tier refused");
            ScopedEnv groups("STRATA_MIMO_WINDOW_CPU_MAX_GROUPS", "0"),
                      mappedoff("STRATA_MIMO_WINDOW_HANDOFF", "0"),
                      expect("STRATA_MIMO_TEST_WINDOW_CPU_EXPECT", "zero");
            check(strata::mimo::run_verify_logits(dir.string().c_str(), {2}, unused, err) == 0,
                  "cap zero needs neither CPU tier nor mapped handoff");
        }
        {
            std::vector<float> baseline;
            {
                ScopedEnv off("STRATA_MIMO_WINDOW_CPU", "0");
                check(strata::mimo::run_verify_logits(dir.string().c_str(), {2, 4}, baseline, err) == 0,
                      "pending seam: GPU-only baseline ran");
            }
            std::vector<float> all;
            err.clear();
            int rc;
            {
                ScopedEnv pend("STRATA_MIMO_TEST_PENDING_INCOMING", "all"),
                          expect("STRATA_MIMO_TEST_WINDOW_CPU_EXPECT", "zero");
                rc = strata::mimo::run_verify_logits(dir.string().c_str(), {2, 4}, all, err);
            }
            check(rc == 0 && all.size() == baseline.size() &&
                  std::memcmp(all.data(), baseline.data(), all.size() * sizeof(float)) == 0,
                  "full pending-incoming: CPU jobs 0, GPU scratch rows bitwise the baseline");
            {
                ScopedEnv pend("STRATA_MIMO_TEST_PENDING_INCOMING", "half"),
                          expect("STRATA_MIMO_TEST_WINDOW_CPU_EXPECT", "jobs");
                std::vector<float> half;
                err.clear();
                check(strata::mimo::run_verify_logits(dir.string().c_str(), {2, 4}, half, err) == 0,
                      "half pending-incoming: CPU engages on unclaimed experts only (seam-checked)");
            }
        }
    }

    {
        const fs::path dir2 = base / "fixture-geo", cache2 = base / "cache-geo";
        build_fixture_geo(dir2, 0.22 / std::sqrt(32.0));
        std::printf("fixture-geo: %s (H=4096 FF=2048)\n", dir2.string().c_str());
        ScopedEnv window("STRATA_MIMO_WINDOW_HANDOFF", "1"), cpu("STRATA_MIMO_WINDOW_CPU", "1"),
                  tier("STRATA_EXL3_CPU_TIER", "1"), threads("STRATA_MIMO_CPU_WORKERS", "8"),
                  stats("STRATA_MIMO_WINDOW_CPU_STATS", "1"), cache0("STRATA_EXL3_CPU_CACHE_MIB", "0"),
                  zero("STRATA_MIMO_TEST_EXPERT_CACHE_ZERO", "1"),
                  rows("STRATA_MIMO_TEST_WINDOW_CPU_ROWS", "1");
        for (const char* cap : {"1", "2"}) {
            ScopedEnv groups("STRATA_MIMO_WINDOW_CPU_MAX_GROUPS", cap),
                      expect("STRATA_MIMO_TEST_WINDOW_CPU_EXPECT", "jobs");
            std::vector<float> native, packed;
            err.clear();
            const int a = strata::mimo::run_verify_logits(dir2.string().c_str(), {2, 4, 8}, native, err);
            if (a) std::printf("window-geo cap %s native error: %s\n", cap, err.c_str());
            int b;
            {
                ScopedEnv on("STRATA_MIMO_BAND8", "1"), root("STRATA_EXL3_BAND8_CACHE", cache2.string().c_str());
                err.clear();
                b = strata::mimo::run_verify_logits(dir2.string().c_str(), {2, 4, 8}, packed, err);
            }
            if (b) std::printf("window-geo cap %s packed error: %s\n", cap, err.c_str());
            check(a == 0 && b == 0, (std::string("window CPU real-geometry rows pass the 3%/12% "
                                                 "GPU oracle + wiring proofs cap=") + cap).c_str());
            check(a == 0 && b == 0 && native.size() == 14 * 256 && native.size() == packed.size() &&
                  std::memcmp(native.data(), packed.data(), native.size() * sizeof(float)) == 0,
                  (std::string("window CPU real-geometry native/Band8 logits bitwise cap=") + cap).c_str());
        }
    }

    {
        ScopedEnv on("STRATA_MIMO_BAND8", "1");
        std::vector<float> lg;
        err.clear();
        rc = strata::mimo::run_verify_logits(dir.string().c_str(), widths, lg, err);
        check(rc != 0 && err.find("STRATA_EXL3_BAND8_CACHE") != std::string::npos,
              "band8 without an explicit cache root errors naming the missing variable (before the build)");
    }
    {
        const std::string exe = self_exe();
        std::string cache_off, cache_on;
        const int rc_off = run_child(exe, base.string(), "0", "avx2", "tier0-avx2", cache_off);
        check(rc_off == 0, "fresh child: CPU_TIER=0 (explicit off) + avx2 cap loads the packed GPU run");
        const int rc_on = run_child(exe, base.string(), "1", "avx2", "tier1-avx2", cache_on);
        std::ifstream refused(base.string() + "/child-tier1-avx2.out");
        std::string refused_text((std::istreambuf_iterator<char>(refused)), std::istreambuf_iterator<char>());
        const bool named = refused_text.find("AVX-512BW") != std::string::npos ||
                           refused_text.find("ISA level") != std::string::npos;
        check(rc_on == 2 && named,
              "fresh child: CPU_TIER=1 + avx2 cap is refused with the ISA reason (flag VALUE, not presence)");
        std::error_code ec2;
        check(!fs::exists(cache_on, ec2),
              "the ISA refusal happened BEFORE any cache byte was written (no generation dir)");
    }
    {
        const std::string mimo = fs::path(self_exe()).parent_path().string() + "/strata-mimo";
        auto cli = [&](const std::string& extra, const std::string& cache_dir) {
            const std::string out = base.string() + "/cli.out";
            const std::string cmd = "STRATA_MIMO_BAND8=1 STRATA_EXL3_BAND8_CACHE='" + cache_dir + "' '" +
                                    mimo + "' --exl3 '" + dir.string() + "' --tokens 3 --n 2 " + extra +
                                    " > '" + out + "' 2>&1";
            const int r = std::system(cmd.c_str());
            std::ifstream f(out);
            return std::make_pair(r == -1 ? -1 : WEXITSTATUS(r),
                                  std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()));
        };
        {
            const auto [r, text] = cli("--expert-ram-cache -1 --max-context 512 --chunk 8",
                                       base.string() + "/cli-cache-ram");
            check(r != 0 && text.find("exactly 0") != std::string::npos &&
                  !fs::exists(base.string() + "/cli-cache-ram"),
                  "CLI: --expert-ram-cache -1 + band8 refused before any cache write");
        }
        {
            const auto [r, text] = cli("--peer-device 0 --max-context 512 --chunk 8",
                                       base.string() + "/cli-cache-peer");
            check(r != 0 && text.find("peer") != std::string::npos &&
                  !fs::exists(base.string() + "/cli-cache-peer"),
                  "CLI: --peer-device == primary + band8 refused before any cache write");
        }
    }

    {
        strata::Exl3Model plain(dir.string());
        check(plain.expert_layout() == strata::Exl3TrellisLayout::Native,
              "expert_layout() probes Native without a backing");
        std::vector<std::string> prefixes;
        for (int e = 0; e < 4; ++e)
            for (const char* proj : {"gate", "up", "down"})
                prefixes.push_back(strata::mimo_expert_tensor(1, e, proj));
        auto store = strata::Exl3Band8Store::build_or_open(dir.string(), cache.string(), prefixes);
        strata::Exl3Model packed(dir.string(), store);
        check(packed.expert_layout() == strata::Exl3TrellisLayout::Band8,
              "expert_layout() probes the backing's Band8");
        const strata::Exl3Linear ln = plain.linear(strata::mimo_expert_tensor(1, 2, "up"));
        const strata::Exl3Linear lb = packed.linear(strata::mimo_expert_tensor(1, 2, "up"));
        check(lb.layout == strata::Exl3TrellisLayout::Band8 && ln.layout == strata::Exl3TrellisLayout::Native,
              "linear() tags the packed expert Band8, the native source Native");
        check(lb.trellis != ln.trellis && lb.ki == ln.ki && lb.nj == ln.nj && lb.words() == ln.words(),
              "packed linear has its own payload pointer, identical geometry");
        std::string pn, pb;
        size_t on_, ob_, bn_, bb;
        bool en = plain.locate(strata::mimo_expert_tensor(1, 2, "up") + ".trellis", pn, on_, bn_);
        bool eb = packed.locate(strata::mimo_expert_tensor(1, 2, "up") + ".trellis", pb, ob_, bb);
        check(en && eb && pb != pn && pb == store->payload_path() && bb == bn_,
              "locate() hands the staging the backing's payload span (same bytes linear() maps)");
        std::string pd; size_t odd, bdd;
        bool ed = packed.locate("model.layers.0.mlp.gate_proj.trellis", pd, odd, bdd);
        check(ed && pd.find("model-00001-of-00001.safetensors") != std::string::npos,
              "dense projections still resolve the native source shard");
        check(store->record_count() == 3 * prefixes.size(), "record count is 3 planes per prefix");

        bool threw = false;
        try {
            k::Exl3ExpertStream s(dir.string(), 128, 2, 0, nullptr, (size_t) 1 << 20,
                                  (size_t) 512 << 20, 1, 2, 8, "model.layers.", store);
        } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()).find("ram_cache_bytes") != std::string::npos;
        }
        check(threw, "expert stream refuses ram_cache_bytes > 0 beside a backing (not silently lowered)");
        bool native_ok = false;
        try {
            k::Exl3ExpertStream s(dir.string(), 128, 2, 0, nullptr, (size_t) 1 << 20,
                                  (size_t) 512 << 20, 1, 2, 8, "model.layers.");
            native_ok = true;
        } catch (...) {}
        check(native_ok, "the native stream still accepts a managed RAM cache (default path unchanged)");

        k::Exl3Peer peer;
        std::vector<k::Exl3Peer::Entry> entries;
        for (int e = 0; e < 2; ++e) {
            k::Exl3Peer::Entry en;
            en.layer = 1;
            en.expert = e;
            auto set = [&](k::Exl3Mat& m, const strata::Exl3Linear& l) {
                m.trellis = l.trellis; m.suh = l.suh; m.svh = l.svh;
                m.ki = l.ki; m.nj = l.nj; m.bits = l.bits; m.frac = l.frac; m.cb = l.cb;
                m.layout = l.layout;
            };
            set(en.g, plain.linear(strata::mimo_expert_tensor(1, e, "gate")));
            set(en.u, plain.linear(strata::mimo_expert_tensor(1, e, "up")));
            set(en.d, plain.linear(strata::mimo_expert_tensor(1, e, "down")));
            entries.push_back(en);
        }
        check(peer.open(0, 128, entries, 16, 2, err), "native peer open (the None control)");
        if (!peer.valid()) { std::printf("open error: %s\n", err.c_str()); return 1; }
        {
            k::Exl3Peer::Replacement r;
            r.out = 0;
            r.in.layer = 1;
            r.in.expert = 3;
            auto set = [&](k::Exl3Mat& m, const strata::Exl3Linear& l) {
                m.trellis = l.trellis; m.suh = l.suh; m.svh = l.svh;
                m.ki = l.ki; m.nj = l.nj; m.bits = l.bits; m.frac = l.frac; m.cb = l.cb;
                m.layout = l.layout;
            };
            set(r.in.g, packed.linear(strata::mimo_expert_tensor(1, 3, "gate")));
            set(r.in.u, packed.linear(strata::mimo_expert_tensor(1, 3, "up")));
            set(r.in.d, packed.linear(strata::mimo_expert_tensor(1, 3, "down")));
            check(!peer.can_replace(r) && peer.replacement_bytes(r) == 0,
                  "native peer rejects a band8-tagged refill candidate (can_replace/bytes, before any withdraw)");
        }
        {
            k::Exl3Peer::Replacement r;
            r.out = 0;
            r.in.layer = 1;
            r.in.expert = 3;
            auto set = [&](k::Exl3Mat& m, const strata::Exl3Linear& l) {
                m.trellis = l.trellis; m.suh = l.suh; m.svh = l.svh;
                m.ki = l.ki; m.nj = l.nj; m.bits = l.bits; m.frac = l.frac; m.cb = l.cb;
                m.layout = l.layout;
            };
            set(r.in.g, plain.linear(strata::mimo_expert_tensor(1, 3, "gate")));
            set(r.in.u, plain.linear(strata::mimo_expert_tensor(1, 3, "up")));
            set(r.in.d, plain.linear(strata::mimo_expert_tensor(1, 3, "down")));
            check(peer.can_replace(r) && peer.replacement_bytes(r) > 0,
                  "the native candidate of the same geometry remains eligible (the guard is the tag only)");
        }
        peer.close();
        {
            std::vector<k::Exl3Peer::Entry> mixed = entries;
             const strata::Exl3Linear lg = packed.linear(strata::mimo_expert_tensor(1, 2, "gate"));
             mixed[1].g.layout = lg.layout;
             k::Exl3Peer mixed_peer;
             std::string mixed_err;
             const bool opened = mixed_peer.open(0, 128, mixed, 16, 2, mixed_err);
             check(!opened && mixed_err.find("mixed trellis layout") != std::string::npos,
                   "mixed-tag peer subset refused at open before allocation");
         }

         {
            std::vector<std::string> geo_prefixes;
            for (int e = 0; e < 4; ++e)
                for (const char* proj : {"gate", "up", "down"})
                    geo_prefixes.push_back(strata::mimo_expert_tensor(1, e, proj));
            const fs::path geo_dir = base / "fixture-geo", geo_cache = base / "cache-geo";
            auto geo_store = strata::Exl3Band8Store::build_or_open(geo_dir.string(), geo_cache.string(),
                                                                   geo_prefixes);
            strata::Exl3Model geo_plain(geo_dir.string());
            strata::Exl3Model geo_packed(geo_dir.string(), geo_store);
            auto entry_of = [&](const strata::Exl3Model& model, int e) {
                k::Exl3Peer::Entry en;
                en.layer = 1;
                en.expert = e;
                auto set = [&](k::Exl3Mat& t, const char* proj) {
                    const strata::Exl3Linear l = model.linear(strata::mimo_expert_tensor(1, e, proj));
                    t.trellis = l.trellis; t.suh = l.suh; t.svh = l.svh;
                    t.ki = l.ki; t.nj = l.nj; t.bits = l.bits; t.frac = l.frac; t.cb = l.cb;
                    t.layout = l.layout;
                };
                set(en.g, "gate"); set(en.u, "up"); set(en.d, "down");
                return en;
            };
            const k::Exl3Peer::Entry probe = entry_of(geo_packed, 0);
            const int EMB = probe.g.ki * 16, FFD = probe.g.nj * 16;
            check(EMB == 4096 && FFD == 2048 && probe.g.nj == 128 && probe.d.nj == 256,
                  (std::string("5b runs the real geometry (H=") + std::to_string(EMB) + " FF=" +
                   std::to_string(FFD) + " gate.nj=" + std::to_string(probe.g.nj) + " down.nj=" +
                   std::to_string(probe.d.nj) + ", not the identity-permutation mini shape)").c_str());
            {
                auto diff_words = [](const strata::Exl3Linear& a, const strata::Exl3Linear& b) {
                    const size_t n = (size_t) a.ki * a.nj * a.words();
                    size_t diff = 0;
                    const uint16_t* pa = a.trellis;
                    const uint16_t* pb = b.trellis;
                    for (size_t i = 0; i < n; ++i) diff += pa[i] != pb[i];
                    return diff;
                };
                const size_t dg = diff_words(geo_plain.linear(strata::mimo_expert_tensor(1, 0, "gate")),
                                             geo_packed.linear(strata::mimo_expert_tensor(1, 0, "gate")));
                const size_t dd = diff_words(geo_plain.linear(strata::mimo_expert_tensor(1, 0, "down")),
                                             geo_packed.linear(strata::mimo_expert_tensor(1, 0, "down")));
                std::printf("5b non-identity packed trellis: gate differing u16 words=%zu (of %zu), "
                            "down differing u16 words=%zu (of %zu)\n",
                            dg, (size_t) probe.g.ki * probe.g.nj * probe.g.words(), dd,
                            (size_t) probe.d.ki * probe.d.nj * probe.d.words());
                check(dg > 0 && dd > 0,
                      "native vs packed trellis words DIFFER (non-identity band-8 permutation)");
            }
            struct PackedOracle {
                std::vector<std::vector<uint8_t*>> planes;
                std::vector<k::Exl3Mat> g, u, d;
                strata::kernels::Exl3MoeWorkspace ws;
                bool add(const strata::Exl3Linear& lg, const strata::Exl3Linear& lu,
                         const strata::Exl3Linear& ld, std::string& err) {
                    const strata::Exl3Linear host[3] = {lg, lu, ld};
                    k::Exl3Mat devm[3];
                    std::vector<uint8_t*> mine;
                    for (int p = 0; p < 3; ++p) {
                        const size_t tr = (size_t) host[p].ki * (size_t) host[p].nj *
                                          (size_t) host[p].words() * 2;
                        const size_t sizes[3] = {tr, (size_t) host[p].ki * 16 * 2,
                                                 (size_t) host[p].nj * 16 * 2};
                        const void* src[3] = {host[p].trellis, host[p].suh, host[p].svh};
                        void* dst[3] = {};
                        for (int q = 0; q < 3; ++q) {
                            if (cudaMalloc(&dst[q], sizes[q]) != cudaSuccess) { err = "oracle plane alloc"; return false; }
                            if (cudaMemcpy(dst[q], src[q], sizes[q], cudaMemcpyHostToDevice) != cudaSuccess) {
                                err = "oracle plane upload"; return false;
                            }
                            mine.push_back((uint8_t*) dst[q]);
                        }
                        devm[p] = k::Exl3Mat{};
                        devm[p].trellis = (const uint16_t*) dst[0];
                        devm[p].suh = (const uint16_t*) dst[1];
                        devm[p].svh = (const uint16_t*) dst[2];
                        devm[p].ki = host[p].ki; devm[p].nj = host[p].nj;
                        devm[p].bits = host[p].bits; devm[p].frac = host[p].frac;
                        devm[p].cb = host[p].cb;
                        devm[p].layout = host[p].layout;
                    }
                    planes.push_back(std::move(mine));
                    g.push_back(devm[0]); u.push_back(devm[1]); d.push_back(devm[2]);
                    return true;
                }
                ~PackedOracle() { for (const auto& v : planes) for (uint8_t* p : v) (void) cudaFree(p); }
            };
            PackedOracle oracle;
            for (int e = 0; e < 3; ++e)
                if (!oracle.add(geo_packed.linear(strata::mimo_expert_tensor(1, e, "gate")),
                                geo_packed.linear(strata::mimo_expert_tensor(1, e, "up")),
                                geo_packed.linear(strata::mimo_expert_tensor(1, e, "down")), err)) {
                    std::printf("packed oracle setup error: %s\n", err.c_str());
                    ++g_failures;
                    break;
                }
            const int tokens = 4, topk = 3, routes = tokens * topk;
            std::vector<float> x((size_t) tokens * EMB);
            for (size_t i = 0; i < x.size(); ++i) x[i] = ((int) ((i * 71 + 5) % 2000) - 1000) * 0.001f;
            const std::vector<std::vector<int32_t>> windows{
                {2,0,1,2, 1,2,0,1, 0,1,2,0}, {1,1,2,0, 2,0,1,2, 0,2,2,1}};
            std::vector<int32_t> kind(routes, 2);
            auto oracle_rows = [&](const std::vector<int32_t>& ids, std::vector<float>& ref) {
                ref.assign((size_t) routes * EMB, 3.25f);
                strata::kernels::Exl3MoeWorkspace& ws = oracle.ws;
                ws.reserve(1, EMB, FFD, EMB, true);
                float* d_x32 = nullptr; uint16_t* d_x16 = nullptr, * d_row = nullptr;
                cudaStream_t st = nullptr;
                bool ok = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
                          cudaMalloc(&d_x32, x.size() * 4) == cudaSuccess &&
                          cudaMalloc(&d_x16, x.size() * 2) == cudaSuccess &&
                          cudaMalloc(&d_row, (size_t) EMB * 2) == cudaSuccess;
                if (ok) {
                    ok = cudaMemcpy(d_x32, x.data(), x.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
                    strata::kernels::f32_to_f16_bulk(d_x32, d_x16, (int64_t) x.size(), st);
                    ok = ok && cudaGetLastError() == cudaSuccess;
                }
                std::vector<uint16_t> h_row(EMB);
                for (int r = 0; ok && r < routes; ++r) {
                    const int e = ids[(size_t) r], tok = r / topk;
                    strata::kernels::exl3_moe_rows(&oracle.g[(size_t) e], &oracle.u[(size_t) e],
                                                   &oracle.d[(size_t) e], nullptr, 1,
                                                   d_x16 + (size_t) tok * EMB, d_row, st, &ws);
                    ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
                         cudaMemcpy(h_row.data(), d_row, EMB * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
                    for (int i = 0; i < EMB; ++i)
                        ref[(size_t) r * EMB + i] = strata::kernels::f32_from_f16(h_row[(size_t) i]);
                }
                if (d_x32) (void) cudaFree(d_x32);
                if (d_x16) (void) cudaFree(d_x16);
                if (d_row) (void) cudaFree(d_row);
                if (st) (void) cudaStreamDestroy(st);
                return ok;
            };
            auto row_rel5e3 = [](const float* a, const float* b, size_t n, double* worst_out) {
                double scale = 0, worst = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return false;
                    scale = std::max(scale, (double) std::fabs(b[i]));
                    worst = std::max(worst, (double) std::fabs(a[i] - b[i]));
                }
                *worst_out = worst / std::max(1e-6, scale);
                return *worst_out <= 5e-3;
            };
            auto row_sane = [](const float* p, size_t n) {
                bool varied = false;
                for (size_t i = 0; i < n; ++i) {
                    if (!std::isfinite(p[i])) return false;
                    if (p[i] != p[0]) varied = true;
                }
                return varied;
            };
            auto env_is = [](const char* name, const char* value) {
                const char* v = std::getenv(name);
                return v && std::strcmp(v, value) == 0;
            };
            const bool native_mode = env_is("STRATA_EXL3_RDNA", "1") &&
                                     env_is("STRATA_EXL3_FUSE", "3") &&
                                     env_is("STRATA_EXL3_RDNA_NATIVE", "1") &&
                                     env_is("STRATA_EXL3_NATIVE_GROUPED", "1") &&
                                     env_is("STRATA_EXL3_PEER_NATIVE_WIDTH4", "1") &&
                                     env_is("STRATA_EXL3_GEMV_SPLIT", "1");
            std::printf("5b mode: %s (widths labeled REQUESTED unless dispatched)\n",
                        native_mode ? "native-flags (width-4 native dispatch asserted)"
                                    : "default (global RDNA off; fallback dispatch types allowed)");
            const char* saved_w = std::getenv("STRATA_EXL3_PEER_MULTIROW");
            const char* saved_f = std::getenv("STRATA_EXL3_PEER_MULTIROW_FRAC");
            const std::string keep_w = saved_w ? saved_w : "", keep_f = saved_f ? saved_f : "";
            auto set_env = [](const char* name, const char* value) {
                if (value) setenv(name, value, 1); else unsetenv(name);
            };
            std::vector<float> ref, ref2;
            bool oracle_ok = oracle_rows(windows[0], ref) && oracle_rows(windows[1], ref2);
            check(oracle_ok && std::all_of(ref.begin(), ref.end(), [](float v) { return v != 3.25f; }) &&
                      std::all_of(ref.begin(), ref.end(), [](float v) { return std::isfinite(v); }) &&
                      std::all_of(ref2.begin(), ref2.end(), [](float v) { return std::isfinite(v); }),
                  "packed independent oracle produced finite rows (not sentinels) for both windows");
            for (const char* width : {"0", "2", "4"}) {
                set_env("STRATA_EXL3_PEER_MULTIROW", width);
                set_env("STRATA_EXL3_PEER_MULTIROW_FRAC", "1");
                std::vector<k::Exl3Peer::Entry> native_sub, packed_sub;
                for (int e = 0; e < 3; ++e) {
                    native_sub.push_back(entry_of(geo_plain, e));
                    packed_sub.push_back(entry_of(geo_packed, e));
                }
                k::Exl3Peer native_peer, packed_peer;
                std::string nerr, perr;
                const bool nopen = native_peer.open(0, EMB, native_sub, 8, 3, nerr);
                const bool popen = packed_peer.open(0, EMB, packed_sub, 8, 3, perr);
                check(nopen && popen, (std::string("packed subset peer opens at REQUESTED width ") +
                                       width + " (H=" + std::to_string(EMB) + ")").c_str());
                if (!popen) { std::printf("packed open error: %s\n", perr.c_str()); break; }
                bool tags = true;
                for (int e = 0; e < 3; ++e) {
                    tags = tags && packed_peer.slot_layout(1, e) == strata::Exl3TrellisLayout::Band8;
                    tags = tags && native_peer.slot_layout(1, e) == strata::Exl3TrellisLayout::Native;
                }
                check(tags, (std::string("open-filled slots carry their entries' layout tag at REQUESTED width ") +
                             width + " (pre-fix: Native default over packed planes)").c_str());
                bool bytes = true, close = true, sane = true;
                const int64_t w4_before = packed_peer.native_width4_calls();
                for (size_t w = 0; w < windows.size(); ++w) {
                    const auto& ids = windows[w];
                    const std::vector<float>& reference = w == 0 ? ref : ref2;
                    std::vector<float> want((size_t) routes * EMB, 3.25f), got = want;
                    if (!native_peer.launch(1, x.data(), ids.data(), tokens, topk, kind.data(), nerr) ||
                        !native_peer.finish(want.data(), nerr) ||
                        !packed_peer.launch(1, x.data(), ids.data(), tokens, topk, kind.data(), perr) ||
                        !packed_peer.finish(got.data(), perr)) {
                        std::printf("width %s launch error native='%s' packed='%s'\n", width,
                                    nerr.c_str(), perr.c_str());
                        bytes = close = false;
                        break;
                    }
                    bytes = bytes && std::memcmp(want.data(), got.data(), got.size() * sizeof(float)) == 0;
                    sane = sane && row_sane(got.data(), (size_t) routes * EMB);
                    double worst_rel = 0;
                    for (int r = 0; r < routes; ++r) {
                        double w = 0;
                        const bool ok_row = row_rel5e3(got.data() + (size_t) r * EMB,
                                                        reference.data() + (size_t) r * EMB, EMB, &w);
                        close = close && ok_row;
                        worst_rel = std::max(worst_rel, w);
                    }
                    std::printf("REQUESTED width %s window %zu vs independent oracle: "
                                "worst row rel %.4g %s\n",
                                width, w, worst_rel, close ? "" : "(over 5e-3)");
                }
                std::printf("REQUESTED width %s: grouped_launches=%lld native_width4_calls=%lld->%lld\n",
                            width, (long long) packed_peer.grouped_launches(), (long long) w4_before,
                            (long long) packed_peer.native_width4_calls());
                check(sane, (std::string("packed peer rows are finite and varied at REQUESTED width ") +
                             width).c_str());
                check(bytes, (std::string("packed peer rows BYTE-equal the native twin at REQUESTED width ") +
                              width).c_str());
                check(close, (std::string("packed peer rows match the independent oracle (5e-3/row) at "
                                          "REQUESTED width ") + width).c_str());
                if (native_mode && std::string(width) == "4") {
                    check(packed_peer.native_width4() &&
                          packed_peer.native_width4_calls() > w4_before,
                          "native-flags mode: width 4 ACTUALLY dispatched the native width-4 arm "
                          "(counter rose); REQUESTED alone would not pass this");
                }
                if (std::string(width) == "4") {
                    check(packed_peer.enable_adaptation(4, (size_t) 8 << 20, perr) &&
                          native_peer.enable_adaptation(4, (size_t) 8 << 20, nerr),
                          "adaptation enabled on both tiers");
                    k::Exl3Peer::Replacement pr, nr;
                    pr.out = nr.out = 0;
                    pr.in = entry_of(geo_packed, 3);
                    nr.in = entry_of(geo_plain, 3);
                    check(packed_peer.can_replace(pr) && packed_peer.replacement_bytes(pr) > 0 &&
                          native_peer.can_replace(nr) && native_peer.replacement_bytes(nr) > 0,
                          "the incoming expert 3 (same geometry) is replace-eligible on both tiers");
                    std::vector<k::Exl3Peer::Replacement> landed;
                    bool adapt = packed_peer.replace({pr}, perr) &&
                                 packed_peer.apply_refill(true, landed, perr) && landed.size() == 1 &&
                                 native_peer.replace({nr}, nerr) &&
                                 native_peer.apply_refill(true, landed, nerr) && landed.size() == 1;
                    check(adapt, "replace + apply_refill landed on both tiers (raw pinned sources)");
                    check(!packed_peer.has(1, 0) && packed_peer.has(1, 3) &&
                          packed_peer.slot_layout(1, 3) == strata::Exl3TrellisLayout::Band8,
                          "the landed slot stays Band8-tagged (the pre-fix mixed-tag source)");
                    if (adapt) {
                        const std::vector<int32_t> after{3,1,2,3, 2,3,1,2, 1,2,3,1};
                        std::vector<float> want((size_t) routes * EMB, 3.25f), got = want;
                        const bool ran = native_peer.launch(1, x.data(), after.data(), tokens, topk,
                                                            kind.data(), nerr) &&
                                         native_peer.finish(want.data(), nerr) &&
                                         packed_peer.launch(1, x.data(), after.data(), tokens, topk,
                                                            kind.data(), perr) &&
                                         packed_peer.finish(got.data(), perr);
                        check(ran && std::memcmp(want.data(), got.data(), got.size() * sizeof(float)) == 0,
                              "post-adapt packed rows byte-equal the native twin (no mixed-layout refusal)");
                    }
                }
                native_peer.close();
                packed_peer.close();
            }
            resident_exchange_check(geo_dir,geo_store);
            resident_direct_dma_check(geo_dir,geo_store);
            resident_direct_dma_mixed_check(base);
            set_env("STRATA_EXL3_PEER_MULTIROW", keep_w.empty() ? nullptr : keep_w.c_str());
            set_env("STRATA_EXL3_PEER_MULTIROW_FRAC", keep_f.empty() ? nullptr : keep_f.c_str());
         }
     }

    uintmax_t payload = 0;
    bool found_payload = false;
    if (fs::exists(cache))
        for (const auto& gen : fs::directory_iterator(cache))
            if (fs::is_directory(gen)) {
                std::error_code ec2;
                const uintmax_t b = fs::file_size(gen.path() / "payload.bin", ec2);
                if (!ec2) { payload += b; found_payload = true; }
            }
    check(found_payload && payload <= (uintmax_t) 32 << 20,
          "packed cache payload is tiny (<= 32 MiB, no real cache)");
    if (g_failures == 0)
        std::printf("ALL MIMO BAND8 INTEGRATION CHECKS PASSED (%zu logits float values compared)\n", lg_native.size());
    return g_failures == 0 ? 0 : 1;
}
