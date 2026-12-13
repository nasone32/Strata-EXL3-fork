// src/program/hy4_exl3.cpp - the Hy4 Flash EXL3 checkpoint directory for the native runner (hy4_exl3.hpp).
#include "hy4_exl3.hpp"
#include "hy4_platform.hpp"

#include "strata/artifact/exl3_model.hpp"
#include "strata/artifact/safetensors.hpp"
#include "strata/core/exl3_band8_permute.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/cpu/exl3.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <fcntl.h>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#include <utility>

namespace strata::hy4x {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("Hy4 EXL3: " + what); }
void need(bool ok, const std::string& what) {
    if (!ok) fail(what);
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    need(bool(in), "cannot open " + path);
    std::ostringstream text;
    text << in.rdbuf();
    need(bool(text), "cannot read " + path);
    return text.str();
}

std::string shape_text(const std::vector<int64_t>& shape) {
    std::string out = "[";
    for (size_t i = 0; i < shape.size(); ++i) out += (i ? ", " : "") + std::to_string(shape[i]);
    return out + "]";
}

// ---- JSON: enough for config.json and a safetensors header ----
struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool boolean = false;
    double number = 0;
    std::string text;
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> members;
    const Json* find(const std::string& key) const {
        for (const auto& kv : members)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
    const Json& at(const std::string& key) const {
        const Json* v = find(key);
        need(v != nullptr, "missing key " + key);
        return *v;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& text) : p_(text.data()), end_(text.data() + text.size()) {}
    Json parse() {
        Json v = value();
        space();
        need(p_ == end_, "trailing data after the JSON value");
        return v;
    }

private:
    const char* p_;
    const char* end_;

    void space() {
        while (p_ != end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }
    char peek() const {
        if (p_ == end_) fail("unexpected end of JSON");
        return *p_;
    }
    void expect(char c) {
        if (peek() != c) fail(std::string("unexpected character '") + peek() + "' in JSON");
        ++p_;
    }
    bool literal(const char* word) {
        const size_t n = std::strlen(word);
        if (size_t(end_ - p_) < n || std::memcmp(p_, word, n) != 0) return false;
        p_ += n;
        return true;
    }
    unsigned hex4() {
        unsigned v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = peek();
            unsigned d;
            if (c >= '0' && c <= '9') d = unsigned(c - '0');
            else if (c >= 'a' && c <= 'f') d = unsigned(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = unsigned(c - 'A' + 10);
            else fail("bad \\u escape in JSON");
            v = v * 16 + d;
            ++p_;
        }
        return v;
    }
    static void utf8(std::string& s, unsigned cp) {
        if (cp < 0x80) {
            s.push_back(char(cp));
        } else if (cp < 0x800) {
            s.push_back(char(0xC0 | (cp >> 6)));
            s.push_back(char(0x80 | (cp & 63)));
        } else if (cp < 0x10000) {
            s.push_back(char(0xE0 | (cp >> 12)));
            s.push_back(char(0x80 | ((cp >> 6) & 63)));
            s.push_back(char(0x80 | (cp & 63)));
        } else {
            s.push_back(char(0xF0 | (cp >> 18)));
            s.push_back(char(0x80 | ((cp >> 12) & 63)));
            s.push_back(char(0x80 | ((cp >> 6) & 63)));
            s.push_back(char(0x80 | (cp & 63)));
        }
    }
    std::string string() {
        expect('"');
        std::string s;
        for (;;) {
            if (p_ == end_) fail("unterminated JSON string");
            const char c = *p_++;
            if (c == '"') break;
            if (c != '\\') {
                s.push_back(c);
                continue;
            }
            if (p_ == end_) fail("unterminated JSON escape");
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
                case 'u': {
                    unsigned cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                        p_ += 2;
                        const unsigned low = hex4();
                        if (low >= 0xDC00 && low <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    }
                    utf8(s, cp);
                    break;
                }
                default: fail("bad JSON escape");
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
                need(d == ',', "expected ',' or '}' in JSON");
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
                need(d == ',', "expected ',' or ']' in JSON");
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
            while (p_ != end_ && ((unsigned(*p_ - '0') < 10) || *p_ == '.' || *p_ == 'e' || *p_ == 'E' ||
                                  *p_ == '+' || *p_ == '-'))
                ++p_;
            need(p_ != begin, "bad JSON number");
            const std::string text(begin, p_);
            char* stop = nullptr;
            v.number = std::strtod(text.c_str(), &stop);
            need(stop == text.c_str() + text.size(), "bad JSON number " + text);
        }
        return v;
    }
};

Json parse_json(const std::string& text, const std::string& what) {
    try {
        return JsonParser(text).parse();
    } catch (const std::runtime_error& error) {
        fail(what + ": " + error.what());
    }
}

int integer(const Json& object, const std::string& key, const std::string& where) {
    const Json& v = object.at(key);
    need(v.kind == Json::Number && std::isfinite(v.number) && v.number == std::floor(v.number) &&
             std::abs(v.number) < 1e15,
         where + ": " + key + " is not an integer");
    return int(v.number);
}
double real(const Json& object, const std::string& key, const std::string& where) {
    const Json& v = object.at(key);
    need(v.kind == Json::Number && std::isfinite(v.number), where + ": " + key + " is not a number");
    return v.number;
}
std::string text_of(const Json& object, const std::string& key, const std::string& where) {
    const Json& v = object.at(key);
    need(v.kind == Json::String, where + ": " + key + " is not a string");
    return v.text;
}
std::vector<std::string> strings(const Json& object, const std::string& key, const std::string& where) {
    const Json& v = object.at(key);
    need(v.kind == Json::Array, where + ": " + key + " is not an array");
    std::vector<std::string> out;
    for (const Json& item : v.items) {
        need(item.kind == Json::String, where + ": " + key + " holds a non-string");
        out.push_back(item.text);
    }
    return out;
}

Tensor tensor(const uint8_t* data, int rows, int cols, int type, size_t stride) {
    Tensor t;
    t.data = data;
    t.cols = cols;
    t.rows = rows;
    t.type = type;
    t.stride = stride;
    return t;
}

size_t trellis_bytes_of(int ki, int nj, int words) {
    return size_t(ki) * nj * words * 2 + size_t(ki + nj) * 16 * 2;
}

// One tensor of an open safetensors file, checked against the dtype and shape the runner needs.
const uint8_t* stored(const SafetensorsFile& f, const std::string& name, const char* dtype,
                      const std::vector<int64_t>& shape) {
    const StTensor* t = f.find(name);
    need(t && t->dtype == dtype && t->shape == shape, "missing or incompatible tensor " + name + " (need " +
                                                          dtype + " of shape " + shape_text(shape) + ")");
    return f.data(*t);
}

// Engram hash rows are isolated: readahead around a bucket only displaces useful pages.
void advise_random(const uint8_t* data, size_t bytes) {
#if !defined(_WIN32)
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0 || !bytes) return;
    const size_t begin = reinterpret_cast<size_t>(data);
    const size_t start = (begin / size_t(page) + 1) * size_t(page);
    const size_t end = (begin + bytes) / size_t(page) * size_t(page);
    if (end > start) (void)::madvise(reinterpret_cast<void*>(start), end - start, MADV_RANDOM);
#else
    (void)data;
    (void)bytes;
#endif
}

} // namespace

bool is_checkpoint(const std::string& path) {
    if (!hy4_platform::is_directory(path.c_str())) return false;
    for (const char* name : {"/config.json", "/model.safetensors.index.json"}) {
        const std::string file = path + name;
        if (hy4_platform::path_type(file.c_str()) != hy4_platform::PathType::File) return false;
    }
    return true;
}

struct Checkpoint::Impl {
    std::string dir;
    Config cfg;
    std::unique_ptr<Exl3Model> model;                                   // the index and the trellis linears
    std::map<std::string, std::unique_ptr<SafetensorsFile>> files;      // the shards, for tensors as stored
    std::deque<std::vector<uint8_t>> owned;                             // every host copy made here
    std::deque<TrellisLinear> linears;
    std::deque<Exl3Ring> rings;
    std::vector<Engram> engram;
    std::vector<Tensor> k_b, v_b;                                       // per layer, from kv_b_proj
    std::vector<std::vector<uint8_t>> keys, values;                       // their BF16 rows before ownership
    std::vector<std::array<std::vector<kernels::cpu::Exl3CpuMatrix>, 3>> expert_mats;   // per layer
    std::map<int, int> expert_cb;                                         // MoE layer -> its experts' codebook
    std::vector<uint64_t> token_map;
    std::vector<Span> spans;
    std::unique_ptr<kernels::cpu::Exl3CpuMoe> tier = std::make_unique<kernels::cpu::Exl3CpuMoe>();
    std::string timing;                                     // startup phases, for the report
    std::map<int, std::vector<uint64_t>> engram_vocab;   // Engram layer id -> its heads' hash moduli
    std::vector<int> no_ngram;                           // tokens that own no n-gram
    int engram_pad = -1;
    uint64_t pad = 0;
    size_t materialized = 0, trellis = 0, dense = 0;

    // The owned host arena (stage_arena): every routed expert's record, once staged.
    std::unique_ptr<uint8_t[]> arena;
    size_t arena_bytes = 0, arena_record = 0;
    bool arena_band8 = false;
    bool arena_avx2_swz2 = false;
    std::vector<int> arena_layer;            // decoder layer -> its index among the MoE layers (-1: dense)
    std::string arena_report;

    // A zeroed host copy of `count` values, owned by the checkpoint.
    template<class T>
    T* own(size_t count) {
        return reinterpret_cast<T*>(own_bytes(std::vector<uint8_t>(count * sizeof(T))));
    }
    // Take over a filled host copy; the pointer stays valid for the checkpoint's life.
    uint8_t* own_bytes(std::vector<uint8_t>&& bytes) {
        materialized += bytes.size();
        owned.emplace_back(std::move(bytes));
        return owned.back().data();
    }

    const SafetensorsFile& file(const std::string& name) {
        std::string path;
        size_t offset = 0, bytes = 0;
        need(model->locate(name, path, offset, bytes), "no tensor " + name + " in the index");
        auto it = files.find(path);
        if (it == files.end()) it = files.emplace(path, std::make_unique<SafetensorsFile>(path)).first;
        return *it->second;
    }

    // A tensor as the pack stores it, with the dtype and shape the runner needs.
    const uint8_t* raw(const std::string& name, const char* dtype, const std::vector<int64_t>& shape) {
        return stored(file(name), name, dtype, shape);
    }

    // A copy of a BF16 / F16 / F32 tensor as F32: the runner reads every small vector as F32.
    float* f32_values(const std::string& name, size_t count) {
        const SafetensorsFile& f = file(name);
        const StTensor* t = f.find(name);
        need(t && t->nelem() == count, "missing or incompatible tensor " + name);
        const auto* p = f.data(*t);
        float* out = own<float>(count);
        if (t->dtype == "BF16") {
            const auto* s = reinterpret_cast<const uint16_t*>(p);
            for (size_t i = 0; i < count; ++i) out[i] = kernels::f32_from_bf16(s[i]);
        } else if (t->dtype == "F16") {
            const auto* s = reinterpret_cast<const uint16_t*>(p);
            for (size_t i = 0; i < count; ++i) out[i] = kernels::f32_from_f16(s[i]);
        } else if (t->dtype == "F32") {
            std::memcpy(out, p, count * sizeof(float));
        } else {
            fail("tensor " + name + " is " + t->dtype + ", not a 16- or 32-bit float");
        }
        return out;
    }

    Tensor vector_f32(const std::string& name, int n) {
        return tensor(reinterpret_cast<const uint8_t*>(f32_values(name, size_t(n))), n, 1, 0, size_t(n) * 4);
    }

    // A tensor as stored: rows of `cols` values (the pack keeps [out, in]); one row is a vector.
    Tensor direct(const std::string& name, const char* dtype, int rows, int cols, int type) {
        const uint8_t* p = raw(name, dtype, rows == 1 ? std::vector<int64_t>{cols} : std::vector<int64_t>{rows, cols});
        return tensor(p, rows, cols, type, size_t(cols) * (type == 30 ? 2 : 4));
    }

    // One trellis linear; `out` is the logical output count where the pack padded the projection.
    Tensor linear(const std::string& name, int out, int in) {
        const strata::Exl3Linear L = model->linear(name);
        need(L.layout == Exl3TrellisLayout::Native, name + ": not in the safetensors trellis order");
        need(L.in() == in && L.out() >= out && out % 16 == 0 && (L.out() - out) % 16 == 0,
             name + ": a " + std::to_string(L.out()) + " x " + std::to_string(L.in()) + " linear, expected " +
                 std::to_string(out) + " x " + std::to_string(in));
        linears.push_back({L.trellis, L.suh, L.svh, L.ki, L.nj, L.bits, L.cb, out, L.frac});
        trellis += trellis_bytes_of(L.ki, L.nj, L.words());
        Tensor t;
        t.cols = in;
        t.rows = out;
        t.type = kExl3;
        t.exl = &linears.back();
        return t;
    }

    // A hyper-connection site (F32 as stored): <prefix>.hc_fn/_base/_scale for a layer's hc_pre,
    // model.hc_head.hc_head_* for the head.  The layer sites mix pre and post weights for every
    // stream (2*HC rows), the head only the pre weights (HC).
    Mix site(const std::string& prefix, bool head) {
        const int n = head ? HC : 2 * HC;
        Mix m;
        const std::string leaf = head ? ".hc_head" : ".hc";
        m.fn = direct(prefix + leaf + "_fn", "F32", n, HC * H, 0);
        m.base = direct(prefix + leaf + "_base", "F32", 1, n, 0);
        m.scale = direct(prefix + leaf + "_scale", "F32", 1, head ? 1 : 2, 0);
        return m;
    }

    Config read_config(const Json& root) const;
    void open_engram();
    void build_token_map();
    void build_kv_b();
    void build_experts();
};

namespace {

// Output tiles [first, first + count) of the linear: their trellis tiles gathered in the order a
// whole [ki, count] trellis holds them, decoded by the CPU reference into part[in][count * 16].
void reconstruct_chunk(const TrellisLinear& L, int first, int count, std::vector<uint16_t>& tiles,
                       std::vector<uint16_t>& part) {
    const int w = L.words();
    tiles.resize(size_t(L.ki) * count * w);
    part.resize(size_t(L.in()) * count * 16);
    for (int kt = 0; kt < L.ki; ++kt)
        std::memcpy(tiles.data() + size_t(kt) * count * w, L.trellis + (size_t(kt) * L.nj + first) * w,
                    size_t(count) * w * 2);
    kernels::cpu::exl3_reconstruct_weight(tiles.data(), L.ki, count, L.bits, kernels::cpu::Exl3Codebook(L.cb),
                                          L.suh, L.svh + size_t(first) * 16, part.data(), L.frac);
}

TrellisLinear linear_of(const strata::Exl3Linear& L) {
    return {L.trellis, L.suh, L.svh, L.ki, L.nj, L.bits, L.cb, L.out(), L.frac};
}

size_t part_trellis_bytes(const TrellisLinear& L) { return size_t(L.ki) * L.nj * L.words() * 2; }
size_t part_suh_bytes(const TrellisLinear& L) { return size_t(L.ki) * 16 * 2; }
size_t part_svh_bytes(const TrellisLinear& L) { return size_t(L.nj) * 16 * 2; }

#if defined(_WIN32)
using FileOffset = int64_t;
#else
using FileOffset = off_t;
#endif

// A whole byte range from a file descriptor at `at`, in a loop: reads may return short.
void pread_exact(int fd, void* dst, size_t bytes, FileOffset at, const std::string& path) {
    auto* out = static_cast<uint8_t*>(dst);
    while (bytes > 0) {
#if defined(_WIN32)
        const auto got = strata::platform::read_at(fd, out, bytes, at);
#else
        const ssize_t got = ::pread(fd, out, bytes, at);
#endif
        if (got <= 0) fail("cannot read " + std::to_string(bytes) + " bytes at " + std::to_string(at) + " of " + path +
                           (got < 0 ? std::string(": ") + std::strerror(errno) : std::string()));
        out += got;
        at += got;
        bytes -= size_t(got);
    }
}

} // namespace

// ---- an expert's packed record ----

size_t record_align(size_t n) { return (n + kRecordAlign - 1) & ~(kRecordAlign - 1); }

RecordParts expert_record_layout(const TrellisLinear& gate, const TrellisLinear& up, const TrellisLinear& down) {
    RecordParts p;
    size_t at = 0;
    const TrellisLinear* parts[3] = {&gate, &up, &down};
    for (int i = 0; i < 3; ++i) {
        const TrellisLinear& L = *parts[i];
        // The runner's experts share one mul1 record layout for a device's slots.
        need(L.in() == F && L.out == F && L.words() == gate.words() && L.cb == 2,
             "a routed expert is not a " + std::to_string(F) + " x " + std::to_string(F) +
                 " native mul1 trellis at one bitrate");
        p.trellis[size_t(i)] = at;
        at += record_align(part_trellis_bytes(L));
        p.suh[size_t(i)] = at;
        at += record_align(part_suh_bytes(L));
        p.svh[size_t(i)] = at;
        at += record_align(part_svh_bytes(L));
    }
    p.bytes = at;
    return p;
}

size_t expert_record_bytes(const TrellisLinear& gate, const TrellisLinear& up, const TrellisLinear& down) {
    return expert_record_layout(gate, up, down).bytes;
}

void gather_expert_record(uint8_t* dst, const TrellisLinear& gate, const TrellisLinear& up,
                          const TrellisLinear& down) {
    const RecordParts p = expert_record_layout(gate, up, down);
    const TrellisLinear* parts[3] = {&gate, &up, &down};
    for (int i = 0; i < 3; ++i) {
        const TrellisLinear& L = *parts[size_t(i)];
        if (L.avx2_swz2) {
            strata::exl3_avx2_swz2_unpermute(L.trellis, reinterpret_cast<uint16_t*>(dst + p.trellis[size_t(i)]),
                                             uint32_t(L.ki), uint32_t(L.nj), L.bits);
        } else {
            std::memcpy(dst + p.trellis[size_t(i)], L.trellis, part_trellis_bytes(L));
        }
        std::memcpy(dst + p.suh[size_t(i)], L.suh, part_suh_bytes(L));
        std::memcpy(dst + p.svh[size_t(i)], L.svh, part_svh_bytes(L));
    }
}

void copy_expert_record_for_gpu(uint8_t* dst, const uint8_t* src, const RecordParts& p,
                                int ki, int nj, int bits, bool avx2_swz2) {
    if (!avx2_swz2) {
        std::memcpy(dst, src, p.bytes);
        return;
    }
    const size_t suh_n = size_t(ki) * 16 * sizeof(uint16_t);
    const size_t svh_n = size_t(nj) * 16 * sizeof(uint16_t);
    for (int i = 0; i < 3; ++i) {
        strata::exl3_avx2_swz2_unpermute(reinterpret_cast<const uint16_t*>(src + p.trellis[size_t(i)]),
                                         reinterpret_cast<uint16_t*>(dst + p.trellis[size_t(i)]),
                                         uint32_t(ki), uint32_t(nj), bits);
        std::memcpy(dst + p.suh[size_t(i)], src + p.suh[size_t(i)], suh_n);
        std::memcpy(dst + p.svh[size_t(i)], src + p.svh[size_t(i)], svh_n);
    }
}


void reconstruct(const TrellisLinear& L, uint16_t* out) {
    const int n = L.nj * 16;
    const int chunks = (L.nj + kReconstructChunk - 1) / kReconstructChunk;
    // From inside another parallel region (a caller's layer loop) the chunks run on the calling thread.
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
    for (int c = 0; c < chunks; ++c) {
        const int first = c * kReconstructChunk, count = std::min(kReconstructChunk, L.nj - first);
        std::vector<uint16_t> tiles, part;
        reconstruct_chunk(L, first, count, tiles, part);
        for (int i = 0; i < L.in(); ++i)
            std::memcpy(out + size_t(i) * n + size_t(first) * 16, part.data() + size_t(i) * count * 16,
                        size_t(count) * 16 * 2);
    }
}

namespace {

// kv_b_proj reconstructs to [latent, heads * (NoR + V)]: per head NoR key rows then V value rows.
// The runner multiplies the key half transposed (attn_k_b is [NoR, Kr] per head in the GGUF), so
// both halves are materialized once in that shape as BF16.  One chunk of output columns at a time.
void split_kv_b_chunk(const strata::Exl3Linear& L, int first, int count, const std::vector<uint16_t>& part,
                      uint8_t* key, uint8_t* value) {
    const int heads = L.out() / (NoR + V), width = count * 16;
    auto* k = key;
    auto* v = value;
    for (int h = 0; h < heads; ++h) {
        // This chunk's share of the head's rows: a < NoR of them are keys, the rest values.
        const int begin = std::max(first * 16, h * (NoR + V)), end = std::min(first * 16 + width, (h + 1) * (NoR + V));
        if (begin >= end) continue;
        for (int o = begin; o < end; ++o) {
            const int a = o - h * (NoR + V), column = o - first * 16;
            for (int c = 0; c < Kr; ++c) {
                // The reconstruction is fp16; the GGUF shapes are kept in BF16, one rounding.
                const uint16_t b = kernels::bf16_from_f32(kernels::f32_from_f16(part[size_t(c) * width + column]));
                if (a < NoR) {
                    // attn_k_b ne = [NoR, Kr, heads]: element (n, k, h) at (h * Kr + k) * NoR + n
                    std::memcpy(k + (size_t(h) * Kr + c) * NoR * 2 + size_t(a) * 2, &b, 2);
                } else {
                    // attn_v_b ne = [Kr, V, heads]: element (k, o, h) at (h * V + o) * Kr + k
                    std::memcpy(v + (size_t(h) * V + (a - NoR)) * Kr * 2 + size_t(c) * 2, &b, 2);
                }
            }
        }
    }
}

} // namespace

Config Checkpoint::Impl::read_config(const Json& root) const {
    const std::string where = "config.json";
    need(text_of(root, "model_type", where) == "hy_v4_flash", where + ": not a hy_v4_flash model");
    need(text_of(root.at("quantization_config"), "quant_method", where) == "exl3",
         where + ": the weights are not EXL3 (quant_method)");
    const Json& t = root.at("text_config");
    const std::string tw = where + " text_config";
    Config c;
    c.layers = integer(t, "num_hidden_layers", tw);
    c.hidden = integer(t, "hidden_size", tw);
    c.hc = integer(t, "hc_mult", tw);
    c.q_rank = integer(t, "q_lora_rank", tw);
    c.kv_rank = integer(t, "kv_lora_rank", tw);
    c.rope = integer(t, "qk_rope_head_dim", tw);
    c.nope = integer(t, "qk_nope_head_dim", tw);
    c.v = integer(t, "v_head_dim", tw);
    c.index_heads = integer(t, "index_n_heads", tw);
    c.index_dim = integer(t, "index_head_dim", tw);
    c.index_topk = integer(t, "index_topk", tw);
    c.index_group = integer(t, "compressed_indexer_compress_ratio", tw);
    c.window = integer(t, "sliding_window", tw);
    c.dense_ff = integer(t, "intermediate_size", tw);
    c.n_experts = integer(t, "n_routed_experts", tw);
    c.top = integer(t, "num_experts_per_tok", tw);
    c.latent = integer(t, "routed_expert_hidden_size", tw);
    c.n_shared = integer(t, "n_shared_experts", tw);
    c.vocab = integer(t, "vocab_size", tw);
    c.engram_max_ngram = integer(t, "engram_max_ngram_size", tw);
    c.engram_heads_per_ngram = integer(t, "engram_n_head_per_ngram", tw);
    c.engram_row_dim = integer(t, "engram_n_embed_per_ngram", tw) / std::max(1, c.engram_heads_per_ngram);
    c.eos_id = integer(t, "eos_token_id", tw);
    c.eps = float(real(t, "rms_norm_eps", tw));
    c.hc_eps = float(real(t, "hc_eps", tw));
    c.hc_magnitude = float(real(t, "hc_magnitude", tw));
    c.route_scale = float(real(t, "routed_scaling_factor", tw));
    need(integer(t, "max_position_embeddings", tw) == 1048576, tw + ": only the 1,048,576-token context is supported");
    need(text_of(t, "compressed_indexer_key_pooling", tw) == "gated", tw + ": only the gated indexer pooling is supported");
    const float clamp = float(real(t, "swiglu_limit", tw));
    need(clamp > 0 && std::isfinite(clamp), tw + ": swiglu_limit must be positive");

    const auto types = strings(t, "layer_types", tw);
    need(types.size() == size_t(c.layers), tw + ": layer_types does not cover every layer");
    for (const std::string& type : types) {
        need(type == "deepseek_sparse_attention" || type == "indexed_attention" || type == "sliding_attention",
             tw + ": unknown layer type " + type);
        c.sparse.push_back(type != "sliding_attention");
    }
    // mlp_layer_types names every layer's MLP; without it the reference reads one dense MLP and
    // MoE layers after it.
    std::vector<std::string> mlp = t.find("mlp_layer_types") ? strings(t, "mlp_layer_types", tw)
                                                             : std::vector<std::string>{"dense"};
    need(mlp.size() <= size_t(c.layers), tw + ": mlp_layer_types names more layers than there are");
    for (int i = 0; i < c.layers; ++i) c.moe.push_back(i >= int(mlp.size()) || mlp[i] != "dense");
    need(c.layers == 0 || c.sparse.size() == size_t(c.layers), tw + ": layer_types");
    const int sparse_heads = integer(t, "num_attention_heads", tw);
    const int sliding_heads = t.find("swa_num_attention_heads") ? integer(t, "swa_num_attention_heads", tw) : sparse_heads;
    for (int i = 0; i < c.layers; ++i) {
        c.heads.push_back(c.sparse[i] ? sparse_heads : sliding_heads);
        c.clamp.push_back(clamp);
    }
    const Json& rope = t.at("rope_parameters");
    const Json* sparse_rope = rope.find("deepseek_sparse_attention");
    if (!sparse_rope) sparse_rope = rope.find("indexed_attention");
    need(sparse_rope != nullptr && rope.find("sliding_attention") != nullptr, tw + ": rope_parameters");
    c.theta_sparse = float(real(*sparse_rope, "rope_theta", tw));
    c.theta_sliding = float(real(*rope.find("sliding_attention"), "rope_theta", tw));

    // The values the runner's arithmetic is written for.  Anything else is refused, not approximated.
    auto same = [&](int got, int want, const char* what) {
        need(got == want, tw + ": " + what + " is " + std::to_string(got) + ", this runner is written for " +
                              std::to_string(want));
    };
    same(c.layers, NL, "num_hidden_layers");
    same(c.hidden, H, "hidden_size");
    same(c.hc, HC, "hc_mult");
    same(c.q_rank, Qr, "q_lora_rank");
    same(c.kv_rank, Kr, "kv_lora_rank");
    same(c.rope, R, "qk_rope_head_dim");
    same(c.nope, NoR, "qk_nope_head_dim");
    same(c.v, V, "v_head_dim");
    same(c.index_heads, IH, "index_n_heads");
    same(c.index_dim, I, "index_head_dim");
    same(c.index_group, Group, "compressed_indexer_compress_ratio");
    same(c.window, Window, "sliding_window");
    same(c.dense_ff, 13824, "intermediate_size");
    same(c.n_experts, E, "n_routed_experts");
    same(c.top, Top, "num_experts_per_tok");
    same(c.latent, F, "routed_expert_hidden_size");
    same(c.n_shared, 1, "n_shared_experts");
    same(c.vocab, Vocab, "vocab_size");
    same(c.engram_max_ngram, 3, "engram_max_ngram_size");
    same(c.engram_heads_per_ngram, EN / 2, "engram_n_head_per_ngram");
    same(c.engram_row_dim, EH, "engram row dimension");
    same(sparse_heads, 32, "num_attention_heads");
    same(sliding_heads, 64, "swa_num_attention_heads");
    same(c.moe[0], 0, "mlp_layer_types[0] (the first layer must be the dense MLP)");
    need(c.index_topk % Group == 0 && c.index_topk / Group - 1 >= 1, tw + ": index_topk");
    need(c.eos_id >= 0 && c.eos_id < Vocab, tw + ": eos_token_id");
    need(c.eps > 0 && c.hc_eps > 0 && c.hc_magnitude > 0 && c.theta_sparse > 0 && c.theta_sliding > 0 &&
             c.route_scale > 0,
         tw + ": invalid normalization, RoPE or routing parameters");
    // Engram modules: ids are one-based (layer index + 1), each with its heads' hash moduli.
    for (const Json& id : t.at("engram_layer_ids").items) {
        need(id.kind == Json::Number && id.number == std::floor(id.number), tw + ": engram_layer_ids");
        c.engram_layers.push_back(int(id.number) - 1);
    }
    need(std::is_sorted(c.engram_layers.begin(), c.engram_layers.end()) &&
             std::adjacent_find(c.engram_layers.begin(), c.engram_layers.end()) == c.engram_layers.end(),
         tw + ": engram_layer_ids");
    return c;
}

// The Engram tables: one file per module, format exl3_ngram_trellis (word 0 of a row the fp16 scale,
// then a tail-biting mul1 ring).  The hash multipliers, head offsets and moduli are read from the file
// and checked against config.json's engram_layer_head_vocab_sizes.
void Checkpoint::Impl::open_engram() {
    const int heads = (cfg.engram_max_ngram - 1) * cfg.engram_heads_per_ngram;
    need(heads == EN && cfg.engram_row_dim == EH, "config.json: the Engram modules must have " +
                                                     std::to_string(EN) + " heads of " + std::to_string(EH) +
                                                     " values, found " + std::to_string(heads) + " x " +
                                                     std::to_string(cfg.engram_row_dim));
    for (size_t e = 0; e < cfg.engram_layers.size(); ++e) {
        const int il = cfg.engram_layers[e], layer_id = il + 1;
        need(il >= 0 && il < cfg.layers, "config.json: engram_layer_ids names layer " + std::to_string(il));
        const std::string path = dir + "/engram.layers." + std::to_string(il) + ".safetensors";
        need(hy4_platform::path_type(path.c_str()) == hy4_platform::PathType::File, "missing Engram table " + path);
        std::ifstream in(path, std::ios::binary);
        uint64_t length = 0;
        in.read(reinterpret_cast<char*>(&length), 8);
        need(bool(in) && length > 0 && length < (64u << 20), path + ": bad safetensors header length");
        std::string header(size_t(length), '\0');
        in.read(header.data(), std::streamsize(length));
        need(bool(in), path + ": cannot read the header");
        const Json json = parse_json(header, path);
        const Json* md = json.find("__metadata__");
        need(md && md->kind == Json::Object, path + ": no format metadata");
        need(text_of(*md, "format", path) == "exl3_ngram_trellis", path + ": not an exl3_ngram_trellis file");
        need(text_of(*md, "codebook", path) == "mul1", path + ": only the mul1 codebook is supported");
        const auto number = [&](const char* key) -> int64_t {
            const Json& v = md->at(key);
            need(v.kind == Json::String, path + ": metadata " + key + " is not a string");
            char* stop = nullptr;
            const int64_t n = std::strtoll(v.text.c_str(), &stop, 10);
            need(!v.text.empty() && stop == v.text.c_str() + v.text.size(), path + ": metadata " + key);
            return n;
        };
        need(number("version") == 1, path + ": unsupported format version");
        const int64_t K = number("K"), dim = number("row_dim"), rows = number("rows");
        const int64_t stored_layer = number("layer_id");
        need(stored_layer == layer_id, path + ": holds Engram layer " + std::to_string(stored_layer) +
                                           ", this layer reads " + std::to_string(layer_id));
        need(K >= 1 && K <= 8 && dim == EH && (dim * K) % 16 == 0 && rows > 0 && rows <= INT32_MAX,
             path + ": unsupported table geometry");
        std::string key;
        for (const auto& kv : json.members) {
            const std::string suffix = ".trellis";
            if (kv.first != "__metadata__" && kv.first.size() > suffix.size() &&
                kv.first.compare(kv.first.size() - suffix.size(), suffix.size(), suffix) == 0) {
                need(key.empty(), path + ": more than one trellis tensor");
                key = kv.first.substr(0, kv.first.size() - suffix.size());
            }
        }
        need(!key.empty(), path + ": no trellis tensor");
        auto f = std::make_unique<SafetensorsFile>(path);
        const int words = 1 + int(dim * K / 16);
        const uint8_t* table = stored(*f, key + ".trellis", "I16", {rows, words});
        const uint8_t* bias16 = stored(*f, key + ".head_bias", "F16", {heads, dim});
        const auto* offsets = reinterpret_cast<const int64_t*>(stored(*f, key + ".head_offsets", "I64", {heads}));
        const auto* sizes = reinterpret_cast<const int64_t*>(stored(*f, key + ".head_vocab_sizes", "I64", {heads}));
        const auto* multipliers =
            reinterpret_cast<const int64_t*>(stored(*f, key + ".layer_multipliers", "I64", {cfg.engram_max_ngram}));
        // The config's moduli for this layer, both n-gram sizes in order.
        const auto it = engram_vocab.find(layer_id);
        need(it != engram_vocab.end() && it->second.size() == size_t(heads),
             "config.json: engram_layer_head_vocab_sizes has no entry for layer " + std::to_string(layer_id));
        int64_t sum = 0;
        for (int h = 0; h < heads; ++h) {
            need(offsets[h] == sum && sizes[h] > 1 && sizes[h] <= INT32_MAX,
                 path + ": head " + std::to_string(h) + " does not start at the running row count");
            need(uint64_t(sizes[h]) == it->second[size_t(h)], path + ": head " + std::to_string(h) +
                                                                   " modulus differs from config.json");
            sum += sizes[h];
        }
        need(sum == rows, path + ": the heads cover " + std::to_string(sum) + " rows, the file holds " +
                               std::to_string(rows));
        float* bias = own<float>(size_t(heads) * dim);
        for (int i = 0; i < heads * dim; ++i)
            bias[i] = kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(bias16)[i]);
        advise_random(table, size_t(rows) * words * 2);
        Engram module;
        module.layer = il;
        rings.push_back({reinterpret_cast<const uint16_t*>(table), words, int(K), int(dim), size_t(rows),
                         reinterpret_cast<const uint64_t*>(offsets), bias});
        module.table = tensor(table, int(rows), int(dim), kExl3Ring, size_t(words) * 2);
        module.table.ring = &rings.back();
        for (int k = 0; k < cfg.engram_max_ngram; ++k) {
            need(multipliers[k] > 0, path + ": a hash multiplier is not positive");
            module.multipliers[size_t(k)] = uint64_t(multipliers[k]);
        }
        for (int h = 0; h < heads; ++h) {
            module.vocab_sizes[size_t(h)] = uint64_t(sizes[h]);
            module.offsets[size_t(h)] = uint64_t(offsets[h]);
        }
        engram.push_back(std::move(module));
        files.emplace(path, std::move(f));
    }
}

// token id -> Engram vocabulary id.  The pack's lookup_table holds the base vocabulary; every id past
// it reads as the pad token (HyV4EngramTable.row_ids).  The pad, image and video tokens keep their
// own entries: they own no n-gram (HyV4Engram.forward adds no residual at their position) but count
// as context like any other token.
void Checkpoint::Impl::build_token_map() {
    need(engram_pad >= 0 && engram_pad < Vocab, "config.json: engram_pad_id");
    token_map.assign(Vocab, 0);
    std::vector<int32_t> first;
    for (int il : cfg.engram_layers) {
        const std::string name = "model.layers." + std::to_string(il) + ".engram_layer.lookup_table";
        const SafetensorsFile& f = file(name);
        const StTensor* t = f.find(name);
        need(t && t->dtype == "I32" && t->shape.size() == 1 && t->shape[0] > engram_pad &&
                 t->shape[0] <= Vocab,
             "missing or incompatible tensor " + name + " (need I32 [n], pad < n <= vocab)");
        const auto* lut = reinterpret_cast<const int32_t*>(f.data(*t));
        const size_t n = size_t(t->shape[0]);
        for (size_t i = 0; i < n; ++i) need(lut[i] >= 0, name + ": a negative Engram vocabulary id");
        if (first.empty()) {
            first.assign(lut, lut + n);
            pad = uint64_t(lut[engram_pad]);
            for (size_t i = 0; i < n; ++i) token_map[i] = uint64_t(lut[i]);
        } else {
            need(first.size() == n && std::equal(first.begin(), first.end(), lut),
                 "the Engram modules' lookup tables differ");
        }
    }
    for (size_t i = first.size(); i < token_map.size(); ++i) token_map[i] = pad;
}

void Checkpoint::Impl::build_kv_b() {
    k_b.assign(cfg.layers, Tensor{});
    v_b.assign(cfg.layers, Tensor{});
    std::vector<strata::Exl3Linear> linears(size_t(cfg.layers));
    struct Task { int layer, first, count; };
    std::vector<Task> tasks;
    for (int il = 0; il < cfg.layers; ++il) {
        const strata::Exl3Linear& L = linears[size_t(il)] =
            model->linear("model.layers." + std::to_string(il) + ".self_attn.kv_b_proj");
        const int heads = cfg.heads[size_t(il)];
        need(L.layout == Exl3TrellisLayout::Native, "self_attn.kv_b_proj: not a native trellis");
        need(L.in() == Kr && L.out() == heads * (NoR + V), "self_attn.kv_b_proj of layer " + std::to_string(il) +
                                                                 ": expected " + std::to_string(heads * (NoR + V)) +
                                                                 " x " + std::to_string(Kr));
        keys.emplace_back(size_t(heads) * Kr * NoR * 2);
        values.emplace_back(size_t(heads) * V * Kr * 2);
        for (int first = 0; first < L.nj; first += kReconstructChunk)
            tasks.push_back({il, first, std::min(kReconstructChunk, L.nj - first)});
    }
    std::vector<std::exception_ptr> errors(tasks.size());
    // Every chunk of every layer is one task: the whole split uses every thread throughout.
#pragma omp parallel for schedule(dynamic, 1)
    for (int t = 0; t < int(tasks.size()); ++t) {
        try {
            const Task& task = tasks[size_t(t)];
            const TrellisLinear L = linear_of(linears[size_t(task.layer)]);
            std::vector<uint16_t> tiles, part;
            reconstruct_chunk(L, task.first, task.count, tiles, part);
            split_kv_b_chunk(linears[size_t(task.layer)], task.first, task.count, part,
                             keys[size_t(task.layer)].data(), values[size_t(task.layer)].data());
        } catch (...) {
            errors[size_t(t)] = std::current_exception();
        }
    }
    for (std::exception_ptr& error : errors)
        if (error) std::rethrow_exception(error);
    for (int il = 0; il < cfg.layers; ++il) {
        const int heads = cfg.heads[size_t(il)];
        // The GGUF shapes: attn_k_b ne [NoR, Kr, heads], attn_v_b ne [Kr, V, heads].
        k_b[size_t(il)] = tensor(own_bytes(std::move(keys[size_t(il)])), Kr * heads, NoR, 30, size_t(NoR) * 2);
        v_b[size_t(il)] = tensor(own_bytes(std::move(values[size_t(il)])), V * heads, Kr, 30, size_t(Kr) * 2);
        dense += k_b[size_t(il)].stride * size_t(k_b[size_t(il)].rows) +
                 v_b[size_t(il)].stride * size_t(v_b[size_t(il)].rows);
    }
}

void Checkpoint::Impl::build_experts() {
    expert_mats.assign(cfg.layers, {});
    int words = 0;
    for (int il = 0; il < cfg.layers; ++il) {
        if (!cfg.moe[size_t(il)]) continue;
        auto& mats = expert_mats[size_t(il)];
        for (auto& m : mats) m.assign(size_t(cfg.n_experts), kernels::cpu::Exl3CpuMatrix{});
        static const char* const projection[3] = {"gate_proj", "up_proj", "down_proj"};
        for (int e = 0; e < cfg.n_experts; ++e) {
            const std::string base = "model.layers." + std::to_string(il) + ".mlp.experts." + std::to_string(e) + ".";
            for (int p = 0; p < 3; ++p) {
                const strata::Exl3Linear L = model->linear(base + projection[p]);
                need(L.layout == Exl3TrellisLayout::Native && L.in() == F && L.out() == F,
                     base + projection[p] + ": expected a " + std::to_string(F) + " x " + std::to_string(F) +
                         " native trellis");
                if (!words) words = L.words();
                need(L.words() == words, base + projection[p] + ": different bitrate from the shared expert slot layout");
                if (e == 0 && p == 0) expert_cb[il] = L.cb;
                else need(expert_cb[il] == L.cb, base + projection[p] + ": a different codebook from expert 0's");
                mats[size_t(p)][size_t(e)] = {L.trellis, L.suh, L.svh, L.in(), L.out(), L.bits, L.frac,
                                              kernels::cpu::Exl3CpuTrellisLayout::Native};
                spans.push_back({L.trellis, size_t(L.ki) * L.nj * L.words() * 2});
                spans.push_back({L.suh, size_t(L.in()) * 2});
                spans.push_back({L.svh, size_t(L.out()) * 2});
            }
        }
    }
}

Checkpoint::Checkpoint(const std::string& dir) : impl(std::make_unique<Impl>()) {
    need(is_checkpoint(dir), dir + " is not an EXL3 checkpoint directory (config.json and "
                              "model.safetensors.index.json)");
    impl->dir = dir;
    const auto started = std::chrono::steady_clock::now();
    const auto lap = [&](const char* what) {
        impl->timing += std::string(impl->timing.empty() ? "" : ", ") + what + " " +
                        std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()) + " s";
    };
    const Json root = parse_json(read_file(dir + "/config.json"), "config.json");
    impl->cfg = impl->read_config(root);
    lap("config");
    const Json& t = root.at("text_config");
    impl->engram_pad = integer(t, "engram_pad_id", "config.json text_config");
    for (const char* key : {"image_token_id", "video_token_id"}) {
        const Json* v = root.find(key);
        if (v && v->kind == Json::Number) impl->no_ngram.push_back(integer(root, key, "config.json"));
    }
    if (t.find("engram_layer_head_vocab_sizes")) {
        for (const auto& kv : t.at("engram_layer_head_vocab_sizes").members) {
            char* stop = nullptr;
            const long id = std::strtol(kv.first.c_str(), &stop, 10);
            need(stop == kv.first.c_str() + kv.first.size() && kv.second.kind == Json::Array,
                 "config.json: engram_layer_head_vocab_sizes");
            auto& sizes = impl->engram_vocab[int(id)];
            for (const Json& order : kv.second.items) {
                need(order.kind == Json::Array, "config.json: engram_layer_head_vocab_sizes");
                for (const Json& size : order.items) {
                    need(size.kind == Json::Number && size.number > 1 && size.number < 4e18,
                         "config.json: an Engram head modulus");
                    sizes.push_back(uint64_t(size.number));
                }
            }
        }
    }
    impl->model = std::make_unique<Exl3Model>(dir);
    lap("index");
    impl->open_engram();
    impl->build_token_map();
    lap("engram");
    // The accessor maps a shard the first time a tensor of it is asked for; that is not thread
    // safe, so every layer's shard is opened here before the kv_b split reads them in parallel.
    for (int il = 0; il < impl->cfg.layers; ++il)
        (void)impl->model->meta("model.layers." + std::to_string(il) + ".input_layernorm.weight");
    impl->build_kv_b();
    lap("kv_b split");
    impl->build_experts();
    lap("expert tensors");
    need(std::find(impl->cfg.moe.begin(), impl->cfg.moe.end(), 1) == impl->cfg.moe.end() ||
             kernels::cpu::Exl3CpuMoe::supported(),
         "this CPU cannot run the EXL3 expert kernels");
}

Checkpoint::~Checkpoint() = default;

const Config& Checkpoint::config() const { return impl->cfg; }
const std::vector<Engram>& Checkpoint::engram() const { return impl->engram; }
const std::vector<uint64_t>& Checkpoint::token_map() const { return impl->token_map; }
uint64_t Checkpoint::pad() const { return impl->pad; }
const std::vector<int>& Checkpoint::no_ngram() const { return impl->no_ngram; }
TrellisLinear Checkpoint::find_linear(const std::string& name) const {
    Impl& d = *impl;
    const strata::Exl3Linear L = d.model->linear(name);
    need(L.layout == Exl3TrellisLayout::Native, name + ": not a native trellis");
    return linear_of(L);
}
Checkpoint::Expert Checkpoint::expert(int il, int e) const {
    const auto& mats = impl->expert_mats.at(size_t(il));
    need(e >= 0 && e < impl->cfg.n_experts, "expert index out of range");
    const auto pick = [&](const kernels::cpu::Exl3CpuMatrix& m) {
        return TrellisLinear{m.trellis, m.suh, m.svh, m.k / 16, m.n / 16, m.bits, impl->expert_cb.at(size_t(il)),
                             m.n, m.hb, m.layout == kernels::cpu::Exl3CpuTrellisLayout::Avx2Swz2};
    };
    return {pick(mats[0][size_t(e)]), pick(mats[1][size_t(e)]), pick(mats[2][size_t(e)])};
}
kernels::cpu::Exl3CpuMoe& Checkpoint::experts() { return *impl->tier; }
size_t Checkpoint::trellis_bytes() const { return impl->trellis; }
size_t Checkpoint::dense_bytes() const { return impl->dense; }
size_t Checkpoint::materialized_bytes() const { return impl->materialized; }
const std::string& Checkpoint::timing() const { return impl->timing; }

bool Checkpoint::audited_pack() const {
    struct File { const char* name; uint64_t bytes; };
    static constexpr File audited[] = {
        {"engram.layers.1.safetensors", 10229655816ull},     {"engram.layers.11.safetensors", 10229942752ull},
        {"engram.layers.21.safetensors", 10230257588ull},     {"engram.layers.31.safetensors", 10230558660ull},
        {"model-00001-of-00009.safetensors", 8207207538ull},  {"model-00002-of-00009.safetensors", 7377414146ull},
        {"model-00003-of-00009.safetensors", 7329651080ull},  {"model-00004-of-00009.safetensors", 7377438969ull},
        {"model-00005-of-00009.safetensors", 7290098204ull},  {"model-00006-of-00009.safetensors", 7377438969ull},
        {"model-00007-of-00009.safetensors", 7329651080ull},  {"model-00008-of-00009.safetensors", 7329651080ull},
        {"model-00009-of-00009.safetensors", 2445424518ull},
    };
    size_t seen = 0;
    for (const auto& [path, file] : impl->files) {
        const size_t slash = path.rfind('/');
        const std::string name = path.substr(slash == std::string::npos ? 0 : slash + 1);
        const File* match = nullptr;
        for (const File& a : audited)
            if (name == a.name) match = &a;
        if (!match || match->bytes != file->size()) return false;
        ++seen;
    }
    return seen == std::size(audited);
}
const std::vector<Span>& Checkpoint::expert_file_spans() const { return impl->spans; }

// With the arena staged there is nothing to fault in: the spans name the files' expert pages.
const std::vector<Span>& Checkpoint::expert_spans() const {
    static const std::vector<Span> none;
    return impl->arena ? none : impl->spans;
}

// ---- the owned host arena ----

namespace {

#if !defined(_WIN32)
// One "key: N" line of /proc/meminfo or /proc/pressure, as a raw number.
uint64_t proc_number(const char* path, const char* key) {
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);)
        if (line.compare(0, std::strlen(key), key) == 0) {
            const auto a = line.find_first_of("0123456789"), b = line.find_last_of("0123456789");
            return a == std::string::npos ? 0 : std::strtoull(line.substr(a, b - a + 1).c_str(), nullptr, 10);
        }
    return 0;
}
// Microseconds the system spent stalled on memory (PSI's cumulative counters), for the staging report.
uint64_t memory_pressure_us(const char* which) {
    std::ifstream in("/proc/pressure/memory");
    for (std::string line; std::getline(in, line);) {
        if (line.compare(0, std::strlen(which), which) != 0) continue;
        const auto at = line.find("total=");
        if (at == std::string::npos) break;
        return std::strtoull(line.c_str() + at + 6, nullptr, 10);
    }
    return 0;
}

#endif

uint64_t available_memory() {
#if defined(_WIN32)
    MEMORYSTATUSEX info{};
    info.dwLength = sizeof(info);
    return GlobalMemoryStatusEx(&info) ? std::min(info.ullAvailPhys, info.ullAvailPageFile) : 0;
#else
    return proc_number("/proc/meminfo", "MemAvailable:") << 10;
#endif
}

} // namespace

void Checkpoint::stage_arena(bool release_file_pages, bool enable_band8) {
    Impl& d = *impl;
    const Config& c = d.cfg;
    need(!d.arena, "the expert arena is staged twice");
    if (const char* env_b8 = std::getenv("HY4_BAND8"); env_b8 && *env_b8 && std::strcmp(env_b8, "0") == 0)
        enable_band8 = false;
    const auto started = std::chrono::steady_clock::now();
    const auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(); };
#if !defined(_WIN32)
    const uint64_t pressure_some = memory_pressure_us("some"), pressure_full = memory_pressure_us("full");
#else
    (void)release_file_pages;
#endif
    std::vector<int> moe;
    d.arena_layer.assign(size_t(c.layers), -1);
    for (int il = 0; il < c.layers; ++il)
        if (c.moe[size_t(il)]) {
            d.arena_layer[size_t(il)] = int(moe.size());
            moe.push_back(il);
        }
    const auto& first = d.expert_mats.at(size_t(moe.front()));
    const TrellisLinear probe{first[0][0].trellis, first[0][0].suh, first[0][0].svh, first[0][0].k / 16,
                              first[0][0].n / 16, first[0][0].bits, d.expert_cb.at(moe.front()), first[0][0].n,
                              first[0][0].hb};
    const bool use_band8 = enable_band8 && kernels::cpu::Exl3CpuMoe::band8_supported() &&
                           strata::exl3_band8_verified_rate(probe.bits, probe.frac) && (probe.nj % 8 == 0);
    const char* env_avx2_swz = std::getenv("HY4_ARENA_AVX2_SWZ2");
    const bool allow_avx2_swz = !(env_avx2_swz && std::strcmp(env_avx2_swz, "0") == 0);
    const bool use_avx2_swz2 = !use_band8 && enable_band8 && allow_avx2_swz &&
                               kernels::cpu::Exl3CpuMoe::avx2_swz2_supported() &&
                               strata::exl3_avx2_swz2_verified_rate(probe.bits, probe.frac) && (probe.nj % 2 == 0);
    const RecordParts layout = expert_record_layout(probe, probe, probe);
    const size_t suh_n = part_suh_bytes(probe), svh_n = part_svh_bytes(probe), trellis_n = part_trellis_bytes(probe);
    const size_t count = moe.size() * size_t(c.n_experts), total = count * layout.bytes;
    const uint64_t available = available_memory();
    size_t headroom = kArenaHeadroom;
    if (const char* env_hr = std::getenv("HY4_ARENA_HEADROOM_MIB"); env_hr && *env_hr) {
        const long mib = std::strtol(env_hr, nullptr, 10);
        if (mib >= 0) headroom = size_t(mib) << 20;
    }
    need(available >= total + headroom,
         "staging " + std::to_string(total >> 30) + " GiB of routed experts in system RAM needs that plus " +
              std::to_string(headroom >> 20) + " MiB of headroom (available memory is " +
             std::to_string(available >> 20) + " MiB); pass --no-expert-arena to keep routed experts file-backed");
    d.arena.reset(new uint8_t[total]);   // not zeroed: every byte is written below, then verified
    d.arena_bytes = total;
    d.arena_record = layout.bytes;
    d.arena_band8 = use_band8;
    d.arena_avx2_swz2 = use_avx2_swz2;

    // Where the nine parts of every expert are in the files, asked of the accessor on this thread
    // only (it opens a shard the first time a tensor of it is named, which is not thread safe).
    // Every part's file offset is tied to the mapped address the loader uses: base + offset, the
    // base being the shard mapping's, so a page of the mapping can be named by its file offset.
    struct Part { int32_t file; FileOffset at[3]; };                // suh, svh, trellis
    static const char* const projection[3] = {"gate_proj", "up_proj", "down_proj"};
    static const char* const tensor_kind[3] = {"suh", "svh", "trellis"};
    const size_t tensor_bytes[3] = {suh_n, svh_n, trellis_n};
    std::vector<Part> parts(count * 3);
    std::map<std::string, int32_t> file_index;
    std::vector<std::string> paths;
    std::vector<const uint8_t*> bases;   // each shard's mapping base
    std::vector<int> fds;
    struct Close {
        std::vector<int>& fds;
        ~Close() {
            for (int fd : fds) {
                if (fd < 0) continue;
#if defined(_WIN32)
                ::_close(fd);
#else
                ::close(fd);
#endif
            }
        }
    } close{fds};
    const auto tensor = [&](const std::string& name, const uint8_t* mapped, FileOffset& at, size_t bytes) {
        std::string path;
        size_t off = 0, got = 0;
        need(d.model->locate(name, path, off, got), "no tensor " + name + " in the index");
        need(got == bytes, name + ": " + std::to_string(got) + " bytes, expected " + std::to_string(bytes));
        at = static_cast<FileOffset>(off);
        auto inserted = file_index.emplace(path, int32_t(paths.size()));
        if (inserted.second) {
            paths.push_back(path);
            bases.push_back(mapped - off);
#if defined(_WIN32)
            fds.push_back(strata::platform::open_read_only(path.c_str()));
#else
            fds.push_back(::open(path.c_str(), O_RDONLY));
#endif
            need(fds.back() >= 0, "cannot open " + path + ": " + std::strerror(errno));
        }
        const int32_t file = inserted.first->second;
        need(mapped == bases[size_t(file)] + off, name + ": not at its file offset in the shard mapping");
        return file;
    };
    for (size_t m = 0; m < moe.size(); ++m) {
        const auto& mats = d.expert_mats[size_t(moe[m])];
        for (int e = 0; e < c.n_experts; ++e) {
            const std::string base = "model.layers." + std::to_string(moe[m]) + ".mlp.experts." + std::to_string(e) + ".";
            for (int p = 0; p < 3; ++p) {
                Part& part = parts[(m * size_t(c.n_experts) + size_t(e)) * 3 + size_t(p)];
                const auto& matrix = mats[size_t(p)][size_t(e)];
                const uint8_t* mapped[3] = {reinterpret_cast<const uint8_t*>(matrix.suh),
                                            reinterpret_cast<const uint8_t*>(matrix.svh),
                                            reinterpret_cast<const uint8_t*>(matrix.trellis)};
                for (int k = 0; k < 3; ++k)
                    part.file = tensor(base + projection[size_t(p)] + "." + tensor_kind[size_t(k)], mapped[size_t(k)],
                                       part.at[size_t(k)], tensor_bytes[size_t(k)]);
            }
        }
    }

    // One MoE layer at a time - about 1.3 GiB - is staged from the files, verified against the
    // mapped bytes, and (when asked) released from the page cache, so the arena and the page cache
    // hold the same expert bytes for at most one layer at a time.
    std::vector<std::exception_ptr> errors(size_t(std::max(1, omp_get_max_threads())));
    double stage_seconds = 0, verify_seconds = 0;
    size_t differing = 0;
#if !defined(_WIN32)
    double release_seconds = 0;
    size_t advised = 0, partial_pages = 0;
    const long page_size = ::sysconf(_SC_PAGESIZE);
    need(page_size > 0, "cannot determine page size");
    const off_t page = page_size;
#endif
    for (size_t m = 0; m < moe.size(); ++m) {
        const size_t first_expert = m * size_t(c.n_experts);
        const auto& mats = d.expert_mats[size_t(moe[m])];
        size_t layer_differing = 0;
        const auto layer_at = std::chrono::steady_clock::now();
        if (use_band8 || use_avx2_swz2) {
            const size_t tile_words = size_t(probe.words());
            #pragma omp parallel for schedule(dynamic, 1) reduction(+:layer_differing)
            for (int e = 0; e < c.n_experts; ++e) {
                const int thread = omp_get_thread_num();
                if (errors[size_t(thread)]) continue;
                try {
                    thread_local std::vector<uint16_t> raw_trellis;
                    raw_trellis.resize(trellis_n / 2);
                    const size_t i = first_expert + size_t(e);
                    uint8_t* record = d.arena.get() + i * layout.bytes;
                    for (int p = 0; p < 3; ++p) {
                        const Part& part = parts[i * 3 + size_t(p)];
                        const int fd = fds[size_t(part.file)];
                        const std::string& path = paths[size_t(part.file)];
                        const auto& matrix = mats[size_t(p)][size_t(e)];
                        pread_exact(fd, record + layout.suh[size_t(p)], suh_n, part.at[0], path);
                        pread_exact(fd, record + layout.svh[size_t(p)], svh_n, part.at[1], path);
                        pread_exact(fd, raw_trellis.data(), trellis_n, part.at[2], path);
                        layer_differing += std::memcmp(record + layout.suh[size_t(p)], matrix.suh, suh_n) != 0;
                        layer_differing += std::memcmp(record + layout.svh[size_t(p)], matrix.svh, svh_n) != 0;
                        layer_differing += std::memcmp(raw_trellis.data(), matrix.trellis, trellis_n) != 0;
                        auto* dst_tr = reinterpret_cast<uint16_t*>(record + layout.trellis[size_t(p)]);
                        if (use_band8) {
                            strata::exl3_band8_permute(raw_trellis.data(), dst_tr,
                                                       uint32_t(probe.ki), uint32_t(probe.nj), tile_words);
                        } else {
                            strata::exl3_avx2_swz2_permute(raw_trellis.data(), dst_tr,
                                                           uint32_t(probe.ki), uint32_t(probe.nj), probe.bits);
                        }
                    }
                } catch (...) {
                    errors[size_t(thread)] = std::current_exception();
                }
            }
            for (auto& error : errors)
                if (error) std::rethrow_exception(error);
            stage_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - layer_at).count();
            need(layer_differing == 0, std::to_string(layer_differing) + " expert parts of layer " +
                                            std::to_string(moe[m]) + " differ between the arena and the files");
            differing += layer_differing;
        } else {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int e = 0; e < c.n_experts; ++e) {
                const int thread = omp_get_thread_num();
                if (errors[size_t(thread)]) continue;   // a failed read stops the rest; it is rethrown below
                try {
                    const size_t i = first_expert + size_t(e);
                    uint8_t* record = d.arena.get() + i * layout.bytes;
                    for (int p = 0; p < 3; ++p) {
                        const Part& part = parts[i * 3 + size_t(p)];
                        const int fd = fds[size_t(part.file)];
                        const std::string& path = paths[size_t(part.file)];
                        pread_exact(fd, record + layout.suh[size_t(p)], suh_n, part.at[0], path);
                        pread_exact(fd, record + layout.svh[size_t(p)], svh_n, part.at[1], path);
                        pread_exact(fd, record + layout.trellis[size_t(p)], trellis_n, part.at[2], path);
                    }
                } catch (...) {
                    errors[size_t(thread)] = std::current_exception();
                }
            }
            for (auto& error : errors)
                if (error) std::rethrow_exception(error);
            stage_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - layer_at).count();
            // Every byte against the mapped file, before the tier is redirected to the arena.
            const auto verify_at = std::chrono::steady_clock::now();
            #pragma omp parallel for schedule(dynamic, 1) reduction(+:layer_differing)
            for (int e = 0; e < c.n_experts; ++e) {
                const uint8_t* record = d.arena.get() + (first_expert + size_t(e)) * layout.bytes;
                for (int p = 0; p < 3; ++p) {
                    const auto& matrix = mats[size_t(p)][size_t(e)];
                    layer_differing += std::memcmp(record + layout.suh[size_t(p)], matrix.suh, suh_n) != 0;
                    layer_differing += std::memcmp(record + layout.svh[size_t(p)], matrix.svh, svh_n) != 0;
                    layer_differing += std::memcmp(record + layout.trellis[size_t(p)], matrix.trellis, trellis_n) != 0;
                }
            }
            need(layer_differing == 0, std::to_string(layer_differing) + " expert parts of layer " +
                                            std::to_string(moe[m]) + " differ between the arena and the files");
            differing += layer_differing;
            verify_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - verify_at).count();
        }
#if !defined(_WIN32)
        if (release_file_pages) {
            // The staged tensors' page-cache pages are a second copy of the arena: ask the kernel to
            // drop them.  A page still mapped here would survive POSIX_FADV_DONTNEED (the verification
            // mapped them), so the mapping's pages are dropped first with MADV_DONTNEED.  Only whole
            // pages inside an expert's tensors are named: a page that also holds bytes of another
            // tensor stays, which leaves the partial first and last pages of the experts cached.
            const auto release_at = std::chrono::steady_clock::now();
            std::map<int32_t, std::vector<std::pair<off_t, off_t>>> by_file;   // [first page, past last page)
            for (int e = 0; e < c.n_experts; ++e) {
                const size_t i = first_expert + size_t(e);
                std::array<std::pair<off_t, off_t>, 9> tensors{};
                for (int p = 0; p < 3; ++p)
                    for (int k = 0; k < 3; ++k) {
                        const Part& part = parts[i * 3 + size_t(p)];
                        tensors[size_t(p * 3 + k)] = {part.at[size_t(k)], part.at[size_t(k)] + off_t(tensor_bytes[size_t(k)])};
                    }
                std::sort(tensors.begin(), tensors.end());
                // The pack's own order inside a projection (suh, svh, a 4-byte codebook marker,
                // trellis) leaves marker bytes between tensors: gaps no wider than that are part of
                // the expert's block; a wider gap is somebody else's bytes and ends it.
                off_t block_begin = tensors[0].first, block_end = tensors[0].second;
                const auto release_block = [&](off_t begin, off_t end) {
                    const off_t first_page = (begin + page - 1) / page, last_page = end / page;
                    if (first_page >= last_page) { partial_pages += 2; return; }
                    partial_pages += (first_page * page != begin) + (last_page * page != end);
                    by_file[parts[i * 3].file].emplace_back(first_page, last_page);
                };
                for (size_t t = 1; t < tensors.size(); ++t) {
                    if (tensors[t].first <= block_end + 16) { block_end = std::max(block_end, tensors[t].second); continue; }
                    release_block(block_begin, block_end);
                    block_begin = tensors[t].first;
                    block_end = tensors[t].second;
                }
                release_block(block_begin, block_end);
            }
            for (auto& [file, ranges] : by_file) {
                std::sort(ranges.begin(), ranges.end());
                size_t merged = 0;
                for (const auto& r : ranges) {
                    if (merged && r.first <= ranges[merged - 1].second)
                        ranges[merged - 1].second = std::max(ranges[merged - 1].second, r.second);
                    else ranges[merged++] = r;
                }
                for (size_t r = 0; r < merged; ++r) {
                    const off_t at = ranges[r].first * page, bytes = (ranges[r].second - ranges[r].first) * page;
                    (void)::madvise(const_cast<uint8_t*>(bases[size_t(file)] + at), size_t(bytes), MADV_DONTNEED);
                    (void)::posix_fadvise(fds[size_t(file)], at, bytes, POSIX_FADV_DONTNEED);
                    advised += size_t(bytes);
                }
            }
            release_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - release_at).count();
        }
#endif
        // From here the tier (registered per layer afterwards) and every device fill read the arena.
        for (int e = 0; e < c.n_experts; ++e) {
            const uint8_t* record = d.arena.get() + (first_expert + size_t(e)) * layout.bytes;
            for (int p = 0; p < 3; ++p) {
                auto& matrix = d.expert_mats[size_t(moe[m])][size_t(p)][size_t(e)];
                matrix.trellis = reinterpret_cast<const uint16_t*>(record + layout.trellis[size_t(p)]);
                matrix.suh = reinterpret_cast<const uint16_t*>(record + layout.suh[size_t(p)]);
                matrix.svh = reinterpret_cast<const uint16_t*>(record + layout.svh[size_t(p)]);
                if (use_band8) matrix.layout = kernels::cpu::Exl3CpuTrellisLayout::Band8;
                else if (use_avx2_swz2) matrix.layout = kernels::cpu::Exl3CpuTrellisLayout::Avx2Swz2;
            }
        }
    }
    const double total_s = seconds();
    std::ostringstream out;
    out << "staged " << count << " experts (" << (total >> 30) << " GiB"
        << (use_band8 ? ", Band8 tile layout" : (use_avx2_swz2 ? ", Avx2Swz2 planar tile layout" : ", Native tile layout"))
        << ") with " << errors.size() << " threads, one "
        << "layer at a time, in " << stage_seconds << " s (" << (double(total) / stage_seconds / (1ull << 30))
        << " GiB/s); every byte verified against the files"
        << (use_band8 ? " in L2 before Band8 permutation; "
                      : (use_avx2_swz2 ? " in L2 before Avx2Swz2 permutation; "
                                       : (" in " + std::to_string(verify_seconds) + " s; ")));
#if !defined(_WIN32)
    if (release_file_pages)
        out << (advised >> 30) << " GiB of whole file pages advised away (MADV_DONTNEED, then POSIX_FADV_DONTNEED) in "
            << release_seconds << " s - an advisory count: what is resident afterwards is measured in the run's "
            << "storage report; " << partial_pages << " partial pages at the experts' edges kept";
    else
        out << "the file pages left in the page cache (" << (total >> 30) << " GiB held twice)";
    out << "; " << (total >> 30) << " GiB in " << total_s << " s; MemAvailable " << (available >> 20) << " -> "
        << (proc_number("/proc/meminfo", "MemAvailable:") >> 10) << " MiB; memory pressure while staging: some "
        << ((memory_pressure_us("some") - pressure_some) / 1000) << " ms, full "
        << ((memory_pressure_us("full") - pressure_full) / 1000) << " ms; the arena is anonymous and not locked";
#else
    out << "file pages left to the Windows cache manager; " << (total >> 30) << " GiB in " << total_s
        << " s; available memory " << (available >> 20) << " -> " << (available_memory() >> 20)
        << " MiB; the arena is anonymous and not locked";
#endif
    d.arena_report = out.str();
}

bool Checkpoint::arena_staged() const { return impl->arena != nullptr; }
bool Checkpoint::arena_band8() const { return impl->arena_band8; }
bool Checkpoint::arena_avx2_swz2() const { return impl->arena_avx2_swz2; }

const uint8_t* Checkpoint::expert_record(int il, int e) const {
    need(impl->arena && impl->arena_layer.at(size_t(il)) >= 0 && e >= 0 && e < impl->cfg.n_experts,
         "expert " + std::to_string(e) + " of layer " + std::to_string(il) + " is not in the arena");
    return impl->arena.get() + (size_t(impl->arena_layer[size_t(il)]) * size_t(impl->cfg.n_experts) + size_t(e)) *
                                   impl->arena_record;
}

size_t Checkpoint::arena_bytes() const { return impl->arena_bytes; }

const std::string& Checkpoint::arena_report() const { return impl->arena_report; }



void Checkpoint::load_layer(int il, Layer& l) {
    auto& d = *impl;
    const Config& c = d.cfg;
    need(il >= 0 && il < c.layers, "layer index out of range");
    const std::string x = "model.layers." + std::to_string(il) + ".";
    const bool sparse = c.sparse[size_t(il)], moe = c.moe[size_t(il)];
    const int heads = c.heads[size_t(il)];
    l.heads = heads;
    l.sliding = !sparse;   // a window layer (true) or one that reads through the compressed indexer
    l.clamp = c.clamp[size_t(il)];
    const auto found = std::find(c.engram_layers.begin(), c.engram_layers.end(), il);
    l.engram = found == c.engram_layers.end() ? -1 : int(found - c.engram_layers.begin());

    const auto norm = [&](const std::string& name, int n) { return d.vector_f32(name, n); };
    l.attn_mix = d.site(x + "hc_attn_layer.hc_pre", false);
    l.ffn_mix = d.site(x + "hc_mlp_layer.hc_pre", false);
    l.an = norm(x + "input_layernorm.weight", H);
    l.q_a = d.linear(x + "self_attn.q_a_proj", Qr, H);
    l.q_n = norm(x + "self_attn.q_a_layernorm.weight", Qr);
    l.q_b = d.linear(x + "self_attn.q_b_proj", heads * (NoR + R), Qr);
    l.kv_a = d.linear(x + "self_attn.kv_a_proj_with_mqa", Kr + R, H);
    l.kv_n = norm(x + "self_attn.kv_a_layernorm.weight", Kr);
    l.k_b = d.k_b[size_t(il)];
    l.v_b = d.v_b[size_t(il)];
    l.gate = d.linear(x + "self_attn.linear_gate", heads * V, H);
    l.out = d.linear(x + "self_attn.o_proj", H, heads * V);
    l.sinks = d.direct(x + "self_attn.learnable_sink_param", "F32", 1, heads, 0);
    l.an_post = norm(x + "self_attn.post_proj_norm.weight", H);

    l.fn = norm(x + "post_attention_layernorm.weight", H);
    if (!sparse) l.kv.resize(size_t(Window) * (Kr + R));   // the ring of latent rows a window layer attends over
    if (sparse) {
        const std::string ix = x + "self_attn.compressed_indexer.";
        // token_key_norm is the key norm, key_norm the pooling norm (the GGUF's indexer.k_norm
        // and indexer_compressor_norm); the GGUF and the pack both keep the position bias as
        // [group position][dim].
        l.ik = d.direct(ix + "token_key_projection.weight", "BF16", I, H, 30);
        l.ikn = norm(ix + "token_key_norm.weight", I);
        l.iq = d.linear(ix + "query_projection", IH * I, Qr);
        l.iw = d.direct(ix + "head_weight_projection.weight", "BF16", IH, H, 30);
        l.iv = d.direct(ix + "key_value_projection.weight", "F32", I, I, 0);
        l.ig = d.direct(ix + "key_gate_projection.weight", "F32", I, I, 0);
        l.iape = d.direct(ix + "intra_group_ape", "F32", Group, I, 0);
        l.ipn = norm(ix + "key_norm.weight", I);
        d.dense += size_t(I + IH) * H * 2;
    }
    if (l.engram >= 0) {
        const std::string ex = x + "engram_layer.";
        // engram_kv rows 0..4H: the four key projections, one per stream; 4H..5H: the value projection.
        auto* kv = d.own<uint16_t>(size_t((HC + 1) * H) * (EN * EH));
        float* bias = d.own<float>(size_t((HC + 1) * H));
        for (int k = 0; k <= HC; ++k) {
            const std::string p = (k < HC ? ex + "key_projs." + std::to_string(k) : ex + "value_proj");
            const auto* w = reinterpret_cast<const uint16_t*>(d.raw(p + ".weight", "BF16", {H, EN * EH}));
            const auto* b = reinterpret_cast<const uint16_t*>(d.raw(p + ".bias", "BF16", {H}));
            std::memcpy(kv + size_t(k) * H * (EN * EH), w, size_t(H) * (EN * EH) * 2);
            for (int j = 0; j < H; ++j) bias[size_t(k) * H + j] = kernels::f32_from_bf16(b[j]);
        }
        l.ekv = tensor(reinterpret_cast<const uint8_t*>(kv), (HC + 1) * H, EN * EH, 30, size_t(EN * EH) * 2);
        l.ekvb = tensor(reinterpret_cast<const uint8_t*>(bias), (HC + 1) * H, 1, 0, size_t((HC + 1) * H) * 4);
        // engram_gate [stream][dim] is the product of the stream's key and query norm weights.
        float* gate = d.own<float>(size_t(HC) * H);
        for (int k = 0; k < HC; ++k) {
            const auto* nk = reinterpret_cast<const uint16_t*>(d.raw(ex + "norm_key." + std::to_string(k) + ".weight", "BF16", {H}));
            const auto* nq = reinterpret_cast<const uint16_t*>(d.raw(ex + "norm_query." + std::to_string(k) + ".weight", "BF16", {H}));
            for (int j = 0; j < H; ++j) gate[size_t(k) * H + j] = kernels::f32_from_bf16(nk[j]) * kernels::f32_from_bf16(nq[j]);
        }
        l.eg = tensor(reinterpret_cast<const uint8_t*>(gate), HC, H, 0, size_t(H) * 4);
        float* lookup = d.own<float>(size_t(EN) * EH);
        for (int h = 0; h < EN; ++h)
            std::memcpy(lookup + size_t(h) * EH, d.f32_values(ex + "lookup_per_head_norms." + std::to_string(h) + ".weight", EH),
                        size_t(EH) * 4);
        l.eln = tensor(reinterpret_cast<const uint8_t*>(lookup), EN, EH, 0, size_t(EH) * 4);
        l.epg = norm(ex + "unified_pre_gamma", H);
        float* scales = d.own<float>(size_t(HC) * H);
        for (int k = 0; k < HC; ++k)
            std::memcpy(scales + size_t(k) * H, d.f32_values(ex + "unified_per_hc_scales." + std::to_string(k), H),
                        size_t(H) * 4);
        l.ehs = tensor(reinterpret_cast<const uint8_t*>(scales), HC, H, 0, size_t(H) * 4);
        l.engram_table = d.engram[size_t(l.engram)].table;
        d.dense += size_t((HC + 1) * H) * (EN * EH) * 2;
    }
    if (!moe) {
        l.dense = {d.linear(x + "mlp.gate_proj", c.dense_ff, H), d.linear(x + "mlp.up_proj", c.dense_ff, H),
                   d.linear(x + "mlp.down_proj", H, c.dense_ff)};
        l.fn_post = norm(x + "mlp.post_fc2_norm.weight", H);
    } else {
        const std::string m = x + "mlp.";
        l.dense = {d.linear(m + "shared_experts.gate_proj", F, H), d.linear(m + "shared_experts.up_proj", F, H),
                   d.linear(m + "shared_experts.down_proj", H, F)};
        l.fn_post = norm(m + "combine_output_norm.weight", H);
        // The pack keeps the router in F16 [E, H]; the runner reads F32 rows.
        l.router = tensor(reinterpret_cast<const uint8_t*>(d.f32_values(m + "gate.weight", size_t(E) * H)), E, H, 0,
                          size_t(H) * 4);
        l.bias = d.direct(m + "gate.e_score_correction_bias", "F32", 1, E, 0);
        l.latent_down = d.linear(m + "routed_expert_down_proj", F, H);
        l.latent_up = d.linear(m + "routed_expert_up_proj", H, F);
        const auto& mats = d.expert_mats[size_t(il)];
        d.tier->add_layer(il, mats[0].data(), mats[1].data(), mats[2].data(), c.n_experts);
        d.tier->set_activation_limit(il, l.clamp);
        l.experts_cpu = d.tier.get();
        l.experts_layer = il;
        l.experts.gate = tensor(reinterpret_cast<const uint8_t*>(mats[0][0].trellis), F, F, kExl3, 0);
    }
}

void Checkpoint::load_head(Mix& mix, Tensor& norm, Tensor& head, Tensor& embedding) {
    auto& d = *impl;
    mix = d.site("model.hc_head", true);
    norm = d.vector_f32("model.norm.weight", H);
    head = d.linear("lm_head", Vocab, H);
    embedding = d.direct("model.embed_tokens.weight", "BF16", Vocab, H, 30);
}

bool self_test() {
    try {
        // The JSON reader against every form config.json and a safetensors header use.
        const Json j = parse_json(
            R"-({"a": [1, -2.5, "x\"y\u00e9", true, null], "o": {"n": 1e3, "12": [[7], [8]]}, "e": {}})-",
            "self test");
        need(j.at("a").items.size() == 5 && j.at("a").items[0].number == 1 && j.at("a").items[1].number == -2.5 &&
                 j.at("a").items[2].text == "x\"y\xc3\xa9" && j.at("a").items[3].boolean &&
                 j.at("a").items[4].kind == Json::Null,
             "JSON scalars");
        need(j.at("o").at("n").number == 1000, "JSON exponent");
        need(j.at("o").at("12").items[0].items[0].number == 7 && j.at("o").at("12").items[1].items[0].number == 8 &&
                 j.at("e").members.empty(),
             "JSON nesting");
        bool refused = false;
        try {
            (void)parse_json("[1,]", "self test");
        } catch (const std::runtime_error&) {
            refused = true;
        }
        need(refused, "JSON must refuse a trailing comma");

        // A ring table written from the format's definition: word 0 the fp16 scale, then stream bits
        // [p*K, (p+1)*K) the low K bits of position p's symbol.
        constexpr int K = 5, Dim = EH, Heads = 3, Words = 1 + Dim * K / 16;
        std::vector<uint16_t> table(size_t(Heads) * 10 * Words);
        std::vector<float> bias(size_t(Heads) * Dim);
        std::vector<uint64_t> offsets(EN, ~uint64_t(0));
        offsets[0] = 0;
        offsets[1] = 10;
        offsets[2] = 20;
        for (int h = 0; h < Heads; ++h)
            for (int i = 0; i < Dim; ++i) bias[size_t(h) * Dim + i] = (h - 1) * 0.25f;
        std::vector<float> expected(size_t(Heads) * 10 * Dim);
        uint64_t seed = 0x9E3779B97F4A7C15ull;
        const auto next = [&] { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed >> 11; };
        static uint16_t lut[1 << 16];
        kernels::cpu::exl3_codebook_lut(kernels::cpu::Exl3Codebook::Mul1, lut);
        for (size_t r = 0; r < size_t(Heads) * 10; ++r) {
            uint16_t* row = table.data() + r * Words;
            std::vector<uint32_t> symbols(Dim);
            for (auto& sym : symbols) sym = uint32_t(next() & ((1u << K) - 1));
            for (int p = 0; p < Dim; ++p)
                for (int q = 0; q < K; ++q) {
                    const int b = p * K + q;
                    row[1 + (b >> 4)] |= uint16_t(((symbols[size_t(p)] >> q) & 1u) << (b & 15));
                }
            const float scale = 0.5f + float(r) / 64.f;
            row[0] = kernels::f16_from_f32(scale);
            // Position i's 16-bit state stacks the symbols of i, i-1, ... from bit 0: (15 + K) / K of
            // them, the last contributing only the bits that fit (ngram_codec.unpack_rows).
            for (int i = 0; i < Dim; ++i) {
                uint32_t state = 0;
                for (int j = 0; j < (15 + K) / K; ++j)
                    state |= symbols[size_t((i - j + Dim) % Dim)] << (j * K);
                state &= 0xFFFF;
                const int head = int(std::upper_bound(offsets.begin(), offsets.end(), r) - offsets.begin()) - 1;
                // A float multiply then a float add, each rounded once: the decoder's arithmetic, kept from
                // being contracted into one FMA here by doing both steps in double and rounding.
                const float v = float(double(kernels::f32_from_f16(lut[state])) * double(kernels::f32_from_f16(row[0])));
                expected[size_t(r) * Dim + i] = float(double(v) + double(bias[size_t(head) * Dim + i]));
            }
        }
        Exl3Ring ring{table.data(), Words, K, Dim, size_t(Heads) * 10, offsets.data(), bias.data()};
        float got[Dim];
        for (size_t r = 0; r < size_t(Heads) * 10; ++r) {
            decode_ring(ring, r, got);
            for (int i = 0; i < Dim; ++i)
                need(got[i] == expected[size_t(r) * Dim + i], "ring row " + std::to_string(r) + " value " + std::to_string(i));
        }

        // The kv_b split: per head NoR key rows then V value rows of a [Kr, heads * (NoR + V)]
        // reconstruction, the keys transposed, both as BF16.
        for (const int heads : {1, 2}) {
            const int out = heads * (NoR + V);
            std::vector<uint16_t> trellis(size_t(Kr / 16) * (out / 16) * 80), suh(Kr), svh(out);
            for (auto& w : trellis) w = uint16_t(next());
            for (size_t i = 0; i < suh.size(); ++i) suh[i] = kernels::f16_from_f32(float(int(next() % 81) - 40) / 32.f);
            for (size_t i = 0; i < svh.size(); ++i) svh[i] = kernels::f16_from_f32(float(int(next() % 81) - 40) / 32.f);
            const strata::Exl3Linear L{trellis.data(), suh.data(), svh.data(), Kr / 16, out / 16, 5, 0, 2,
                                       Exl3TrellisLayout::Native};
            std::vector<uint8_t> key(size_t(heads) * Kr * NoR * 2), value(size_t(heads) * V * Kr * 2);
            std::vector<uint16_t> whole(size_t(Kr) * out);
            reconstruct(linear_of(L), whole.data());
            for (int first = 0; first < L.nj; first += kReconstructChunk) {
                std::vector<uint16_t> tiles, part;
                reconstruct_chunk(linear_of(L), first, std::min(kReconstructChunk, L.nj - first), tiles, part);
                split_kv_b_chunk(L, first, std::min(kReconstructChunk, L.nj - first), part, key.data(), value.data());
            }
            std::vector<uint16_t> what(size_t(Kr) * out);
            kernels::cpu::exl3_reconstruct_weight(trellis.data(), L.ki, L.nj, L.bits, kernels::cpu::Exl3Codebook(L.cb),
                                                  suh.data(), svh.data(), what.data(), 0);
            // The chunked reconstruction is the whole-matrix one, value for value.
            need(whole == what, "chunked reconstruction differs from the whole-matrix decode");
            // Every element of both halves against the whole-matrix reconstruction, in the GGUF's order.
            const auto bf16 = [](uint16_t h) { return kernels::bf16_from_f32(kernels::f32_from_f16(h)); };
            const auto* keys16 = reinterpret_cast<const uint16_t*>(key.data());
            const auto* values16 = reinterpret_cast<const uint16_t*>(value.data());
            size_t checked = 0;
            for (int h = 0; h < heads; ++h)
                for (int a = 0; a < NoR + V; ++a)
                    for (int c = 0; c < Kr; ++c) {
                        const uint16_t want = bf16(what[size_t(c) * out + size_t(h) * (NoR + V) + a]);
                        if (a < NoR)
                            need(keys16[(size_t(h) * Kr + c) * NoR + a] == want,
                                 "attn_k_b element (head " + std::to_string(h) + ", key " + std::to_string(a) +
                                     ", latent " + std::to_string(c) + ")");
                        else
                            need(values16[(size_t(h) * V + (a - NoR)) * Kr + c] == want,
                                 "attn_v_b element (head " + std::to_string(h) + ", value " + std::to_string(a - NoR) +
                                     ", latent " + std::to_string(c) + ")");
                        ++checked;
                    }
            need(checked == size_t(heads) * (NoR + V) * Kr && key.size() == size_t(heads) * Kr * NoR * 2 &&
                     value.size() == size_t(heads) * V * Kr * 2,
                 "kv_b split sizes");
        }

        // The mul1 codebook as the expert cache's device kernel decodes it (hy4_exl3_hip.hip): the
        // byte sum of window * 0x83DCD12D with the fp16 constant 0x6400 added, one fma with h2f(0x1eee)
        // and h2f(0xc931), rounded once to fp16.  It has to be the reference's table, window for window.
        need(kernels::f32_from_f16(0x1EEE) == 0.00676727294921875f && kernels::f32_from_f16(0xC931) == -10.3828125f,
             "the mul1 codebook's constants");
        {
            std::vector<uint16_t> lut(1u << 16);
            kernels::cpu::exl3_codebook_lut(kernels::cpu::Exl3Codebook::Mul1, lut.data());
            size_t bad = 0;
            for (uint32_t w = 0; w <= 0xFFFFu; ++w) {
                const uint32_t x = w * 0x83DCD12Du;
                const uint32_t s = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24) + 0x6400u;
                const uint16_t v = kernels::f16_from_f32(
                    std::fma(float(1024 + (s & 0x3FFu)), 0.00676727294921875f, -10.3828125f));
                bad += v != lut[w];
            }
            need(bad == 0, "the mul1 codebook decode differs from the reference table");
        }
        // Avx2Swz2 permute/unpermute bijection across K2/K3/K4/K5 and bitwise CPU parity under Isa::Avx2.
        for (const int bits : {2, 3, 4, 5}) {
            constexpr int D = 256, T = D / 16;
            const size_t words = size_t(T) * T * 16 * size_t(bits);
            std::vector<uint16_t> orig(words), swz(words), back(words), su(D, 0x3c00), sv(D, 0x3c00);
            for (size_t i = 0; i < words; ++i) orig[i] = uint16_t(next());
            strata::exl3_avx2_swz2_permute(orig.data(), swz.data(), T, T, bits);
            strata::exl3_avx2_swz2_unpermute(swz.data(), back.data(), T, T, bits);
            need(orig == back, "Avx2Swz2 permute/unpermute round-trip differs at K" + std::to_string(bits));
            if (kernels::cpu::Exl3CpuMoe::avx2_swz2_supported()) {
                kernels::cpu::Exl3CpuMatrix nat{orig.data(), su.data(), sv.data(), D, D, bits, 0,
                                                kernels::cpu::Exl3CpuTrellisLayout::Native};
                kernels::cpu::Exl3CpuMatrix pkd{swz.data(), su.data(), sv.data(), D, D, bits, 0,
                                                kernels::cpu::Exl3CpuTrellisLayout::Avx2Swz2};
                kernels::cpu::Exl3CpuMoe m_nat, m_pkd;
                m_nat.set_cache_budget(0);
                m_pkd.set_cache_budget(0);
                m_nat.add_layer(0, &nat, &nat, &nat, 1);
                m_pkd.add_layer(0, &pkd, &pkd, &pkd, 1);
                m_nat.set_activation_limit(0, 7.f);
                m_pkd.set_activation_limit(0, 7.f);
                std::vector<float> xin(D), y_nat(D, -1.f), y_pkd(D, -2.f);
                for (int i = 0; i < D; ++i) xin[size_t(i)] = float(int(next() % 513) - 256) / 64.f;
                const int ids0 = 0, tok0 = 0, row0 = 0;
                m_nat.run_rows(0, xin.data(), D, &ids0, &tok0, &row0, 1, y_nat.data(), D);
                m_pkd.run_rows(0, xin.data(), D, &ids0, &tok0, &row0, 1, y_pkd.data(), D);
                need(std::memcmp(y_nat.data(), y_pkd.data(), size_t(D) * sizeof(float)) == 0,
                     "Avx2Swz2 CPU tier differs from Native at K" + std::to_string(bits));
            }
        }
        std::cout << "Hy4 Flash: EXL3 loader JSON, ring, kv_b split and mul1 decode tests passed\n";
        return true;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return false;
    }
}

void decode_ring(const Exl3Ring& ring, size_t row, float* out) {
    static const uint16_t* lut = [] {
        static std::vector<uint16_t> table(1u << 16);
        kernels::cpu::exl3_codebook_lut(kernels::cpu::Exl3Codebook::Mul1, table.data());
        return table.data();
    }();
    const size_t head = size_t(std::upper_bound(ring.offsets, ring.offsets + EN, row) - ring.offsets) - 1;
    kernels::cpu::exl3_ngram_decode_row(ring.table + row * size_t(ring.words), ring.K, lut, ring.dim,
                                        ring.head_bias + head * size_t(ring.dim), out);
}

} // namespace strata::hy4x
