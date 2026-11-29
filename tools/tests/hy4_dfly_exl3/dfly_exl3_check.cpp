// tools/tests/hy4_dfly_exl3/dfly_exl3_check.cpp - standalone fixture runner for the Hy4 DFly2
// drafter's two weight sources (src/program/hy4_dfly.*).  Not part of any build target: the Python
// fixture tools/tests/hy4_dfly_exl3/run.py compiles it directly, twice:
//
//   without STRATA_HY4_EXL3   the BF16 sidecar path as a GGUF-only runner build sees it
//   with    STRATA_HY4_EXL3   and the checkpoint reader (src/kernels/cpu/exl3.cpp linked in)
//
// PATH is the BF16 sidecar shard (a file) or the EXL3 checkpoint directory; every mode accepts
// either and says which it loaded.
//
//   --selftest
//       No model: the 16-bit widening kernels against scalar arithmetic (exhaustive), the batched
//       product against one row at a time, and in an EXL3 build the float->fp16 rounding of the
//       reconstruction against the repo's converter.
//   PATH --load-only
//   PATH --check
//       The invariant battery of tools/test_hy4_dfly_check.cpp on whichever source PATH is.
//   PATH --width W --count C --rounds R --data-dir DIR
//       Episodes from DIR's binary inputs (the format of tools/test_hy4_dfly.py: tokens.bin,
//       pos0s.bin, hidden.bin, kv.bin): DRAFT lines per round for cross-implementation parity.
//   DIR --audit
//       EXL3 only.  Loads through the reader the drafter uses, then rebuilds EVERY linear with the
//       scalar reference kernel (strata::kernels::cpu::exl3_reconstruct_weight, column chunks in parallel)
//       and compares the two fp16 matrices bitwise by FNV-1a over the same byte order:
//       LINEAR lines, then an AUDIT line.
//   DIR --gemv-check
//       EXL3 only.  The reconstructed matrix as a product (double-precision dot of the arena rows)
//       against the native trellis's product (strata::kernels::cpu::exl3_folded_gemv), per linear; a
//       reversed-row control shows the check would see a mis-mapped weight.
//   [--hip-device N] [--mask-token N] [--max-arena BYTES]
//       With a load: asks for the opt-in accelerator.  A BF16 sidecar loads as before in a
//       STRATA_HY4_DFLY_HIP build and is refused without one; an EXL3 checkpoint is always refused.
//   DIR --dump-arena OUTDIR
//       EXL3 only.  Writes every reconstructed linear as the loader holds it ([stored][in] fp16,
//       little-endian) to OUTDIR/<index>_<name>.f16 and lists them: what the numpy specification
//       in run.py compares against, value for value.
//   PATH --replay DUMP
//       Rounds the runner captured (HY4_SPEC_DUMP: anchor token, position, the target's final
//       hidden, the gathered latent rows, the drafts it got) through this drafter with the
//       synthetic embedding and head below, so two weight sources meet the same real target state.
//
// The synthetic target side (embeddings and the greedy head) is the deterministic function of
// tools/test_hy4_dfly_check.cpp, bit for bit, so the NumPy oracle of tools/test_hy4_dfly.py and of
// this fixture's run.py applies to the drafts.
#include "../../../src/program/hy4_dfly.hpp"
#ifdef STRATA_HY4_EXL3
#include "../../../src/program/hy4_dfly_exl3.hpp"
#endif

#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace strata::hy4dfly;

namespace {

uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
}

inline float unit(uint64_t h) { return float(int(h & 0xFFFF) - 32768) / 32768.0f; }

void embed_fn(void* /*ctx*/, int64_t token, float* out) {
    const uint64_t t = uint64_t(token) * 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < kHidden; ++i)
        out[i] = unit(mix64(t ^ (uint64_t(i) * 0xC2B2AE3D27D4EB4Full)));
}

int64_t greedy_fn(void* /*ctx*/, const float* hidden) {
    // score_j = sum_{k<64} hidden[k * 48] * r(j, k); the lowest index wins a tie.
    float hs[64];
    for (int k = 0; k < 64; ++k) hs[k] = hidden[k * 48];
    int64_t best = 0;
    float best_s = -1e30f;
    for (int j = 0; j < kVocab; ++j) {
        const uint64_t tj = uint64_t(j) * 0x9E3779B97F4A7C15ull;
        float s = 0.f;
        for (int k = 0; k < 64; ++k)
            s += hs[k] * unit(mix64(tj ^ (uint64_t(k) * 0xC2B2AE3D27D4EB4Full)));
        if (s > best_s) {
            best_s = s;
            best = j;
        }
    }
    return best;
}

TargetIO io() {
    TargetIO t;
    t.embed = embed_fn;
    t.greedy = greedy_fn;
    return t;
}

using Clock = std::chrono::steady_clock;
[[maybe_unused]] double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

[[maybe_unused]] uint64_t fnv1a(const void* data, size_t bytes) {
    uint64_t h = 1469598103934665603ull;
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

[[maybe_unused]] std::string hex16(uint64_t h) {
    char out[32];
    std::snprintf(out, sizeof out, "%016llx", (unsigned long long)h);
    return out;
}

int hip_device = -1;   // --hip-device N: the opt-in accelerator a checkpoint load must refuse
int64_t mask_token = -1;  // --mask-token N: a forced mask token (the checkpoint's own must then equal it)
int64_t max_arena = 0;    // --max-arena N: a host limit on the reconstruction

struct Loaded {
    std::unique_ptr<Drafter> drafter;
    bool load(const std::string& path, int block, int threads) {
        Drafter::Options options;
        options.block = block;
        options.threads = threads;
        options.hip_device = hip_device;
        if (mask_token >= 0) options.mask_token = mask_token;  // --mask-token: otherwise the official default
        options.max_reconstructed_bytes = uint64_t(max_arena);
        drafter = std::make_unique<Drafter>(options);
        err.clear();
        if (drafter->load_auto(path, err)) return true;
        return false;
    }
    std::string err;
};

bool print_source(const Drafter& d) {
    const Drafter::Source source = d.source();
    std::printf("SOURCE %s block %d weight_bytes %llu reconstructed_bytes %llu\n", d.describe().c_str(), d.block(),
                (unsigned long long)d.weight_bytes(), (unsigned long long)d.reconstructed_bytes());
    return source != Drafter::Source::none;
}

// ---- the invariant battery of tools/test_hy4_dfly_check.cpp, over either source
std::vector<float> synth_hidden(uint64_t seed) {
    std::vector<float> h(size_t(kHidden), 0.f);
    for (int i = 0; i < kHidden; ++i) h[size_t(i)] = unit(mix64(seed ^ (uint64_t(i) * 3ull))) * 0.05f;
    return h;
}

void rope_tail(float* tail, int64_t pos) {
    for (int j = 0; j < kRope / 2; ++j) {
        const double t = double(pos) * std::pow(1e7, -double(j) / double(kRope / 2));
        const float c = float(std::cos(t)), s = float(std::sin(t));
        const float a = tail[2 * j], b = tail[2 * j + 1];
        tail[2 * j] = a * c - b * s;
        tail[2 * j + 1] = b * c + a * s;
    }
}

std::vector<float> synth_kv(int count, uint64_t seed, int64_t near_pos) {
    std::vector<float> v(size_t(kLayers) * size_t(count) * kLatent);
    for (size_t i = 0; i < v.size(); ++i) v[i] = unit(mix64(seed + i)) * 0.04f;
    for (int l = 0; l < kLayers; ++l)
        for (int t = 0; t < count; ++t) {
            float* tail = v.data() + (size_t(l) * size_t(count) + size_t(t)) * kLatent + kVLora;
            rope_tail(tail, near_pos - int64_t(t) - 1);
        }
    return v;
}

int check_mode(const std::string& path) {
    const TargetIO cb = io();
    std::string err;
    {  // bad options refuse to load
        Drafter bad(Drafter::Options{18, kMaskToken, 0});
        if (bad.load_auto(path, err) || bad.loaded()) { std::printf("CHECK bad-block-18 not rejected\n"); return 1; }
        Drafter bad2(Drafter::Options{4, kVocab, 0});
        if (bad2.load_auto(path, err) || bad2.loaded()) { std::printf("CHECK bad-mask not rejected\n"); return 1; }
    }
    for (int width : {2, 3, 4, 8, 17}) {
        Drafter::Options o;
        o.block = width;
        Drafter d(o);
        if (!d.load_auto(path, err)) { std::printf("CHECK load: %s\n", err.c_str()); return 1; }
        if (d.block() != width) { std::printf("CHECK block mismatch\n"); return 1; }
        if (d.weight_bytes() == 0) { std::printf("CHECK weight_bytes zero\n"); return 1; }
        const int count = 96;
        auto hidden = synth_hidden(0xABCDull + uint64_t(width));
        auto kv = synth_kv(count, 0x1234ull + uint64_t(width), 1234);
        DraftInputs in;
        in.anchor_token = 4242;
        in.pos0 = 1234;
        in.target_hidden = hidden.data();
        for (int i = 0; i < kLayers; ++i) in.kv[i] = {kv.data() + size_t(i) * count * kLatent, count};
        std::vector<int64_t> drafts(size_t(width - 1)), again(size_t(width - 1));
        if (!d.propose(in, cb, drafts.data(), err)) { std::printf("CHECK propose: %s\n", err.c_str()); return 1; }
        if (!d.propose(in, cb, again.data(), err)) { std::printf("CHECK propose: %s\n", err.c_str()); return 1; }
        for (int i = 0; i < width - 1; ++i) {
            if (drafts[size_t(i)] < 0 || drafts[size_t(i)] >= kVocab) {
                std::printf("CHECK draft out of vocab: %lld\n", (long long)drafts[size_t(i)]);
                return 1;
            }
            if (drafts[size_t(i)] != again[size_t(i)]) { std::printf("CHECK not deterministic\n"); return 1; }
        }
        std::printf("CHECK width %d ok:", width);
        for (int i = 0; i < width - 1; ++i) std::printf(" %lld", (long long)drafts[size_t(i)]);
        std::printf("\n");
        if (width == 4) {  // sensitivity: hidden, the target KV, the selection size; an empty history is legal
            auto perturbed = synth_hidden(0x5EEDull + uint64_t(width));
            DraftInputs p = in;
            p.target_hidden = perturbed.data();
            std::vector<int64_t> out(size_t(width - 1));
            if (!d.propose(p, cb, out.data(), err)) { std::printf("CHECK propose: %s\n", err.c_str()); return 1; }
            if (out == drafts) { std::printf("CHECK insensitive to target hidden\n"); return 1; }
            auto kv2 = kv;
            for (auto& v : kv2) v = -v;
            DraftInputs q = in;
            for (int i = 0; i < kLayers; ++i) q.kv[i].rows = kv2.data() + size_t(i) * count * kLatent;
            if (!d.propose(q, cb, out.data(), err)) { std::printf("CHECK propose: %s\n", err.c_str()); return 1; }
            if (out == drafts) { std::printf("CHECK insensitive to target KV\n"); return 1; }
            DraftInputs r = in;
            r.pos0 = in.pos0 + 5000;
            if (!d.propose(r, cb, out.data(), err)) { std::printf("CHECK propose: %s\n", err.c_str()); return 1; }
            std::printf("CHECK position %s drafts\n", out == drafts ? "keeps" : "changes");
            DraftInputs s = in;
            for (int i = 0; i < kLayers; ++i) s.kv[i].count = count / 2;
            if (!d.propose(s, cb, out.data(), err)) { std::printf("CHECK propose: %s\n", err.c_str()); return 1; }
            if (out == drafts) { std::printf("CHECK insensitive to selection size\n"); return 1; }
            DraftInputs z = in;
            for (int i = 0; i < kLayers; ++i) z.kv[i] = {nullptr, 0};
            if (!d.propose(z, cb, out.data(), err)) { std::printf("CHECK propose: %s\n", err.c_str()); return 1; }
            std::printf("CHECK sensitivity + empty history ok\n");
            TargetIO broken = cb;
            broken.embed = nullptr;
            if (d.propose(in, broken, drafts.data(), err) || err.empty()) {
                std::printf("CHECK missing callback not rejected\n");
                return 1;
            }
        }
    }
    std::printf("CHECK all\n");
    return 0;
}

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize(size_t(n));
    const bool ok = n == 0 || std::fread(out.data(), 1, size_t(n), f) == size_t(n);
    std::fclose(f);
    return ok;
}

int run_mode(const std::string& path, int width, int count, int rounds, const std::string& data_dir, int threads) {
    Loaded l;
    if (!l.load(path, width, threads)) { std::printf("LOADERR %s\n", l.err.c_str()); return 1; }
    print_source(*l.drafter);
    std::vector<uint8_t> tokens, pos0s, hidden, kv_bytes;
    if (!read_file(data_dir + "/tokens.bin", tokens) || !read_file(data_dir + "/pos0s.bin", pos0s) ||
        !read_file(data_dir + "/hidden.bin", hidden) || !read_file(data_dir + "/kv.bin", kv_bytes)) {
        std::printf("RUNERR cannot read episode files in %s\n", data_dir.c_str());
        return 1;
    }
    const int64_t* tok = reinterpret_cast<const int64_t*>(tokens.data());
    const int64_t* pos = reinterpret_cast<const int64_t*>(pos0s.data());
    const float* hid = reinterpret_cast<const float*>(hidden.data());
    const float* kvr = reinterpret_cast<const float*>(kv_bytes.data());
    const size_t kv_round = size_t(kLayers) * size_t(count) * kLatent;
    const TargetIO cb = io();
    std::vector<int64_t> drafts(size_t(width - 1));
    for (int r = 0; r < rounds; ++r) {
        DraftInputs in;
        in.anchor_token = tok[r];
        in.pos0 = pos[r];
        in.target_hidden = hid + size_t(r) * kHidden;
        for (int i = 0; i < kLayers; ++i)
            in.kv[i] = {kvr + size_t(r) * kv_round + size_t(i) * count * kLatent, count};
        const auto t0 = Clock::now();
        if (!l.drafter->propose(in, cb, drafts.data(), l.err)) {
            std::printf("RUNERR round %d: %s\n", r, l.err.c_str());
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::printf("MS %d %.1f\n", r, ms);
        std::printf("DRAFT %d", r);
        for (int i = 0; i < width - 1; ++i) std::printf(" %lld", (long long)drafts[size_t(i)]);
        std::printf("\n");
        std::fflush(stdout);
    }
    return 0;
}

#ifdef STRATA_HY4_EXL3
// ---- the audit: the loader's arena against the scalar reference, every linear, bitwise
int audit_mode(const std::string& dir, int threads) {
    exl3::Options options;
    options.threads = threads;
    exl3::Weights w;
    std::string err;
    const auto t0 = Clock::now();
    if (!exl3::read(dir, options, w, err)) { std::printf("LOADERR %s\n", err.c_str()); return 1; }
    const double load_s = seconds(t0, Clock::now());
    int bad = 0;
    const auto t1 = Clock::now();
    // The accessor must outlive the loop: its shards hold every pointer linear() hands out.
    const strata::Exl3Model model(dir);
    for (const exl3::Linear& L : w.linears) {
        const strata::Exl3Linear R = model.linear(L.name);
        // the loader's bytes: [stored][in], fp16
        const uint64_t loader = fnv1a(L.w16, size_t(L.stored) * size_t(L.in) * 2);
        // the reference: [in][stored], by the scalar kernel, in column chunks of 32 tiles
        std::vector<uint16_t> ref(size_t(L.in) * size_t(L.stored));
        const int chunks = (R.nj + 31) / 32;
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < chunks; ++c) {
            const int first = c * 32, count = std::min(32, R.nj - first), words = R.words();
            std::vector<uint16_t> tiles(size_t(R.ki) * count * words), part(size_t(L.in) * count * 16);
            for (int kt = 0; kt < R.ki; ++kt)
                std::memcpy(tiles.data() + size_t(kt) * count * words, R.trellis + (size_t(kt) * R.nj + first) * words,
                            size_t(count) * words * 2);
            strata::kernels::cpu::exl3_reconstruct_weight(tiles.data(), R.ki, count, R.bits,
                                                          strata::kernels::cpu::Exl3Codebook(R.cb), R.suh,
                                                          R.svh + size_t(first) * 16, part.data());
            for (int i = 0; i < L.in; ++i)  // `first` counts tiles: column first * 16
                std::memcpy(ref.data() + size_t(i) * L.stored + size_t(first) * 16, part.data() + size_t(i) * count * 16,
                            size_t(count) * 16 * 2);
        }
        // the same byte order as the arena: output row by output row, input by input
        uint64_t reference = 1469598103934665603ull;
        for (int j = 0; j < L.stored; ++j)
            for (int i = 0; i < L.in; ++i) {
                const uint16_t v = ref[size_t(i) * L.stored + j];
                reference = (reference ^ (v & 0xFF)) * 1099511628211ull;
                reference = (reference ^ (v >> 8)) * 1099511628211ull;
            }
        // and the canonical order of the audit hashes: input row by input row
        uint64_t canonical = 1469598103934665603ull;
        for (int i = 0; i < L.in; ++i)
            for (int j = 0; j < L.stored; ++j) {
                const uint16_t v = L.w16[size_t(j) * L.in + i];
                canonical = (canonical ^ (v & 0xFF)) * 1099511628211ull;
                canonical = (canonical ^ (v >> 8)) * 1099511628211ull;
            }
        const bool same = loader == reference;
        bad += !same;
        std::printf("LINEAR %s out=%d in=%d stored=%d K=%d loader=%s reference=%s canonical=%s %s\n", L.name.c_str(), L.out,
                    L.in, L.stored, L.bits, hex16(loader).c_str(), hex16(reference).c_str(), hex16(canonical).c_str(),
                    same ? "ok" : "MISMATCH");
        std::fflush(stdout);
    }
    std::printf("AUDIT %d of %d linears bit-identical to the scalar reference; load %.2f s (reconstruction %.2f s, "
                "%llu values self-checked), reference pass %.1f s, arena %llu bytes, tensors %llu bytes\n",
                exl3::kLinearCount - bad, exl3::kLinearCount, load_s, w.seconds, (unsigned long long)w.checked_values,
                seconds(t1, Clock::now()), (unsigned long long)w.arena_bytes, (unsigned long long)w.tensor_bytes);
    return bad ? 1 : 0;
}

// ---- the arena on disk, exactly as the loader holds it, for the numpy specification to compare
int dump_arena_mode(const std::string& dir, const std::string& out_dir, int threads) {
    exl3::Options options;
    options.threads = threads;
    exl3::Weights w;
    std::string err;
    if (!exl3::read(dir, options, w, err)) { std::printf("LOADERR %s\n", err.c_str()); return 1; }
    for (size_t i = 0; i < w.linears.size(); ++i) {
        const exl3::Linear& L = w.linears[i];
        const std::string short_name = L.name.substr(std::strlen(exl3::kPrefix));
        const std::string path = out_dir + "/" + std::to_string(i) + "_" + short_name + ".f16";
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f || std::fwrite(L.w16, 2, size_t(L.stored) * size_t(L.in), f) != size_t(L.stored) * size_t(L.in) ||
            std::fclose(f) != 0) {
            std::printf("DUMPERR cannot write %s\n", path.c_str());
            return 1;
        }
        std::printf("DUMP %zu %s out=%d in=%d stored=%d K=%d %s\n", i, short_name.c_str(), L.out, L.in, L.stored, L.bits,
                    path.c_str());
    }
    return 0;
}

// ---- the product: the arena as a matrix against the native trellis's folded product
int gemv_check_mode(const std::string& dir) {
    exl3::Options options;
    exl3::Weights w;
    std::string err;
    if (!exl3::read(dir, options, w, err)) { std::printf("LOADERR %s\n", err.c_str()); return 1; }
    strata::Exl3Model model(dir);
    uint64_t seed = 0x243F6A8885A308D3ull;
    const auto next = [&] { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return int(seed >> 33); };
    double worst = 0, weakest_control = 1e300;
    const char* worst_name = "";
    for (const exl3::Linear& L : w.linears) {
        const strata::Exl3Linear R = model.linear(L.name);
        const int tokens = 4, stored = R.nj * 16;
        std::vector<float> x(size_t(tokens) * L.in);
        std::vector<uint16_t> x16(x.size());
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(next() % 513 - 256) / 16.f;  // fp16-exact
        for (size_t i = 0; i < x.size(); ++i) x16[i] = strata::kernels::f16_from_f32(x[i]);
        std::vector<float> ref(size_t(tokens) * stored);
        strata::kernels::cpu::exl3_folded_gemv(R.trellis, R.ki, R.nj, R.bits, strata::kernels::cpu::Exl3Codebook(R.cb), R.suh, R.svh,
                                      x16.data(), tokens, ref.data());
        double err2 = 0, norm2 = 0, control2 = 0;
        for (int t = 0; t < tokens; ++t)
            for (int r = 0; r < L.out; ++r) {
                double acc = 0, flipped = 0;
                for (int i = 0; i < L.in; ++i) {
                    const double wv = strata::kernels::f32_from_f16(L.w16[size_t(r) * L.in + i]);
                    acc += wv * x[size_t(t) * L.in + i];
                    flipped += strata::kernels::f32_from_f16(L.w16[size_t(L.out - 1 - r) * L.in + i]) *
                              x[size_t(t) * L.in + i];
                }
                const double b = ref[size_t(t) * stored + r];
                err2 += (acc - b) * (acc - b);
                norm2 += b * b;
                control2 += (flipped - b) * (flipped - b);
            }
        const double rel = std::sqrt(err2 / norm2), control = std::sqrt(control2 / norm2);
        if (rel > worst) { worst = rel; worst_name = L.name.c_str(); }
        weakest_control = std::min(weakest_control, control);
        std::printf("GEMV %s rel=%.3e reversed_rows_rel=%.3e\n", L.name.c_str(), rel, control);
    }
    std::printf("GEMVCHECK max_rel=%.3e (%s) min_reversed_rows_rel=%.3e\n", worst, worst_name, weakest_control);
    return worst < 1e-2 && weakest_control > 1e-1 ? 0 : 1;
}
#endif

// ---- the runner's HY4_SPEC_DUMP: one record per speculative round
struct Record {
    int64_t anchor = 0, pos0 = 0, n = 0, block = 0;
    std::vector<float> hidden;
    std::vector<std::vector<float>> kv;
    std::vector<int64_t> drafts;
};

int replay_mode(const std::string& path, const std::string& dump, int threads) {
    std::vector<uint8_t> bytes;
    if (!read_file(dump, bytes)) { std::printf("RUNERR cannot read %s\n", dump.c_str()); return 1; }
    std::vector<Record> records;
    size_t at = 0;
    const auto take = [&](size_t n) -> const unsigned char* {
        if (at + n > bytes.size()) return nullptr;
        const unsigned char* p = bytes.data() + at;
        at += n;
        return p;
    };
    while (at < bytes.size()) {
        Record r;
        const auto* header = take(4 * sizeof(int64_t));
        const auto* hidden = take(kHidden * sizeof(float));
        if (!header || !hidden) break;
        std::memcpy(&r.anchor, header, 4 * sizeof(int64_t));
        r.hidden.resize(size_t(kHidden));
        std::memcpy(r.hidden.data(), hidden, kHidden * sizeof(float));
        bool short_read = false;
        for (int i = 0; i < kLayers; ++i) {
            const auto* count = take(sizeof(int64_t));
            if (!count) { short_read = true; break; }
            const int64_t c = *reinterpret_cast<const int64_t*>(count);
            const auto* rows = take(size_t(c) * kLatent * sizeof(float));
            if (!rows || c > kTargetTopk) { short_read = true; break; }
            r.kv.emplace_back(size_t(c) * kLatent);
            std::memcpy(r.kv.back().data(), rows, size_t(c) * kLatent * sizeof(float));
        }
        if (short_read) break;
        const auto* drafts = take(size_t(r.n) * sizeof(int64_t));
        if (!drafts) break;
        r.drafts.resize(size_t(r.n));
        std::memcpy(r.drafts.data(), drafts, size_t(r.n) * sizeof(int64_t));
        records.push_back(std::move(r));
    }
    std::map<int, std::unique_ptr<Drafter>> by_block;
    const TargetIO cb = io();
    int failures = 0;
    for (size_t rec = 0; rec < records.size(); ++rec) {
        const Record& r = records[rec];
        auto it = by_block.find(int(r.block));
        if (it == by_block.end()) {
            Drafter::Options options;
            options.block = int(r.block);
            options.threads = threads;
            auto d = std::make_unique<Drafter>(options);
            std::string err;
            if (!d->load_auto(path, err)) { std::printf("LOADERR %s\n", err.c_str()); return 1; }
            print_source(*d);
            it = by_block.emplace(int(r.block), std::move(d)).first;
        }
        DraftInputs in;
        in.anchor_token = r.anchor;
        in.pos0 = r.pos0;
        in.target_hidden = r.hidden.data();
        for (int i = 0; i < kLayers; ++i) in.kv[i] = {r.kv[size_t(i)].data(), int(r.kv[size_t(i)].size() / kLatent)};
        std::vector<int64_t> drafts(size_t(r.block - 1));
        std::string err;
        const auto t0 = Clock::now();
        if (!it->second->propose(in, cb, drafts.data(), err)) {
            std::printf("RUNERR record %zu: %s\n", rec, err.c_str());
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::printf("REPLAY %zu anchor %lld pos0 %lld n %lld block %lld ms %.1f counts", rec, (long long)r.anchor,
                    (long long)r.pos0, (long long)r.n, (long long)r.block, ms);
        for (int i = 0; i < kLayers; ++i) std::printf(" %zu", r.kv[size_t(i)].size() / kLatent);
        std::printf(" drafts");
        for (int64_t d : drafts) std::printf(" %lld", (long long)d);
        std::printf(" | recorded");
        for (int64_t d : r.drafts) std::printf(" %lld", (long long)d);
        std::printf("\n");
        std::fflush(stdout);
    }
    return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--selftest") {
        std::string report;
        const bool ok = numeric_selftest(&report);
        std::fputs(report.c_str(), stdout);
        std::printf("SELFTEST %s\n", ok ? "ok" : "FAILED");
        return ok ? 0 : 1;
    }
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s (--selftest | PATH (--load-only | --check | --width W --count C --rounds R --data-dir "
                     "DIR | --audit | --gemv-check | --replay DUMP | --dump-arena OUTDIR) [--threads N])\n",
                     argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    std::string data_dir, dump, mode;
    int width = 4, count = 96, rounds = 1, threads = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&](int& j) -> int { return j + 1 < argc ? std::atoi(argv[++j]) : 0; };
        if (a == "--check") mode = "check";
        else if (a == "--load-only") mode = "load";
        else if (a == "--audit") mode = "audit";
        else if (a == "--gemv-check") mode = "gemv";
        else if (a == "--width") width = next(i);
        else if (a == "--count") count = next(i);
        else if (a == "--rounds") rounds = next(i);
        else if (a == "--threads") threads = next(i);
        else if (a == "--hip-device") hip_device = next(i);
        else if (a == "--mask-token") mask_token = next(i);
        else if (a == "--max-arena") max_arena = next(i);
        else if (a == "--data-dir") { mode = "run"; data_dir = argv[++i]; }
        else if (a == "--replay") { mode = "replay"; dump = argv[++i]; }
        else if (a == "--dump-arena") { mode = "dump"; dump = argv[++i]; }
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (mode == "load") {
        Loaded l;
        if (l.load(path, 4, threads)) { print_source(*l.drafter); return 0; }
        std::printf("LOADERR %s\n", l.err.c_str());
        return 1;
    }
    if (mode == "check") return check_mode(path);
    if (mode == "run") return run_mode(path, width, count, rounds, data_dir, threads);
    if (mode == "replay") return replay_mode(path, dump, threads);
#ifdef STRATA_HY4_EXL3
    if (mode == "audit") return audit_mode(path, threads);
    if (mode == "dump") return dump_arena_mode(path, dump, threads);
    if (mode == "gemv") return gemv_check_mode(path);
    std::fprintf(stderr, "no mode\n");
    return 2;
#else
    (void)dump;
    std::fprintf(stderr, "%s: --audit and --gemv-check need the EXL3 build of this tool\n", argv[0]);
    return 2;
#endif
}
