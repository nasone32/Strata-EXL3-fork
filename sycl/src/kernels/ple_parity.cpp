#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/kernels/ple.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "ple_oracle_vectors.inc"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>
#include <vector>

namespace k = strata::kernels;
namespace o = strata::kernels::ple_oracle;

namespace {

void ck(dpct::err0 e, const char *what) {
}

bool le(double x, double t) { return std::isfinite(x) && x <= t; }
bool gt(double x, double t) { return std::isfinite(x) && x > t; }

long long nonfinite(const float* a, size_t n) {
    long long k = 0;
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(a[i])) ++k;
    return k;
}

double rel_l1(const float* a, const float* b, size_t n, double* mag_out = nullptr,
              long long* nf_out = nullptr) {
    double d = 0, m = 0;
    long long nf = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++nf; continue; }
        d += std::fabs((double) a[i] - (double) b[i]);
        m += std::fabs((double) a[i]);
    }
    if (mag_out) *mag_out = m / (double) (n ? n : 1);
    if (nf_out) *nf_out = nf;
    if (nf) return std::nan("");
    return d / (m > 1e-30 ? m : 1e-30);
}

long long file_size(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return -1;
#if defined(_MSC_VER)
    _fseeki64(f, 0, SEEK_END);
    const long long n = _ftelli64(f);
#else
    std::fseek(f, 0, SEEK_END);
    const long long n = std::ftell(f);
#endif
    std::fclose(f);
    return n;
}

std::vector<uint8_t> read_at(const char* path, long long off, size_t n) {
    std::vector<uint8_t> v(n);
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return {};
#if defined(_MSC_VER)
    if (_fseeki64(f, off, SEEK_SET) != 0) { std::fclose(f); return {}; }
#else
    if (std::fseek(f, (long) off, SEEK_SET) != 0) { std::fclose(f); return {}; }
#endif
    const size_t got = std::fread(v.data(), 1, n, f);
    std::fclose(f);
    if (got != n) return {};
    return v;
}

std::vector<uint8_t> read_path(const char* path) {
    const long long n = file_size(path);
    if (n <= 0) return {};
    return read_at(path, 0, (size_t) n);
}

void deq_interleaved(const uint8_t* row, float* out160) {
    for (int b = 0; b < k::PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t db;
        std::memcpy(&db, blk, 2);
        const float d = k::f32_from_f16(db);
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + 2 * j] = d * (float) k::iq4nl_code(blk[2 + j] & 0x0F);
            out160[b * 32 + 2 * j + 1] = d * (float) k::iq4nl_code(blk[2 + j] >> 4);
        }
    }
}

struct PleCapture {
    int n_embd = 0, hc = 0, nt = 0, kern = 0, dil = 0;
    float eps = 0.0f;
    std::vector<float> emb, hidden, w_key, w_value, w_nk, w_nq, w_nc, w_conv, hist;
    std::vector<float> key, value, gate, gated, normalized, conv_out, result;
};

bool load_capture(const char* in_path, const char* out_path, PleCapture& c) {
    std::FILE* fi = std::fopen(in_path, "rb");
    if (!fi) return false;
    int32_t h[5] = {0};
    if (std::fread(h, 4, 5, fi) != 5) { std::fclose(fi); return false; }
    c.n_embd = h[0]; c.hc = h[1]; c.nt = h[2]; c.kern = h[3]; c.dil = h[4];
    if (std::fread(&c.eps, 4, 1, fi) != 1) { std::fclose(fi); return false; }
    if (c.n_embd != k::NG_N_EMBD || c.hc != k::NG_HC || c.nt <= 0 || c.nt > 64 ||
        c.kern != k::PLE_CONV_KERNEL || c.dil != k::NGRAM_SIZE || c.eps != k::NG_RMS_EPS) {
        std::fclose(fi); return false;
    }
    const long long nd = c.n_embd, hcd = (long long) c.hc * c.n_embd, nt = c.nt,
                    hist = (long long) (c.kern - 1) * c.dil;
    const long long in_bytes = 24 + 4 * (nt * nd + nt * hcd + hcd * nd + nd * nd +
                                        3 * hcd + hcd * c.kern + hist * hcd);
    const long long out_bytes = 12 + 4 * nt * (5 * hcd + nd + c.hc);
    if (file_size(in_path) != in_bytes || file_size(out_path) != out_bytes) {
        std::fclose(fi); return false;
    }
    auto rd = [](std::FILE* file, std::vector<float>& v, long long n) {
        v.resize((size_t) n);
        return n == 0 || std::fread(v.data(), 4, (size_t) n, file) == (size_t) n;
    };
    bool ok = rd(fi, c.emb, nt * nd) && rd(fi, c.hidden, nt * hcd) && rd(fi, c.w_key, hcd * nd) &&
              rd(fi, c.w_value, nd * nd) && rd(fi, c.w_nk, hcd) && rd(fi, c.w_nq, hcd) && rd(fi, c.w_nc, hcd) &&
              rd(fi, c.w_conv, hcd * c.kern) && rd(fi, c.hist, hist * hcd);
    std::fclose(fi);
    if (!ok) return false;

    std::FILE* fo = std::fopen(out_path, "rb");
    if (!fo) return false;
    int32_t oh[3] = {0};
    if (std::fread(oh, 4, 3, fo) != 3) { std::fclose(fo); return false; }
    if (oh[0] != c.n_embd || oh[1] != hcd || oh[2] != c.nt) { std::fclose(fo); return false; }
    ok = rd(fo, c.key, nt * hcd) && rd(fo, c.value, nt * nd) && rd(fo, c.gate, nt * c.hc) && rd(fo, c.gated, nt * hcd) &&
         rd(fo, c.normalized, nt * hcd) && rd(fo, c.conv_out, nt * hcd) && rd(fo, c.result, nt * hcd);
    std::fclose(fo);
    return ok;
}

int history_advance_regression() {
    const size_t channels = (size_t) k::NG_HC_DIM, rows = (size_t) k::NG_HIST, guard = 16;
    const size_t count = channels * rows;
    std::vector<float> expected(count), normalized(channels), actual(count);
    for (size_t c = 0; c < channels; ++c)
        for (size_t r = 0; r < rows; ++r) expected[c * rows + r] = -float(c * 16 + r + 1);
    float *history_storage = nullptr, *norm_storage = nullptr;
    ck(DPCT_CHECK_ERROR(history_storage = sycl::malloc_device<float>(
                            (count + 2 * guard), dpct::get_in_order_queue())),
       "history regression allocation");
    ck(DPCT_CHECK_ERROR(
           norm_storage = sycl::malloc_device<float>(
               (channels + 2 * guard), dpct::get_in_order_queue())),
       "history norm allocation");
    ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                            .memset(history_storage, 0xa5,
                                    (count + 2 * guard) * sizeof(float))
                            .wait()),
       "history guard init");
    ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                            .memset(norm_storage, 0xa5,
                                    (channels + 2 * guard) * sizeof(float))
                            .wait()),
       "history norm guard init");
    float* history = history_storage + guard;
    float* norm = norm_storage + guard;
    ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
           history, expected.data(), count * sizeof(float)).wait()),
       "history initial values");
    dpct::queue_ptr stream;
    dpct::experimental::command_graph_ptr graph;
    dpct::experimental::command_graph_exec_ptr executable;
    ck(DPCT_CHECK_ERROR(stream = dpct::get_current_device().create_queue(true)),
       "history regression stream");
    ck(DPCT_CHECK_ERROR(dpct::experimental::begin_recording(stream)),
       "history regression capture");
    k::ple_history_advance(history, norm, stream);
    ck(DPCT_CHECK_ERROR(dpct::experimental::end_recording(stream, &graph)),
       "history regression capture end");
    ck(DPCT_CHECK_ERROR(
           executable = new sycl::ext::oneapi::experimental::command_graph<
               sycl::ext::oneapi::experimental::graph_state::executable>(
               graph->finalize())),
       "history regression instantiate");
    int bad = 0;
    for (int token = 0; token < 12; ++token) {
        for (size_t c = 0; c < channels; ++c) {
            normalized[c] = float((token + 1) * 1000000 + c);
            for (size_t r = 0; r + 1 < rows; ++r) expected[c * rows + r] = expected[c * rows + r + 1];
            expected[c * rows + rows - 1] = normalized[c];
        }
        ck(DPCT_CHECK_ERROR(stream->memcpy(norm, normalized.data(),
                                           channels * sizeof(float))),
           "history new normalized row");
        ck(DPCT_CHECK_ERROR(stream->ext_oneapi_graph(*executable)),
           "history captured advance");
        ck(DPCT_CHECK_ERROR(stream->wait()), "history captured advance sync");
        ck(DPCT_CHECK_ERROR(
               (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                   .memcpy(actual.data(), history, count * sizeof(float))
                   .wait()),
           "history readback");
        if (std::memcmp(actual.data(), expected.data(), count * sizeof(float)) != 0) {
            std::printf("  history advance mismatch after token %d\n", token);
            ++bad;
        }
    }
    bool overlap_refused = false, null_refused = false;
    try { k::ple_history_advance(history, history + 1, stream); }
    catch (const std::invalid_argument&) { overlap_refused = true; }
    try { k::ple_history_advance(history, nullptr, stream); }
    catch (const std::invalid_argument&) { null_refused = true; }
    if (!overlap_refused || !null_refused) ++bad;
    auto guard_ok = [&](float* storage, size_t payload) {
        uint8_t before[64], after[64];
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(before, storage, sizeof(before))
                                .wait()),
           "history prefix guard");
        ck(DPCT_CHECK_ERROR(
               (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                   .memcpy(after, storage + guard + payload, sizeof(after))
                   .wait()),
           "history suffix guard");
        return std::all_of(before, before + 64, [](uint8_t b) { return b == 0xa5; }) &&
               std::all_of(after, after + 64, [](uint8_t b) { return b == 0xa5; });
    };
    if (!guard_ok(history_storage, count) || !guard_ok(norm_storage, channels)) ++bad;
    std::printf("  PLE history 12 captured steps, row-fastest state and guards: %s\n", bad == 0 ? "pass" : "FAIL");
    ck(DPCT_CHECK_ERROR(delete (executable)), "history graph exec destroy");
    ck(DPCT_CHECK_ERROR(delete (graph)), "history graph destroy");
    ck(DPCT_CHECK_ERROR(dpct::get_current_device().destroy_queue(stream)),
       "history stream destroy");
    sycl::free(history_storage, dpct::get_in_order_queue());
        sycl::free(norm_storage, dpct::get_in_order_queue());
    return bad;
}

}

int main(int argc, char** argv) {
    bool selftest = false;
    bool check_fixtures = false;
    std::string pack = "pack/full";
    std::string gguf = std::getenv("STRATA_PLE_GGUF") ? std::getenv("STRATA_PLE_GGUF")
                                                      : "../../Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf";
    std::string in_bin = "bench/micro/ple_in.bin", out_bin = "bench/micro/ple_out.bin";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--selftest") selftest = true;
        else if (a == "--check-fixtures") check_fixtures = true;
        else if (a == "--pack" && i + 1 < argc) pack = argv[++i];
        else if (a == "--gguf" && i + 1 < argc) gguf = argv[++i];
        else if (a == "--in" && i + 1 < argc) in_bin = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_bin = argv[++i];
        else { std::fprintf(stderr, "usage: ple_parity [--selftest] [--check-fixtures] [--pack D] [--gguf F] [--in F] [--out F]\n");
               return 2; }
    }
    if (selftest && check_fixtures) {
        std::fprintf(stderr, "ple_parity: --check-fixtures is CPU-only; use it separately from --selftest\n");
        return 2;
    }
    k::PleTable table;
    std::string err;
    PleCapture cap;
    bool preflight_done = false;
    if (selftest || check_fixtures) {
        if (!table.open(gguf, err) || table.rows() != o::kTableRows ||
            file_size(gguf.c_str()) != (long long) o::kTableDataStart + (long long) o::kTableRows * k::PLE_ROW_BYTES) {
            std::fprintf(stderr, "ple_parity: required PLE table is missing or incompatible: %s (%s)\n", gguf.c_str(), err.c_str());
            return 2;
        }
        const uint64_t pack_needed = std::max({o::kKeyCodesOffset + o::kKeyCodesBytes,
            o::kKeyScalesOffset + o::kKeyScalesBytes, o::kValueOffset + o::kValueBytes});
        const long long pack_size = file_size((pack + "/dense.bin").c_str());
        if (pack_size < 0 || (uint64_t) pack_size < pack_needed) {
            std::fprintf(stderr, "ple_parity: required dense pack is missing or truncated: %s/dense.bin\n", pack.c_str());
            return 2;
        }
        if (!load_capture(in_bin.c_str(), out_bin.c_str(), cap)) {
            std::fprintf(stderr, "ple_parity: required block fixtures are missing, truncated or incompatible: %s / %s\n", in_bin.c_str(), out_bin.c_str());
            return 2;
        }
        preflight_done = true;
        if (check_fixtures) {
            std::puts("PASS required PLE fixture structure on CPU; no GPU numerical checks were run");
            return 0;
        }
        if (!k::ple_block_available()) {
            std::fprintf(stderr, "ple_parity: --selftest requires a CUDA device for block checks\n");
            return 2;
        }
    }
    int bad = history_advance_regression();
    const k::PleConsts C = k::ple_artifact_consts();

    std::printf("A. the n-gram hash, against ref/ngram.py with the artifact's own constants\n");

    {
        uint64_t run = 0;
        bool ok = true;
        for (int h = 0; h < k::PLE_N_HEADS; ++h) {
            if (C.offset[h] != run) ok = false;
            run += C.vocab[h];
        }
        const uint64_t total = run;
        const bool fits = total <= k::PLE_TABLE_ROWS;
        std::printf("  %-46s %s (sum %llu <= %llu rows; %llu spare)\n",
                    "head_offsets == the running sum of vocab_sizes", ok && fits ? "yes" : "*** NO ***",
                    (unsigned long long) total, (unsigned long long) k::PLE_TABLE_ROWS,
                    (unsigned long long) (k::PLE_TABLE_ROWS - total));
        if (!ok || !fits) ++bad;
    }

    for (int ci = 0; ci < o::kHashCaseCount; ++ci) {
        const o::HashCase& hc = o::kHashCases[ci];
        std::vector<uint32_t> got((size_t) hc.n_tokens * k::PLE_N_HEADS);
        k::ngram_rows(hc.tokens, hc.prev, hc.n_tokens, C, got.data());
        long long diff = 0;
        for (size_t i = 0; i < got.size(); ++i)
            if (got[i] != hc.rows[i]) ++diff;
        std::printf("  %-46s %s (%lld of %zu differ)\n", hc.name, diff ? "*** WRONG ***" : "matches", diff,
                    got.size());
        if (diff) {
            for (int t = 0; t < hc.n_tokens && diff; ++t) {
                for (int h = 0; h < k::PLE_N_HEADS; ++h) {
                    const uint32_t g = got[(size_t) t * 16 + h], w = hc.rows[(size_t) t * 16 + h];
                    if (g != w) {
                        std::printf("      first: t=%d h=%d got %u want %u\n", t, h, g, w);
                        t = hc.n_tokens;
                        break;
                    }
                }
            }
            ++bad;
        }
    }

    {
        const o::HashCase& hc = o::kHashCases[0];
        const int T = hc.n_tokens, np = k::NGRAM_SIZE - 1, n_heads = k::PLE_N_HEADS;
        std::vector<uint32_t> xor_v((size_t) T * n_heads), sum_v((size_t) T * n_heads),
            mask_v((size_t) T * n_heads), back_v((size_t) T * n_heads), zero_v((size_t) T * n_heads);
        for (int i = 0; i < T; ++i) {
            int64_t ctx[k::NGRAM_SIZE];
            ctx[0] = hc.tokens[i];
            for (int s = 1; s < k::NGRAM_SIZE; ++s) ctx[s] = hc.prev[i * np + (np - s)];
            for (int n = 2; n <= k::NGRAM_SIZE; ++n) {
                uint64_t sum = 0;
                for (int j = 0; j < n; ++j) sum += (uint64_t) ctx[j] * C.mult[j];
                uint64_t xr = k::ngram_mixed(ctx, C.mult, n);
                int64_t ctx0[k::NGRAM_SIZE];
                for (int j = 0; j < k::NGRAM_SIZE; ++j)
                    ctx0[j] = (ctx[j] == k::TOKEN_NULL || ctx[j] == 0) ? k::PLE_EOS_TOKEN_ID : ctx[j];
                uint64_t xr0 = k::ngram_mixed(ctx0, C.mult, n);
                int64_t ctxb[k::NGRAM_SIZE];
                ctxb[0] = hc.tokens[i];
                for (int s = 1; s < k::NGRAM_SIZE; ++s) ctxb[s] = hc.prev[i * np + (s - 1)];
                uint64_t xrb = k::ngram_mixed(ctxb, C.mult, n);
                const int base = (n - 2) * k::HEADS_PER_NGRAM;
                for (int g = 0; g < k::HEADS_PER_NGRAM; ++g) {
                    const int h = base + g;
                    xor_v[(size_t) i * n_heads + h] = (uint32_t) (xr % C.vocab[h] + C.offset[h]);
                    sum_v[(size_t) i * n_heads + h] = (uint32_t) (sum % C.vocab[h] + C.offset[h]);
                    mask_v[(size_t) i * n_heads + h] =
                        (uint32_t) ((xr & (C.vocab[h] - 1)) + C.offset[h]);
                    back_v[(size_t) i * n_heads + h] = (uint32_t) (xrb % C.vocab[h] + C.offset[h]);
                    zero_v[(size_t) i * n_heads + h] = (uint32_t) (xr0 % C.vocab[h] + C.offset[h]);
                }
            }
        }
        struct Rival { const char* name; const std::vector<uint32_t>* v; };
        const Rival rivals[] = {{"XOR vs SUM", &sum_v},
                                {"% vs & (vocab sizes are not powers of two)", &mask_v},
                                {"window read newest-first, not oldest-first", &back_v},
                                {"token id 0 treated as the NULL sentinel", &zero_v}};
        for (const Rival& r : rivals) {
            long long d = 0;
            for (size_t i = 0; i < r.v->size(); ++i)
                if ((*r.v)[i] != hc.rows[i]) ++d;
            const bool visible = d > 0;
            std::printf("  %-46s %s (%lld of %zu rows differ from the oracle)\n", r.name,
                        visible ? "yes" : "*** NO - the fixture cannot see this ***", d, r.v->size());
            if (!visible) ++bad;
        }
        (void) xor_v;
    }

    {
        const o::HashCase& hc = o::kHashCases[1];
        const int T = hc.n_tokens, np = k::NGRAM_SIZE - 1, n_heads = k::PLE_N_HEADS;
        std::vector<uint32_t> fwd((size_t) T * n_heads), bwd((size_t) T * n_heads);
        for (int i = 0; i < T; ++i) {
            int64_t f[k::NGRAM_SIZE], b[k::NGRAM_SIZE];
            f[0] = b[0] = hc.tokens[i];
            bool cf = false, cb = false;
            for (int s = 1; s < k::NGRAM_SIZE; ++s) {
                const int32_t fv = hc.prev[i * np + (np - s)];
                cf = cf || fv < 0 || fv == k::PLE_EOS_TOKEN_ID;
                f[s] = cf ? k::PLE_EOS_TOKEN_ID : fv;
                const int32_t bv = hc.prev[i * np + (np - s)];
                b[s] = (bv < 0 || bv == k::PLE_EOS_TOKEN_ID) ? k::PLE_EOS_TOKEN_ID : bv;
                (void) cb;
            }
            for (int n = 2; n <= k::NGRAM_SIZE; ++n) {
                const uint64_t mf = k::ngram_mixed(f, C.mult, n), mb = k::ngram_mixed(b, C.mult, n);
                const int base = (n - 2) * k::HEADS_PER_NGRAM;
                for (int g = 0; g < k::HEADS_PER_NGRAM; ++g) {
                    const int h = base + g;
                    fwd[(size_t) i * n_heads + h] = (uint32_t) (mf % C.vocab[h] + C.offset[h]);
                    bwd[(size_t) i * n_heads + h] = (uint32_t) (mb % C.vocab[h] + C.offset[h]);
                }
            }
        }
        long long d = 0;
        for (size_t i = 0; i < fwd.size(); ++i)
            if (fwd[i] != bwd[i]) ++d;
        std::printf("  %-46s %s (%lld of %zu rows differ)\n",
                    "cut propagates FORWARD vs only at the EOS position",
                    d > 0 ? "yes" : "*** NO ***", d, fwd.size());
        if (!d) ++bad;
    }

    std::printf("\nB. the IQ4_NL table, against numpy reading the original GGUF\n");
    if (!preflight_done && !table.open(gguf, err)) {
        std::printf("  cannot open the PLE table: %s\n", err.c_str());
        std::printf("\nple_parity: %d failures, TABLE AND BLOCK SKIPPED; partial diagnostic only\n", bad);
        return selftest || bad ? 1 : 0;
    }
    std::printf("  %-46s %llu (expected %llu)\n", "rows", (unsigned long long) table.rows(),
                (unsigned long long) o::kTableRows);
    if (table.rows() != o::kTableRows) ++bad;

    {
        const long long sz = file_size(gguf.c_str());
        const long long need = (long long) o::kTableDataStart + (long long) table.rows() * k::PLE_ROW_BYTES;
        const bool ok = sz == need;
        std::printf("  %-46s %s (%lld vs %lld; data_start %llu)\n",
                    "data_start + rows*90 == file size", ok ? "yes" : "*** NO ***", sz, need,
                    (unsigned long long) o::kTableDataStart);
        if (!ok) ++bad;
    }

    {
        int probe_bad = 0;
        for (int p = 0; p < o::kProbeCount; ++p) {
            const uint32_t row = o::kProbeRows[p];
            std::vector<float> got(k::PLE_HEAD_DIM);
            table.read_row(row, got.data());
            const std::vector<uint8_t> raw =
                read_at(gguf.c_str(), (long long) o::kTableDataStart + (long long) row * k::PLE_ROW_BYTES,
                        (size_t) k::PLE_ROW_BYTES);
            if (raw.size() != (size_t) k::PLE_ROW_BYTES) { std::printf("  short read at row %u\n", row); ++probe_bad; continue; }
            std::vector<float> ref(k::PLE_HEAD_DIM);
            k::iq4nl_dequant_row(raw.data(), ref.data());
            double head = 0, tail = 0, sum = 0;
            for (int i = 0; i < 8; ++i) {
                const double dh = std::fabs((double) got[i] - (double) o::kProbeHead[p][i]);
                const double dt = std::fabs((double) got[k::PLE_HEAD_DIM - 8 + i] -
                                            (double) o::kProbeTail[p][i]);
                if (p == 0 && i == 0) { head = dh; tail = dt; }
                else { head = (dh > head) ? dh : head; tail = (dt > tail) ? dt : tail; }
            }
            for (int i = 0; i < k::PLE_HEAD_DIM; ++i) sum += std::fabs((double) got[i]);
            const long long nfg = nonfinite(got.data(), k::PLE_HEAD_DIM);
            const bool ok = le(head, 0.0) && le(tail, 0.0) && le(std::fabs(sum - o::kProbeSum[p]), 1e-9) &&
                            nfg == 0;
            std::printf("  %-46s %s (row %u: head %.3e tail %.3e sum d %.3e, non-finite %lld)\n",
                        p == 0 ? "row matches numpy's decode of the same bytes" : "  (same, another row)",
                        ok ? "yes" : "*** NO ***", row, head, tail, std::fabs(sum - o::kProbeSum[p]), nfg);
            if (!ok) ++probe_bad;
            for (int i = 0; i < k::PLE_HEAD_DIM; ++i)
                if (got[i] != ref[i]) { std::printf("      byte-level decode differs at %d\n", i); ++probe_bad; break; }
        }
        bad += probe_bad;
    }

    {
        const std::vector<uint8_t> raw =
            read_at(gguf.c_str(), (long long) o::kTableDataStart +
                                      (long long) o::kProbeRows[0] * k::PLE_ROW_BYTES,
                    (size_t) k::PLE_ROW_BYTES);
        std::vector<float> want(k::PLE_HEAD_DIM), inter(k::PLE_HEAD_DIM);
        k::iq4nl_dequant_row(raw.data(), want.data());
        deq_interleaved(raw.data(), inter.data());
        const double rel = rel_l1(want.data(), inter.data(), k::PLE_HEAD_DIM);
        const bool visible = gt(rel, 0.05);
        std::printf("  %-46s %s (%.2f%% apart; generator says %.4f)\n",
                    "split-half vs INTERLEAVED nibbles observable",
                    visible ? "yes" : "*** NO ***", rel * 100, (double) o::kInterleavedSeparation);
        if (!visible) ++bad;
    }

    {
        const std::vector<uint8_t> at_ds = read_at(gguf.c_str(), (long long) o::kTableDataStart,
                                                   (size_t) k::PLE_ROW_BYTES);
        const std::vector<uint8_t> at_0 = read_at(gguf.c_str(), 0, (size_t) k::PLE_ROW_BYTES);
        std::vector<float> ok_v(k::PLE_HEAD_DIM), at0(k::PLE_HEAD_DIM);
        k::iq4nl_dequant_row(at_ds.data(), ok_v.data());
        k::iq4nl_dequant_row(at_0.data(), at0.data());
        const double rel = rel_l1(ok_v.data(), at0.data(), k::PLE_HEAD_DIM);
        const bool visible = gt(rel, 0.05);
        std::printf("  %-46s %s (%.2f%% apart)\n",
                    "data_start 192 vs file offset 0 observable", visible ? "yes" : "*** NO ***", rel * 100);
        if (!visible) ++bad;
    }

    {
        const uint32_t rows16[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        std::vector<float> emb(k::NG_N_EMBD), one(k::PLE_HEAD_DIM);
        table.gather(rows16, emb.data());
        bool blockwise = true;
        for (int h = 0; h < k::PLE_N_HEADS && blockwise; ++h) {
            table.read_row((uint32_t) h, one.data());
            for (int d = 0; d < k::PLE_HEAD_DIM; ++d)
                if (emb[h * k::PLE_HEAD_DIM + d] != one[d]) { blockwise = false; break; }
        }
        std::vector<float> fast(k::NG_N_EMBD);
        for (int d = 0; d < k::PLE_HEAD_DIM; ++d)
            for (int h = 0; h < k::PLE_N_HEADS; ++h) fast[d * k::PLE_N_HEADS + h] = emb[h * k::PLE_HEAD_DIM + d];
        long long diff = 0;
        for (int i = 0; i < k::NG_N_EMBD; ++i)
            if (fast[i] != emb[i]) ++diff;
        std::printf("  %-46s %s (head h occupies [h*160,(h+1)*160))\n", "gather is head-slowest",
                    blockwise ? "yes" : "*** NO ***");
        std::printf("  %-46s %s (%lld of %d elements differ)\n", "head-fastest would differ",
                    diff > 0 ? "yes" : "*** NO ***", diff, k::NG_N_EMBD);
        if (!blockwise || !diff) ++bad;
    }

    std::printf("\nC. the PLE block, against ggml's own graph (ple_in.bin / ple_out.bin)\n");
    if (!preflight_done && !load_capture(in_bin.c_str(), out_bin.c_str(), cap)) {
        std::printf("  cannot load %s / %s\n", in_bin.c_str(), out_bin.c_str());
        std::printf("\nple_parity: %d failures, BLOCK SKIPPED; partial diagnostic only\n", bad);
        return selftest || bad ? 1 : 0;
    }
    std::printf("  capture: n_embd %d, hc %d, nt %d, kern %d, dil %d, eps %g\n", cap.n_embd, cap.hc, cap.nt,
                cap.kern, cap.dil, (double) cap.eps);
    if (cap.n_embd != k::NG_N_EMBD || cap.hc != k::NG_HC || cap.kern != k::PLE_CONV_KERNEL ||
        cap.dil != k::NGRAM_SIZE) {
        std::printf("  *** the capture's geometry is not the artifact's ***\n");
        return 1;
    }

    if (!k::ple_block_available()) {
        std::printf("  no CUDA device; the block SKIPPED, not passed.\n");
        std::printf("\nple_parity: %d failures, BLOCK SKIPPED\n", bad);
        return selftest || bad ? 1 : 0;
    }

    std::vector<uint8_t> key_codes =
        read_at((pack + "/dense.bin").c_str(), (long long) o::kKeyCodesOffset, (size_t) o::kKeyCodesBytes);
    const std::vector<uint8_t> raw_scales =
        read_at((pack + "/dense.bin").c_str(), (long long) o::kKeyScalesOffset, (size_t) o::kKeyScalesBytes);
    const std::vector<uint8_t> raw_value =
        read_at((pack + "/dense.bin").c_str(), (long long) o::kValueOffset, (size_t) o::kValueBytes);
    if (key_codes.empty() || raw_scales.empty() || raw_value.empty()) {
        std::printf("  cannot read the ple_key/ple_value regions from %s/dense.bin\n", pack.c_str());
        return 2;
    }
    const size_t n_scales = raw_scales.size() / 2;
    std::vector<float> key_scales(n_scales);
    for (size_t i = 0; i < n_scales; ++i) {
        uint16_t h;
        std::memcpy(&h, raw_scales.data() + i * 2, 2);
        key_scales[i] = k::f32_from_f16(h);
    }
    std::vector<uint16_t> value_bf16(raw_value.size() / 4);
    for (size_t i = 0; i < value_bf16.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, raw_value.data() + i * 4, 4);
        value_bf16[i] = (uint16_t) (u >> 16);
    }
    std::vector<uint16_t> conv1d_f16(cap.w_conv.size());
    for (size_t i = 0; i < conv1d_f16.size(); ++i) conv1d_f16[i] = k::f16_from_f32(cap.w_conv[i]);

    {
        double worst = 0;
        bool first = true;
        long long nf = 0;
        for (int d = 0; d < k::NG_N_EMBD; ++d) {
            const uint8_t byte = key_codes[d / 4];
            const int code = (byte >> ((d % 4) * 2)) & 3;
            const float v = (float) (code + (-1)) * key_scales[d / 64];
            if (!std::isfinite(v) || !std::isfinite(cap.w_key[d])) { ++nf; continue; }
            const double diff = std::fabs((double) v - (double) cap.w_key[d]);
            if (first) { worst = diff; first = false; }
            else worst = (diff > worst) ? diff : worst;
        }
        std::printf("  %-46s %s (worst |d| %.3e, non-finite %lld)\n",
                    "pack ple_key row 0 == the capture's w_key row 0",
                    (le(worst, 0.0) && nf == 0) ? "yes" : "*** NO ***", worst, nf);
        if (!le(worst, 0.0) || nf) ++bad;
    }

    const size_t hcd = (size_t) k::NG_HC_DIM, nd = (size_t) k::NG_N_EMBD;
    std::vector<float> dev_key(hcd), dev_value(nd), dev_gate(k::NG_HC), dev_gated(hcd), dev_norm(hcd),
        dev_conv(hcd), dev_res(hcd);
    float *d_emb = nullptr, *d_hid = nullptr, *d_hist = nullptr, *d_nk = nullptr, *d_nq = nullptr,
          *d_nc = nullptr, *d_ck = nullptr, *d_cv = nullptr, *d_cn = nullptr, *d_cr = nullptr;
    uint8_t* d_kc = nullptr;
    uint16_t *d_vb = nullptr, *d_c1 = nullptr;
    float *d_g = nullptr, *d_v = nullptr, *d_gd = nullptr, *d_nm = nullptr, *d_co = nullptr;
    ck(DPCT_CHECK_ERROR(d_emb = (float *)sycl::malloc_device(
                            nd * 4, dpct::get_in_order_queue())),
       "emb");
    ck(DPCT_CHECK_ERROR(d_hid = (float *)sycl::malloc_device(
                            hcd * 4, dpct::get_in_order_queue())),
       "hid");
    ck(DPCT_CHECK_ERROR(
           d_hist = (float *)sycl::malloc_device((size_t)k::NG_HIST * hcd * 4,
                                                 dpct::get_in_order_queue())),
       "hist");
    ck(DPCT_CHECK_ERROR(d_nk = (float *)sycl::malloc_device(
                            hcd * 4, dpct::get_in_order_queue())),
       "nk");
    ck(DPCT_CHECK_ERROR(d_nq = (float *)sycl::malloc_device(
                            hcd * 4, dpct::get_in_order_queue())),
       "nq");
    ck(DPCT_CHECK_ERROR(d_nc = (float *)sycl::malloc_device(
                            hcd * 4, dpct::get_in_order_queue())),
       "nc");
    ck(DPCT_CHECK_ERROR(d_kc = (uint8_t *)sycl::malloc_device(
                            key_codes.size(), dpct::get_in_order_queue())),
       "kc");
    ck(DPCT_CHECK_ERROR(d_vb = (uint16_t *)sycl::malloc_device(
                            value_bf16.size() * 2, dpct::get_in_order_queue())),
       "vb");
    ck(DPCT_CHECK_ERROR(d_c1 = (uint16_t *)sycl::malloc_device(
                            conv1d_f16.size() * 2, dpct::get_in_order_queue())),
       "c1");
    ck(DPCT_CHECK_ERROR(d_g = (float *)sycl::malloc_device(
                            k::NG_HC * 4, dpct::get_in_order_queue())),
       "g");
    ck(DPCT_CHECK_ERROR(d_v = (float *)sycl::malloc_device(
                            nd * 4, dpct::get_in_order_queue())),
       "v");
    ck(DPCT_CHECK_ERROR(d_gd = (float *)sycl::malloc_device(
                            hcd * 4, dpct::get_in_order_queue())),
       "gd");
    ck(DPCT_CHECK_ERROR(d_nm = (float *)sycl::malloc_device(
                            hcd * 4, dpct::get_in_order_queue())),
       "nm");
    ck(DPCT_CHECK_ERROR(d_co = (float *)sycl::malloc_device(
                            hcd * 4, dpct::get_in_order_queue())),
       "co");
    ck(DPCT_CHECK_ERROR(d_ck = (float *)sycl::malloc_device(
                            hcd * 4, dpct::get_in_order_queue())),
       "ck");
    ck(DPCT_CHECK_ERROR(d_cv = (float *)sycl::malloc_device(
                            nd * 4, dpct::get_in_order_queue())),
       "cv");
    ck(DPCT_CHECK_ERROR(d_cn = (float *)sycl::malloc_device(
                            hcd * 4, dpct::get_in_order_queue())),
       "cn");
    ck(DPCT_CHECK_ERROR(d_cr = (float *)sycl::malloc_device(
                            hcd * 4, dpct::get_in_order_queue())),
       "cr");
    ck(DPCT_CHECK_ERROR(
           (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_nk, cap.w_nk.data(), hcd * 4).wait()),
       "cnk");
    ck(DPCT_CHECK_ERROR(
           (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_nq, cap.w_nq.data(), hcd * 4).wait()),
       "cnq");
    ck(DPCT_CHECK_ERROR(
           (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_nc, cap.w_nc.data(), hcd * 4).wait()),
       "cnc");
    ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
           d_kc, key_codes.data(), key_codes.size()).wait()),
       "ckc");
    ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
           d_vb, value_bf16.data(), value_bf16.size() * 2).wait()),
       "cvb");
    ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
           d_c1, conv1d_f16.data(), conv1d_f16.size() * 2).wait()),
       "cc1");

    k::PleWeights w{};
    w.key_codes = d_kc;
    w.key_scales = key_scales.data();
    w.value_bf16 = d_vb;
    w.norm_key = d_nk;
    w.norm_query = d_nq;
    w.norm_conv = d_nc;
    w.conv1d_f16 = d_c1;
    float* d_ks = nullptr;
    ck(DPCT_CHECK_ERROR(d_ks = (float *)sycl::malloc_device(
                            key_scales.size() * 4, dpct::get_in_order_queue())),
       "ks");
    ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
           d_ks, key_scales.data(), key_scales.size() * 4).wait()),
       "cks");
    w.key_scales = d_ks;

    struct Stage { const char* name; const std::vector<float>* got; const std::vector<float>* all;
                   size_t offset; size_t n; };
    double worst_all = 0;

    std::vector<float> hist_state = cap.hist;
    for (int t = 0; t < cap.nt; ++t) {
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
               d_emb, cap.emb.data() + (size_t)t * nd, nd * 4).wait()),
           "cemb");
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
               d_hid, cap.hidden.data() + (size_t)t * hcd, hcd * 4).wait()),
           "chid");
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
               d_hist, hist_state.data(), (size_t)k::NG_HIST * hcd * 4).wait()),
           "chist");
        k::PleOut out{};
        out.key = d_ck; out.value = d_cv; out.gate = d_g; out.gated = d_gd;
        out.normalized = d_nm; out.conv = d_co; out.result = d_cr;
    void* ple_ws = nullptr;
    ck(DPCT_CHECK_ERROR(
           ple_ws = (void *)sycl::malloc_device(k::ple_block_scratch_bytes(),
                                                dpct::get_in_order_queue())),
       "ple_block scratch");
    if (t == 0) {
        const size_t bytes = (size_t) k::ple_block_scratch_bytes();
        ck(DPCT_CHECK_ERROR(
               (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memset(ple_ws, 0xa5, bytes).wait()),
           "PLE prelaunch guard sentinel");
        const struct AliasCase { float* k::PleOut::* field; size_t offset; } cases[] = {
            {&k::PleOut::key, 0}, {&k::PleOut::value, hcd}, {&k::PleOut::gate, hcd + nd},
            {&k::PleOut::gated, hcd + nd + (size_t) k::NG_HC},
            {&k::PleOut::normalized, 2 * hcd + nd + (size_t) k::NG_HC},
            {&k::PleOut::conv, 3 * hcd + nd + (size_t) k::NG_HC}, {&k::PleOut::result, 0}
        };
        int refused = 0;
        for (const auto& item : cases) {
            k::PleOut invalid = out;
            invalid.*(item.field) = static_cast<float*>(ple_ws) + item.offset;
            try { k::ple_block(d_emb, d_hid, d_hist, w, invalid, ple_ws, nullptr); }
            catch (const std::invalid_argument&) { ++refused; }
        }
        ck(DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw()),
           "PLE guard no-launch sync");
        std::vector<uint8_t> sentinel(bytes);
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(sentinel.data(), ple_ws, bytes)
                                .wait()),
           "PLE guard sentinel readback");
        const bool unchanged = std::all_of(sentinel.begin(), sentinel.end(), [](uint8_t b) { return b == 0xa5; });
        const bool rejected = refused == 7 && unchanged;
        std::printf("  PLE old caller output offsets rejected before launch: %s (%d/7, scratch %s)\n",
                    rejected ? "pass" : "FAIL", refused, unchanged ? "unchanged" : "CORRUPTED");
        if (!rejected) ++bad;
    }
    k::ple_block(d_emb, d_hid, d_hist, w, out, ple_ws, nullptr);
    ck(DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw()),
       "ple_block sync");
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(dev_key.data(), d_ck, hcd * 4)
                                .wait()),
           "rck");
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(dev_value.data(), d_cv, nd * 4)
                                .wait()),
           "rcv");
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(dev_gate.data(), d_g, k::NG_HC * 4)
                                .wait()),
           "rg");
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(dev_gated.data(), d_gd, hcd * 4)
                                .wait()),
           "rgd");
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(dev_norm.data(), d_nm, hcd * 4)
                                .wait()),
           "rnm");
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(dev_conv.data(), d_co, hcd * 4)
                                .wait()),
           "rco");
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(dev_res.data(), d_cr, hcd * 4)
                                .wait()),
           "rcr");

        const size_t ok_ = (size_t) t * hcd, ov = (size_t) t * nd, og = (size_t) t * (size_t) k::NG_HC;
        const Stage stages[] = {
            {"key        (grouped_norm of ple_key @ emb)", &dev_key, &cap.key, ok_, hcd},
            {"value      (ple_value @ emb, BF16)", &dev_value, &cap.value, ov, nd},
            {"gate       (signed sqrt, sigmoid)", &dev_gate, &cap.gate, og, (size_t) k::NG_HC},
            {"gated      (value broadcast * gate)", &dev_gated, &cap.gated, ok_, hcd},
            {"normalized (grouped_norm(gated, ple_norm_conv))", &dev_norm, &cap.normalized, ok_, hcd},
            {"conv_out   (dilated conv, then SiLU)", &dev_conv, &cap.conv_out, ok_, hcd},
            {"result     (hidden + gated + conv)", &dev_res, &cap.result, ok_, hcd},
        };
        for (const Stage& s : stages) {
            std::vector<float> want(s.all->begin() + (long long) s.offset,
                                    s.all->begin() + (long long) (s.offset + s.n));
            double mag = 0;
            long long nf = 0;
            const double rel = rel_l1(want.data(), s.got->data(), s.n, &mag, &nf);
            worst_all = (rel > worst_all) ? rel : worst_all;
            if (nf) worst_all = std::nan("");
            const bool last = (std::strncmp(s.name, "result", 6) == 0);
            std::printf("  token %d %-46s rel %.3e   (mean |ref| %.4f, non-finite %lld)%s\n", t, s.name, rel,
                        mag, nf, last && !le(rel, 1e-2) ? "   *** over 1e-2 ***" : "");
            if (last && !le(rel, 1e-2)) ++bad;
        }

        if (t == 0) {
            std::vector<float> witness(nd), reference_value(nd), native_value(nd), native_result(hcd), replay(hcd);
            for (size_t i = 0; i < nd; ++i) witness[i] = i % 7 == 0 ? 1.00390625f : -0.501953125f;
            for (size_t row = 0; row < nd; ++row) {
                double sum = 0.0;
                for (size_t col = 0; col < nd; ++col) {
                    const uint32_t bits = uint32_t(value_bf16[row * nd + col]) << 16;
                    float weight;
                    std::memcpy(&weight, &bits, sizeof(weight));
                    sum += double(weight) * witness[col];
                }
                reference_value[row] = float(sum);
            }
            ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                   d_emb, witness.data(), nd * sizeof(float)).wait()),
               "native PLE witness");
            k::ple_block(d_emb, d_hid, d_hist, w, out, ple_ws, nullptr);
            ck(DPCT_CHECK_ERROR(
                   dpct::get_current_device().queues_wait_and_throw()),
               "legacy PLE witness sync");
            std::vector<float> legacy_value(nd);
            ck(DPCT_CHECK_ERROR(
                   (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                       .memcpy(legacy_value.data(), d_cv, nd * sizeof(float))
                       .wait()),
               "legacy PLE witness value");
            dpct::queue_ptr stream;
            ck(DPCT_CHECK_ERROR(
                   stream = dpct::get_current_device().create_queue(true)),
               "native PLE stream");
            k::ple_set_native_bf16(true);
            k::ple_block(d_emb, d_hid, d_hist, w, out, ple_ws, stream);
            ck(DPCT_CHECK_ERROR(stream->wait()), "native PLE sync");
            ck(DPCT_CHECK_ERROR(
                   (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                       .memcpy(native_value.data(), d_cv, nd * sizeof(float))
                       .wait()),
               "native PLE value");
            ck(DPCT_CHECK_ERROR(
                   (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                       .memcpy(native_result.data(), d_cr, hcd * sizeof(float))
                       .wait()),
               "native PLE result");
            long long nf = 0;
            const double rel = rel_l1(reference_value.data(), native_value.data(), nd, nullptr, &nf);
            const double separation = rel_l1(native_value.data(), legacy_value.data(), nd);
            const bool correct = le(rel, 2e-6) && nf == 0 && gt(separation, 1e-5);
            std::printf("  native PLE value: %s (ref rel %.3e, BF16 separation %.3e)\n",
                        correct ? "pass" : "FAIL", rel, separation);
            if (!correct) ++bad;
            dpct::experimental::command_graph_ptr graph;
            dpct::experimental::command_graph_exec_ptr executable;
            ck(DPCT_CHECK_ERROR(dpct::experimental::begin_recording(stream)),
               "native PLE capture");
            k::ple_block(d_emb, d_hid, d_hist, w, out, ple_ws, stream);
            ck(DPCT_CHECK_ERROR(
                   dpct::experimental::end_recording(stream, &graph)),
               "native PLE capture end");
            ck(DPCT_CHECK_ERROR(
                   executable =
                       new sycl::ext::oneapi::experimental::command_graph<
                           sycl::ext::oneapi::experimental::graph_state::
                               executable>(graph->finalize())),
               "native PLE instantiate");
            k::ple_set_native_bf16(false);
            ck(DPCT_CHECK_ERROR(stream->ext_oneapi_graph(*executable)),
               "native PLE replay");
            ck(DPCT_CHECK_ERROR(stream->wait()), "native PLE replay sync");
            ck(DPCT_CHECK_ERROR(
                   (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                       .memcpy(replay.data(), d_cr, hcd * sizeof(float))
                       .wait()),
               "native PLE replay result");
            const bool captured = std::memcmp(native_result.data(), replay.data(), hcd * sizeof(float)) == 0;
            std::printf("  native PLE captured selection: %s\n", captured ? "byte-identical" : "FAIL");
            if (!captured) ++bad;
            ck(DPCT_CHECK_ERROR(delete (executable)),
               "native PLE graph exec destroy");
            ck(DPCT_CHECK_ERROR(delete (graph)), "native PLE graph destroy");
            ck(DPCT_CHECK_ERROR(
                   dpct::get_current_device().destroy_queue(stream)),
               "native PLE stream destroy");
            ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                   d_emb, cap.emb.data(), nd * sizeof(float)).wait()),
               "restore PLE embedding");
            k::ple_block(d_emb, d_hid, d_hist, w, out, ple_ws, nullptr);
            ck(DPCT_CHECK_ERROR(
                   dpct::get_current_device().queues_wait_and_throw()),
               "restored PLE sync");
            ck(DPCT_CHECK_ERROR(
                   (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                       .memcpy(replay.data(), d_cr, hcd * sizeof(float))
                       .wait()),
               "restored PLE result");
            const bool restored = std::memcmp(dev_res.data(), replay.data(), hcd * sizeof(float)) == 0;
            std::printf("  restored PLE default: %s\n", restored ? "byte-identical" : "FAIL");
            if (!restored) ++bad;
        }

        if (t == 0) {
            const size_t blocks = n_scales, native_bytes = blocks * 18, guard = 64;
            const size_t qbytes = k::native_q8_1_bytes(k::NG_N_EMBD);
            std::vector<uint8_t> native_key(native_bytes);
            for (size_t b = 0; b < blocks; ++b) {
                std::memcpy(native_key.data() + b * 18, raw_scales.data() + b * 2, 2);
                std::memcpy(native_key.data() + b * 18 + 2, key_codes.data() + b * 16, 16);
            }
            void *native_storage = nullptr, *q_storage = nullptr;
            float* raw_projection = nullptr;
            ck(DPCT_CHECK_ERROR(
                   native_storage = (void *)sycl::malloc_device(
                       native_bytes + 2 * guard, dpct::get_in_order_queue())),
               "native PLE weights");
            ck(DPCT_CHECK_ERROR(
                   q_storage = (void *)sycl::malloc_device(
                       qbytes + 2 * guard, dpct::get_in_order_queue())),
               "native PLE q8 scratch");
            ck(DPCT_CHECK_ERROR(raw_projection = (float *)sycl::malloc_device(
                                    hcd * 4, dpct::get_in_order_queue())),
               "native PLE raw projection");
            ck(DPCT_CHECK_ERROR(
                   (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                       .memset(native_storage, 0xa5, native_bytes + 2 * guard)
                       .wait()),
               "native PLE weight guards");
            ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                    .memset(q_storage, 0xa5, qbytes + 2 * guard)
                                    .wait()),
               "native PLE q8 guards");
            void* native_data = static_cast<uint8_t*>(native_storage) + guard;
            void* native_q = static_cast<uint8_t*>(q_storage) + guard;
            ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                   native_data, native_key.data(), native_bytes).wait()),
               "native PLE weights upload");
            k::PleWeights nw = w;
            nw.key_native_data = native_data; nw.key_native_type = 42; nw.key_native_q8_1 = native_q;
            dpct::queue_ptr stream;
            ck(DPCT_CHECK_ERROR(
                   stream = dpct::get_current_device().create_queue(true)),
               "native PLE key stream");
            const size_t workspace_bytes = (size_t) k::ple_block_scratch_bytes();
            ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                    .memset(ple_ws, 0xa5, workspace_bytes)
                                    .wait()),
               "native PLE no-launch sentinel");
            int refused = 0;
            for (int c = 0; c < 9; ++c) {
                auto invalid = nw;
                if (c == 0) invalid.key_native_type = 11;
                if (c == 1) invalid.key_native_q8_1 = nullptr;
                if (c == 3) invalid.key_native_q8_1 = ple_ws;
                if (c == 4) invalid.key_native_q8_1 = d_emb;
                if (c == 5) invalid.key_native_q8_1 = out.key;
                if (c == 6) invalid.key_native_q8_1 = static_cast<uint8_t*>(native_q) + 1;
                if (c == 7) invalid.key_native_data = static_cast<uint8_t*>(native_data) + 1;
                if (c == 8) invalid.key_native_q8_1 = native_data;
                try {
                    k::ple_block(d_emb, d_hid, d_hist, invalid, out, ple_ws,
                                 c == 2 ? &dpct::get_in_order_queue() : stream);
                }
                catch (const std::invalid_argument&) { ++refused; }
            }
            ck(DPCT_CHECK_ERROR(stream->wait()), "native PLE refusal sync");
            std::vector<uint8_t> sentinel(workspace_bytes);
            ck(DPCT_CHECK_ERROR(
                   (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                       .memcpy(sentinel.data(), ple_ws, workspace_bytes)
                       .wait()),
               "native PLE refusal sentinel");
            const bool untouched = std::all_of(sentinel.begin(), sentinel.end(), [](uint8_t x) { return x == 0xa5; });
            std::printf("  native PLE key prelaunch guards: %s (%d/9, workspace %s)\n",
                        refused == 9 && untouched ? "pass" : "FAIL", refused, untouched ? "unchanged" : "changed");
            if (refused != 9 || !untouched) ++bad;
            dpct::experimental::command_graph_ptr graph = nullptr;
                dpct::experimental::command_graph_exec_ptr executable = nullptr;
            std::vector<float> projected(hcd), normalized(hcd), actual_key(hcd), actual_result(hcd), replay(hcd);
            for (int p = 0; p < std::min(cap.nt, 2); ++p) {
                ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                       d_emb, cap.emb.data() + (size_t)p * nd, nd * 4).wait()),
                   "native PLE key input");
                k::native_q2_0_f32(native_data, d_emb, native_q, raw_projection, k::NG_N_EMBD, k::NG_HC_DIM, 1, stream);
                ck(DPCT_CHECK_ERROR(stream->wait()), "native PLE raw key sync");
                ck(DPCT_CHECK_ERROR(
                       (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                           .memcpy(projected.data(), raw_projection, hcd * 4)
                           .wait()),
                   "native PLE raw key read");
                for (int c = 0; c < k::NG_HC; ++c) {
                    double sum = 0;
                    for (size_t j = 0; j < nd; ++j) { const float v = projected[(size_t) c * nd + j]; sum += double(v * v); }
                    const float scale = 1.0f / std::sqrt(float(sum / double(nd)) + k::NG_RMS_EPS);
                    for (size_t j = 0; j < nd; ++j) { const size_t i = (size_t) c * nd + j; normalized[i] = projected[i] * scale * cap.w_nk[i]; }
                }
                k::ple_block(d_emb, d_hid, d_hist, nw, out, ple_ws, stream);
                ck(DPCT_CHECK_ERROR(stream->wait()),
                   "native PLE key direct sync");
                ck(DPCT_CHECK_ERROR(
                       (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                           .memcpy(actual_key.data(), d_ck, hcd * 4)
                           .wait()),
                   "native PLE key read");
                ck(DPCT_CHECK_ERROR(
                       (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                           .memcpy(actual_result.data(), d_cr, hcd * 4)
                           .wait()),
                   "native PLE result read");
                const double rel = rel_l1(normalized.data(), actual_key.data(), hcd);
                const bool wired = le(rel, 2e-6) && nonfinite(actual_result.data(), hcd) == 0;
                std::printf("  native PLE key projection->existing norm input %d: %s (rel %.3e)\n", p, wired ? "pass" : "FAIL", rel);
                if (!wired) ++bad;
                if (p == 0) {
                    ck(DPCT_CHECK_ERROR(
                           dpct::experimental::begin_recording(stream)),
                       "native PLE key capture");
                    k::ple_block(d_emb, d_hid, d_hist, nw, out, ple_ws, stream);
                    ck(DPCT_CHECK_ERROR(
                           dpct::experimental::end_recording(stream, &graph)),
                       "native PLE key capture end");
                    ck(DPCT_CHECK_ERROR(
                           executable = new sycl::ext::oneapi::experimental::
                               command_graph<sycl::ext::oneapi::experimental::
                                                 graph_state::executable>(
                                   graph->finalize())),
                       "native PLE key instantiate");
                }
                nw.key_native_data = nullptr;
                for (int repeat = 0; repeat < 2; ++repeat) {
                    ck(DPCT_CHECK_ERROR(stream->ext_oneapi_graph(*executable)),
                       "native PLE key replay");
                    ck(DPCT_CHECK_ERROR(stream->wait()),
                       "native PLE key replay sync");
                    ck(DPCT_CHECK_ERROR(
                           (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                               .memcpy(replay.data(), d_cr, hcd * 4)
                               .wait()),
                       "native PLE key replay read");
                    if (std::memcmp(actual_result.data(), replay.data(), hcd * 4) != 0) ++bad;
                }
                nw.key_native_data = native_data;
            }
            ck(DPCT_CHECK_ERROR(delete (executable)),
               "native PLE key executable destroy");
            ck(DPCT_CHECK_ERROR(delete (graph)),
               "native PLE key graph destroy");
            for (int b = 0; b < 2; ++b) {
                const void* storage = b == 0 ? native_storage : q_storage;
                const size_t payload = b == 0 ? native_bytes : qbytes;
                std::vector<uint8_t> ends(2 * guard);
                ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                        .memcpy(ends.data(), storage, guard)
                                        .wait()),
                   "native PLE prefix guard");
                ck(DPCT_CHECK_ERROR(
                       (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                           .memcpy(ends.data() + guard,
                                   static_cast<const uint8_t *>(storage) +
                                       guard + payload,
                                   guard)
                           .wait()),
                   "native PLE suffix guard");
                if (!std::all_of(ends.begin(), ends.end(), [](uint8_t x) { return x == 0xa5; })) ++bad;
            }
            ck(DPCT_CHECK_ERROR(
                   dpct::get_current_device().destroy_queue(stream)),
               "native PLE key stream destroy");
            sycl::free(raw_projection, dpct::get_in_order_queue());
                sycl::free(q_storage, dpct::get_in_order_queue());
                sycl::free(native_storage, dpct::get_in_order_queue());
            ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                   d_emb, cap.emb.data(), nd * 4).wait()),
               "native PLE restore input");
            k::ple_block(d_emb, d_hid, d_hist, w, out, ple_ws, nullptr);
            ck(DPCT_CHECK_ERROR(
                   dpct::get_current_device().queues_wait_and_throw()),
               "native PLE default restore sync");
            ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                    .memcpy(replay.data(), d_cr, hcd * 4)
                                    .wait()),
               "native PLE default restore read");
            const bool restored = std::memcmp(dev_res.data(), replay.data(), hcd * 4) == 0;
            std::printf("  native PLE key graph/repeat/buffer guards checked; restored default: %s\n", restored ? "byte-identical" : "FAIL");
            if (!restored) ++bad;
        }

        if (t == 0) {
            const size_t workspace_bytes = (size_t) k::ple_block_scratch_bytes();
            void* compact_workspace = nullptr;
            ck(DPCT_CHECK_ERROR(compact_workspace = (void *)sycl::malloc_device(
                                    workspace_bytes + hcd * sizeof(float),
                                    dpct::get_in_order_queue())),
               "compact PLE workspace");
            k::PleOut compact{};
            compact.normalized = reinterpret_cast<float*>(static_cast<uint8_t*>(compact_workspace) + workspace_bytes);
            compact.result = d_hid;
            k::ple_block(d_emb, d_hid, d_hist, w, compact, compact_workspace, nullptr);
            ck(DPCT_CHECK_ERROR(
                   dpct::get_current_device().queues_wait_and_throw()),
               "compact PLE sync");
            std::vector<float> compact_norm(hcd), compact_result(hcd);
            ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                    .memcpy(compact_norm.data(),
                                            compact.normalized,
                                            hcd * sizeof(float))
                                    .wait()),
               "compact PLE normalized");
            ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                    .memcpy(compact_result.data(), d_hid,
                                            hcd * sizeof(float))
                                    .wait()),
               "compact PLE result");
            const bool equal = std::memcmp(compact_norm.data(), dev_norm.data(), hcd * sizeof(float)) == 0 &&
                               std::memcmp(compact_result.data(), dev_res.data(), hcd * sizeof(float)) == 0;
            std::printf("  PLE separate exports and in-place hidden result: %s\n", equal ? "byte-identical" : "FAIL");
            if (!equal) ++bad;
            ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                   d_hid, cap.hidden.data(), hcd * sizeof(float)).wait()),
               "restore PLE hidden input");
            sycl::free(compact_workspace, dpct::get_in_order_queue());
        }

        for (size_t c = 0; c < hcd; ++c)
            for (size_t r = 0; r + 1 < (size_t) k::NG_HIST; ++r)
                hist_state[r + (size_t) k::NG_HIST * c] = hist_state[(r + 1) + (size_t) k::NG_HIST * c];
        for (size_t c = 0; c < hcd; ++c)
            hist_state[((size_t) k::NG_HIST - 1) + (size_t) k::NG_HIST * c] = dev_norm[c];
        sycl::free(ple_ws, dpct::get_in_order_queue());
    }

    {
        const double rel_norm_gated = rel_l1(cap.gated.data(), cap.normalized.data(), hcd);
        std::printf("  %-52s %s (%.2f%% apart)\n", "normalized vs gated as the conv input is observable",
                    rel_norm_gated > 0.05 ? "yes" : "*** NO ***", rel_norm_gated * 100);
        if (!(rel_norm_gated > 0.05)) ++bad;
    }

    {
        const size_t hcd2 = hcd;
        std::vector<float> rev(hcd2, 0.0f);
        for (size_t c = 0; c < hcd2; ++c) {
            float acc = 0;
            for (int kk = 0; kk < k::PLE_CONV_KERNEL; ++kk) {
                const int row = (k::PLE_CONV_KERNEL - 1 - kk) * k::NGRAM_SIZE;
                const float v = (row == k::NG_HIST) ? cap.normalized[c]
                                                    : cap.hist[(size_t) row + (size_t) k::NG_HIST * c];
                acc += cap.w_conv[(size_t) kk + (size_t) k::PLE_CONV_KERNEL * c] * v;
            }
            rev[c] = acc / (1.0f + std::exp(-acc));
        }
        const double rel = rel_l1(cap.conv_out.data(), rev.data(), hcd2);
        std::printf("  %-52s %s (%.2f%% apart)\n", "reversed conv tap order is observable",
                    gt(rel, 0.05) ? "yes" : "*** NO ***", rel * 100);
        if (!gt(rel, 0.05)) ++bad;
    }

    std::vector<float> hist_last;
    {
        const size_t H = hcd, N = nd;
        std::vector<float> k_ref(H), q_ref(H), v_ref(N), gt_ref(k::NG_HC), gd_ref(H), nm_ref(H), cv_ref(H),
            rs_ref(H);
        auto gnorm = [&](const float* x, const float* w, float* y, int n) {
            for (int c = 0; c < k::NG_HC; ++c) {
                double sum = 0.0;
                for (int d = 0; d < k::NG_N_EMBD; ++d) {
                    const float xv = x[c * k::NG_N_EMBD + d];
                    sum += (double) (xv * xv);
                }
                const float mean = (float) (sum / k::NG_N_EMBD);
                const float scale = 1.0f / std::sqrt(mean + cap.eps);
                for (int d = 0; d < k::NG_N_EMBD; ++d)
                    y[c * k::NG_N_EMBD + d] = x[c * k::NG_N_EMBD + d] * scale * w[c * k::NG_N_EMBD + d];
            }
            (void) n;
        };
        std::vector<float> hist_ref = cap.hist;
        for (int t = 0; t < cap.nt; ++t) {
            const float* emb = cap.emb.data() + (size_t) t * N;
            const float* hid = cap.hidden.data() + (size_t) t * H;
            for (size_t o = 0; o < H; ++o) {
                double a = 0;
                for (size_t i = 0; i < N; ++i) a += (double) cap.w_key[o * N + i] * (double) emb[i];
                k_ref[o] = (float) a;
            }
            gnorm(k_ref.data(), cap.w_nk.data(), k_ref.data(), k::NG_N_EMBD);
            gnorm(hid, cap.w_nq.data(), q_ref.data(), k::NG_N_EMBD);
            for (size_t o = 0; o < N; ++o) {
                double a = 0;
                for (size_t i = 0; i < N; ++i) a += (double) cap.w_value[o * N + i] * (double) emb[i];
                v_ref[o] = (float) a;
            }
            for (int c = 0; c < k::NG_HC; ++c) {
                double a = 0;
                for (int d = 0; d < k::NG_N_EMBD; ++d)
                    a += (double) k_ref[c * k::NG_N_EMBD + d] * (double) q_ref[c * k::NG_N_EMBD + d];
                const float s = (float) (a / (double) 1.0) / std::sqrt((float) k::NG_N_EMBD);
                const float mag = std::sqrt(std::fmax(std::fabs(s), 1e-6f));
                const float sgn = (s > 0) ? 1.0f : ((s < 0) ? -1.0f : 0.0f);
                gt_ref[c] = 1.0f / (1.0f + std::exp(-(sgn * mag)));
            }
            for (size_t i = 0; i < H; ++i)
                gd_ref[i] = v_ref[i % N] * gt_ref[i / N];
            gnorm(gd_ref.data(), cap.w_nc.data(), nm_ref.data(), k::NG_N_EMBD);
            for (size_t c = 0; c < H; ++c) {
                float acc = 0;
                for (int kk = 0; kk < k::PLE_CONV_KERNEL; ++kk) {
                    const int row = k::NG_HIST - (k::PLE_CONV_KERNEL - 1 - kk) * k::NGRAM_SIZE;
                    const float vv = (row == k::NG_HIST) ? nm_ref[c]
                                                        : hist_ref[(size_t) row + (size_t) k::NG_HIST * c];
                    acc += cap.w_conv[(size_t) kk + (size_t) k::PLE_CONV_KERNEL * c] * vv;
                }
                cv_ref[c] = acc / (1.0f + std::exp(-acc));
            }
            for (size_t i = 0; i < H; ++i) rs_ref[i] = hid[i] + gd_ref[i] + cv_ref[i];

            const size_t ok_ = (size_t) t * H, ov = (size_t) t * N, og = (size_t) t * (size_t) k::NG_HC;
            struct HCmp { const char* name; const std::vector<float>* got; const std::vector<float>* all;
                          size_t off; size_t n; };
            const HCmp cmps[] = {
                {"key", &k_ref, &cap.key, ok_, H},          {"value", &v_ref, &cap.value, ov, N},
                {"gate", &gt_ref, &cap.gate, og, (size_t) k::NG_HC},
                {"gated", &gd_ref, &cap.gated, ok_, H},     {"normalized", &nm_ref, &cap.normalized, ok_, H},
                {"conv_out", &cv_ref, &cap.conv_out, ok_, H},
                {"result", &rs_ref, &cap.result, ok_, H},
            };
            for (const HCmp& s : cmps) {
                std::vector<float> want(s.all->begin() + (long long) s.off,
                                        s.all->begin() + (long long) (s.off + s.n));
                long long nf = 0;
                const double rel = rel_l1(want.data(), s.got->data(), s.n, nullptr, &nf);
                const bool ok = le(rel, 1e-4) && nf == 0;
                std::printf("  host f32 reference, token %d %-12s rel %.3e (non-finite %lld)%s\n", t, s.name,
                            rel, nf, ok ? "" : "   *** FAIL ***");
                if (!ok) ++bad;
            }

            if (t == cap.nt - 1) hist_last = hist_ref;
            for (size_t c = 0; c < hcd; ++c)
                for (size_t r = 0; r + 1 < (size_t) k::NG_HIST; ++r)
                    hist_ref[r + (size_t) k::NG_HIST * c] = hist_ref[(r + 1) + (size_t) k::NG_HIST * c];
            for (size_t c = 0; c < hcd; ++c)
                hist_ref[((size_t) k::NG_HIST - 1) + (size_t) k::NG_HIST * c] = nm_ref[c];
        }
    }

    {
        const float* oc = cap.conv_out.data() + (size_t) (cap.nt - 1) * hcd;
        double num = 0, terms = 0, res = 0;
        for (size_t c = 0; c < hcd; ++c) {
            double t_sum = 0;
            for (int kk = 0; kk < k::PLE_CONV_KERNEL; ++kk) {
                const int row = k::NG_HIST - (k::PLE_CONV_KERNEL - 1 - kk) * k::NGRAM_SIZE;
                const float v = (row == k::NG_HIST)
                                    ? cap.normalized[(size_t) (cap.nt - 1) * hcd + c]
                                    : hist_last[(size_t) row + (size_t) k::NG_HIST * c];
                t_sum += std::fabs((double) cap.w_conv[(size_t) kk + (size_t) k::PLE_CONV_KERNEL * c] *
                                   (double) v);
            }
            terms += t_sum;
            res += std::fabs((double) oc[c]);
            num += std::fabs((double) oc[c] - (double) dev_conv[c]);
        }
        std::printf("\n  conv_out (token %d) against the TERM magnitude, not the result: rel %.3e"
                    "   (|result|/|terms| = %.4f)\n",
                    cap.nt - 1, num / terms, res / terms);
    }

    std::printf("\nple_parity: %d failures (worst stage rel %.3e)\n", bad, worst_all);
    if (bad) return 1;
    if (selftest) std::printf("ple_parity OK\n");
    return 0;
}
