#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s_gemv.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <cmath>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void check(dpct::err0 e, const char *what) {
}

using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;
inline uint16_t f32_to_f16(float f) { return f16_from_f32(f); }
inline float f16_to_f32(uint16_t h) { return f32_from_f16(h); }

double rel_l1(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += std::fabs((double) a[i] - (double) b[i]);
        m += std::fabs((double) a[i]);
    }
    return d / (m > 1e-30 ? m : 1e-30);
}

double q8_0_host(const std::vector<uint8_t>& x, long long i) {
    const uint8_t* blk = x.data() + (size_t) (i / 32) * 34;
    uint16_t db;
    std::memcpy(&db, blk, 2);
    const int8_t q = ((const int8_t*) (blk + 2))[i % 32];
    return (double) strata::kernels::f32_from_f16(db) * (double) q;
}

float s2_weight(const std::vector<uint8_t>& codes, const std::vector<float>& scales, long long row,                long long n_in, long long i) {
    const uint8_t byte = codes[(size_t) (row * (n_in / 4) + i / 4)];
    const int code = (byte >> ((i % 4) * 2)) & 3;
    return (float) (code - 1) * scales[(size_t) (row * (n_in / 64) + i / 64)];
}

}

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else { std::fprintf(stderr, "usage: shared_expert_parity [--selftest]\n"); return 2; }
    }

    const long long n_embd = 256, n_ff = 64;
    const int tpr = 32;
    std::mt19937 rng(77);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> fx((size_t) n_embd);
    for (auto& v : fx) v = std::fabs(gauss(rng)) + 0.5f;
    std::vector<uint16_t> hx((size_t) n_embd);
    std::vector<uint8_t> hx0;
    for (long long i = 0; i < n_embd; ++i) hx[(size_t) i] = f32_to_f16(fx[(size_t) i]);

    std::vector<uint8_t> gc((size_t) n_ff * n_embd / 4, 0xFF), uc((size_t) n_ff * n_embd / 4, 0x00),
        dc((size_t) n_embd * n_ff / 4);
    for (auto& v : dc) v = (uint8_t) (rng() & 0xFF);
    std::vector<float> gs((size_t) n_ff * (n_embd / 64)), us((size_t) n_ff * (n_embd / 64)),
        ds((size_t) n_embd * (n_ff / 64));
    auto fill_gu = [&](std::vector<float>& v) { for (auto& s : v) s = 0.02f + 0.001f * (float) (rng() % 50); };
    auto fill_d = [&](std::vector<float>& v) { for (auto& s : v) s = 0.2f + 0.01f * (float) (rng() % 50); };
    fill_gu(gs);
    fill_gu(us);
    fill_d(ds);
    std::vector<float> ginp((size_t) n_embd);
    for (auto& v : ginp) v = gauss(rng) * 0.05f;

    std::vector<uint16_t> hx_bf16((size_t) n_embd), hginp_bf16((size_t) n_embd);
    for (long long i = 0; i < n_embd; ++i) {
        hx_bf16[(size_t) i] = strata::kernels::bf16_from_f32(fx[(size_t) i]);
        hginp_bf16[(size_t) i] = strata::kernels::bf16_from_f32(ginp[(size_t) i]);
    }

    auto reference = [&](bool silu_on_up, bool elementwise_gate) {
        std::vector<float> gp((size_t) n_ff, 0.0f), upp((size_t) n_ff, 0.0f);
        for (long long r = 0; r < n_ff; ++r) {
            double a = 0, b = 0;
            for (long long i = 0; i < n_embd; ++i) {
                const double xv = q8_0_host(hx0, i);
                a += xv * (double) s2_weight(gc, gs, r, n_embd, i);
                b += xv * (double) s2_weight(uc, us, r, n_embd, i);
            }
            gp[(size_t) r] = (float) a;
            upp[(size_t) r] = (float) b;
        }
        std::vector<float> h((size_t) n_ff);
        for (long long r = 0; r < n_ff; ++r) {
            const double gv = silu_on_up ? upp[(size_t) r] : gp[(size_t) r];
            const double other = silu_on_up ? gp[(size_t) r] : upp[(size_t) r];
            h[(size_t) r] = (float) (gv / (1.0 + std::exp(-gv))) * (float) other;
        }
        std::vector<float> h16((size_t) n_ff);
        for (long long b = 0; b < n_ff; b += 32) {
            const long long e = (b + 32 < n_ff) ? b + 32 : n_ff;
            double amax = 0;
            for (long long r = b; r < e; ++r) amax = std::fmax(amax, std::fabs((double) h[(size_t) r]));
            const double dd = amax / 127.0;
            const double id = dd > 0 ? 1.0 / dd : 0.0;
            for (long long r = b; r < e; ++r) {
                double q = std::round((double) h[(size_t) r] * id);
                q = std::fmax(-127.0, std::fmin(127.0, q));
                h16[(size_t) r] = (float) (q * dd);
            }
        }
        std::vector<float> out((size_t) n_embd, 0.0f);
        for (long long o = 0; o < n_embd; ++o) {
            double a = 0;
            for (long long r = 0; r < n_ff; ++r) a += (double) h16[(size_t) r] * (double) s2_weight(dc, ds, o, n_ff, r);
            out[(size_t) o] = (float) a;
        }
        double dot = 0;
        for (long long i = 0; i < n_embd; ++i)
            dot += (double) strata::kernels::f32_from_bf16(hx_bf16[(size_t) i]) * (double) strata::kernels::f32_from_bf16(hginp_bf16[(size_t) i]);
        const double sg = 1.0 / (1.0 + std::exp(-dot));
        for (long long o = 0; o < n_embd; ++o) {
            out[(size_t) o] = elementwise_gate ? (float) ((double) out[(size_t) o] * sg)
                                               : (float) ((double) out[(size_t) o] * sg);
        }
        return out;
    };

    uint16_t* d_x = nullptr;
    uint8_t* d_x_used = nullptr;
    uint16_t *d_xb = nullptr, *d_ginpb = nullptr;
    uint8_t *d_gc = nullptr, *d_uc = nullptr, *d_dc = nullptr;
    float *d_gs = nullptr, *d_us = nullptr, *d_ds = nullptr, *d_ginp = nullptr, *d_out = nullptr;
    check(DPCT_CHECK_ERROR(d_x = sycl::malloc_device<uint16_t>(
                               hx.size(), dpct::get_in_order_queue())),
          "m x");
    check(DPCT_CHECK_ERROR(d_gc = (uint8_t *)sycl::malloc_device(
                               gc.size(), dpct::get_in_order_queue())),
          "m gc");
    check(DPCT_CHECK_ERROR(d_uc = (uint8_t *)sycl::malloc_device(
                               uc.size(), dpct::get_in_order_queue())),
          "m uc");
    check(DPCT_CHECK_ERROR(d_dc = (uint8_t *)sycl::malloc_device(
                               dc.size(), dpct::get_in_order_queue())),
          "m dc");
    check(DPCT_CHECK_ERROR(d_gs = sycl::malloc_device<float>(
                               gs.size(), dpct::get_in_order_queue())),
          "m gs");
    check(DPCT_CHECK_ERROR(d_us = sycl::malloc_device<float>(
                               us.size(), dpct::get_in_order_queue())),
          "m us");
    check(DPCT_CHECK_ERROR(d_ds = sycl::malloc_device<float>(
                               ds.size(), dpct::get_in_order_queue())),
          "m ds");
    check(DPCT_CHECK_ERROR(d_ginp = sycl::malloc_device<float>(
                               ginp.size(), dpct::get_in_order_queue())),
          "m ginp");
    check(DPCT_CHECK_ERROR(d_xb = sycl::malloc_device<uint16_t>(
                               hx_bf16.size(), dpct::get_in_order_queue())),
          "m xb");
    check(DPCT_CHECK_ERROR(d_ginpb = sycl::malloc_device<uint16_t>(
                               hginp_bf16.size(), dpct::get_in_order_queue())),
          "m ginpb");
    check(DPCT_CHECK_ERROR(d_out = sycl::malloc_device<float>(
                               (size_t)n_embd, dpct::get_in_order_queue())),
          "m out");
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
              d_x, hx.data(), hx.size() * sizeof(uint16_t)).wait()),
          "c x");
    check(DPCT_CHECK_ERROR(
              (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_gc, gc.data(), gc.size()).wait()),
          "c gc");
    check(DPCT_CHECK_ERROR(
              (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_uc, uc.data(), uc.size()).wait()),
          "c uc");
    check(DPCT_CHECK_ERROR(
              (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_dc, dc.data(), dc.size()).wait()),
          "c dc");
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
              d_gs, gs.data(), gs.size() * sizeof(float)).wait()),
          "c gs");
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
              d_us, us.data(), us.size() * sizeof(float)).wait()),
          "c us");
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
              d_ds, ds.data(), ds.size() * sizeof(float)).wait()),
          "c ds");
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
              d_ginp, ginp.data(), ginp.size() * sizeof(float)).wait()),
          "c ginp");
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
              d_xb, hx_bf16.data(), hx_bf16.size() * sizeof(uint16_t)).wait()),
          "c xb");
    check(
        DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
            d_ginpb, hginp_bf16.data(), hginp_bf16.size() * sizeof(uint16_t)).wait()),
        "c ginpb");

    const strata::kernels::SForm f{2, -1, 64, strata::kernels::Codebook::Affine, false, 0};
    hx0.assign((size_t) (n_embd / 32) * 34, 0);
    {
        float* d_xf = nullptr;
        uint8_t* d_x0 = nullptr;
        check(DPCT_CHECK_ERROR(
                  d_xf = (float *)sycl::malloc_device(
                      (size_t)n_embd * 4, dpct::get_in_order_queue())),
              "xf");
        check(DPCT_CHECK_ERROR(d_x0 = (uint8_t *)sycl::malloc_device(
                                   hx0.size(), dpct::get_in_order_queue())),
              "x0");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                  d_xf, fx.data(), (size_t)n_embd * 4).wait()),
              "cxf");
        strata::kernels::quantize_q8_0(d_xf, d_x0, n_embd, nullptr);
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                   .memcpy(hx0.data(), d_x0, hx0.size())
                                   .wait()),
              "cx0");
        d_x_used = d_x0;
        sycl::free(d_xf, dpct::get_in_order_queue());
    }
    float* d_scratch = nullptr;
    check(
        DPCT_CHECK_ERROR(d_scratch = (float *)sycl::malloc_device(
                             strata::kernels::shared_expert_scratch_bytes(n_ff),
                             dpct::get_in_order_queue())),
        "m scratch");
    strata::kernels::shared_expert(d_x_used, nullptr, d_xb, f, d_gc, d_gs, nullptr, f, d_uc, d_us, nullptr, f,
                                   d_dc, d_ds, nullptr, d_ginpb, d_scratch, d_out, n_embd, n_ff, tpr, nullptr);
    std::vector<float> got((size_t) n_embd);
    check(DPCT_CHECK_ERROR(
              (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                  .memcpy(got.data(), d_out, got.size() * sizeof(float))
                  .wait()),
          "c out");

    int bad = 0;
    const std::vector<float> want = reference(false, false);
    const std::vector<float> wrong_silu = reference(true, false);

    double d_wrong = 0, mag = 0;
    for (long long o = 0; o < n_embd; ++o) {
        d_wrong += std::fabs((double) want[(size_t) o] - (double) wrong_silu[(size_t) o]);
        mag += std::fabs((double) want[(size_t) o]);
    }
    const double rel_wrong = d_wrong / (mag > 1e-30 ? mag : 1e-30);
    std::printf("  %-40s %s (%.2f%% apart)\n", "silu-on-gate vs silu-on-up is observable",
                rel_wrong > 0.5 ? "yes" : "*** NO - THE TEST CANNOT SEE THE TRAP ***", rel_wrong * 100);
    if (!(rel_wrong > 0.5)) ++bad;

    double worst = 0, sum = 0;
    long long nonfinite = 0;
    for (long long o = 0; o < n_embd; ++o) {
        const double a = want[(size_t) o], b = got[(size_t) o];
        sum += std::fabs(a);
        if (!std::isfinite(a) || !std::isfinite(b)) ++nonfinite;
        const double rel = std::fabs(a - b) / (std::fabs(a) > 1e-30 ? std::fabs(a) : 1e-30);
        if (!(rel <= worst)) worst = rel;
    }
    if (nonfinite) {
        std::printf("    *** %lld of %lld outputs are NOT FINITE - the fixture is out of range and every\n",
                    nonfinite, n_embd);
        std::printf("        comparison below is meaningless ***\n");
        ++bad;
    }
    std::printf("  %-40s worst rel %.3e over %lld outputs (mean |ref| %.4f)\n", "structure vs reference",
                worst, n_embd, sum / (double) n_embd);
    if (!(worst <= 1e-2)) {
        std::printf("    *** over 1e-2 - that is beyond the activation-format floor, so it is structural ***\n");
        ++bad;
    }

    {
        double hmax = 0;
        for (long long r = 0; r < n_ff; ++r) {
            double a = 0, b = 0;
            for (long long i = 0; i < n_embd; ++i) {
                const double xv = q8_0_host(hx0, i);
                a += xv * (double) s2_weight(gc, gs, r, n_embd, i);
                b += xv * (double) s2_weight(uc, us, r, n_embd, i);
            }
            const double h = (a / (1.0 + std::exp(-a))) * b;
            hmax = std::fmax(hmax, std::fabs(h));
        }
        const bool in_range = hmax < 65504.0 && std::isfinite(hmax);
        std::printf("  %-40s %s (max |h| %.1f, fp16 max 65504)\n", "the fixture's SwiGLU stays in fp16 range",
                    in_range ? "yes" : "*** NO ***", hmax);
        if (!in_range) ++bad;
    }

    {
        using namespace strata::kernels;
        std::vector<uint16_t> zeros((size_t) n_embd, 0), basis(zeros);
        basis[0] = bf16_from_f32(1.0f);
        std::vector<float> witness((size_t) n_embd, 0.0f);
        witness[0] = 1.00390625f;
        std::vector<uint16_t> witness_bf16((size_t) n_embd, 0);
        witness_bf16[0] = bf16_from_f32(witness[0]);
        float* d_witness = nullptr;
        check(DPCT_CHECK_ERROR(d_witness = sycl::malloc_device<float>(
                                   witness.size(), dpct::get_in_order_queue())),
              "native shared x");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                  d_witness, witness.data(), witness.size() * sizeof(float)).wait()),
              "native shared upload x");
        auto run = [&](void* stream, const float* x_float = nullptr) {
            shared_expert(d_x_used, nullptr, d_xb, f, d_gc, d_gs, nullptr, f, d_uc, d_us, nullptr, f,
                          d_dc, d_ds, nullptr, d_ginpb, d_scratch, d_out, n_embd, n_ff, tpr, stream, x_float);
        };
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                  d_ginpb, zeros.data(), zeros.size() * sizeof(uint16_t)).wait()),
              "zero shared gate");
        run(nullptr);
        std::vector<float> half_output((size_t) n_embd), legacy((size_t) n_embd), native((size_t) n_embd), replay((size_t) n_embd);
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                   .memcpy(half_output.data(), d_out,
                                           half_output.size() * sizeof(float))
                                   .wait()),
              "half shared output");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                  d_ginpb, basis.data(), basis.size() * sizeof(uint16_t)).wait()),
              "basis shared gate");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                  d_xb, witness_bf16.data(),
                  witness_bf16.size() * sizeof(uint16_t)).wait()),
              "witness shared bf16");
        run(nullptr);
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                   .memcpy(legacy.data(), d_out,
                                           legacy.size() * sizeof(float))
                                   .wait()),
              "legacy witness output");
        shared_expert_set_native_bf16(true);
        bool refused_missing = false;
        try { run(nullptr); } catch (const std::invalid_argument&) { refused_missing = true; }
        if (!refused_missing) ++bad;
        dpct::queue_ptr stream;
        check(DPCT_CHECK_ERROR(
                  stream = dpct::get_current_device().create_queue(true)),
              "native shared stream");
        run(stream, d_witness);
        check(DPCT_CHECK_ERROR(stream->wait()), "native shared sync");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                   .memcpy(native.data(), d_out,
                                           native.size() * sizeof(float))
                                   .wait()),
              "native witness output");
        const float expected_gate = 1.0f / (1.0f + std::exp(-witness[0]));
        double error = 0.0, magnitude = 0.0;
        for (size_t i = 0; i < native.size(); ++i) {
            const float expected = (half_output[i] * 2.0f) * expected_gate;
            error += std::fabs((double) native[i] - expected);
            magnitude += std::fabs((double) expected);
        }
        const double rel = error / (magnitude > 1e-30 ? magnitude : 1e-30);
        const double visible = rel_l1(native, legacy);
        const bool correct = std::isfinite(rel) && rel < 2e-6 && visible > 1e-5 && refused_missing;
        std::printf("  native shared scalar gate: %s (ref rel %.3e, BF16 separation %.3e, missing input %s)\n",
                    correct ? "pass" : "FAIL", rel, visible, refused_missing ? "refused" : "FAIL");
        if (!correct) ++bad;
        dpct::experimental::command_graph_ptr graph;
        dpct::experimental::command_graph_exec_ptr executable;
        check(DPCT_CHECK_ERROR(dpct::experimental::begin_recording(stream)),
              "native shared capture");
        run(stream, d_witness);
        check(
            DPCT_CHECK_ERROR(dpct::experimental::end_recording(stream, &graph)),
            "native shared capture end");
        check(
            DPCT_CHECK_ERROR(
                executable = new sycl::ext::oneapi::experimental::command_graph<
                    sycl::ext::oneapi::experimental::graph_state::executable>(
                    graph->finalize())),
            "native shared graph instantiate");
        shared_expert_set_native_bf16(false);
        check(DPCT_CHECK_ERROR(stream->ext_oneapi_graph(*executable)),
              "native shared graph replay");
        check(DPCT_CHECK_ERROR(stream->wait()), "native shared graph sync");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                   .memcpy(replay.data(), d_out,
                                           replay.size() * sizeof(float))
                                   .wait()),
              "native shared graph read");
        const bool captured = std::memcmp(native.data(), replay.data(), native.size() * sizeof(float)) == 0;
        std::printf("  native shared captured selection: %s\n", captured ? "byte-identical" : "FAIL");
        if (!captured) ++bad;
        check(DPCT_CHECK_ERROR(delete (executable)),
              "native shared graph exec destroy");
        check(DPCT_CHECK_ERROR(delete (graph)), "native shared graph destroy");
        check(
            DPCT_CHECK_ERROR(dpct::get_current_device().destroy_queue(stream)),
            "native shared stream destroy");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                  d_ginpb, hginp_bf16.data(),
                  hginp_bf16.size() * sizeof(uint16_t)).wait()),
              "restore shared gate");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                  d_xb, hx_bf16.data(), hx_bf16.size() * sizeof(uint16_t)).wait()),
              "restore shared bf16");
        run(nullptr);
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                   .memcpy(replay.data(), d_out,
                                           replay.size() * sizeof(float))
                                   .wait()),
              "restored shared output");
        const bool restored = std::memcmp(got.data(), replay.data(), got.size() * sizeof(float)) == 0;
        std::printf("  restored shared default: %s\n", restored ? "byte-identical" : "FAIL");
        if (!restored) ++bad;
        sycl::free(d_witness, dpct::get_in_order_queue());
    }

    {
        const long long n_embd2 = 256, k2 = 10;
        std::mt19937 rng2(31337);
        std::normal_distribution<float> g2(0.0f, 1.0f);
        std::vector<float> parts((size_t) (k2 * n_embd2)), w((size_t) k2), shared((size_t) n_embd2);
        for (auto& v : parts) v = g2(rng2);
        double wsum = 0;
        for (auto& v : w) { v = std::fabs(g2(rng2)) + 0.05f; wsum += v; }
        for (auto& v : w) v = (float) (v / wsum);
        for (auto& v : shared) v = g2(rng2) * 3.0f;

        auto ref = [&](bool weight_routed, bool weight_shared) {
            std::vector<float> y((size_t) n_embd2, 0.0f);
            for (long long j = 0; j < n_embd2; ++j) {
                double a = 0;
                for (long long e = 0; e < k2; ++e)
                    a += (weight_routed ? (double) w[(size_t) e] : 1.0) * (double) parts[(size_t) (e * n_embd2 + j)];
                a += weight_shared ? (double) w[0] * (double) shared[(size_t) j] : (double) shared[(size_t) j];
                y[(size_t) j] = (float) a;
            }
            return y;
        };
        const std::vector<float> want = ref(true, false);

        float *d_p = nullptr, *d_w = nullptr, *d_s = nullptr, *d_y = nullptr;
        check(
            DPCT_CHECK_ERROR(d_p = (float *)sycl::malloc_device(
                                 parts.size() * 4, dpct::get_in_order_queue())),
            "mc p");
        check(DPCT_CHECK_ERROR(d_w = (float *)sycl::malloc_device(
                                   w.size() * 4, dpct::get_in_order_queue())),
              "mc w");
        check(DPCT_CHECK_ERROR(
                  d_s = (float *)sycl::malloc_device(
                      shared.size() * 4, dpct::get_in_order_queue())),
              "mc s");
        check(DPCT_CHECK_ERROR(
                  d_y = (float *)sycl::malloc_device(
                      (size_t)n_embd2 * 4, dpct::get_in_order_queue())),
              "mc y");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                  d_p, parts.data(), parts.size() * 4).wait()),
              "mc cp");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_w, w.data(),
                                                                 w.size() * 4).wait()),
              "mc cw");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                  d_s, shared.data(), shared.size() * 4).wait()),
              "mc cs");
        strata::kernels::moe_combine(d_p, d_w, d_s, d_y, n_embd2, k2, nullptr);
        std::vector<float> got((size_t) n_embd2);
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                   .memcpy(got.data(), d_y, got.size() * 4)
                                   .wait()),
              "mc cy");

        for (const auto& trap : {std::make_pair(false, false), std::make_pair(true, true)}) {
            const std::vector<float> wrong = ref(trap.first, trap.second);
            const double rel = rel_l1(want, wrong);
            const char* what = (!trap.first && !trap.second) ? "routed sum left UNWEIGHTED is observable"
                              : "shared output router-WEIGHTED is observable";
            const bool visible = rel > 0.05;
            std::printf("  %-42s %-4s (%.2f%% apart)\n", what, visible ? "yes" : "*** NO ***", rel * 100);
            if (!visible) ++bad;
        }

        const double rel_k = rel_l1(want, got);
        std::printf("  %-42s rel %.3e\n", "moe_combine vs reference", rel_k);
        if (!(rel_k <= 1e-6)) { std::printf("    *** over 1e-6 ***\n"); ++bad; }

        strata::kernels::moe_combine(d_p, d_w, nullptr, d_y, n_embd2, k2, nullptr);
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                   .memcpy(got.data(), d_y, got.size() * 4)
                                   .wait()),
              "mc cy2");
        const double rel_no_shared = rel_l1(want, got);
        const bool differs = rel_no_shared > 0.05;
        std::printf("  %-42s %s (%.2f%% apart - null shared really omits it)\n",
                    "a null `shared` is observable", differs ? "yes" : "*** NO ***", rel_no_shared * 100);
        if (!differs) ++bad;
        sycl::free(d_p, dpct::get_in_order_queue());
            sycl::free(d_w, dpct::get_in_order_queue());
            sycl::free(d_s, dpct::get_in_order_queue());
            sycl::free(d_y, dpct::get_in_order_queue());
    }

    std::printf("\nshared_expert: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("shared_expert_parity OK\n");
    return 0;
}