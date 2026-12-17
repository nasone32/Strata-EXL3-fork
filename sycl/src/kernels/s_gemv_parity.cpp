#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/s_gemv.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <random>
#include <string>
#include <vector>

namespace {

void check(dpct::err0 e, const char *what) {
}

const uint16_t kScales[] = {0x3E00, 0x3555, 0x3C01, 0x4248, 0x4123, 0x2AAA, 0x4A2B, 0x3800,
                            0xBE00, 0xB555, 0xC248, 0x2AAB, 0x4A2C, 0x2AAB, 0xB800};

struct Case {
    const char* name;
    strata::kernels::SForm form;
    int raw_bytes;
    int (*to_raw)(const uint8_t* codes, size_t code_off, const uint16_t* scale_bits, size_t scale_off, uint8_t* raw);
    double (*dequant)(const uint8_t* raw, float* out);
};

int q2_0_to_raw(const uint8_t* codes, size_t co, const uint16_t* scale_bits, size_t so, uint8_t* raw) {
    const uint16_t d = scale_bits[so];
    raw[0] = (uint8_t) (d & 0xFF);
    raw[1] = (uint8_t) (d >> 8);
    for (int b = 0; b < 16; ++b) {
        raw[2 + b] = (uint8_t) ((codes[co + 4 * b + 0] & 3) | ((codes[co + 4 * b + 1] & 3) << 2) |
                                ((codes[co + 4 * b + 2] & 3) << 4) | ((codes[co + 4 * b + 3] & 3) << 6));
    }
    return 64;
}
double q2_0_deq(const uint8_t* raw, float* out) {
    strata::dequantize_q2_0(raw, out);
    return 64;
}

int q4_0_to_raw(const uint8_t* codes, size_t co, const uint16_t* scale_bits, size_t so, uint8_t* raw) {
    const uint16_t d = scale_bits[so];
    raw[0] = (uint8_t) (d & 0xFF);
    raw[1] = (uint8_t) (d >> 8);
    for (int j = 0; j < 16; ++j) raw[2 + j] = (uint8_t) ((codes[co + j] & 0x0F) | (codes[co + 16 + j] << 4));
    return 32;
}
double q4_0_deq(const uint8_t* raw, float* out) {
    strata::dequantize_q4_0(raw, out);
    return 32;
}

int iq4_to_raw(const uint8_t* codes, size_t co, const uint16_t* scale_bits, size_t so, uint8_t* raw) {
    return q4_0_to_raw(codes, co, scale_bits, so, raw);
}
double iq4_deq(const uint8_t* raw, float* out) {
    strata::dequantize_iq4_nl(raw, out);
    return 32;
}

int q8_0_to_raw(const uint8_t* codes, size_t co, const uint16_t* scale_bits, size_t so, uint8_t* raw) {
    const uint16_t d = scale_bits[so];
    raw[0] = (uint8_t) (d & 0xFF);
    raw[1] = (uint8_t) (d >> 8);
    for (int j = 0; j < 32; ++j) raw[2 + j] = (uint8_t) (codes[co + j] ^ 0x80);
    return 32;
}
double q8_0_deq(const uint8_t* raw, float* out) {
    strata::dequantize_q8_0(raw, out);
    return 32;
}

void test_q4k(long long n_in, long long n_out, double tol, int* total_bad) {
    using strata::kernels::Codebook;
    using strata::kernels::SForm;
    const SForm form{4, 0, 32, Codebook::Affine, true};

    std::mt19937 rng(777);
    const int n_scales = (int) (sizeof(kScales) / sizeof(kScales[0]));
    const long long n_groups = n_in / 32;
    const long long codes_per_row = n_in / 2;

    std::vector<uint16_t> x((size_t) n_in);
    for (long long i = 0; i < n_in; ++i) x[(size_t) i] = kScales[rng() % n_scales];

    std::vector<uint8_t> codes_el((size_t) n_out * n_in);
    for (size_t i = 0; i < codes_el.size(); ++i) codes_el[i] = (uint8_t) (rng() & 0x0F);
    std::vector<uint8_t> codes((size_t) n_out * codes_per_row, 0);
    for (size_t i = 0; i < codes_el.size(); ++i) {
        const size_t o = i / (size_t) n_in, k = i % (size_t) n_in;
        codes[o * (size_t) codes_per_row + k / 2] |= (uint8_t) (codes_el[i] << ((k % 2) * 4));
    }
    std::vector<float> scales((size_t) n_out * n_groups), offsets((size_t) n_out * n_groups);

    struct Row {
        uint16_t d, dmin;
        uint8_t sc[8], m[8];
    };
    std::vector<Row> rows((size_t) n_out);
    for (long long o = 0; o < n_out; ++o) {
        Row& r = rows[(size_t) o];
        r.d = kScales[rng() % n_scales];
        r.dmin = kScales[rng() % n_scales];
        for (int g = 0; g < 8; ++g) {
            r.sc[g] = (uint8_t) (rng() & 0x3F);
            r.m[g] = (uint8_t) (rng() & 0x3F);
            for (long long sb = 0; sb < n_in / 256; ++sb) {
                scales[(size_t) (o * n_groups + sb * 8 + g)] = strata::fp16_to_fp32(r.d) * (float) r.sc[g];
                offsets[(size_t) (o * n_groups + sb * 8 + g)] = -(strata::fp16_to_fp32(r.dmin) * (float) r.m[g]);
            }
        }
    }

    std::vector<float> ref((size_t) n_out, 0.0f);
    std::vector<double> cond((size_t) n_out, 0.0);
    double worst_plane_ref = 0.0;
    std::vector<uint8_t> blk(144);
    std::vector<float> dec(256);
    for (long long o = 0; o < n_out; ++o) {
        const Row& r = rows[(size_t) o];
        float acc = 0.0f;
        double sum_abs = 0.0;
        double plane_ref_diff = 0.0;
        for (long long sb = 0; sb < n_in / 256; ++sb) {
            blk.assign(144, 0);
            blk[0] = (uint8_t) (r.d & 0xFF);
            blk[1] = (uint8_t) (r.d >> 8);
            blk[2] = (uint8_t) (r.dmin & 0xFF);
            blk[3] = (uint8_t) (r.dmin >> 8);
            for (int j = 0; j < 4; ++j) {
                blk[4 + j] = (uint8_t) ((r.sc[j] & 0x3F) | ((r.sc[j + 4] >> 4) << 6));
                blk[8 + j] = (uint8_t) ((r.m[j] & 0x3F) | ((r.m[j + 4] >> 4) << 6));
                blk[12 + j] = (uint8_t) ((r.sc[j + 4] & 0x0F) | ((r.m[j + 4] & 0x0F) << 4));
            }
            for (int step = 0; step < 4; ++step) {
                for (int l = 0; l < 32; ++l) {
                    const long long e0 = o * n_in + sb * 256 + step * 64 + l;
                    const long long e1 = e0 + 32;
                    blk[16 + step * 32 + l] =
                        (uint8_t) ((codes_el[(size_t) e0] & 0x0F) | (codes_el[(size_t) e1] << 4));
                }
            }
            strata::dequantize_q4_K(blk.data(), dec.data());
            for (int j = 0; j < 256; ++j) {
                const float term = dec[(size_t) j] * strata::fp16_to_fp32(x[(size_t) (sb * 256 + j)]);
                acc += term;
                sum_abs += std::fabs((double) term);

                const long long elem = sb * 256 + j;
                const long long g = elem / 32;
                const int code = (int) codes_el[(size_t) (o * n_in + elem)];
                const float b_dec = (float) code * scales[(size_t) (o * n_groups + g)] +
                                    offsets[(size_t) (o * n_groups + g)];
                if (std::fabs((double) (b_dec - dec[(size_t) j])) > plane_ref_diff) {
                    plane_ref_diff = std::fabs((double) (b_dec - dec[(size_t) j]));
                }
            }
        }
        ref[(size_t) o] = acc;
        cond[(size_t) o] = sum_abs;
        if (!(plane_ref_diff <= worst_plane_ref)) worst_plane_ref = plane_ref_diff;
    }

    uint16_t* d_x = nullptr;
    uint8_t* d_codes = nullptr;
    float *d_scales = nullptr, *d_offsets = nullptr, *d_y = nullptr;
    check(DPCT_CHECK_ERROR(d_x = sycl::malloc_device<uint16_t>(
                               x.size(), dpct::get_in_order_queue())),
          "cudaMalloc x");
    check(DPCT_CHECK_ERROR(d_codes = (uint8_t *)sycl::malloc_device(
                               codes.size(), dpct::get_in_order_queue())),
          "cudaMalloc codes");
    check(DPCT_CHECK_ERROR(d_scales = sycl::malloc_device<float>(
                               scales.size(), dpct::get_in_order_queue())),
          "cudaMalloc scales");
    check(DPCT_CHECK_ERROR(d_offsets = sycl::malloc_device<float>(
                               offsets.size(), dpct::get_in_order_queue())),
          "cudaMalloc offsets");
    check(DPCT_CHECK_ERROR(d_y = sycl::malloc_device<float>(
                               (size_t)n_out, dpct::get_in_order_queue())),
          "cudaMalloc y");
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
              d_x, x.data(), x.size() * sizeof(uint16_t)).wait()),
          "copy x");
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
              d_codes, codes.data(), codes.size()).wait()),
          "copy codes");
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
              d_scales, scales.data(), scales.size() * sizeof(float)).wait()),
          "copy scales");
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
              d_offsets, offsets.data(), offsets.size() * sizeof(float)).wait()),
          "copy offsets");
    strata::kernels::s_gemv(d_x, d_codes, d_scales, d_offsets, d_y, n_in, n_out, form);
    std::vector<float> got((size_t) n_out);
    check(DPCT_CHECK_ERROR(
              (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                  .memcpy(got.data(), d_y, got.size() * sizeof(float))
                  .wait()),
          "copy back");

    long long bad = 0;
    double worst = 0.0, worst_res = 0.0;
    for (long long o = 0; o < n_out; ++o) {
        const double a = ref[(size_t) o], b = got[(size_t) o];
        const double scale = cond[(size_t) o] > 1e-30 ? cond[(size_t) o] : 1e-30;
        const double rel = std::fabs(a - b) / scale;
        const double rel_res = std::fabs(a - b) / (std::fabs(a) > 1e-30 ? std::fabs(a) : 1e-30);
        if (!(rel <= worst)) worst = rel;
        if (!(rel_res <= worst_res)) worst_res = rel_res;
        if (!(rel <= tol)) ++bad;
    }
    double lo = ref[0], hi = ref[0];
    for (float v : ref) {
        lo = std::fmin(lo, v);
        hi = std::fmax(hi, v);
    }
    std::printf("  %-10s %lld rows, %lld over tol, worst rel-to-terms %.3e (rel-to-result %.3e)\n",
                "S4/Q4_K", n_out, bad, worst, worst_res);
    std::printf("             ref spread [%.4g, %.4g], condition (sum|term|) up to %.4g\n", lo, hi,
                *std::max_element(cond.begin(), cond.end()));
    std::printf("             CPU planes vs CPU raw block: max |diff| = %.3e -> %s\n", worst_plane_ref,
                worst_plane_ref == 0.0
                    ? "the test is SELF-CONSISTENT"
                    : "*** THE TEST DISAGREES WITH ITSELF - fix the reference before believing any GPU result ***");
    if (hi - lo <= 0.0) {
        std::fprintf(stderr, "VACUOUS: S4/Q4_K reference is constant\n");
        std::exit(1);
    }
    *total_bad += (int) bad;
    sycl::free(d_x, dpct::get_in_order_queue());
    sycl::free(d_codes, dpct::get_in_order_queue());
    sycl::free(d_scales, dpct::get_in_order_queue());
    sycl::free(d_offsets, dpct::get_in_order_queue());
    sycl::free(d_y, dpct::get_in_order_queue());
}

}


void bench_s2_gemv(long long n_in, long long n_out, int iters, int* split_bad) {
    using strata::kernels::Codebook;
    using strata::kernels::SForm;
    const SForm form{2, -1, 64, Codebook::Affine, false};
    const long long n_groups = n_in / 64;
    const long long codes_per_row = n_in / 4;

    std::vector<uint8_t> codes((size_t) n_out * codes_per_row, 0xA5);
    std::vector<float> scales((size_t) n_out * n_groups, 0.001f);
    std::vector<uint16_t> x((size_t) n_in, 0x3C00);

    uint16_t* d_x = nullptr;
    uint8_t* d_codes = nullptr;
    float *d_scales = nullptr, *d_y = nullptr;
    check(DPCT_CHECK_ERROR(d_x = sycl::malloc_device<uint16_t>(
                               x.size(), dpct::get_in_order_queue())),
          "bench x");
    check(DPCT_CHECK_ERROR(d_codes = (uint8_t *)sycl::malloc_device(
                               codes.size(), dpct::get_in_order_queue())),
          "bench codes");
    check(DPCT_CHECK_ERROR(d_scales = sycl::malloc_device<float>(
                               scales.size(), dpct::get_in_order_queue())),
          "bench scales");
    check(DPCT_CHECK_ERROR(d_y = sycl::malloc_device<float>(
                               (size_t)n_out, dpct::get_in_order_queue())),
          "bench y");
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
              d_x, x.data(), x.size() * sizeof(uint16_t)).wait()),
          "bench copy x");
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
              d_codes, codes.data(), codes.size()).wait()),
          "bench copy codes");
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
              d_scales, scales.data(), scales.size() * sizeof(float)).wait()),
          "bench copy scales");

    for (int i = 0; i < 3; ++i) strata::kernels::s_gemv(d_x, d_codes, d_scales, nullptr, d_y, n_in, n_out, form);

    std::vector<double> ms;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        strata::kernels::s_gemv(d_x, d_codes, d_scales, nullptr, d_y, n_in, n_out, form);
        const auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    double mean = 0;
    for (double v : ms) mean += v;
    mean /= (double) ms.size();

    const double weights = (double) n_in * (double) n_out;
    const double bytes = (double) n_out * (double) codes_per_row + (double) n_out * n_groups * 4.0;
    std::printf("s2_gemv bench  [%lld x %lld]  %d iters\n", n_in, n_out, iters);
    std::printf("  ms per gemv: min %.4f  median %.4f  mean %.4f\n", ms.front(), ms[ms.size() / 2], mean);
    std::printf("  min -> %.1f G weights/s, %.1f GiB/s of S2 streamed\n", weights / ms.front() / 1e6,
                bytes / (1024.0 * 1024 * 1024) / (ms.front() / 1000.0));

    const double roles_per_token = 48.0 * 10.0 * 3.0;
    const double tok_ms = roles_per_token * ms.front();
    std::printf("  per token: %.0f roles x %.4f ms = %.1f ms  ->  %.1f tok/s (expert matvec only)\n",
                roles_per_token, ms.front(), tok_ms, tok_ms > 0 ? 1000.0 / tok_ms : 0.0);
    std::printf("  NOTE: expert matvec ONLY. No attention, no KV, no norm, no router, no sampling, and it\n"
                "        assumes every expert is already resident in VRAM at zero cost.\n");

    strata::kernels::s_gemv(d_x, d_codes, d_scales, nullptr, d_y, n_in, n_out, form);
    std::vector<float> ref_naive((size_t) n_out);
    check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                               .memcpy(ref_naive.data(), d_y,
                                       ref_naive.size() * sizeof(float))
                               .wait()),
          "copy naive reference");

    for (int tpr : {32, 64, 128, 256}) {
        if (tpr > n_in) continue;
        for (int i = 0; i < 3; ++i) {
            strata::kernels::s_gemv_split(d_x, d_codes, d_scales, nullptr, d_y, n_in, n_out, form, tpr);
        }
        std::vector<double> sms;
        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            strata::kernels::s_gemv_split(d_x, d_codes, d_scales, nullptr, d_y, n_in, n_out, form, tpr);
            sms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                              .count());
        }
        std::sort(sms.begin(), sms.end());

        std::vector<float> got((size_t) n_out);
        check(DPCT_CHECK_ERROR(
                  (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                      .memcpy(got.data(), d_y, got.size() * sizeof(float))
                      .wait()),
              "copy split result");
        long long bad = 0;
        double worst = 0.0;
        for (long long o = 0; o < n_out; ++o) {
            const double a = ref_naive[(size_t) o], b = got[(size_t) o];
            const double rel = std::fabs(a - b) / (std::fabs(a) > 1e-30 ? std::fabs(a) : 1e-30);
            if (!(rel <= worst)) worst = rel;
            if (!(rel <= 1e-4)) ++bad;
        }
        if (bad) {
            std::printf("  split tpr=%-4d *** WRONG *** %lld of %lld rows differ, worst rel %.3e\n", tpr,
                        bad, n_out, worst);
            *split_bad += (int) bad;
        }

        if (form.code_bits == 2 && (n_in % 64) == 0) {
            for (int t2 : {32, 64, 128}) {
                for (int i = 0; i < 3; ++i) {
                    strata::kernels::s2_gemv_quads(d_x, d_codes, d_scales, d_y, n_in, n_out, t2);
                }
                std::vector<double> qms;
                for (int i = 0; i < iters; ++i) {
                    const auto q0 = std::chrono::steady_clock::now();
                    strata::kernels::s2_gemv_quads(d_x, d_codes, d_scales, d_y, n_in, n_out, t2);
                    qms.push_back(std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - q0).count());
                }
                std::sort(qms.begin(), qms.end());
                check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                           .memcpy(got.data(), d_y,
                                                   got.size() * sizeof(float))
                                           .wait()),
                      "copy quads result");
                long long qbad = 0;
                double qworst = 0.0;
                for (long long o = 0; o < n_out; ++o) {
                    const double a = ref_naive[(size_t) o], b = got[(size_t) o];
                    const double rel = std::fabs(a - b) / (std::fabs(a) > 1e-30 ? std::fabs(a) : 1e-30);
                    if (rel > qworst) qworst = rel;
                    if (!(rel <= 1e-4)) ++qbad;
                }
                if (qbad) *split_bad += (int) qbad;
                std::printf("  quads tpr=%-4d min %.4f ms  -> %6.1f G weights/s   vs naive %.2fx   %s\n", t2,
                            qms.front(), weights / qms.front() / 1e6, ms.front() / qms.front(),
                            qbad ? "*** WRONG ***" : "checked ok");
            }
        }

        if (form.code_bits == 2 && (n_in % 64) == 0) {
            for (int staged = 0; staged < 2; ++staged) {
                for (int t3 : {32, 64, 128}) {
                    for (int i = 0; i < 3; ++i) {
                        strata::kernels::s2_gemv_fast(d_x, d_codes, d_scales, d_y, n_in, n_out, t3, staged != 0);
                    }
                    std::vector<double> fms;
                    for (int i = 0; i < iters; ++i) {
                        const auto q0 = std::chrono::steady_clock::now();
                        strata::kernels::s2_gemv_fast(d_x, d_codes, d_scales, d_y, n_in, n_out, t3, staged != 0);
                        fms.push_back(std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - q0).count());
                    }
                    std::sort(fms.begin(), fms.end());
                    check(
                        DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                             .memcpy(got.data(), d_y,
                                                     got.size() * sizeof(float))
                                             .wait()),
                        "copy fast result");
                    long long fbad = 0;
                    for (long long o = 0; o < n_out; ++o) {
                        const double a = ref_naive[(size_t) o], b = got[(size_t) o];
                        const double rel = std::fabs(a - b) / (std::fabs(a) > 1e-30 ? std::fabs(a) : 1e-30);
                        if (!(rel <= 1e-4)) ++fbad;
                    }
                    if (fbad) *split_bad += (int) fbad;
                    std::printf("  fast %s tpr=%-4d min %.4f ms  -> %6.1f G weights/s   vs naive %.2fx   %s\n",
                                staged ? "staged" : "global", t3, fms.front(),
                                weights / fms.front() / 1e6, ms.front() / fms.front(),
                                fbad ? "*** WRONG ***" : "checked ok");
                }
            }
        }

        const double sp = ms.front() / sms.front();
        std::printf("  split tpr=%-4d min %.4f ms  -> %6.1f G weights/s   speedup vs naive %.2fx\n", tpr,
                    sms.front(), weights / sms.front() / 1e6, sp);
    }

    sycl::free(d_x, dpct::get_in_order_queue());
    sycl::free(d_codes, dpct::get_in_order_queue());
    sycl::free(d_scales, dpct::get_in_order_queue());
    sycl::free(d_y, dpct::get_in_order_queue());
}

int main(int argc, char** argv) {
    long long n_in = 2560;
    long long n_out = 128;
    double tol = 1e-4;
    bool selftest = false;
    bool bench = false;
    int iters = 200;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--selftest") selftest = true;
        else if (a == "--bench") bench = true;
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--n-in" && i + 1 < argc) n_in = std::atoll(argv[++i]);
        else if (a == "--n-out" && i + 1 < argc) n_out = std::atoll(argv[++i]);
        else {
            std::fprintf(stderr, "usage: s_gemv_parity [--selftest] [--n-in N] [--n-out N]\n");
            return 2;
        }
    }

    using strata::kernels::Codebook;
    using strata::kernels::SForm;
    std::vector<Case> cases;
    cases.push_back({"S2/Q2_0", SForm{2, -1, 64, Codebook::Affine, false}, 18, q2_0_to_raw, q2_0_deq});
    cases.push_back({"S4/Q4_0", SForm{4, -8, 32, Codebook::Affine, false}, 18, q4_0_to_raw, q4_0_deq});
    cases.push_back({"S4/IQ4_NL", SForm{4, 0, 32, Codebook::Iq4Nl, false}, 18, iq4_to_raw, iq4_deq});
    cases.push_back({"S8/Q8_0", SForm{8, -128, 32, Codebook::Affine, false}, 34, q8_0_to_raw, q8_0_deq});

    std::mt19937 rng(4242);
    const int n_scales = (int) (sizeof(kScales) / sizeof(kScales[0]));
    int total_bad = 0;

    for (const Case& tc : cases) {
        const int bits = tc.form.code_bits;
        const int per_byte = 8 / bits;
        const int G = tc.form.group_elems;
        const long long n_groups = n_in / G;
        const long long codes_per_row = n_in / per_byte;

        std::vector<uint16_t> x((size_t) n_in);
        for (long long i = 0; i < n_in; ++i) x[(size_t) i] = kScales[rng() % n_scales];

        std::vector<uint8_t> codes_el((size_t) n_out * n_in);
        for (size_t i = 0; i < codes_el.size(); ++i) codes_el[i] = (uint8_t) (rng() & ((1u << bits) - 1));
        std::vector<uint8_t> codes((size_t) n_out * codes_per_row, 0);
        for (long long o = 0; o < n_out; ++o) {
            for (long long i = 0; i < n_in; ++i) {
                const long long byi = o * codes_per_row + i / per_byte;
                codes[(size_t) byi] |= (uint8_t) (codes_el[(size_t) (o * n_in + i)]
                                                  << ((i % per_byte) * bits));
            }
        }
        std::vector<float> scales((size_t) n_out * n_groups);
        std::vector<uint16_t> scale_bits((size_t) n_out * n_groups);
        for (size_t i = 0; i < scales.size(); ++i) {
            scale_bits[i] = kScales[rng() % n_scales];
            scales[i] = strata::fp16_to_fp32(scale_bits[i]);
        }

        std::vector<float> ref((size_t) n_out, 0.0f);
        std::vector<uint8_t> raw((size_t) tc.raw_bytes);
        std::vector<float> dec((size_t) G);
        for (long long o = 0; o < n_out; ++o) {
            float acc = 0.0f;
            for (long long g = 0; g < n_groups; ++g) {
                const size_t co = (size_t) o * n_in + (size_t) g * G;
                const size_t so = (size_t) o * n_groups + (size_t) g;
                const int n = tc.to_raw(codes_el.data(), co, scale_bits.data(), so, raw.data());
                tc.dequant(raw.data(), dec.data());
                for (long long j = 0; j < (long long) n; ++j) {
                    acc += dec[(size_t) j] * strata::fp16_to_fp32(x[(size_t) (g * G + j)]);
                }
            }
            ref[(size_t) o] = acc;
        }

        uint16_t* d_x = nullptr;
        uint8_t* d_codes = nullptr;
        float *d_scales = nullptr, *d_y = nullptr;
        check(DPCT_CHECK_ERROR(d_x = sycl::malloc_device<uint16_t>(
                                   x.size(), dpct::get_in_order_queue())),
              "cudaMalloc x");
        check(DPCT_CHECK_ERROR(d_codes = (uint8_t *)sycl::malloc_device(
                                   codes.size(), dpct::get_in_order_queue())),
              "cudaMalloc codes");
        check(DPCT_CHECK_ERROR(d_scales = sycl::malloc_device<float>(
                                   scales.size(), dpct::get_in_order_queue())),
              "cudaMalloc scales");
        check(DPCT_CHECK_ERROR(d_y = sycl::malloc_device<float>(
                                   (size_t)n_out, dpct::get_in_order_queue())),
              "cudaMalloc y");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                  d_x, x.data(), x.size() * sizeof(uint16_t)).wait()),
              "copy x");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                  d_codes, codes.data(), codes.size()).wait()),
              "copy codes");
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                  d_scales, scales.data(), scales.size() * sizeof(float)).wait()),
              "copy scales");
        strata::kernels::s_gemv(d_x, d_codes, d_scales, nullptr, d_y, n_in, n_out, tc.form);
        std::vector<float> got((size_t) n_out);
        check(DPCT_CHECK_ERROR(
                  (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                      .memcpy(got.data(), d_y, got.size() * sizeof(float))
                      .wait()),
              "copy back");

        long long bad = 0;
        double worst = 0.0;
        for (long long o = 0; o < n_out; ++o) {
            const double a = ref[(size_t) o], b = got[(size_t) o];
            const double rel = std::fabs(a - b) / (std::fabs(a) > 1e-30 ? std::fabs(a) : 1e-30);
            if (!(rel <= worst)) worst = rel;
            if (!(rel <= tol)) ++bad;
        }
        double lo = ref[0], hi = ref[0];
        for (float v : ref) {
            lo = std::fmin(lo, v);
            hi = std::fmax(hi, v);
        }
        std::printf("  %-10s %lld rows, %lld over tol, worst rel %.3e   ref spread [%.4g, %.4g]\n", tc.name,
                    n_out, bad, worst, lo, hi);
        if (hi - lo <= 0.0) {
            std::fprintf(stderr, "VACUOUS: %s reference is constant\n", tc.name);
            return 1;
        }
        total_bad += (int) bad;

        sycl::free(d_x, dpct::get_in_order_queue());
        sycl::free(d_codes, dpct::get_in_order_queue());
        sycl::free(d_scales, dpct::get_in_order_queue());
        sycl::free(d_y, dpct::get_in_order_queue());
    }

    std::printf("s_gemv: %zu type cases, %d rows over tolerance (tol %.1e)\n", cases.size(), total_bad, tol);
    test_q4k(n_in, n_out, tol, &total_bad);
    std::printf("s_gemv total: %d rows over tolerance\n", total_bad);
    if (bench) {
        int split_bad = 0;
        bench_s2_gemv(2560, 640, iters, &split_bad);
        bench_s2_gemv(640, 2560, iters, &split_bad);
        std::printf("split kernel rows disagreeing with the naive reference: %d\n", split_bad);
        total_bad += split_bad;
    }
    if (total_bad) return 1;
    if (selftest) std::printf("s_gemv_parity OK\n");
    return 0;
}
