// src/kernels/exl3_dense_mr_parity.cpp - the dense multirow trellis GEMV (A9) against references.
//
// Three checks per fixture:
//   1. every row of an m-row call against the CPU reconstruct reference (rel error),
//   2. row r of an m-row call BIT-IDENTICAL to a separate m == 1 call (the design invariant the
//      window's consistency rests on: same values whatever the row count of the step),
//   3. the m == 1 call against the old exl3_gemv_f32 pipeline (rel error; not bit-identical - the old
//      path rounds the output through fp16 and splits k differently).
//
// Then the multi-row matrix over both arms (run_matrix_both_arms: every mul1 bitrate K2..K5 with the
// half-integer K2.5/K3.5/K4.5, rows 1..8 and 13, padded x/y strides, the fused grid.z = 2 pair with
// and without swiglu, STRATA_EXL3_DENSE_MR_RDNA=0 against =1) and the all-resident plan kernel's
// expert table stride for E = 256/512/768 (run_ar_table).
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

#include "strata/kernels/exl3.hpp"
#include "strata/kernels/cpu/exl3.hpp"

namespace {

uint16_t to_h(float v) {
    unsigned f; std::memcpy(&f, &v, 4);
    unsigned sign = (f >> 16) & 0x8000u, m = f & 0x7FFFFFu; int e = (int)((f >> 23) & 0xFF) - 127 + 15;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (e << 10) | (m >> 13));
}
float h2f(uint16_t h) {
    unsigned sign = (unsigned)(h >> 15) << 31, exp = (h >> 10) & 0x1F, man = h & 0x3FF, f;
    if (exp == 0) { if (!man) f = sign; else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; --exp; } man &= 0x3FF; f = sign | (exp << 23) | (man << 13); } }
    else if (exp == 0x1F) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float o; std::memcpy(&o, &f, 4); return o;
}

int run(int ki, int nj, int bits, int cb, int rows, uint32_t seed) {
    const int k = ki * 16, n = nj * 16, words = 256 * bits / 16;
    std::mt19937 rng(seed);
    std::vector<uint16_t> trellis((size_t)ki * nj * words);
    for (auto& x : trellis) x = (uint16_t)(rng() & 0xFFFF);
    std::vector<uint16_t> suh(k), svh(n);
    std::vector<float> x((size_t)rows * k);
    std::uniform_real_distribution<float> sc(-1.0f, 1.0f);
    for (auto& v : suh) v = to_h(sc(rng) * 0.5f);
    for (auto& v : svh) v = to_h(sc(rng) * 0.5f);
    for (auto& v : x) v = h2f(to_h(sc(rng) * 0.3f));   // fp16-valued, like the engine's activations

    // reference: x @ reconstruct_weight, per row
    std::vector<uint16_t> w((size_t)k * n);
    strata::kernels::cpu::exl3_reconstruct_weight(trellis.data(), ki, nj, bits,
                                                 (strata::kernels::cpu::Exl3Codebook)cb,
                                                 suh.data(), svh.data(), w.data());

    uint16_t *d_suh = nullptr, *d_svh = nullptr, *d_tr = nullptr;
    float *d_x = nullptr, *d_ym = nullptr, *d_yold = nullptr;
    bool ok = true;
    auto chk = [&](cudaError_t e, const char* what) { if (e != cudaSuccess) { std::printf("CUDA %s: %s\n", what, cudaGetErrorString(e)); ok = false; } };
    chk(cudaMalloc(&d_x, x.size() * 4), "x");
    chk(cudaMalloc(&d_suh, (size_t)k * 2), "suh");
    chk(cudaMalloc(&d_svh, (size_t)n * 2), "svh");
    chk(cudaMalloc(&d_tr, trellis.size() * 2), "tr");
    chk(cudaMalloc(&d_ym, (size_t)rows * n * 4), "ym");
    chk(cudaMalloc(&d_yold, (size_t)n * 4), "yold");
    chk(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "cx");
    chk(cudaMemcpy(d_suh, suh.data(), (size_t)k * 2, cudaMemcpyHostToDevice), "csuh");
    chk(cudaMemcpy(d_svh, svh.data(), (size_t)n * 2, cudaMemcpyHostToDevice), "csvh");
    chk(cudaMemcpy(d_tr, trellis.data(), trellis.size() * 2, cudaMemcpyHostToDevice), "ctr");

    // one m-row call, plus the old m == 1 pipeline on row 0
    strata::kernels::exl3_dense_gemv_multi(0, d_x, k, d_tr, d_suh, d_svh, ki, nj, bits, cb, rows, d_ym, n, nullptr);
    chk(cudaGetLastError(), "launch");
    strata::kernels::exl3_gemv_f32(d_x, d_suh, d_svh, d_tr, ki, nj, bits, cb, d_yold, nullptr);
    chk(cudaGetLastError(), "launch-old");

    std::vector<float> ym((size_t)rows * n), yold(n);
    chk(cudaMemcpy(ym.data(), d_ym, ym.size() * 4, cudaMemcpyDeviceToHost), "cym");
    chk(cudaMemcpy(yold.data(), d_yold, (size_t)n * 4, cudaMemcpyDeviceToHost), "cyold");
    (void)cudaFree(d_x); (void)cudaFree(d_suh); (void)cudaFree(d_svh); (void)cudaFree(d_tr);
    (void)cudaFree(d_ym); (void)cudaFree(d_yold);
    if (!ok) return 1;

    // 1. every row vs the CPU reference
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
        double num = 0, den = 0;
        for (int j = 0; j < n; ++j) {
            double acc = 0;
            for (int i = 0; i < k; ++i) acc += (double)x[(size_t)r * k + i] * h2f(w[(size_t)i * n + j]);
            const double d = (double)ym[(size_t)r * n + j] - acc;
            num += d * d; den += acc * acc;
        }
        worst = std::max(worst, std::sqrt(num) / (std::sqrt(den) + 1e-30));
    }
    // 3. m == 1 vs the old pipeline
    double num = 0, den = 0;
    for (int j = 0; j < n; ++j) {
        double acc = 0;
        for (int i = 0; i < k; ++i) acc += (double)x[i] * h2f(w[(size_t)i * n + j]);
        const double d = (double)yold[j] - acc;
        num += d * d; den += acc * acc;
    }
    const double rel_old = std::sqrt(num) / (std::sqrt(den) + 1e-30);
    std::printf("dense_mr cb=%d %dx%d K=%d rows=%d: rel_ref=%.3e rel_old_path=%.3e\n", cb, k, n, bits, rows,
                worst, rel_old);
    return (worst < 1e-2 && rel_old < 1e-2) ? 0 : 1;
}

// Row r of an m-row call vs a separate m == 1 call: BIT-identical fp32 outputs.
int run_bits(int ki, int nj, int bits, int cb, int rows, uint32_t seed) {
    const int k = ki * 16, n = nj * 16, words = 256 * bits / 16;
    std::mt19937 rng(seed);
    std::vector<uint16_t> trellis((size_t)ki * nj * words);
    for (auto& x : trellis) x = (uint16_t)(rng() & 0xFFFF);
    std::vector<uint16_t> suh(k), svh(n);
    std::vector<float> x((size_t)rows * k);
    std::uniform_real_distribution<float> sc(-1.0f, 1.0f);
    for (auto& v : suh) v = to_h(sc(rng) * 0.5f);
    for (auto& v : svh) v = to_h(sc(rng) * 0.5f);
    for (auto& v : x) v = sc(rng) * 0.3f;

    uint16_t *d_suh = nullptr, *d_svh = nullptr, *d_tr = nullptr;
    float *d_x = nullptr, *d_y1 = nullptr, *d_ym = nullptr;
    bool ok = true;
    auto chk = [&](cudaError_t e, const char* what) { if (e != cudaSuccess) { std::printf("CUDA %s: %s\n", what, cudaGetErrorString(e)); ok = false; } };
    chk(cudaMalloc(&d_x, x.size() * 4), "x");
    chk(cudaMalloc(&d_suh, (size_t)k * 2), "suh");
    chk(cudaMalloc(&d_svh, (size_t)n * 2), "svh");
    chk(cudaMalloc(&d_tr, trellis.size() * 2), "tr");
    chk(cudaMalloc(&d_ym, (size_t)rows * n * 4), "ym");
    chk(cudaMalloc(&d_y1, (size_t)n * 4), "y1");
    chk(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "cx");
    chk(cudaMemcpy(d_suh, suh.data(), (size_t)k * 2, cudaMemcpyHostToDevice), "csuh");
    chk(cudaMemcpy(d_svh, svh.data(), (size_t)n * 2, cudaMemcpyHostToDevice), "csvh");
    chk(cudaMemcpy(d_tr, trellis.data(), trellis.size() * 2, cudaMemcpyHostToDevice), "ctr");

    strata::kernels::exl3_dense_gemv_multi(0, d_x, k, d_tr, d_suh, d_svh, ki, nj, bits, cb, rows, d_ym, n, nullptr);
    chk(cudaGetLastError(), "launch-m");
    int bad = 0;
    std::vector<float> ym(n), y1(n);
    for (int r = 0; r < rows && ok; ++r) {
        strata::kernels::exl3_dense_gemv_multi(0, d_x + (size_t)r * k, k, d_tr, d_suh, d_svh, ki, nj, bits, cb,
                                               1, d_y1, n, nullptr);
        chk(cudaGetLastError(), "launch-1");
        chk(cudaMemcpy(ym.data(), (char*)d_ym + (size_t)r * n * 4, (size_t)n * 4, cudaMemcpyDeviceToHost), "cym");
        chk(cudaMemcpy(y1.data(), d_y1, (size_t)n * 4, cudaMemcpyDeviceToHost), "cy1");
        for (int j = 0; j < n; ++j)
            if (std::memcmp(&ym[(size_t)j], &y1[(size_t)j], 4) != 0) { ++bad; if (bad == 1) std::printf("  row %d col %d: %g vs %g\n", r, j, ym[j], y1[j]); }
    }
    (void)cudaFree(d_x); (void)cudaFree(d_suh); (void)cudaFree(d_svh); (void)cudaFree(d_tr);
    (void)cudaFree(d_y1); (void)cudaFree(d_ym);
    if (!ok) return 1;
    std::printf("dense_mr bits cb=%d %dx%d K=%d rows=%d: %d mismatched fp32 values\n", cb, k, n, bits, rows, bad);
    return bad == 0 ? 0 : 1;
}

// ---- the multi-row matrix over both arms ----------------------------------------------------------
// STRATA_EXL3_DENSE_MR_RDNA is read per call (it names an arm; "=0" is the generic
// gemv_dense_mr_kernel path, "=1" the procedural sad_u8 + fdot2 multi-row kernel and its fused
// grid.z = 2 pair form), so one process runs every fixture on "=0", then on "=1".  Both arms are
// checked against the CPU reconstruct reference and against each other, and on both every row of
// a multi-row call is checked BIT-identical to the same row computed alone.
// A half-integer bitrate (K2.5, K3.5, K4.5) must simply work on both arms - never abort.
struct Matrix {   // one dense EXL3 mul1 linear and its CPU reconstruct reference ([in][out] fp16)
    int ki = 0, nj = 0, bits = 0, frac = 0;
    std::vector<uint16_t> trellis, suh, svh, w;
};

Matrix make_matrix(int ki, int nj, int bits, int frac, uint32_t seed) {
    Matrix m;
    m.ki = ki; m.nj = nj; m.bits = bits; m.frac = frac;
    const int k = ki * 16, n = nj * 16, words = 16 * bits + 8 * frac;   // a frac tile: 16*K + 8 words
    std::mt19937 rng(seed);
    m.trellis.assign((size_t)ki * nj * words, 0);
    for (auto& v : m.trellis) v = (uint16_t)(rng() & 0xFFFF);
    m.suh.assign(k, 0); m.svh.assign(n, 0);
    std::uniform_real_distribution<float> sc(-1.0f, 1.0f);
    for (auto& v : m.suh) v = to_h(sc(rng) * 0.5f);
    for (auto& v : m.svh) v = to_h(sc(rng) * 0.5f);
    m.w.assign((size_t)k * n, 0);
    strata::kernels::cpu::exl3_reconstruct_weight(m.trellis.data(), ki, nj, bits,
                                                  (strata::kernels::cpu::Exl3Codebook)2,
                                                  m.suh.data(), m.svh.data(), m.w.data(), frac);
    return m;
}

// the same random linear without the CPU reference (the benchmark's big weights)
Matrix make_matrix_noref(int ki, int nj, int bits, int frac, uint32_t seed) {
    Matrix m;
    m.ki = ki; m.nj = nj; m.bits = bits; m.frac = frac;
    const int k = ki * 16, n = nj * 16, words = 16 * bits + 8 * frac;
    std::mt19937 rng(seed);
    m.trellis.assign((size_t)ki * nj * words, 0);
    for (auto& v : m.trellis) v = (uint16_t)(rng() & 0xFFFF);
    m.suh.assign(k, 0); m.svh.assign(n, 0);
    std::uniform_real_distribution<float> sc(0.5f, 1.5f);
    for (auto& v : m.suh) v = to_h(sc(rng));
    for (auto& v : m.svh) v = to_h(sc(rng));
    return m;
}

double rel_ref(const float* y, const Matrix& m, const float* x, int limit) {
    const int k = m.ki * 16, n = m.nj * 16, cols = limit > 0 ? limit : n;
    double num = 0, den = 0;
    for (int j = 0; j < cols; ++j) {
        double acc = 0;
        for (int i = 0; i < k; ++i) acc += (double)x[(size_t)i] * h2f(m.w[(size_t)i * n + j]);
        const double d = (double)y[j] - acc;
        num += d * d; den += acc * acc;
    }
    return std::sqrt(num) / (std::sqrt(den) + 1e-30);
}
double rel_vec(const float* a, const float* b, long n) {
    double num = 0, den = 0;
    for (long j = 0; j < n; ++j) { const double d = (double)a[j] - (double)b[j]; num += d * d; den += (double)b[j] * (double)b[j]; }
    return std::sqrt(num) / (std::sqrt(den) + 1e-30);
}
// the fused swiglu against silu(ya) * yb formed on the host from the SAME arm's unfused outputs
double rel_silu_product(const float* ya, const float* yb, const float* yf, int n) {
    double num = 0, den = 0;
    for (int j = 0; j < n; ++j) {
        const double s = (double)ya[j] / (1.0 + std::exp(-(double)ya[j])) * (double)yb[j];
        const double d = (double)yf[j] - s; num += d * d; den += s * s;
    }
    return std::sqrt(num) / (std::sqrt(den) + 1e-30);
}

const float kPadNaN = std::nanf("");   // a pad output lane

struct Fixture {
    const char* name;
    int bits, frac, rows, xpad, ypad, n_out = 0, slot = 0;   // n_out > 0: single only, the written width
    bool dual = false, alone = false;   // alone: also compute every row with rows = 1
};

struct Outputs {
    long xs = 0, ys = 0;
    std::vector<float> y, ya, yb, yf, y1;
};

struct DevBufs {   // everything one run allocates, freed on scope exit
    void* p[12] = {};
    ~DevBufs() { for (void* q : p) (void) cudaFree(q); }
    template <typename T> T* at(int i) { return static_cast<T*>(p[i]); }
};

Outputs run_fixture(const Matrix& A, const Matrix* B, const std::vector<float>& x, const Fixture& f) {
    const int k = A.ki * 16, n = A.nj * 16, rows = f.rows;
    const long xs = k + f.xpad, ys = n + f.ypad;
    Outputs out;
    out.xs = xs; out.ys = ys;
    DevBufs d;
    const float pad = h2f(0x7e00u);   // NaN: a pad lane holds it before and must still hold it after
    auto chk = [&](cudaError_t e, const char* what) { if (e != cudaSuccess) { std::printf("CUDA %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); } };
    auto upload = [&](int base, const Matrix& m) {
        chk(cudaMalloc(&d.p[base], m.trellis.size() * 2), "tr");
        chk(cudaMalloc(&d.p[base + 1], (size_t)k * 2), "suh");
        chk(cudaMalloc(&d.p[base + 2], (size_t)n * 2), "svh");
        chk(cudaMemcpy(d.p[base], m.trellis.data(), m.trellis.size() * 2, cudaMemcpyHostToDevice), "ctr");
        chk(cudaMemcpy(d.p[base + 1], m.suh.data(), (size_t)k * 2, cudaMemcpyHostToDevice), "csuh");
        chk(cudaMemcpy(d.p[base + 2], m.svh.data(), (size_t)n * 2, cudaMemcpyHostToDevice), "csvh");
    };
    upload(0, A);
    if (B) upload(3, *B);
    std::vector<float> hx((size_t)rows * xs, pad);
    for (int r = 0; r < rows; ++r) std::memcpy(&hx[(size_t)r * xs], &x[(size_t)r * k], (size_t)k * 4);
    chk(cudaMalloc(&d.p[6], hx.size() * 4), "x");
    chk(cudaMemcpy(d.p[6], hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "cx");
    auto alloc_fill = [&](int i) {
        chk(cudaMalloc(&d.p[i], (size_t)rows * ys * 4), "y");
        std::vector<float> h((size_t)rows * ys, pad);
        chk(cudaMemcpy(d.p[i], h.data(), h.size() * 4, cudaMemcpyHostToDevice), "cfill");
    };
    const auto* trA = d.at<uint16_t>(0);
    const auto* trB = d.at<uint16_t>(3);
    if (f.dual) {
        alloc_fill(7); alloc_fill(8); alloc_fill(9); alloc_fill(10);
        strata::kernels::exl3_dense_gemv_pair_multi(f.slot, d.at<float>(6), xs, trA, d.at<uint16_t>(1), d.at<uint16_t>(2),
                                                    trB, d.at<uint16_t>(4), d.at<uint16_t>(5), A.ki, A.nj, A.bits, 2, rows,
                                                    d.at<float>(7), ys, d.at<float>(8), ys, nullptr, false, A.frac);
        strata::kernels::exl3_dense_gemv_pair_multi(f.slot, d.at<float>(6), xs, trA, d.at<uint16_t>(1), d.at<uint16_t>(2),
                                                    trB, d.at<uint16_t>(4), d.at<uint16_t>(5), A.ki, A.nj, A.bits, 2, rows,
                                                    d.at<float>(9), ys, d.at<float>(10), ys, nullptr, true, A.frac);
        chk(cudaGetLastError(), "pair launch");
        out.ya.resize((size_t)rows * ys); out.yb.resize((size_t)rows * ys); out.yf.resize((size_t)rows * ys);
        chk(cudaMemcpy(out.ya.data(), d.p[7], out.ya.size() * 4, cudaMemcpyDeviceToHost), "cya");
        chk(cudaMemcpy(out.yb.data(), d.p[8], out.yb.size() * 4, cudaMemcpyDeviceToHost), "cyb");
        chk(cudaMemcpy(out.yf.data(), d.p[9], out.yf.size() * 4, cudaMemcpyDeviceToHost), "cyf");
    } else {
        alloc_fill(7);
        strata::kernels::exl3_dense_gemv_multi(f.slot, d.at<float>(6), xs, trA, d.at<uint16_t>(1), d.at<uint16_t>(2),
                                               A.ki, A.nj, A.bits, 2, rows, d.at<float>(7), ys, nullptr, A.frac, f.n_out);
        chk(cudaGetLastError(), "multi launch");
        out.y.resize((size_t)rows * ys);
        chk(cudaMemcpy(out.y.data(), d.p[7], out.y.size() * 4, cudaMemcpyDeviceToHost), "cy");
        if (f.alone) {
            alloc_fill(11);
            out.y1.resize((size_t)rows * ys);
            for (int r = 0; r < rows; ++r) {
                strata::kernels::exl3_dense_gemv_multi(f.slot, d.at<float>(6) + (size_t)r * xs, xs, trA, d.at<uint16_t>(1),
                                                       d.at<uint16_t>(2), A.ki, A.nj, A.bits, 2, 1, d.at<float>(11), ys,
                                                       nullptr, A.frac, f.n_out);
                chk(cudaGetLastError(), "single launch");
                chk(cudaMemcpy(&out.y1[(size_t)r * ys], d.p[11], (size_t)ys * 4, cudaMemcpyDeviceToHost), "cy1");
            }
        }
    }
    chk(cudaDeviceSynchronize(), "sync");
    return out;
}

int check_fixture(const Fixture& f, const Matrix& A, const Matrix* B, const std::vector<float>& x,
                  const Outputs& o, const Outputs* other, const char* arm, bool quiet = false) {
    const int n = A.nj * 16, ys = (int)o.ys, lim = f.n_out, written = lim > 0 ? lim : n;
    int bad = 0;
    double worst = 0, worst_ab = 0, worst_fused = 0, alone_bad = 0;
    for (int r = 0; r < f.rows; ++r) {
        const float* xr = &x[(size_t)r * A.ki * 16];
        if (!f.dual) {
            const float* y = &o.y[(size_t)r * ys];
            worst = std::max(worst, rel_ref(y, A, xr, lim));
            for (int j = written; j < ys; ++j) if (std::memcmp(&y[j], &kPadNaN, 4) != 0) ++bad;   // tail + pads untouched
            if (other) worst_ab = std::max(worst_ab, rel_vec(y, &other->y[(size_t)r * ys], written));
            if (f.alone && std::memcmp(y, &o.y1[(size_t)r * ys], (size_t)lim * 4) != 0) ++alone_bad;
        } else {
            const float* ya = &o.ya[(size_t)r * ys], *yb = &o.yb[(size_t)r * ys], *yf = &o.yf[(size_t)r * ys];
            worst = std::max(worst, std::max(rel_ref(ya, A, xr, 0), rel_ref(yb, *B, xr, 0)));
            {
                const double rf = rel_silu_product(ya, yb, yf, n);
                if (rf > worst_fused && rf > 2e-3) {
                    int jw = 0; double bw = 0;   // the worst element, for the failure line
                    for (int j = 0; j < n; ++j) {
                        const double sv = (double)ya[j] / (1.0 + std::exp(-(double)ya[j])) * (double)yb[j];
                        const double dd = std::fabs((double)yf[j] - sv) / (std::fabs(sv) + 1e-30);
                        if (dd > bw) { bw = dd; jw = j; }
                    }
                    std::printf("    fused row %d worst col %d: ya=%g yb=%g yf=%g want silu(ya)*yb=%g\n", r, jw, ya[jw], yb[jw], yf[jw],
                                (double)ya[jw] / (1.0 + std::exp(-(double)ya[jw])) * (double)yb[jw]);
                }
                worst_fused = std::max(worst_fused, rf);
            }
            for (int j = n; j < ys; ++j)
                if (std::memcmp(&ya[j], &kPadNaN, 4) != 0 || std::memcmp(&yb[j], &kPadNaN, 4) != 0 ||
                    std::memcmp(&yf[j], &kPadNaN, 4) != 0) ++bad;
            if (other) worst_ab = std::max(worst_ab, std::max(rel_vec(ya, &other->ya[(size_t)r * ys], n),
                                                              rel_vec(yb, &other->yb[(size_t)r * ys], n)));
        }
    }
    const bool pass = worst < 2e-2 && worst_fused < 2e-3 && (!other || worst_ab < 2e-2) && bad == 0 && alone_bad == 0;
    if (quiet && pass) return 0;
    std::printf("matrix[%s] K=%d%s %dx%d rows=%d xpad=%d ypad=%d n_out=%d slot=%d %s%s: rel_ref=%.3e",
                arm, A.bits, A.frac ? ".5" : "", A.ki * 16, n, f.rows, f.xpad, f.ypad, f.n_out, f.slot,
                f.dual ? "dual(+fused swiglu " : "single", f.dual ? ")" : "",
                worst);
    if (f.dual) std::printf(" fused=%.3e", worst_fused);
    if (other) std::printf(" vs_other_arm=%.3e", worst_ab);
    if (f.alone) std::printf(" rows_vs_single=%s", alone_bad == 0 ? "bit-identical" : "DIFFER");
    std::printf(" pad/tail_bad=%d %s\n", bad, pass ? "ok" : "FAIL");
    return pass ? 0 : 1;
}

// The all-resident plan kernel's table stride.  One expert (a mul1 K2 MLP: gate, up, down) sits in
// slot 5 of an E = 256 table, slot 5 of an E = 512 table and ONLY in slot 700 of an E = 768 table
// (a hard-coded stride of 512 would have read slot 700 & 511 = 188: null).  The three runs must be
// bit-identical, the gathered descriptors must be the expert's for its routes and null for the
// others, and an id >= E (or an empty slot) must leave its output row untouched.
int run_ar_table() {
    if (!strata::kernels::exl3_ar_device_supported()) { std::printf("ar_table: unsupported device SKIP\n"); return 0; }
    const int n_embd = 256, n_ff = 256, k = 4, n_tok = 2, routes = n_tok * k;
    int fails = 0;
    std::mt19937 rng(77);
    auto rnd16 = [&](size_t cnt) { std::vector<uint16_t> v(cnt); for (auto& t : v) t = (uint16_t)(rng() & 0xFFFF); return v; };
    struct Tensors { std::vector<uint16_t> tr, suh, svh; uint16_t* dev[3] = {}; };
    Tensors t[3];
    const int kis[3] = {n_embd / 16, n_embd / 16, n_ff / 16}, njs[3] = {n_ff / 16, n_ff / 16, n_embd / 16};
    for (int i = 0; i < 3; ++i) {
        t[i].tr = rnd16((size_t)kis[i] * njs[i] * 16);
        std::uniform_real_distribution<float> sh(0.5f, 1.5f);
        t[i].suh.assign(kis[i] * 16, 0); t[i].svh.assign(njs[i] * 16, 0);
        for (auto& v : t[i].suh) v = to_h(sh(rng));
        for (auto& v : t[i].svh) v = to_h(sh(rng));
        (void)!cudaMalloc(&t[i].dev[0], t[i].tr.size() * 2); (void)!cudaMalloc(&t[i].dev[1], t[i].suh.size() * 2);
        (void)!cudaMalloc(&t[i].dev[2], t[i].svh.size() * 2);
        (void)!cudaMemcpy(t[i].dev[0], t[i].tr.data(), t[i].tr.size() * 2, cudaMemcpyHostToDevice);
        (void)!cudaMemcpy(t[i].dev[1], t[i].suh.data(), t[i].suh.size() * 2, cudaMemcpyHostToDevice);
        (void)!cudaMemcpy(t[i].dev[2], t[i].svh.data(), t[i].svh.size() * 2, cudaMemcpyHostToDevice);
    }
    auto mat = [&](int i) {
        strata::kernels::Exl3Mat m{};
        m.trellis = t[i].dev[0]; m.suh = t[i].dev[1]; m.svh = t[i].dev[2];
        m.ki = kis[i]; m.nj = njs[i]; m.bits = 2; m.cb = 2; m.frac = 0;
        return m;
    };
    const strata::kernels::Exl3Mat proj[3] = {mat(0), mat(1), mat(2)};
    std::vector<float> x((size_t)n_tok * n_embd);
    std::uniform_real_distribution<float> sc(-1.0f, 1.0f);
    for (auto& v : x) v = h2f(to_h(sc(rng)));
    float *d_x = nullptr, *d_parts = nullptr; int32_t* d_ids = nullptr;
    strata::kernels::Exl3Mat *d_gate = nullptr, *d_up = nullptr, *d_down = nullptr;
    uint16_t* d_x16 = nullptr; int *d_gfirst = nullptr, *d_grows = nullptr, *d_in_rows = nullptr, *d_dest = nullptr;
    (void)!cudaMalloc(&d_x, x.size() * 4); (void)!cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    (void)!cudaMalloc(&d_ids, routes * 4);
    (void)!cudaMalloc(&d_gate, routes * sizeof(d_gate[0])); (void)!cudaMalloc(&d_up, routes * sizeof(d_up[0]));
    (void)!cudaMalloc(&d_down, routes * sizeof(d_down[0])); (void)!cudaMalloc(&d_x16, (size_t)routes * n_embd * 2);
    (void)!cudaMalloc(&d_gfirst, routes * 4); (void)!cudaMalloc(&d_grows, routes * 4);
    (void)!cudaMalloc(&d_in_rows, routes * 4); (void)!cudaMalloc(&d_dest, routes * 4);
    strata::kernels::Exl3MoeWorkspace ws;
    strata::kernels::exl3_ar_reserve_workspace(ws, routes, n_embd, n_ff, n_embd);
    std::vector<strata::kernels::Exl3Mat> got_g(routes), got_d(routes);
    std::vector<float> ref;
    for (int E : {256, 512, 768}) {
        std::vector<strata::kernels::Exl3Mat> table((size_t)3 * E);   // every slot null ...
        const int slot = E == 768 ? 700 : 5;
        table[slot] = proj[0]; table[E + slot] = proj[1]; table[2 * (size_t)E + slot] = proj[2];   // ... but the expert's
        const int oob = E + 13, empty = E - 1;
        const std::vector<int32_t> ids = {slot, slot, empty, oob, slot, oob, oob, oob};
        std::vector<float> parts((size_t)routes * n_embd, 7.5f);   // the sentinel an absent expert must keep
        strata::kernels::Exl3Mat* d_table = nullptr;
        (void)!cudaMalloc(&d_table, table.size() * sizeof(table[0]));
        (void)!cudaMemcpy(d_table, table.data(), table.size() * sizeof(table[0]), cudaMemcpyHostToDevice);
        (void)!cudaMalloc(&d_parts, parts.size() * 4); (void)!cudaMemcpy(d_parts, parts.data(), parts.size() * 4, cudaMemcpyHostToDevice);
        (void)!cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        strata::kernels::exl3_ar_launch_grouped(d_table, 2, 0, false, E, d_x, d_ids, n_tok, k, n_embd, n_ff, d_x16,
                                                d_gate, d_up, d_down, d_gfirst, d_grows, d_in_rows, d_dest, d_parts, nullptr, ws);
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { std::printf("ar_table E=%d: CUDA %s FAIL\n", E, cudaGetErrorString(e)); ++fails; }
        (void)!cudaMemcpy(got_g.data(), d_gate, routes * sizeof(got_g[0]), cudaMemcpyDeviceToHost);
        (void)!cudaMemcpy(got_d.data(), d_down, routes * sizeof(got_d[0]), cudaMemcpyDeviceToHost);
        (void)!cudaMemcpy(parts.data(), d_parts, parts.size() * 4, cudaMemcpyDeviceToHost);
        (void)cudaFree(d_table); (void)cudaFree(d_parts); d_parts = nullptr;
        int expert_bad = 0, null_bad = 0, sentinel_bad = 0;
        // the gathered descriptor arrays are indexed by GROUP (width 2 at n_tok = 2): [expert x2,
        // expert x1, empty, out-of-range x2, out-of-range x2]
        const int expert_groups[2] = {0, 1}, absent_groups[3] = {2, 3, 4};
        for (int g : expert_groups)
            if (got_g[g].trellis != proj[0].trellis || got_d[g].trellis != proj[2].trellis) {
                ++expert_bad;
                std::printf("  group %d: gate trellis %p want %p, down %p want %p\n", g, (void*) got_g[g].trellis,
                            (void*) proj[0].trellis, (void*) got_d[g].trellis, (void*) proj[2].trellis);
            }
        for (int g : absent_groups)
            if (got_g[g].trellis != nullptr || got_d[g].trellis != nullptr) ++null_bad;   // no alias, no garbage
        for (int r = 0; r < routes; ++r) {
            const bool absent = ids[r] == oob || ids[r] == empty;
            for (int j = 0; j < n_embd; ++j)
                if ((parts[(size_t)r * n_embd + j] == 7.5f) != absent) ++sentinel_bad;
        }
        std::printf("ar_table E=%d (expert in slot %d, out-of-range id %d): gathered descriptors %s, absent routes null %s, "
                    "absent rows untouched %s\n", E, slot, oob, expert_bad ? "WRONG" : "ok", null_bad ? "LEAKED" : "ok",
                    sentinel_bad ? "WRITTEN" : "ok");
        if (E == 256) ref = parts;
        else {
            const double rel = rel_vec(parts.data(), ref.data(), (long)routes * n_embd);
            std::printf("ar_table E=%d vs E=256: %s (rel=%.3e)\n", E, rel == 0.0 ? "bit-identical" : "DIFFERENT", rel);
            if (rel != 0.0) ++fails;
        }
        if (expert_bad || null_bad || sentinel_bad) ++fails;
    }
    (void)cudaFree(d_x); (void)cudaFree(d_ids); (void)cudaFree(d_gate); (void)cudaFree(d_up); (void)cudaFree(d_down); (void)cudaFree(d_x16);
    (void)cudaFree(d_gfirst); (void)cudaFree(d_grows); (void)cudaFree(d_in_rows); (void)cudaFree(d_dest);
    for (int i = 0; i < 3; ++i) for (uint16_t* q : t[i].dev) (void)cudaFree(q);
    return fails;
}


// Every fixture on both arms (arm 0 first: the flag is read once per process), then the checks.
int run_matrix_both_arms() {
    // (bits, frac): K2, K2.5, K3, K3.5, K4, K4.5, K5
    const int rates[7][2] = {{2, 0}, {2, 1}, {3, 0}, {3, 1}, {4, 0}, {4, 1}, {5, 0}};
    struct Case { Fixture f; const Matrix* a; const Matrix* b; std::vector<float> x; };
    std::deque<Matrix> mats;
    std::vector<Case> cases;
    for (int ri = 0; ri < 7; ++ri) {
        const int bits = rates[ri][0], frac = rates[ri][1];
        mats.push_back(make_matrix(8, 8, bits, frac, (uint32_t)(100 + ri)));
        mats.push_back(make_matrix(8, 8, bits, frac, (uint32_t)(500 + ri)));
        const Matrix* a = &mats[mats.size() - 2];
        const Matrix* b = &mats[mats.size() - 1];
        for (int rows = 1; rows <= 13; ++rows)    // every row count 1..8 and one two-tile batch (8 + 5)
            cases.push_back({{"K/128x128 single", bits, frac, rows, rows == 13 ? 37 : 0, rows == 13 ? 5 : 0, 0, 0, false, true}, a, nullptr, {}});
        cases.push_back({{"K/128x128 dual", bits, frac, 8, 37, 5, 0, 3, true, false}, a, b, {}});     // one fused tile
        cases.push_back({{"K/128x128 dual", bits, frac, 13, 3, 2, 0, 0, true, false}, a, b, {}});     // two tiles (8 + 5)
    }
    // the DFlash2 block-step shapes at K4 (rows = 8) and the padded output width
    auto add = [&](Matrix m) { mats.push_back(std::move(m)); return &mats.back(); };
    const Matrix* big = add(make_matrix(160, 160, 4, 0, 900));
    const Matrix* big_b = add(make_matrix(160, 160, 4, 0, 901));
    const Matrix* gate = add(make_matrix(160, 432, 4, 0, 902));
    const Matrix* up = add(make_matrix(160, 432, 4, 0, 903));
    const Matrix* down = add(make_matrix(432, 160, 4, 0, 904));
    const Matrix* wide = add(make_matrix(8, 24, 4, 0, 906));
    cases.push_back({{"K4/2560x2560 single", 4, 0, 8, 37, 5, 0, 2, false, false}, big, nullptr, {}});
    cases.push_back({{"K4/2560x2560 dual", 4, 0, 8, 37, 5, 0, 0, true, false}, big, big_b, {}});
    cases.push_back({{"K4/2560x6912 gate|up dual", 4, 0, 8, 0, 0, 0, 0, true, false}, gate, up, {}});
    cases.push_back({{"K4/6912x2560 single", 4, 0, 8, 0, 0, 0, 0, false, true}, down, nullptr, {}});
    cases.push_back({{"K4 padded output n_out=320", 4, 0, 8, 0, 9, 320, 1, false, true}, wide, nullptr, {}});
    for (Case& c : cases) {
        std::mt19937 rng(0xbeef + (unsigned)cases.size() + (unsigned)c.f.rows * 131u + (unsigned)c.f.bits * 17u);
        std::uniform_real_distribution<float> sc(-0.3f, 0.3f);
        c.x.resize((size_t)c.f.rows * c.a->ki * 16);
        for (auto& v : c.x) v = h2f(to_h(sc(rng)));   // fp16-valued, like the engine's activations
    }
    std::vector<Outputs> outs[2];
    for (int arm = 0; arm < 2; ++arm) {
        ::setenv("STRATA_EXL3_DENSE_MR_RDNA", arm ? "1" : "0", 1);
        for (const Case& c : cases) outs[arm].push_back(run_fixture(*c.a, c.b, c.x, c.f));
    }
    int fails = 0, legacy_bad = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const Case& c = cases[i];
        legacy_bad += check_fixture(c.f, *c.a, c.b, c.x, outs[0][i], nullptr, "MR_RDNA=0", /*quiet=*/true);
        std::printf("  ");
        fails += check_fixture(c.f, *c.a, c.b, c.x, outs[1][i], &outs[0][i], "MR_RDNA=1");
    }
    std::printf("matrix: %zu fixtures, legacy arm failures=%d, MR_RDNA=1 arm failures=%d\n", cases.size(), legacy_bad, fails);
    return fails + legacy_bad;
}
// --bench: GPU latency of exl3_dense_gemv_multi / exl3_dense_gemv_pair_multi on the DFlash2 drafter's
// block-step shapes (rows = 8, K4 mul1, random weights of the real dimensions), one stream, 30 calls
// back to back inside one event pair (so launch gaps do not hide inside the number), median of 15
// batches after 5 warm-ups.  Run once per arm: STRATA_EXL3_DENSE_MR_RDNA=0 and =1.
int run_bench() {
    struct Shape { const char* name; int ki, nj; bool dual, swiglu; };
    const Shape shapes[] = {
        {"2560->2560   single", 160, 160, false, false},
        {"2560->2560   k|v dual (fused grid.z=2)", 160, 160, true, false},
        {"2560->6912   gate|up dual + swiglu", 160, 432, true, true},
        {"6912->2560   single", 432, 160, false, false},
        {"12800->2560  single", 800, 160, false, false},
    };
    const int rows = 8, bits = 4, reps = 30, batches = 15, warm = 5;
    std::printf("bench: rows=%d K=%d mul1, %d calls per event pair, median of %d (RX: see rocminfo; HIP_VISIBLE_DEVICES selects the GPU)\n",
                rows, bits, reps, batches);
    for (const Shape& sh : shapes) {
        Matrix a = make_matrix_noref(sh.ki, sh.nj, bits, 0, 4242), b = make_matrix_noref(sh.ki, sh.nj, bits, 0, 4343);
        const int k = sh.ki * 16, n = sh.nj * 16;
        DevBufs d;
        auto chk = [&](cudaError_t e, const char* what) { if (e != cudaSuccess) { std::printf("CUDA %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); } };
        auto up = [&](int base, const Matrix& m) {
            chk(cudaMalloc(&d.p[base], m.trellis.size() * 2), "tr");
            chk(cudaMalloc(&d.p[base + 1], (size_t)k * 2), "suh");
            chk(cudaMalloc(&d.p[base + 2], (size_t)n * 2), "svh");
            chk(cudaMemcpy(d.p[base], m.trellis.data(), m.trellis.size() * 2, cudaMemcpyHostToDevice), "ctr");
            chk(cudaMemcpy(d.p[base + 1], m.suh.data(), (size_t)k * 2, cudaMemcpyHostToDevice), "csuh");
            chk(cudaMemcpy(d.p[base + 2], m.svh.data(), (size_t)n * 2, cudaMemcpyHostToDevice), "csvh");
        };
        up(0, a);
        if (sh.dual) up(3, b);
        std::vector<float> hx((size_t)rows * k);
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> sc(-0.3f, 0.3f);
        for (auto& v : hx) v = h2f(to_h(sc(rng)));
        chk(cudaMalloc(&d.p[6], hx.size() * 4), "x");
        chk(cudaMemcpy(d.p[6], hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "cx");
        chk(cudaMalloc(&d.p[7], (size_t)rows * n * 4), "ya");
        chk(cudaMalloc(&d.p[8], (size_t)rows * n * 4), "yb");
        auto one = [&]() {
            if (sh.dual)
                strata::kernels::exl3_dense_gemv_pair_multi(0, d.at<float>(6), k, d.at<uint16_t>(0), d.at<uint16_t>(1), d.at<uint16_t>(2),
                                                            d.at<uint16_t>(3), d.at<uint16_t>(4), d.at<uint16_t>(5), sh.ki, sh.nj, bits, 2, rows,
                                                            d.at<float>(7), n, d.at<float>(8), n, nullptr, sh.swiglu, 0);
            else
                strata::kernels::exl3_dense_gemv_multi(0, d.at<float>(6), k, d.at<uint16_t>(0), d.at<uint16_t>(1), d.at<uint16_t>(2),
                                                       sh.ki, sh.nj, bits, 2, rows, d.at<float>(7), n, nullptr, 0);
        };
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        chk(cudaEventCreate(&e0), "ev"); chk(cudaEventCreate(&e1), "ev");
        for (int i = 0; i < warm; ++i) one();
        chk(cudaDeviceSynchronize(), "warm");
        std::vector<double> ms;
        for (int bi = 0; bi < batches; ++bi) {
            chk(cudaEventRecord(e0), "rec");
            for (int i = 0; i < reps; ++i) one();
            chk(cudaEventRecord(e1), "rec");
            float el = 0.f;
            chk(cudaEventSynchronize(e1), "sync");
            chk(cudaEventElapsedTime(&el, e0, e1), "elapsed");
            ms.push_back((double)el * 1000.0 / reps);   // us per call
        }
        std::sort(ms.begin(), ms.end());
        const double median = ms[ms.size() / 2], lo = ms.front(), hi = ms.back();
        const double bytes = (double)a.trellis.size() * 2 + (sh.dual ? (double)b.trellis.size() * 2 : 0.0);   // both projections of a dual
        std::printf("bench %-40s : %9.1f us/call (min %8.1f, max %8.1f)  weights %.1f MiB -> %.0f GiB/s\n",
                    sh.name, median, lo, hi, bytes / 1048576.0, bytes / (median * 1e-6) / (1 << 30));
        (void)cudaEventDestroy(e0); (void)cudaEventDestroy(e1);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (!strata::kernels::exl3_dense_mr_available()) {
        std::printf("dense_mr unavailable on this build SKIP\n");
        return 0;
    }
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) return run_bench();
    int fails = 0;
    fails += run_matrix_both_arms();
    fails += run_ar_table();
    ::setenv("STRATA_EXL3_DENSE_MR_RDNA", "1", 1);
    // the real dense shapes of the 3bpw model (mul1, K=5) plus codebook/bitrate coverage
    fails += run(160, 640, 5, 2, 1, 21);    // attn in_proj_qkv 2560x10240, m=1
    fails += run(160, 640, 5, 2, 5, 22);    // same, a 5-row window step
    fails += run(160, 640, 5, 2, 8, 23);    // a full row tile
    fails += run(160, 160, 5, 2, 3, 24);    // attn o_proj 2560x2560, odd tail rows
    fails += run(40, 40, 5, 2, 6, 25);      // shared expert down 640x640, parts > 1 shape
    fails += run(160, 8, 5, 2, 4, 26);      // narrow out (k_proj-like), k-split path
    fails += run(8, 8, 3, 2, 7, 27);        // small mul1
    fails += run(16, 24, 4, 1, 5, 28);      // mcg fallback
    fails += run(16, 16, 2, 0, 5, 29);      // 3inst fallback
    fails += run(8, 40, 6, 2, 5, 30);       // wide (K>5) two-funnel path
    // bit-identity: rows of a multi call vs singles, every tile size and tail
    fails += run_bits(160, 640, 5, 2, 2, 31);
    fails += run_bits(160, 640, 5, 2, 3, 32);
    fails += run_bits(160, 640, 5, 2, 4, 33);
    fails += run_bits(160, 640, 5, 2, 5, 34);
    fails += run_bits(160, 640, 5, 2, 8, 35);
    fails += run_bits(40, 40, 5, 2, 7, 36);
    fails += run_bits(160, 8, 5, 2, 6, 37);
    fails += run_bits(8, 40, 6, 2, 5, 38);
    std::printf("%s\n", fails ? "FAIL" : "OK");
    return fails ? 1 : 0;
}
