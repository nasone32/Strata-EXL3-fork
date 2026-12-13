// src/kernels/native_multi_parity.cpp - the multi-token router and the k = 10 combine, bitwise against their
// single-token contracts (#783 PR-c: route_multi, combine_k10_vec4).
//
//   * native_router_top10_multi (one warp per token, 8 tokens per CTA) against native_router_top10 token by token,
//     for n = 1..19 (a partial last CTA, and more than one CTA), on plain logits, on logits with exact ties and on
//     logits with NaN (the router maps NaN to -FLT_MAX): ids and weights are compared with memcmp;
//   * native_moe_combine / native_moe_combine_multi (k = 10 with a shared row takes the float4 kernel; a misaligned
//     output, k = 9 and a null shared row take the scalar one) against a host replay of the documented contract:
//     the first product rounds to F32, the next ones accumulate with FMA in expert order, the shared row is added
//     once: memcmp.
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
T* up(const std::vector<T>& h) {
    void* p = nullptr;
    check(cudaMalloc(&p, h.size() * sizeof(T) + 64), "malloc");
    check(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return (T*) p;
}
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    check(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return h;
}

}  // namespace

int main(int argc, char**) {
    (void) argc;
    using namespace strata::kernels;
    std::mt19937 rng(783);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    int bad = 0;
    cudaStream_t st = nullptr;
    check(cudaStreamCreate(&st), "stream");

    // ---- the multi-token router
    for (int mode = 0; mode < 3; ++mode) {
        const char* names[] = {"random logits", "exact ties", "NaN logits"};
        int mode_bad = 0, cases = 0;
        for (int n = 1; n <= 19; ++n) {
            std::vector<float> lg((size_t) n * 512);
            for (auto& v : lg) v = gauss(rng) * 2.0f;
            if (mode == 1)
                for (size_t i = 0; i < lg.size(); ++i) lg[i] = (float) (int) (lg[i] * 2.0f) * 0.5f;   // coarse: many exact ties
            if (mode == 2)
                for (int t = 0; t < n; ++t) lg[(size_t) t * 512 + (size_t) (rng() % 512)] = std::nanf("");
            float* d_l = up(lg);
            int32_t *d_i, *d_ir;
            float *d_w, *d_wr;
            check(cudaMalloc(&d_i, (size_t) n * 10 * 4), "i");
            check(cudaMalloc(&d_ir, (size_t) n * 10 * 4), "ir");
            check(cudaMalloc(&d_w, (size_t) n * 10 * 4), "w");
            check(cudaMalloc(&d_wr, (size_t) n * 10 * 4), "wr");
            native_router_top10_multi(d_l, d_i, d_w, n, st);
            for (int t = 0; t < n; ++t) native_router_top10(d_l + (size_t) t * 512, d_ir + t * 10, d_wr + t * 10, st);
            check(cudaDeviceSynchronize(), "sync");
            const auto i1 = down(d_i, (size_t) n * 10), i2 = down(d_ir, (size_t) n * 10);
            const auto w1 = down(d_w, (size_t) n * 10), w2 = down(d_wr, (size_t) n * 10);
            ++cases;
            if (std::memcmp(i1.data(), i2.data(), i1.size() * 4) != 0 || std::memcmp(w1.data(), w2.data(), w1.size() * 4) != 0) {
                std::printf("    *** native_router_top10_multi n=%d (%s) differs from native_router_top10 ***\n", n, names[mode]);
                ++mode_bad;
            }
            cudaFree(d_l); cudaFree(d_i); cudaFree(d_ir); cudaFree(d_w); cudaFree(d_wr);
        }
        std::printf("  %-52s %s (%d cases)\n", (std::string("router multi == single, ") + names[mode]).c_str(),
                    mode_bad ? "*** NO ***" : "bitwise", cases);
        bad += mode_bad;
    }

    // ---- #1357: a model that does not have 512 experts takes the generic router (the native one reads 512 floats a
    // row, so mtp.cpp's per-token call is guarded by n_expert == 512 like its siblings): router_top10 on 256-wide
    // rows picks the host reference's ids in order, with its renormalised softmax weights
    {
        const int n = 3, NE = 256, K = 10;
        std::vector<float> lg((size_t) n * NE);
        for (auto& v : lg) v = gauss(rng) * 2.0f;
        float* d_l = up(lg);
        int32_t* d_i = nullptr;
        float* d_w = nullptr;
        check(cudaMalloc(&d_i, (size_t) n * K * 4), "i");
        check(cudaMalloc(&d_w, (size_t) n * K * 4), "w");
        router_top10(d_l, n, NE, K, d_i, d_w, st);
        check(cudaDeviceSynchronize(), "sync");
        const auto gi = down(d_i, (size_t) n * K);
        const auto gw = down(d_w, (size_t) n * K);
        int rbad = 0;
        for (int t = 0; t < n; ++t) {
            std::vector<int> ord(NE);
            for (int i = 0; i < NE; ++i) ord[i] = i;
            const float* row = lg.data() + (size_t) t * NE;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
            double sum = 0;
            for (int j = 0; j < K; ++j) sum += std::exp((double) row[ord[j]] - row[ord[0]]);
            for (int j = 0; j < K; ++j) {
                const double want = std::exp((double) row[ord[j]] - row[ord[0]]) / sum;
                if (gi[(size_t) t * K + j] != ord[j] || std::fabs(gw[(size_t) t * K + j] - want) > 1e-5) ++rbad;
            }
        }
        std::printf("  %-52s %s\n", "router_top10 on 256 experts (non-512 fallback)", rbad ? "*** NO ***" : "matches the host reference");
        bad += rbad;
        cudaFree(d_l); cudaFree(d_i); cudaFree(d_w);
    }

    // ---- native_router_topk: the compiled shapes (256 / 8, 512 / 10) and the runtime k of --experts (16 in its own
    // template, the rest through route_topk_dyn): the host reference's ids in order with its renormalised softmax
    // weights, for every k of 1..32 on both expert counts
    for (int NE : {256, 512})
        for (int K = 1; K <= 32; ++K) {
            const int n = 5;
            std::vector<float> lg((size_t) n * NE);
            for (auto& v : lg) v = gauss(rng) * 2.0f;
            for (int t = 0; t < n; ++t)
                for (size_t i = (size_t) t * NE; i < (size_t) t * NE + 40; ++i)
                    lg[i] = (float) (int) (lg[i] * 2.0f) * 0.5f;   // coarse logits: exact ties among the top
            float* d_l = up(lg);
            int32_t* d_i = nullptr;
            float* d_w = nullptr;
            check(cudaMalloc(&d_i, (size_t) n * K * 4), "i");
            check(cudaMalloc(&d_w, (size_t) n * K * 4), "w");
            if (!native_router_topk_supported(NE, K)) { std::printf("    *** native_router_topk_supported(%d, %d) = false ***\n", NE, K); ++bad; }
            native_router_topk(d_l, d_i, d_w, NE, K, n, st);
            check(cudaDeviceSynchronize(), "sync");
            const auto gi = down(d_i, (size_t) n * K);
            const auto gw = down(d_w, (size_t) n * K);
            int rbad = 0;
            for (int t = 0; t < n; ++t) {
                std::vector<int> ord(NE);
                for (int i = 0; i < NE; ++i) ord[i] = i;
                const float* row = lg.data() + (size_t) t * NE;
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
                // the router's arithmetic: softmax over the row, the top k of it, renormalised over their sum
                float mx = -INFINITY;
                for (int i = 0; i < NE; ++i) mx = std::fmax(mx, row[i]);
                std::vector<float> p(NE);
                float sum = 0.0f;
                for (int i = 0; i < NE; ++i) { p[i] = std::exp(row[i] - mx); sum += p[i]; }
                const float rcp = 1.0f / sum;
                for (int i = 0; i < NE; ++i) p[i] *= rcp;
                float ssum = 0.0f;
                for (int j = 0; j < K; ++j) ssum += p[ord[j]];
                ssum = std::fmax(ssum, 6.103515625e-5f);
                for (int j = 0; j < K; ++j) {
                    const float want = p[ord[j]] / ssum;
                    if (gi[(size_t) t * K + j] != ord[j] || std::fabs(gw[(size_t) t * K + j] - want) > 2e-6f) ++rbad;
                }
            }
            if (rbad) std::printf("    *** native_router_topk (%d experts, k=%d): %d wrong entries ***\n", NE, K, rbad);
            bad += rbad;
            cudaFree(d_l); cudaFree(d_i); cudaFree(d_w);
        }
    std::printf("  %-52s %s\n", "native_router_topk, 256 and 512 experts, k = 1..32", "checked against the host reference");

    // ---- Token Alpha (Eq. 4, arXiv:2612.13386): native_router_topk(..., k_norm) and router_top10(..., k_norm)
    {
        int ta_bad = 0;
        // Support predicate boundary checks
        if (!native_router_topk_norm_supported(256, 16, 8) || !native_router_topk_norm_supported(512, 16, 10) ||
            !native_router_topk_norm_supported(256, 4, 8) || !native_router_topk_norm_supported(256, 16, 0) ||
            !native_router_topk_norm_supported(512, 32, 32) || native_router_topk_norm_supported(256, 16, 33) ||
            native_router_topk_norm_supported(256, 16, -1) || native_router_topk_norm_supported(128, 16, 8) ||
            native_router_topk_norm_supported(256, 0, 8) || native_router_topk_norm_supported(256, 33, 8)) {
            std::printf("    *** native_router_topk_norm_supported boundary check failed ***\n");
            ++ta_bad;
        }

        // Helper: build n_tok rows with random, coarse tied, all-equal, and dominant-expert distributions
        auto make_logits = [&](int n_tok, int NE) {
            std::vector<float> lg((size_t) n_tok * NE);
            for (int t = 0; t < n_tok; ++t) {
                float* row = lg.data() + (size_t) t * NE;
                if (t == 0) {
                    // all equal: maximal ties -> alpha == k_active / k_train
                    for (int e = 0; e < NE; ++e) row[e] = 0.75f;
                } else if (t == 1) {
                    // dominant expert: alpha -> 1.0
                    for (int e = 0; e < NE; ++e) row[e] = 0.0f;
                    row[NE / 3] = 20.0f;
                } else if (t % 2 == 0) {
                    // coarse logits with many exact ties across top ranks
                    for (int e = 0; e < NE; ++e) row[e] = (float) (int) (gauss(rng) * 3.0f) * 0.5f;
                } else {
                    // continuous normal logits
                    for (int e = 0; e < NE; ++e) row[e] = gauss(rng) * 2.0f;
                }
            }
            return lg;
        };

        // Helper: double-precision CPU reference matching full-router softmax + stable descending argsort (ties by id)
        auto cpu_ref = [](const float* row, int NE, int k_active, int k_train, std::vector<int32_t>& ids_out,
                          std::vector<double>& w_std_out, std::vector<double>& w_alpha_out, double& alpha_out) {
            double mx = row[0];
            for (int e = 1; e < NE; ++e) mx = std::max(mx, (double) row[e]);
            std::vector<double> p((size_t) NE);
            double sum = 0.0;
            for (int e = 0; e < NE; ++e) { p[(size_t) e] = std::exp((double) row[e] - mx); sum += p[(size_t) e]; }
            for (int e = 0; e < NE; ++e) p[(size_t) e] /= sum;
            std::vector<int> ord((size_t) NE);
            for (int e = 0; e < NE; ++e) ord[(size_t) e] = e;
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
            const int k_denom = k_train > 0 ? k_train : k_active;
            double sum_active = 0.0, sum_train = 0.0;
            for (int j = 0; j < k_active; ++j) sum_active += p[(size_t) ord[(size_t) j]];
            for (int j = 0; j < k_denom; ++j) sum_train += p[(size_t) ord[(size_t) j]];
            const double denom_active = std::max(sum_active, 6.103515625e-5);
            const double denom_train = std::max(sum_train, 6.103515625e-5);
            alpha_out = denom_active / denom_train;
            ids_out.resize((size_t) k_active);
            w_std_out.resize((size_t) k_active);
            w_alpha_out.resize((size_t) k_active);
            for (int j = 0; j < k_active; ++j) {
                ids_out[(size_t) j] = ord[(size_t) j];
                w_std_out[(size_t) j] = p[(size_t) ord[(size_t) j]] / denom_active;
                w_alpha_out[(size_t) j] = w_std_out[(size_t) j] * alpha_out;
            }
        };

        // (1) k_active == k_train: exact bitwise match against k_norm = 0 for both native_router_topk and router_top10
        struct EqCase { int NE, K; };
        for (const EqCase& c : {EqCase{256, 8}, EqCase{512, 10}, EqCase{256, 16}, EqCase{512, 16}}) {
            const int n = 11;
            const auto lg = make_logits(n, c.NE);
            float* d_l = up(lg);
            int32_t *d_i0 = nullptr, *d_i1 = nullptr;
            float *d_w0 = nullptr, *d_w1 = nullptr;
            check(cudaMalloc(&d_i0, (size_t) n * c.K * 4), "eq i0");
            check(cudaMalloc(&d_i1, (size_t) n * c.K * 4), "eq i1");
            check(cudaMalloc(&d_w0, (size_t) n * c.K * 4), "eq w0");
            check(cudaMalloc(&d_w1, (size_t) n * c.K * 4), "eq w1");

            // native_router_topk
            native_router_topk(d_l, d_i0, d_w0, c.NE, c.K, n, st, 0);
            native_router_topk(d_l, d_i1, d_w1, c.NE, c.K, n, st, c.K);
            check(cudaDeviceSynchronize(), "eq native sync");
            const auto ni0 = down(d_i0, (size_t) n * c.K), ni1 = down(d_i1, (size_t) n * c.K);
            const auto nw0 = down(d_w0, (size_t) n * c.K), nw1 = down(d_w1, (size_t) n * c.K);
            if (std::memcmp(ni0.data(), ni1.data(), ni0.size() * 4) != 0 ||
                std::memcmp(nw0.data(), nw1.data(), nw0.size() * 4) != 0) {
                std::printf("    *** native_router_topk (%d, k=%d, k_norm=%d) != k_norm=0 ***\n", c.NE, c.K, c.K);
                ++ta_bad;
            }

            // router_top10
            router_top10(d_l, n, c.NE, c.K, d_i0, d_w0, st, 0);
            router_top10(d_l, n, c.NE, c.K, d_i1, d_w1, st, c.K);
            check(cudaDeviceSynchronize(), "eq rt sync");
            const auto ri0 = down(d_i0, (size_t) n * c.K), ri1 = down(d_i1, (size_t) n * c.K);
            const auto rw0 = down(d_w0, (size_t) n * c.K), rw1 = down(d_w1, (size_t) n * c.K);
            if (std::memcmp(ri0.data(), ri1.data(), ri0.size() * 4) != 0 ||
                std::memcmp(rw0.data(), rw1.data(), rw0.size() * 4) != 0) {
                std::printf("    *** router_top10 (%d, k=%d, k_norm=%d) != k_norm=0 ***\n", c.NE, c.K, c.K);
                ++ta_bad;
            }
            cudaFree(d_l); cudaFree(d_i0); cudaFree(d_i1); cudaFree(d_w0); cudaFree(d_w1);
        }

        // (2) k_active != k_train (both k_active > k_train and k_active < k_train, hot templates + dynamic + router_top10)
        struct AlphaCase { int NE, K, KN; bool test_native; };
        const AlphaCase alpha_cases[] = {
            // Hot compile-time templates: <256, 16, 8> and <512, 16, 10>
            {256, 16, 8, true},
            {512, 16, 10, true},
            // Dynamic k_active > k_train
            {256, 12, 8, true},
            {512, 20, 10, true},
            {256, 32, 8, true},
            // Dynamic k_active < k_train
            {256, 4, 8, true},
            {256, 1, 8, true},
            {512, 4, 10, true},
            {512, 1, 10, true},
            // Portable block kernel path in router_top10 (n_expert <= 64 or k/k_norm > 32)
            {64, 16, 8, false},
            {64, 4, 8, false},
            {256, 40, 8, false},
            {256, 8, 40, false},
        };
        for (const AlphaCase& c : alpha_cases) {
            const int n = 13;
            const auto lg = make_logits(n, c.NE);
            float* d_l = up(lg);
            int32_t *d_i_a = nullptr, *d_i_stdk = nullptr, *d_i_stdkn = nullptr;
            float *d_w_a = nullptr, *d_w_stdk = nullptr, *d_w_stdkn = nullptr;
            check(cudaMalloc(&d_i_a, (size_t) n * c.K * 4), "ta ia");
            check(cudaMalloc(&d_w_a, (size_t) n * c.K * 4), "ta wa");
            check(cudaMalloc(&d_i_stdk, (size_t) n * c.K * 4), "ta isk");
            check(cudaMalloc(&d_w_stdk, (size_t) n * c.K * 4), "ta wsk");
            check(cudaMalloc(&d_i_stdkn, (size_t) n * c.KN * 4), "ta iskn");
            check(cudaMalloc(&d_w_stdkn, (size_t) n * c.KN * 4), "ta wskn");

            auto verify_kernel = [&](const char* kname, bool is_native) {
                int cbad = 0;
                if (is_native) {
                    native_router_topk(d_l, d_i_a, d_w_a, c.NE, c.K, n, st, c.KN);
                    native_router_topk(d_l, d_i_stdk, d_w_stdk, c.NE, c.K, n, st, 0);
                    native_router_topk(d_l, d_i_stdkn, d_w_stdkn, c.NE, c.KN, n, st, 0);
                } else {
                    router_top10(d_l, n, c.NE, c.K, d_i_a, d_w_a, st, c.KN);
                    router_top10(d_l, n, c.NE, c.K, d_i_stdk, d_w_stdk, st, 0);
                    router_top10(d_l, n, c.NE, c.KN, d_i_stdkn, d_w_stdkn, st, 0);
                }
                check(cudaDeviceSynchronize(), "ta sync");
                const auto ia = down(d_i_a, (size_t) n * c.K);
                const auto wa = down(d_w_a, (size_t) n * c.K);
                const auto isk = down(d_i_stdk, (size_t) n * c.K);
                const auto wskn = down(d_w_stdkn, (size_t) n * c.KN);

                // (a) Selected IDs 0..K-1 must match standard k=K (k_norm=0) 100% identically
                if (std::memcmp(ia.data(), isk.data(), ia.size() * 4) != 0) {
                    std::printf("    *** %s (%d, k=%d, k_norm=%d): IDs differ from k_norm=0 ***\n", kname, c.NE, c.K, c.KN);
                    ++cbad;
                }
                // (b) Top min(K, KN) weights must match standard k=KN (k_norm=0) routing on identical logits
                const int k_min = std::min(c.K, c.KN);
                for (int t = 0; t < n; ++t) {
                    if (std::memcmp(&wa[(size_t) t * c.K], &wskn[(size_t) t * c.KN], (size_t) k_min * 4) != 0) {
                        std::printf("    *** %s (%d, k=%d, k_norm=%d) tok=%d: top-%d weights differ from k=%d std ***\n",
                                    kname, c.NE, c.K, c.KN, t, k_min, c.KN);
                        ++cbad;
                    }
                }
                // (c) Verify alpha bounds, sum(w) == alpha_ref, and w[j] == w_std[j] * alpha_ref against CPU ref
                for (int t = 0; t < n; ++t) {
                    std::vector<int32_t> r_ids;
                    std::vector<double> r_wstd, r_wa;
                    double r_alpha = 0.0;
                    cpu_ref(lg.data() + (size_t) t * c.NE, c.NE, c.K, c.KN, r_ids, r_wstd, r_wa, r_alpha);
                    double sum_w = 0.0;
                    for (int j = 0; j < c.K; ++j) {
                        sum_w += (double) wa[(size_t) t * c.K + j];
                        if (ia[(size_t) t * c.K + j] != r_ids[(size_t) j]) ++cbad;
                        if (std::fabs((double) wa[(size_t) t * c.K + j] - r_wa[(size_t) j]) > 1e-5) ++cbad;
                    }
                    if (std::fabs(sum_w - r_alpha) > 1e-5) ++cbad;
                    if (c.K >= c.KN) {
                        const double max_alpha = (double) c.K / (double) c.KN;
                        if (r_alpha < 1.0 - 1e-12 || r_alpha > max_alpha + 1e-12 ||
                            sum_w < 1.0 - 1e-5 || sum_w > max_alpha + 1e-5) ++cbad;
                        if (c.K == 16 && (c.KN == 8 || c.KN == 10)) {
                            if (sum_w < 1.0 - 1e-5 || sum_w > 2.0 + 1e-5) ++cbad;
                        }
                    } else {
                        if (r_alpha <= 0.0 || r_alpha > 1.0 + 1e-12 ||
                            sum_w <= 0.0 || sum_w > 1.0 + 1e-5) ++cbad;
                    }
                }
                if (cbad) std::printf("    *** %s (%d, k=%d, k_norm=%d): %d failures ***\n", kname, c.NE, c.K, c.KN, cbad);
                ta_bad += cbad;
            };

            if (c.test_native) verify_kernel("native_router_topk", true);
            verify_kernel("router_top10", false);

            cudaFree(d_l); cudaFree(d_i_a); cudaFree(d_w_a);
            cudaFree(d_i_stdk); cudaFree(d_w_stdk); cudaFree(d_i_stdkn); cudaFree(d_w_stdkn);
        }
        std::printf("  %-52s %s\n", "Token Alpha (Eq. 4) native_router_topk + router_top10",
                    ta_bad ? "*** NO ***" : "verified (eq, k>kn, k<kn, ties, bounds)");
        bad += ta_bad;
    }

    // ---- the combine
    struct Cfg { const char* name; int k; bool shared; int out_off; };
    const Cfg cfgs[] = {{"k=10 + shared (float4 kernel)", 10, true, 0}, {"k=10 + shared, output misaligned", 10, true, 1},
                        {"k=10 without shared", 10, false, 0}, {"k=9 + shared", 9, true, 0},
                        {"k=16 + shared (float4 kernel, --experts 16)", 16, true, 0}, {"k=16 + shared, output misaligned", 16, true, 1},
                        {"k=8 + shared (float4 kernel)", 8, true, 0}, {"k=17 + shared (scalar)", 17, true, 0},
                        {"k=32 + shared (scalar)", 32, true, 0}, {"k=64 + shared (scalar)", 64, true, 0}};
    const int N = 2048;
    for (const Cfg& c : cfgs) {
        int cfg_bad = 0, cases = 0;
        for (int n = 1; n <= 8; ++n) {
            std::vector<float> parts((size_t) n * c.k * N), w((size_t) n * c.k), sh((size_t) n * N);
            for (auto& v : parts) v = gauss(rng);
            for (auto& v : w) v = (float) (rng() % 1000) / 1000.0f;
            for (auto& v : sh) v = gauss(rng);
            float* d_p = up(parts);
            float* d_w = up(w);
            float* d_s = up(sh);
            float* d_o = nullptr;
            check(cudaMalloc(&d_o, (size_t) n * N * 4 + 64), "o");
            float* out = d_o + c.out_off;
            if (c.out_off) {
                // a misaligned output cannot take a multi launch of rows with the 4-float stride contract either way:
                // the rows are still n*N floats from `out`
            }
            native_moe_combine_multi(d_p, d_w, c.shared ? d_s : nullptr, out, N, c.k, n, st);
            check(cudaDeviceSynchronize(), "sync");
            const auto got = down(out, (size_t) n * N);
            std::vector<float> want((size_t) n * N);
            for (int t = 0; t < n; ++t)
                for (int col = 0; col < N; ++col) {
                    float s = parts[((size_t) t * c.k) * N + col] * w[(size_t) t * c.k];
                    for (int e = 1; e < c.k; ++e)
                        s = std::fmaf(parts[((size_t) t * c.k + e) * N + col], w[(size_t) t * c.k + e], s);
                    if (c.shared) s += sh[(size_t) t * N + col];
                    want[(size_t) t * N + col] = s;
                }
            ++cases;
            if (std::memcmp(got.data(), want.data(), got.size() * 4) != 0) {
                std::printf("    *** native_moe_combine_multi n=%d (%s) differs from the contract's host replay ***\n", n, c.name);
                ++cfg_bad;
            }
            // the single-token call is the same arithmetic
            if (n == 1) {
                check(cudaMemset(d_o, 0, (size_t) N * 4 + 64), "z");
                native_moe_combine(d_p, d_w, c.shared ? d_s : nullptr, out, N, c.k, st);
                check(cudaDeviceSynchronize(), "sync");
                const auto g1 = down(out, (size_t) N);
                ++cases;
                if (std::memcmp(g1.data(), want.data(), g1.size() * 4) != 0) {
                    std::printf("    *** native_moe_combine (%s) differs from the contract's host replay ***\n", c.name);
                    ++cfg_bad;
                }
            }
            cudaFree(d_p); cudaFree(d_w); cudaFree(d_s); cudaFree(d_o);
        }
        std::printf("  %-52s %s (%d cases)\n", (std::string("combine ") + c.name).c_str(), cfg_bad ? "*** NO ***" : "bitwise", cases);
        bad += cfg_bad;
    }

    std::printf("\nnative_multi: %d failures\n", bad);
    if (bad) return 1;
    std::printf("native_multi_parity OK\n");
    return 0;
}
