// The prompt path's MoE kernels at a RUNTIME routes-per-token (`k_top`): the artifact's k (the default argument), 16
// (--experts 16: its own template) and the other values of 1..32 (the runtime-k kernels), against a host replay of each
// contract.  The combine sums are an FMA chain in k order, so the replay is bitwise; the shared expert's sigmoid is left
// out of the comparison (shared = 0, where the kernels add exactly 0).
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "strata/core/geometry.hpp"
#include "strata/prefill/kernels.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define HIP_CHECK(call) do { \
    const hipError_t status_ = (call); \
    if (status_ != hipSuccess) { \
        std::fprintf(stderr, "HIP failure at %s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(status_)); \
        std::exit(2); \
    } \
} while (0)

namespace {

constexpr int64_t kN = strata::core::kCompiledGeometry.n_embd;
constexpr int64_t kCompiled = strata::core::kCompiledGeometry.n_expert_used;

template <typename T>
T* up(const std::vector<T>& h) {
    void* p = nullptr;
    HIP_CHECK(hipMalloc(&p, h.size() * sizeof(T) + 64));
    HIP_CHECK(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return (T*) p;
}
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    HIP_CHECK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}

int g_bad = 0;

// route(): the ids in the host's order (ties to the lower id) and the renormalised softmax weights of the router
void test_route(hipStream_t st, std::mt19937& rng, int n_expert, int k) {
    const int T = 13;
    std::vector<float> lg((size_t) T * n_expert);
    for (auto& v : lg) v = (float) ((int) (rng() % 2001) - 1000) * 0.031f;   // coarse: exact ties among the top
    for (int t = 0; t < T; ++t) lg[(size_t) t * n_expert + (size_t) (rng() % n_expert)] = std::nanf("");
    float* d_l = up(lg);
    int32_t* d_i = nullptr;
    float* d_w = nullptr;
    HIP_CHECK(hipMalloc(&d_i, (size_t) T * k * 4));
    HIP_CHECK(hipMalloc(&d_w, (size_t) T * k * 4));
    strata::prefill::route(d_l, d_i, d_w, T, n_expert, st, k);
    HIP_CHECK(hipStreamSynchronize(st));
    const auto gi = down(d_i, (size_t) T * k);
    const auto gw = down(d_w, (size_t) T * k);
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        const float* row = lg.data() + (size_t) t * n_expert;
        float mx = -INFINITY;
        for (int i = 0; i < n_expert; ++i) mx = std::fmax(mx, row[i]);
        std::vector<float> p(n_expert);
        float sum = 0.0f;
        for (int i = 0; i < n_expert; ++i) { p[i] = std::exp(row[i] - mx); sum += p[i]; }
        const float rcp = 1.0f / sum;
        for (int i = 0; i < n_expert; ++i) { p[i] *= rcp; if (std::isnan(p[i])) p[i] = -FLT_MAX; }
        // the picks are ordered by these probabilities (a NaN logit is -FLT_MAX, never picked while k <= 32), ties to
        // the lower id
        std::vector<int> ord(n_expert);
        for (int i = 0; i < n_expert; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return p[a] != p[b] ? p[a] > p[b] : a < b; });
        float ssum = 0.0f;
        for (int j = 0; j < k; ++j) ssum += p[ord[j]];
        ssum = std::fmax(ssum, 6.103515625e-5f);
        for (int j = 0; j < k; ++j)
            if (gi[(size_t) t * k + j] != ord[j] || std::fabs(gw[(size_t) t * k + j] - p[ord[j]] / ssum) > 2e-6f) ++bad;
    }
    if (bad) std::printf("    *** route(%d experts, k_top=%d): %d wrong entries ***\n", n_expert, k, bad);
    g_bad += bad;
    hipFree(d_l); hipFree(d_i); hipFree(d_w);
}

struct In {
    int T, k;
    std::vector<float> d, w, sh, sg, sd;        // D [T*k, N], w [T*k], shared [T, N], sg [T], row_sd [T*k]
    std::vector<int32_t> slot, pair;
};
In make_in(std::mt19937& rng, int T, int k, bool scaled) {
    In in;
    in.T = T; in.k = k;
    const size_t rows = (size_t) T * k;
    in.d.resize(rows * (size_t) kN); in.w.resize(rows); in.sh.assign((size_t) T * kN, 0.0f); in.sg.resize(T);
    in.slot.resize(rows); in.pair.resize(rows);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (auto& v : in.d) v = u(rng);
    for (auto& v : in.w) v = u(rng);
    for (auto& v : in.sg) v = u(rng);
    if (scaled) { in.sd.resize(rows); for (auto& v : in.sd) v = 0.5f + 0.5f * u(rng); }
    // the slots: each row's own slot (shifted once past the first), the pair p = the routed entry t * k + j
    for (size_t r = 0; r < rows; ++r) {
        in.slot[r] = (int32_t) (r == 0 ? 0 : r - 1);
        in.pair[r] = (int32_t) r;
    }
    return in;
}

std::vector<float> combine_ref(const In& in, int64_t rows_local) {
    std::vector<float> want((size_t) in.T * kN, 0.0f);
    for (int t = 0; t < in.T; ++t)
        for (int64_t col = 0; col < kN; ++col) {
            float s = 0.0f;
            for (int j = 0; j < in.k; ++j) {
                const int64_t r = in.slot[(size_t) t * in.k + j];
                if (r >= rows_local) continue;
                const float v = in.sd.empty() ? in.d[(size_t) r * kN + col]
                                              : in.d[(size_t) r * kN + col] * in.sd[(size_t) r];
                s = std::fmaf(in.w[(size_t) t * in.k + j], v, s);
            }
            want[(size_t) t * kN + col] = s;
        }
    return want;
}

void test_combine(hipStream_t st, std::mt19937& rng, int k, bool scaled, const char* label) {
    int bad = 0;
    for (int T : {1, 3, 8}) {
        const In in = make_in(rng, T, k, scaled);
        float *d_d = up(in.d), *d_w = up(in.w), *d_sh = up(in.sh), *d_sg = up(in.sg);
        float *d_sd = in.sd.empty() ? nullptr : up(in.sd);
        int32_t* d_slot = up(in.slot);
        const size_t n = (size_t) T * kN;
        std::vector<float> bo_h(n, 7.0f);
        float* d_bo = up(bo_h);
        const auto want = combine_ref(in, INT64_MAX);

        strata::prefill::moe_combine(d_d, d_slot, d_w, d_sh, d_sg, d_bo, T, st, d_sd, k);
        HIP_CHECK(hipStreamSynchronize(st));
        auto got = down(d_bo, n);
        if (std::memcmp(got.data(), want.data(), n * 4) != 0) {
            std::printf("    *** moe_combine %s T=%d differs from the host replay ***\n", label, T); ++bad;
        }
        // the same sum through an unaligned output (the scalar kernel): bitwise the float4 kernel's
        if (T == 3) {
            std::vector<float> bo2(n + 1, 7.0f);
            float* d_bo2 = up(bo2);
            strata::prefill::moe_combine(d_d, d_slot, d_w, d_sh, d_sg, d_bo2 + 1, T, st, d_sd, k);
            HIP_CHECK(hipStreamSynchronize(st));
            auto got2 = down(d_bo2 + 1, n);
            if (std::memcmp(got2.data(), want.data(), n * 4) != 0) {
                std::printf("    *** moe_combine %s T=%d (unaligned output) differs from the host replay ***\n", label, T); ++bad;
            }
            hipFree(d_bo2);
        }

        // the peer combines: rows_local cuts the rows [rows_local, T*k), the peer's per-token sums are added
        // the peer combines and the scatter add take no row_sd (their contract has none), so they run unscaled only
        if (T > 1 && !scaled) {
            const int64_t rows_local = (int64_t) T * k - k - 1;
            const auto want_local = combine_ref(in, rows_local);
            std::vector<float> peer(n), peer16(n);
            for (size_t i = 0; i < n; ++i) {
                peer[i] = (float) ((int) (rng() % 41) - 20) * 0.25f;                 // exactly representable in FP16
                peer16[i] = peer[i];
            }
            float* d_peer = up(peer);
            std::vector<uint16_t> p16(n);
            for (size_t i = 0; i < n; ++i) { const __half h = __float2half_rn(peer16[i]); std::memcpy(&p16[i], &h, 2); }   // the FP16 bits, copied as ushort
            uint16_t* d_p16 = up(p16);
            std::vector<float> bo3(n, 7.0f);
            float* d_bo3 = up(bo3);
            strata::prefill::moe_combine_peer(d_d, d_slot, d_w, d_sh, d_sg, d_peer, rows_local, d_bo3, T, st, k);
            HIP_CHECK(hipStreamSynchronize(st));
            auto got3 = down(d_bo3, n);
            std::vector<float> want3(n);
            for (size_t i = 0; i < n; ++i) want3[i] = (want_local[i] + peer[i]) + 0.0f;
            if (std::memcmp(got3.data(), want3.data(), n * 4) != 0) {
                std::printf("    *** moe_combine_peer %s T=%d differs from the host replay ***\n", label, T); ++bad;
            }
            HIP_CHECK(hipMemset(d_bo3, 0, n * 4));
            strata::prefill::moe_combine_peer16(d_d, d_slot, d_w, d_sh, d_sg, d_p16, rows_local, d_bo3, T, st, k);
            HIP_CHECK(hipStreamSynchronize(st));
            auto got4 = down(d_bo3, n);
            if (std::memcmp(got4.data(), want3.data(), n * 4) != 0) {
                std::printf("    *** moe_combine_peer16 %s T=%d differs from the host replay ***\n", label, T); ++bad;
            }
            // peer_scatter_add: every routed row adds wk[p] * D[slot[p]] to its token's sum, in row order
            std::vector<float> sum(n, 0.125f);
            float* d_sum = up(sum);
            std::vector<float> gath((size_t) T * kN);
            float* d_gath = up(gath);
            std::vector<int32_t> pair_j((size_t) T);
            int32_t* d_pair_j = nullptr;
            HIP_CHECK(hipMalloc(&d_pair_j, (size_t) T * 4));
            for (int j = 0; j < k; ++j) {
                for (int t = 0; t < T; ++t) pair_j[(size_t) t] = (int32_t) (t * k + j);
                HIP_CHECK(hipMemcpy(d_pair_j, pair_j.data(), (size_t) T * 4, hipMemcpyHostToDevice));   // the rows of expert rank j of every token, one launch per rank;
                // `rows` is indexed by the routed row: row i is D[slot[pair[i]]]
                for (int t = 0; t < T; ++t) {
                    const size_t p = (size_t) t * k + j, r = (size_t) in.slot[p];
                    std::memcpy(&gath[(size_t) t * kN], &in.d[r * (size_t) kN], (size_t) kN * 4);
                }
                HIP_CHECK(hipMemcpy(d_gath, gath.data(), gath.size() * 4, hipMemcpyHostToDevice));
                strata::prefill::peer_scatter_add(d_sum, d_gath, d_w, d_pair_j, T, st, k);
            }
            hipFree(d_gath); hipFree(d_pair_j);
            HIP_CHECK(hipStreamSynchronize(st));
            auto got5 = down(d_sum, n);
            std::vector<float> want5(n, 0.125f);
            for (int j = 0; j < k; ++j)
                for (int t = 0; t < T; ++t) {
                    const size_t p = (size_t) t * k + j, r = (size_t) in.slot[p];
                    for (int64_t col = 0; col < kN; ++col)
                        want5[(size_t) t * kN + col] = std::fmaf(in.w[p], in.d[r * (size_t) kN + col], want5[(size_t) t * kN + col]);
                }
            if (std::memcmp(got5.data(), want5.data(), n * 4) != 0) {
                std::printf("    *** peer_scatter_add %s T=%d differs from the host replay ***\n", label, T); ++bad;
            }
            hipFree(d_peer); hipFree(d_p16); hipFree(d_bo3); hipFree(d_sum);
        }
        hipFree(d_d); hipFree(d_w); hipFree(d_sh); hipFree(d_sg); hipFree(d_bo); hipFree(d_slot);
        if (d_sd) hipFree(d_sd);
    }
    if (bad) std::printf("    *** combine %s: %d failing cases ***\n", label, bad);
    g_bad += bad;
}

}  // namespace

int main() {
    std::mt19937 rng(20261211);
    hipStream_t st = nullptr;
    HIP_CHECK(hipStreamCreate(&st));
    std::printf("artifact: n_embd %lld, n_expert_used %lld; N of the prompt kernels is the compiled one\n",
                (long long) kN, (long long) kCompiled);

    // ---- route: both expert counts, every k of 1..32 (the compiled k, 16 and the runtime ones)
    for (int n_expert : {256, 512})
        for (int k = 1; k <= 32; ++k) test_route(st, rng, n_expert, k);
    // route's default argument is the artifact's k
    {
        const int T = 4;
        std::vector<float> lg((size_t) T * 256);
        for (auto& v : lg) v = (float) ((int) (rng() % 2001) - 1000) * 0.031f;
        float* d_l = up(lg);
        int32_t* d_i = nullptr;
        float* d_w = nullptr;
        HIP_CHECK(hipMalloc(&d_i, (size_t) T * kCompiled * 4));
        HIP_CHECK(hipMalloc(&d_w, (size_t) T * kCompiled * 4));
        strata::prefill::route(d_l, d_i, d_w, T, 256, st);
        HIP_CHECK(hipStreamSynchronize(st));
        const auto a = down(d_i, (size_t) T * kCompiled);
        const auto aw = down(d_w, (size_t) T * kCompiled);
        strata::prefill::route(d_l, d_i, d_w, T, 256, st, kCompiled);
        HIP_CHECK(hipStreamSynchronize(st));
        const auto b = down(d_i, (size_t) T * kCompiled);
        const auto bw = down(d_w, (size_t) T * kCompiled);
        if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0 || std::memcmp(aw.data(), bw.data(), aw.size() * 4) != 0) {
            std::printf("    *** route's default k_top is not the artifact's k ***\n"); ++g_bad;
        }
        hipFree(d_l); hipFree(d_i); hipFree(d_w);
    }
    std::printf("  route, 256 and 512 experts, k_top = 1..32 + the default   %s\n", g_bad ? "SEE ABOVE" : "match the host reference");

    // ---- the combines: the artifact's k, 16, and the runtime ones (odd, first, last), with and without row scales
    for (int k : {1, 2, 7, 8, 10, 15, 16, 17, 24, 31, 32}) {
        const std::string label = "k_top=" + std::to_string(k);
        test_combine(st, rng, k, false, label.c_str());
        test_combine(st, rng, k, true, (label + ", row_sd").c_str());
    }
    // moe_combine's default argument is the artifact's k
    {
        const In in = make_in(rng, 3, (int) kCompiled, false);
        const size_t n = (size_t) 3 * kN;
        float *d_d = up(in.d), *d_w = up(in.w), *d_sh = up(in.sh), *d_sg = up(in.sg);
        int32_t* d_slot = up(in.slot);
        std::vector<float> bo(n, 7.0f);
        float* d_bo = up(bo);
        strata::prefill::moe_combine(d_d, d_slot, d_w, d_sh, d_sg, d_bo, 3, st);
        HIP_CHECK(hipStreamSynchronize(st));
        const auto got = down(d_bo, n), want = combine_ref(in, INT64_MAX);
        if (std::memcmp(got.data(), want.data(), n * 4) != 0) {
            std::printf("    *** moe_combine's default k_top differs from the host replay ***\n"); ++g_bad;
        }
        hipFree(d_d); hipFree(d_w); hipFree(d_sh); hipFree(d_sg); hipFree(d_bo); hipFree(d_slot);
    }
    std::printf("  moe_combine*, peer_scatter_add, k_top = 1..32 + the default   %s\n",
                g_bad ? "SEE ABOVE" : "bitwise against the host replay");

    // ---- Token Alpha (Eq. 4, arXiv:2612.13386): prefill::route(..., k_top, k_norm) + shared-expert invariance
    {
        int ta_bad = 0;
        auto make_ta_logits = [&](int T, int n_expert, bool with_nan) {
            std::vector<float> lg((size_t) T * n_expert);
            std::normal_distribution<float> gauss(0.0f, 2.0f);
            for (int t = 0; t < T; ++t) {
                float* row = lg.data() + (size_t) t * n_expert;
                if (t == 0) {
                    for (int e = 0; e < n_expert; ++e) row[e] = 0.5f;   // all equal -> exact ties, max alpha
                } else if (t == 1) {
                    for (int e = 0; e < n_expert; ++e) row[e] = 0.0f;
                    row[n_expert / 4] = 20.0f;                          // dominant expert -> alpha = 1
                } else if (t % 2 == 0) {
                    for (int e = 0; e < n_expert; ++e) row[e] = (float) ((int) (rng() % 21) - 10) * 0.5f;   // ties
                } else {
                    for (int e = 0; e < n_expert; ++e) row[e] = gauss(rng);
                }
                if (with_nan && t == T - 1) row[n_expert - 1] = std::nanf("");
            }
            return lg;
        };

        auto cpu_route_ref = [](const float* row, int n_expert, int k_active, int k_train, std::vector<int32_t>& ids_out,
                                std::vector<double>& w_std_out, std::vector<double>& w_alpha_out, double& alpha_out) {
            double mx = -INFINITY;
            for (int e = 0; e < n_expert; ++e) mx = std::fmax(mx, (double) row[e]);
            std::vector<double> p((size_t) n_expert);
            double sum = 0.0;
            for (int e = 0; e < n_expert; ++e) { p[(size_t) e] = std::exp((double) row[e] - mx); sum += p[(size_t) e]; }
            for (int e = 0; e < n_expert; ++e) {
                p[(size_t) e] /= sum;
                if (std::isnan(p[(size_t) e])) p[(size_t) e] = -(double) FLT_MAX;
            }
            std::vector<int> ord((size_t) n_expert);
            for (int e = 0; e < n_expert; ++e) ord[(size_t) e] = e;
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
            const int k_denom = k_train > 0 ? k_train : k_active;
            double sum_a = 0.0, sum_t = 0.0;
            for (int j = 0; j < k_active; ++j) sum_a += p[(size_t) ord[(size_t) j]];
            for (int j = 0; j < k_denom; ++j) sum_t += p[(size_t) ord[(size_t) j]];
            const double da = std::max(sum_a, 6.103515625e-5);
            const double dt = std::max(sum_t, 6.103515625e-5);
            alpha_out = da / dt;
            ids_out.resize((size_t) k_active);
            w_std_out.resize((size_t) k_active);
            w_alpha_out.resize((size_t) k_active);
            for (int j = 0; j < k_active; ++j) {
                ids_out[(size_t) j] = ord[(size_t) j];
                w_std_out[(size_t) j] = p[(size_t) ord[(size_t) j]] / da;
                w_alpha_out[(size_t) j] = w_std_out[(size_t) j] * alpha_out;
            }
        };

        // (1) k_active == k_train matches k_norm = 0 bitwise
        struct EqCase { int NE, K; };
        for (const EqCase& c : {EqCase{256, 8}, EqCase{512, 10}, EqCase{256, 16}, EqCase{512, 16}}) {
            const int T = 13;
            const auto lg = make_ta_logits(T, c.NE, false);
            float* d_l = up(lg);
            int32_t *d_i0 = nullptr, *d_i1 = nullptr;
            float *d_w0 = nullptr, *d_w1 = nullptr;
            HIP_CHECK(hipMalloc(&d_i0, (size_t) T * c.K * 4));
            HIP_CHECK(hipMalloc(&d_i1, (size_t) T * c.K * 4));
            HIP_CHECK(hipMalloc(&d_w0, (size_t) T * c.K * 4));
            HIP_CHECK(hipMalloc(&d_w1, (size_t) T * c.K * 4));
            strata::prefill::route(d_l, d_i0, d_w0, T, c.NE, st, c.K, 0);
            strata::prefill::route(d_l, d_i1, d_w1, T, c.NE, st, c.K, c.K);
            HIP_CHECK(hipStreamSynchronize(st));
            const auto i0 = down(d_i0, (size_t) T * c.K), i1 = down(d_i1, (size_t) T * c.K);
            const auto w0 = down(d_w0, (size_t) T * c.K), w1 = down(d_w1, (size_t) T * c.K);
            if (std::memcmp(i0.data(), i1.data(), i0.size() * 4) != 0 ||
                std::memcmp(w0.data(), w1.data(), w0.size() * 4) != 0) {
                std::printf("    *** prefill::route(%d, k=%d, k_norm=%d) != k_norm=0 ***\n", c.NE, c.K, c.K);
                ++ta_bad;
            }
            hipFree(d_l); hipFree(d_i0); hipFree(d_i1); hipFree(d_w0); hipFree(d_w1);
        }

        // (2) k_active != k_train (compiled <8,16,8> and <16,16,10>, dynamic k>kn and k<kn, and router_top10 fallback)
        struct TaCase { int NE, K, KN; };
        const TaCase ta_cases[] = {
            {256, 16, 8},
            {512, 16, 10},
            {256, 12, 8},
            {512, 20, 10},
            {256, 4, 8},
            {256, 1, 8},
            {512, 4, 10},
            {512, 1, 10},
            {128, 16, 8},   // router_top10 fallback
            {128, 4, 8},    // router_top10 fallback, k < k_norm
        };
        for (const TaCase& c : ta_cases) {
            const int T = 13;
            const auto lg = make_ta_logits(T, c.NE, false);
            float* d_l = up(lg);
            int32_t *d_ia = nullptr, *d_isk = nullptr, *d_iskn = nullptr;
            float *d_wa = nullptr, *d_wsk = nullptr, *d_wskn = nullptr;
            HIP_CHECK(hipMalloc(&d_ia, (size_t) T * c.K * 4));
            HIP_CHECK(hipMalloc(&d_wa, (size_t) T * c.K * 4));
            HIP_CHECK(hipMalloc(&d_isk, (size_t) T * c.K * 4));
            HIP_CHECK(hipMalloc(&d_wsk, (size_t) T * c.K * 4));
            HIP_CHECK(hipMalloc(&d_iskn, (size_t) T * c.KN * 4));
            HIP_CHECK(hipMalloc(&d_wskn, (size_t) T * c.KN * 4));

            strata::prefill::route(d_l, d_ia, d_wa, T, c.NE, st, c.K, c.KN);
            strata::prefill::route(d_l, d_isk, d_wsk, T, c.NE, st, c.K, 0);
            strata::prefill::route(d_l, d_iskn, d_wskn, T, c.NE, st, c.KN, 0);
            HIP_CHECK(hipStreamSynchronize(st));

            const auto ia = down(d_ia, (size_t) T * c.K);
            const auto wa = down(d_wa, (size_t) T * c.K);
            const auto isk = down(d_isk, (size_t) T * c.K);
            const auto wskn = down(d_wskn, (size_t) T * c.KN);

            int cbad = 0;
            if (std::memcmp(ia.data(), isk.data(), ia.size() * 4) != 0) {
                std::printf("    *** prefill::route(%d, k=%d, k_norm=%d): IDs differ from k_norm=0 ***\n", c.NE, c.K, c.KN);
                ++cbad;
            }
            const int k_min = std::min(c.K, c.KN);
            for (int t = 0; t < T; ++t) {
                if (std::memcmp(&wa[(size_t) t * c.K], &wskn[(size_t) t * c.KN], (size_t) k_min * 4) != 0) {
                    std::printf("    *** prefill::route(%d, k=%d, k_norm=%d) tok=%d: top-%d weights != k=%d std ***\n",
                                c.NE, c.K, c.KN, t, k_min, c.KN);
                    ++cbad;
                }
                std::vector<int32_t> r_ids;
                std::vector<double> r_wstd, r_wa;
                double r_alpha = 0.0;
                cpu_route_ref(lg.data() + (size_t) t * c.NE, c.NE, c.K, c.KN, r_ids, r_wstd, r_wa, r_alpha);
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
            if (cbad) std::printf("    *** prefill::route(%d, k=%d, k_norm=%d): %d failures ***\n", c.NE, c.K, c.KN, cbad);
            ta_bad += cbad;
            hipFree(d_l); hipFree(d_ia); hipFree(d_wa); hipFree(d_isk); hipFree(d_wsk); hipFree(d_iskn); hipFree(d_wskn);
        }

        // (3) Shared-expert invariance in moe_combine and moe_combine_peer:
        // shared * sigm(sg) is completely unchanged by Token Alpha while the routed sum scales by alpha
        for (const TaCase& c : {TaCase{256, 16, 8}, TaCase{256, 4, 8}}) {
            const int T = 6;
            const size_t n = (size_t) T * (size_t) kN;
            const size_t rows = (size_t) T * (size_t) c.K;
            const auto lg = make_ta_logits(T, c.NE, false);
            float* d_l = up(lg);
            int32_t *d_id_std = nullptr, *d_id_a = nullptr;
            float *d_w_std = nullptr, *d_w_a = nullptr;
            HIP_CHECK(hipMalloc(&d_id_std, rows * 4));
            HIP_CHECK(hipMalloc(&d_id_a, rows * 4));
            HIP_CHECK(hipMalloc(&d_w_std, rows * 4));
            HIP_CHECK(hipMalloc(&d_w_a, rows * 4));
            strata::prefill::route(d_l, d_id_std, d_w_std, T, c.NE, st, c.K, 0);
            strata::prefill::route(d_l, d_id_a, d_w_a, T, c.NE, st, c.K, c.KN);
            HIP_CHECK(hipStreamSynchronize(st));
            const auto h_w_std = down(d_w_std, rows);
            const auto h_w_a = down(d_w_a, rows);
            std::vector<double> alpha_tok((size_t) T, 0.0);
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < c.K; ++j) alpha_tok[(size_t) t] += (double) h_w_a[(size_t) t * c.K + j];

            std::uniform_real_distribution<float> u(-1.0f, 1.0f);
            std::vector<float> h_sh(n), h_sg((size_t) T), h_dm(rows * (size_t) kN), h_zero_dm(rows * (size_t) kN, 0.0f);
            std::vector<int32_t> h_slot(rows);
            for (auto& v : h_sh) v = u(rng) * 1.5f + 0.25f;
            for (auto& v : h_sg) v = u(rng) * 2.0f;
            for (auto& v : h_dm) v = u(rng);
            for (size_t r = 0; r < rows; ++r) h_slot[r] = (int32_t) r;

            float *d_sh = up(h_sh), *d_sg = up(h_sg), *d_dm = up(h_dm), *d_zdm = up(h_zero_dm);
            int32_t* d_slot = up(h_slot);
            float *d_bo0 = nullptr, *d_bo1 = nullptr, *d_bo2 = nullptr, *d_bo3 = nullptr;
            HIP_CHECK(hipMalloc(&d_bo0, n * 4));
            HIP_CHECK(hipMalloc(&d_bo1, n * 4));
            HIP_CHECK(hipMalloc(&d_bo2, n * 4));
            HIP_CHECK(hipMalloc(&d_bo3, n * 4));

            // moe_combine: zero Dm -> shared * sigm(sg) must be bitwise identical under Token Alpha
            strata::prefill::moe_combine(d_zdm, d_slot, d_w_std, d_sh, d_sg, d_bo0, T, st, nullptr, c.K);
            strata::prefill::moe_combine(d_zdm, d_slot, d_w_a, d_sh, d_sg, d_bo1, T, st, nullptr, c.K);
            // moe_combine: non-zero Dm -> (bo_alpha - bo_shared) == alpha * (bo_std - bo_shared)
            strata::prefill::moe_combine(d_dm, d_slot, d_w_std, d_sh, d_sg, d_bo2, T, st, nullptr, c.K);
            strata::prefill::moe_combine(d_dm, d_slot, d_w_a, d_sh, d_sg, d_bo3, T, st, nullptr, c.K);
            HIP_CHECK(hipStreamSynchronize(st));

            const auto sh_std = down(d_bo0, n), sh_a = down(d_bo1, n);
            const auto full_std = down(d_bo2, n), full_a = down(d_bo3, n);
            int sbad = 0;
            if (std::memcmp(sh_std.data(), sh_a.data(), n * 4) != 0) {
                std::printf("    *** moe_combine (k=%d, k_norm=%d): shared*sigm(sg) changed under Token Alpha ***\n", c.K, c.KN);
                ++sbad;
            }
            for (int t = 0; t < T; ++t) {
                const double sig = 1.0 / (1.0 + std::exp(-(double) h_sg[(size_t) t]));
                for (int64_t col = 0; col < kN; ++col) {
                    const size_t idx = (size_t) t * (size_t) kN + (size_t) col;
                    const double want_sh = (double) h_sh[idx] * sig;
                    if (std::fabs((double) sh_std[idx] - want_sh) > 1e-5) ++sbad;
                    const double routed_std = (double) full_std[idx] - (double) sh_std[idx];
                    const double routed_a = (double) full_a[idx] - (double) sh_a[idx];
                    if (std::fabs(routed_a - alpha_tok[(size_t) t] * routed_std) > 1e-4) ++sbad;
                }
            }

            // moe_combine_peer: same invariance check (local rows [0, rows_local), peer rows [rows_local, rows))
            const int64_t rows_local = (int64_t) rows / 2;
            std::vector<float> h_zero_peer(n, 0.0f), h_peer_std(n, 0.0f), h_peer_a(n, 0.0f);
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < c.K; ++j) {
                    const int64_t r = h_slot[(size_t) t * c.K + j];
                    if (r < rows_local) continue;
                    const float ws = h_w_std[(size_t) t * c.K + j];
                    const float wa_v = h_w_a[(size_t) t * c.K + j];
                    for (int64_t col = 0; col < kN; ++col) {
                        const float dv = h_dm[(size_t) r * (size_t) kN + (size_t) col];
                        h_peer_std[(size_t) t * (size_t) kN + (size_t) col] += ws * dv;
                        h_peer_a[(size_t) t * (size_t) kN + (size_t) col] += wa_v * dv;
                    }
                }
            float *d_zp = up(h_zero_peer), *d_ps = up(h_peer_std), *d_pa = up(h_peer_a);
            strata::prefill::moe_combine_peer(d_zdm, d_slot, d_w_std, d_sh, d_sg, d_zp, rows_local, d_bo0, T, st, c.K);
            strata::prefill::moe_combine_peer(d_zdm, d_slot, d_w_a, d_sh, d_sg, d_zp, rows_local, d_bo1, T, st, c.K);
            strata::prefill::moe_combine_peer(d_dm, d_slot, d_w_std, d_sh, d_sg, d_ps, rows_local, d_bo2, T, st, c.K);
            strata::prefill::moe_combine_peer(d_dm, d_slot, d_w_a, d_sh, d_sg, d_pa, rows_local, d_bo3, T, st, c.K);
            HIP_CHECK(hipStreamSynchronize(st));

            const auto psh_std = down(d_bo0, n), psh_a = down(d_bo1, n);
            const auto pfull_std = down(d_bo2, n), pfull_a = down(d_bo3, n);
            if (std::memcmp(psh_std.data(), psh_a.data(), n * 4) != 0) {
                std::printf("    *** moe_combine_peer (k=%d, k_norm=%d): shared*sigm(sg) changed under Token Alpha ***\n", c.K, c.KN);
                ++sbad;
            }
            for (int t = 0; t < T; ++t) {
                for (int64_t col = 0; col < kN; ++col) {
                    const size_t idx = (size_t) t * (size_t) kN + (size_t) col;
                    const double routed_std = (double) pfull_std[idx] - (double) psh_std[idx];
                    const double routed_a = (double) pfull_a[idx] - (double) psh_a[idx];
                    if (std::fabs(routed_a - alpha_tok[(size_t) t] * routed_std) > 1e-4) ++sbad;
                }
            }
            if (sbad) std::printf("    *** shared-expert invariance (k=%d, k_norm=%d): %d failures ***\n", c.K, c.KN, sbad);
            ta_bad += sbad;

            hipFree(d_l); hipFree(d_id_std); hipFree(d_id_a); hipFree(d_w_std); hipFree(d_w_a);
            hipFree(d_sh); hipFree(d_sg); hipFree(d_dm); hipFree(d_zdm); hipFree(d_slot);
            hipFree(d_bo0); hipFree(d_bo1); hipFree(d_bo2); hipFree(d_bo3);
            hipFree(d_zp); hipFree(d_ps); hipFree(d_pa);
        }

        std::printf("  Token Alpha (Eq. 4) route + shared-expert invariance        %s\n",
                    ta_bad ? "SEE ABOVE" : "verified (eq, k>kn, k<kn, ties, shared invariance)");
        g_bad += ta_bad;
    }

    hipStreamDestroy(st);
    if (g_bad) { std::printf("prefill_runtime_k_test: %d failures\n", g_bad); return 1; }
    std::printf("prefill_runtime_k_test OK\n");
    return 0;
}
