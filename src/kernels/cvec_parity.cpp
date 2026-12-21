#include "strata/core/geometry.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}

template <typename T>
void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}

int main() {
    constexpr auto G = strata::core::kCompiledGeometry;
    constexpr int64_t L = G.n_layers, N = G.n_embd, HC = G.hc, LR = G.hc_lr, T = 5, D = HC * N;
    constexpr int kFirst = 4, kLast = (int) L - 4;
    constexpr int64_t kLayer = 7, kOff = 3;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    {
        double nrm = 0.0;
        std::vector<float> v((size_t) N);
        for (auto& x : v) { x = nd(rng); nrm += (double) x * x; }
        nrm = std::sqrt(nrm);
        for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] = (float) (v[(size_t) j] / nrm);
        s[(size_t) kLayer] = 2.0f;
    }
    std::string err;
    if (!k::cvec_upload(dir, s,             0, kFirst, kLast, N, HC, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    check(k::cvec().covers(kLayer) && !k::cvec().covers(kOff) && !k::cvec().covers(kLast + 1), "covers(): steered layers only");

    std::vector<float> R((size_t) (T * D)), bo((size_t) (T * N)), inj((size_t) (T * HC));
    for (auto& x : R) x = nd(rng) * 3.0f;
    for (auto& x : bo) x = nd(rng);
    for (auto& x : inj) x = nd(rng);
    float* dR = dalloc<float>(R.size());
    float* dbo = dalloc<float>(bo.size());
    float* dinj = dalloc<float>(inj.size());
    up(dbo, bo);
    up(dinj, inj);

    std::printf("project\n");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "project");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0, worst_dot = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = R.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    const double want = h[j] - 2.0 * dot * v[j];
                    const double g = got[(size_t) (t * D + c * N + j)];
                    worst = std::fmax(worst, std::fabs(g - want));
                    after += g * v[j];
                }

                worst_dot = std::fmax(worst_dot, std::fabs(after + dot));
            }
        std::printf("    max |err| %.3g, max |h'.v + h.v| %.3g\n", worst, worst_dot);
        check(worst < 1e-4, "project matches h - s (h.v) v (s = 2)");
        check(worst_dot < 1e-3, "the component along v is reflected (s = 2)");
    }

    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, 0, kFirst, kLast, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "project s=1");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) after += (double) got[(size_t) (t * D + c * N + j)] * dir[(size_t) (kLayer * N + j)];
                worst = std::fmax(worst, std::fabs(after));
            }
        std::printf("    max |h'.v| %.3g\n", worst);
        check(worst < 1e-3, "s = 1 projects the direction out");
    }

    up(dR, R);
    k::cvec_apply(dR, kOff, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off layer");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "a layer without a direction is untouched");

    std::printf("switched off\n");
    k::cvec_set_enabled(false);
    check(!k::cvec_enabled(), "cvec_enabled() follows the switch");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "off, no pending write: R unchanged");
    {

        std::vector<uint16_t> wd((size_t) (LR * D)), wu((size_t) (D * LR)), wi((size_t) (HC * D));
        std::vector<float> wn((size_t) D);
        auto bf = [&](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) (u >> 16); };
        for (auto& x : wd) x = bf(nd(rng) * 0.02f);
        for (auto& x : wu) x = bf(nd(rng) * 0.02f);
        for (auto& x : wi) x = bf(nd(rng) * 0.02f);
        for (auto& x : wn) x = 1.0f + 0.1f * nd(rng);
        uint16_t* dwd = dalloc<uint16_t>(wd.size());
        uint16_t* dwu = dalloc<uint16_t>(wu.size());
        uint16_t* dwi = dalloc<uint16_t>(wi.size());
        float* dwn = dalloc<float>(wn.size());
        up(dwd, wd); up(dwu, wu); up(dwi, wi); up(dwn, wn);
        float* lo = dalloc<float>(LR);
        float* rs = dalloc<float>(HC);
        float* inj_out = dalloc<float>(HC);
        float* mixed = dalloc<float>(N);
        float* dF = dalloc<float>(R.size());
        up(dF, R);
        for (int64_t t = 0; t < T; ++t) {
            k::FusedGrArgs a;
            a.R = dF + t * D; a.R_out = dF + t * D; a.apply = true;
            a.bo_prev = dbo + t * N; a.inj_prev = dinj + t * HC;
            a.w_norm = dwn; a.w_down = dwd; a.w_up = dwu; a.w_inject = dwi;
            a.lo = lo; a.rs = rs; a.inject_out = inj_out; a.mixed = mixed;
            k::fused_gr_read(a, nullptr);
        }
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "write only");
        const auto fused = down(dF, R.size()), mine = down(dR, R.size());
        check(std::memcmp(fused.data(), mine.data(), R.size() * 4) == 0,
              "off, pending write: bitwise the fused read's folded write");
        k::cvec_set_enabled(true);

        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "write+project");
        const auto both = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = fused.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                for (int64_t j = 0; j < N; ++j)
                    worst = std::fmax(worst, std::fabs(both[(size_t) (t * D + c * N + j)] - (h[j] - dot * v[j])));
            }
        std::printf("    write + project: max |err| %.3g\n", worst);
        check(worst < 1e-4, "on, pending write: the write, then the projection");
    }

    std::printf("add\n");
    for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] *= 0.1f;
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s,         1, kFirst, kLast, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "add");
    {
        const auto got = down(dR, R.size());
        bool same = true;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c)
                for (int64_t j = 0; j < N; ++j) {
                    const size_t i = (size_t) (t * D + c * N + j);
                    same = same && got[i] == R[i] + dir[(size_t) (kLayer * N + j)];
                }
        check(same, "add is h + d in every stream (bitwise)");
    }

    std::printf("subspace (K = 3)\n");
    {
        constexpr int K = 3;
        std::vector<float> dir3((size_t) (L * K * N), 0.0f), s3((size_t) L, 0.0f);

        std::vector<std::vector<double>> orth;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            std::vector<double> w((size_t) N);
            for (int64_t j = 0; j < N; ++j) w[(size_t) j] = (double) nd(rng);
            for (int pass = 0; pass < 2; ++pass) {
                for (const auto& q : orth) {
                    double dot = 0.0;
                    for (int64_t j = 0; j < N; ++j) dot += w[(size_t) j] * q[(size_t) j];
                    for (int64_t j = 0; j < N; ++j) w[(size_t) j] -= dot * q[(size_t) j];
                }
            }
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += w[(size_t) j] * w[(size_t) j];
            nrm = std::sqrt(nrm);
            for (int64_t j = 0; j < N; ++j) {
                w[(size_t) j] /= nrm;
                dir3[(size_t) ((kLayer * K + k_idx) * N + j)] = (float) w[(size_t) j];
            }
            orth.push_back(std::move(w));
        }

        s3[(size_t) kLayer] = 1.0f;
        if (!k::cvec_upload(dir3, s3,             0, kFirst, kLast, N, HC, err, K)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
        check(k::cvec().n_dirs == K && k::cvec().mode == 0, "cvec().n_dirs == 3, mode == 0");
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
        ck(cudaDeviceSynchronize(), "subspace project s=1");
        {
            const auto got = down(dR, R.size());
            double worst = 0.0, worst_proj = 0.0;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t c = 0; c < HC; ++c) {
                    const float* h = R.data() + t * D + c * N;
                    const float* v = dir3.data() + kLayer * K * N;
                    double dots[K] = {};
                    for (int j = 0; j < K; ++j)
                        for (int64_t d = 0; d < N; ++d) dots[j] += (double) h[d] * v[j * N + d];
                    for (int64_t d = 0; d < N; ++d) {
                        double want = h[d];
                        for (int j = 0; j < K; ++j) want -= 1.0 * dots[j] * v[j * N + d];
                        worst = std::fmax(worst, std::fabs((double) got[(size_t) (t * D + c * N + d)] - want));
                    }
                    for (int j = 0; j < K; ++j) {
                        double after = 0.0;
                        for (int64_t d = 0; d < N; ++d) after += (double) got[(size_t) (t * D + c * N + d)] * v[j * N + d];
                        worst_proj = std::fmax(worst_proj, std::fabs(after));
                    }
                }
            std::printf("    K=3 project s=1: max |err| %.3g, max |h'.v_j| %.3g\n", worst, worst_proj);
            check(worst < 1e-4, "K = 3 project (s = 1) matches h - sum_j (h.v_j) v_j");
            check(worst_proj < 1e-3, "K = 3 project (s = 1) annihilates all 3 subspace directions");
        }

        s3[(size_t) kLayer] = 0.85f;
        if (!k::cvec_upload(dir3, s3,             0, kFirst, kLast, N, HC, err, K)) return 2;
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
        ck(cudaDeviceSynchronize(), "subspace project s=0.85");
        {
            const auto got = down(dR, R.size());
            double worst = 0.0, worst_rem = 0.0;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t c = 0; c < HC; ++c) {
                    const float* h = R.data() + t * D + c * N;
                    const float* v = dir3.data() + kLayer * K * N;
                    double dots[K] = {};
                    for (int j = 0; j < K; ++j)
                        for (int64_t d = 0; d < N; ++d) dots[j] += (double) h[d] * v[j * N + d];
                    for (int64_t d = 0; d < N; ++d) {
                        double want = h[d];
                        for (int j = 0; j < K; ++j) want -= 0.85 * dots[j] * v[j * N + d];
                        worst = std::fmax(worst, std::fabs((double) got[(size_t) (t * D + c * N + d)] - want));
                    }
                    for (int j = 0; j < K; ++j) {
                        double after = 0.0;
                        for (int64_t d = 0; d < N; ++d) after += (double) got[(size_t) (t * D + c * N + d)] * v[j * N + d];
                        worst_rem = std::fmax(worst_rem, std::fabs(after - 0.15 * dots[j]));
                    }
                }
            std::printf("    K=3 project s=0.85: max |err| %.3g, max |h'.v_j - 0.15 h.v_j| %.3g\n", worst, worst_rem);
            check(worst < 1e-4, "K = 3 project (s = 0.85) matches h - 0.85 sum_j (h.v_j) v_j");
            check(worst_rem < 1e-3, "K = 3 project (s = 0.85) scales subspace components by 0.15");
        }

        s3[(size_t) kLayer] = 1.0f;
        if (!k::cvec_upload(dir3, s3,                 2, kFirst, kLast, N, HC, err, K)) return 2;
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
        ck(cudaDeviceSynchronize(), "subspace project-pos s=1");
        {
            const auto got = down(dR, R.size());
            double worst = 0.0, worst_pos = 0.0;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t c = 0; c < HC; ++c) {
                    const float* h = R.data() + t * D + c * N;
                    const float* v = dir3.data() + kLayer * K * N;
                    double dots[K] = {};
                    for (int j = 0; j < K; ++j)
                        for (int64_t d = 0; d < N; ++d) dots[j] += (double) h[d] * v[j * N + d];
                    for (int64_t d = 0; d < N; ++d) {
                        double want = h[d];
                        for (int j = 0; j < K; ++j) want -= std::fmax(0.0, dots[j]) * v[j * N + d];
                        worst = std::fmax(worst, std::fabs((double) got[(size_t) (t * D + c * N + d)] - want));
                    }
                    for (int j = 0; j < K; ++j) {
                        double after = 0.0;
                        for (int64_t d = 0; d < N; ++d) after += (double) got[(size_t) (t * D + c * N + d)] * v[j * N + d];
                        const double want_dot = dots[j] > 0.0 ? 0.0 : dots[j];
                        worst_pos = std::fmax(worst_pos, std::fabs(after - want_dot));
                    }
                }
            std::printf("    K=3 project-pos s=1: max |err| %.3g, max |h'.v_j - min(0,h.v_j)| %.3g\n", worst, worst_pos);
            check(worst < 1e-4, "K = 3 project-pos (s = 1) matches h - sum_j max(0, h.v_j) v_j");
            check(worst_pos < 1e-3, "K = 3 project-pos clamps positive components and preserves negative ones");
        }

        k::cvec_set_enabled(false);
        {
            std::vector<uint16_t> wd((size_t) (LR * D)), wu((size_t) (D * LR)), wi((size_t) (HC * D));
            std::vector<float> wn((size_t) D);
            auto bf = [&](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) (u >> 16); };
            for (auto& x : wd) x = bf(nd(rng) * 0.02f);
            for (auto& x : wu) x = bf(nd(rng) * 0.02f);
            for (auto& x : wi) x = bf(nd(rng) * 0.02f);
            for (auto& x : wn) x = 1.0f + 0.1f * nd(rng);
            uint16_t* dwd = dalloc<uint16_t>(wd.size());
            uint16_t* dwu = dalloc<uint16_t>(wu.size());
            uint16_t* dwi = dalloc<uint16_t>(wi.size());
            float* dwn = dalloc<float>(wn.size());
            up(dwd, wd); up(dwu, wu); up(dwi, wi); up(dwn, wn);
            float* lo = dalloc<float>(LR);
            float* rs = dalloc<float>(HC);
            float* inj_out = dalloc<float>(HC);
            float* mixed = dalloc<float>(N);
            float* dF = dalloc<float>(R.size());
            up(dF, R);
            for (int64_t t = 0; t < T; ++t) {
                k::FusedGrArgs a;
                a.R = dF + t * D; a.R_out = dF + t * D; a.apply = true;
                a.bo_prev = dbo + t * N; a.inj_prev = dinj + t * HC;
                a.w_norm = dwn; a.w_down = dwd; a.w_up = dwu; a.w_inject = dwi;
                a.lo = lo; a.rs = rs; a.inject_out = inj_out; a.mixed = mixed;
                k::fused_gr_read(a, nullptr);
            }
            up(dR, R);
            k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
            ck(cudaDeviceSynchronize(), "K=3 off write only");
            const auto fused = down(dF, R.size()), mine = down(dR, R.size());
            check(std::memcmp(fused.data(), mine.data(), R.size() * 4) == 0,
                  "K = 3 off, pending write: bitwise the fused read's folded write");
        }
        k::cvec_set_enabled(true);
    }

    std::printf(g_fail ? "cvec_parity: %d FAILED\n" : "cvec_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
