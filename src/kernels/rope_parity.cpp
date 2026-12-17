#include "strata/kernels/rope.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"

#include <cuda_runtime.h>

#include <cmath>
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

}

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else { std::fprintf(stderr, "usage: rope_parity [--selftest]\n"); return 2; }
    }

    const int n_rot = 64;
    const double theta = 1.0e7;
    const int head_dim = 256;
    const int rows = 24 * 8;
    const int max_pos = 32;
    const int half = n_rot / 2;
    int bad = 0;

    std::vector<float> hcos((size_t) max_pos * half), hsin((size_t) max_pos * half);
    strata::kernels::build_rope_table(n_rot, theta, max_pos, hcos.data(), hsin.data());
    long long table_bad = 0;
    double table_worst = 0.0;
    for (int p = 0; p < max_pos; ++p) {
        for (int i = 0; i < half; ++i) {
            const double inv = std::pow(theta, -2.0 * (double) i / (double) n_rot);
            const double ang = (double) p * inv;
            const float rc = (float) std::cos(ang), rs = (float) std::sin(ang);
            if (std::memcmp(&rc, &hcos[(size_t) p * half + i], 4) != 0) ++table_bad;
            if (std::memcmp(&rs, &hsin[(size_t) p * half + i], 4) != 0) ++table_bad;
            table_worst = std::max(table_worst,
                                   std::fabs((double) rc - (double) hcos[(size_t) p * half + i]));
        }
    }
    std::printf("  rope table vs float64 reference   %s (%lld of %d entries differ, worst %.1e)\n",
                table_bad ? "*** WRONG ***" : "bit-exact", table_bad, max_pos * half * 2, table_worst);
    bad += (int) table_bad;

    std::mt19937 rng(11);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> x((size_t) rows * head_dim);
    for (auto& v : x) v = gauss(rng);
    std::vector<int> pos((size_t) rows);
    for (int r = 0; r < rows; ++r) pos[(size_t) r] = r % max_pos;

    std::vector<float> ref(x.size());
    for (int r = 0; r < rows; ++r) {
        const float* xr = &x[(size_t) r * head_dim];
        float* orow = &ref[(size_t) r * head_dim];
        for (int d = 0; d < head_dim; ++d) orow[d] = xr[d];
        for (int i = 0; i < half; ++i) {
            const float c = hcos[(size_t) pos[(size_t) r] * half + i];
            const float s = hsin[(size_t) pos[(size_t) r] * half + i];
            const float a = xr[i], b = xr[half + i];
            orow[i] = a * c - b * s;
            orow[half + i] = a * s + b * c;
        }
    }

    float *d_x = nullptr, *d_out = nullptr, *d_cos = nullptr, *d_sin = nullptr;
    int* d_pos = nullptr;
    check(cudaMalloc(&d_x, x.size() * sizeof(float)), "malloc x");
    check(cudaMalloc(&d_out, ref.size() * sizeof(float)), "malloc out");
    check(cudaMalloc(&d_cos, hcos.size() * sizeof(float)), "malloc cos");
    check(cudaMalloc(&d_sin, hsin.size() * sizeof(float)), "malloc sin");
    check(cudaMalloc(&d_pos, pos.size() * sizeof(int)), "malloc pos");
    check(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");
    check(cudaMemcpy(d_cos, hcos.data(), hcos.size() * sizeof(float), cudaMemcpyHostToDevice), "copy cos");
    check(cudaMemcpy(d_sin, hsin.data(), hsin.size() * sizeof(float), cudaMemcpyHostToDevice), "copy sin");
    check(cudaMemcpy(d_pos, pos.data(), pos.size() * sizeof(int), cudaMemcpyHostToDevice), "copy pos");
    strata::kernels::rope_neox_apply(d_x, d_out, rows, head_dim, n_rot, d_cos, d_sin, d_pos, nullptr);
    std::vector<float> got(ref.size());
    check(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "back");

    long long rot_bad = 0;
    double worst = 0.0;
    long long first_bad = -1;
    std::vector<double> row_scale((size_t) rows, 0.0);
    for (int r = 0; r < rows; ++r) {
        double m = 0;
        for (int d = 0; d < head_dim; ++d) m = std::max(m, (double) std::fabs(x[(size_t) r * head_dim + d]));
        row_scale[(size_t) r] = m > 1e-30 ? m : 1e-30;
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = got[i];
        const double rel = std::fabs(a - b) / row_scale[i / (size_t) head_dim];
        if (!(rel <= worst)) worst = rel;
        if (!(rel <= 1e-6)) { if (first_bad < 0) first_bad = (long long) i; ++rot_bad; }
    }
    std::printf("  rope rotation vs host reference   %s (%lld of %zu over 1e-6, worst rel %.3e)\n",
                rot_bad ? "*** WRONG ***" : "agrees", rot_bad, ref.size(), worst);
    if (first_bad >= 0) std::printf("    first over-tolerance at element %lld\n", first_bad);
    bad += (int) rot_bad;

    {
        std::vector<float> e((size_t) head_dim, 0.0f);
        e[0] = 1.0f;
        std::vector<float> o((size_t) head_dim, 0.0f);
        check(cudaMemcpy(d_x, e.data(), e.size() * sizeof(float), cudaMemcpyHostToDevice), "copy e");
        int p7 = 7;
        check(cudaMemcpy(d_pos, &p7, sizeof(int), cudaMemcpyHostToDevice), "copy p7");
        strata::kernels::rope_neox_apply(d_x, d_out, 1, head_dim, n_rot, d_cos, d_sin, d_pos, nullptr);
        check(cudaMemcpy(o.data(), d_out, o.size() * sizeof(float), cudaMemcpyDeviceToHost), "back e");
        int moved[4] = {0, 0, 0, 0};
        const float* chk[4] = {&e[0], &e[1], &e[half], &e[half + 1]};
        (void) chk;
        moved[0] = (o[0] != 0.0f || o[half] != 0.0f) ? 1 : 0;
        const bool adjacent_moved = (o[1] != 0.0f);
        const bool neox_moved = (o[half] != 0.0f);
        std::printf("  pairing: dim 0 set -> NEOX moves dim %d (o[half]=%.6f), adjacent would move dim 1 "
                    "(o[1]=%.6f)   %s\n", half, (double) o[half], (double) o[1],
                    (neox_moved && !adjacent_moved) ? "NEOX confirmed" : "*** WRONG CONVENTION ***");
        if (!(neox_moved && !adjacent_moved)) ++bad;
    }

    {
        std::vector<float> nc((size_t) max_pos * half), ns((size_t) max_pos * half);
        strata::kernels::RopeScaling none;
        none.freq_base = theta;
        strata::kernels::build_rope_table(n_rot, none, max_pos, nc.data(), ns.data());
        const long long none_bad =
            (long long) (std::memcmp(nc.data(), hcos.data(), nc.size() * 4) != 0) +
            (long long) (std::memcmp(ns.data(), hsin.data(), ns.size() * 4) != 0);
        std::printf("  scaled table, None vs unscaled builder  %s\n", none_bad ? "*** WRONG ***" : "bit-identical");
        bad += (int) none_bad;

        strata::kernels::RopeScaling lin;
        lin.type = strata::kernels::RopeScalingType::Linear;
        lin.freq_base = theta;
        lin.factor = 4.0;
        std::vector<float> lc((size_t) max_pos * half), ls((size_t) max_pos * half);
        strata::kernels::build_rope_table(n_rot, lin, max_pos, lc.data(), ls.data());
        long long lin_bad = 0;
        for (int p = 0; p < max_pos; ++p) {
            for (int i = 0; i < half; ++i) {
                const double inv = std::pow(theta, -2.0 * (double) i / (double) n_rot);
                const double ang = (double) p * inv / 4.0;
                const float rc = (float) std::cos(ang), rs = (float) std::sin(ang);
                if (std::memcmp(&rc, &lc[(size_t) p * half + i], 4) != 0) ++lin_bad;
                if (std::memcmp(&rs, &ls[(size_t) p * half + i], 4) != 0) ++lin_bad;
            }
        }
        std::printf("  scaled table, linear factor 4          %s (%lld of %d entries differ)\n",
                    lin_bad ? "*** WRONG ***" : "bit-exact", lin_bad, max_pos * half * 2);
        bad += (int) lin_bad;

        std::vector<float> wc((size_t) 4 * max_pos * half), ws((size_t) 4 * max_pos * half);
        strata::kernels::build_rope_table(n_rot, lin, 4 * max_pos, wc.data(), ws.data());
        long long equiv_bad = 0;
        for (int p = 0; p < 4 * max_pos; p += 4) {
            for (int i = 0; i < half; ++i) {
                if (std::memcmp(&wc[(size_t) p * half + i], &hcos[(size_t) (p / 4) * half + i], 4) != 0) ++equiv_bad;
                if (std::memcmp(&ws[(size_t) p * half + i], &hsin[(size_t) (p / 4) * half + i], 4) != 0) ++equiv_bad;
            }
        }
        std::printf("  linear(4) @ p == none @ p/4            %s (%lld of %d rows differ)\n",
                    equiv_bad ? "*** WRONG ***" : "bit-identical", equiv_bad, max_pos);
        bad += (int) equiv_bad;

        strata::kernels::RopeScaling yarn;
        yarn.type = strata::kernels::RopeScalingType::YaRN;
        yarn.freq_base = theta;
        yarn.factor = 4.0;
        yarn.ext_factor = 1.0;
        std::vector<float> yc((size_t) max_pos * half), ys((size_t) max_pos * half);
        strata::kernels::build_rope_table(n_rot, yarn, max_pos, yc.data(), ys.data());
        const double fs = yarn.freq_scale();
        const double ms = yarn.mscale();
        double cd[2];
        yarn.corr_dims(n_rot, cd);
        long long yarn_bad = 0;
        for (int p = 0; p < max_pos; ++p) {
            for (int i = 0; i < half; ++i) {
                const double inv = std::pow(theta, -2.0 * (double) i / (double) n_rot);
                const double extrap = (double) p * inv;
                const double interp = fs * extrap;
                const double ramp = (double) strata::kernels::rope_yarn_ramp((float) cd[0], (float) cd[1], i) *
                                    yarn.ext_factor;
                const double ang = interp * (1.0 - ramp) + extrap * ramp;
                const float rc = (float) (std::cos(ang) * ms), rs = (float) (std::sin(ang) * ms);
                if (std::memcmp(&rc, &yc[(size_t) p * half + i], 4) != 0) ++yarn_bad;
                if (std::memcmp(&rs, &ys[(size_t) p * half + i], 4) != 0) ++yarn_bad;
            }
        }
        std::printf("  scaled table, yarn factor 4            %s (%lld of %d entries differ)\n",
                    yarn_bad ? "*** WRONG ***" : "bit-exact", yarn_bad, max_pos * half * 2);
        bad += (int) yarn_bad;

        {
            const float msv = (float) ms;
            const bool zero_ok = std::memcmp(&msv, &yc[0], 4) == 0 && ys[0] == 0.0f;
            const int far = max_pos - 1;
            const double inv_f = 1.0;
            const double extrap_f = (double) far * inv_f, interp_f = fs * extrap_f;
            const double inv_l = std::pow(theta, -2.0 * (double) (half - 1) / (double) n_rot);
            const double extrap_l = (double) far * inv_l, interp_l = fs * extrap_l;
            const float ef = (float) (std::cos(interp_f * (1.0 - 1.0) + extrap_f * 1.0) * ms);
            const float itf = (float) (std::cos(interp_f * (1.0 - 0.0) + extrap_f * 0.0) * ms);
            const float sl_e = (float) (std::sin(interp_l * (1.0 - 1.0) + extrap_l * 1.0) * ms);
            const float sl_i = (float) (std::sin(interp_l * (1.0 - 0.0) + extrap_l * 0.0) * ms);
            const float got_f = yc[(size_t) far * half], got_l = ys[(size_t) far * half + (half - 1)];
            const bool first_extrapolates = std::memcmp(&got_f, &ef, 4) == 0;
            const bool last_interpolates = std::memcmp(&got_l, &sl_i, 4) == 0;
            const bool distinguishable = std::fabs((double) ef - (double) itf) > 1e-3 &&
                                         std::fabs((double) sl_e - (double) sl_i) > 1e-8;
            std::printf("  yarn structure: cos_tab[0]==mscale %.4f, first pair extrapolates, last interpolates   "
                        "%s\n", (double) msv,
                        zero_ok && first_extrapolates && last_interpolates && distinguishable
                            ? "confirmed"
                            : "*** WRONG ***");
            if (!(zero_ok && first_extrapolates && last_interpolates && distinguishable)) ++bad;
        }

        {
            strata::kernels::RopeScaling lin2;
            lin2.type = strata::kernels::RopeScalingType::Linear;
            lin2.freq_base = theta;
            lin2.factor = 2.0;
            std::vector<float> l2c((size_t) 101 * half), l2s((size_t) 101 * half);
            strata::kernels::build_rope_table(n_rot, lin2, 101, l2c.data(), l2s.data());
            const float c_none = (float) std::cos(100.0);
            const float c_lin = l2c[(size_t) 100 * half];
            const bool sees = std::fabs((double) c_none - (double) c_lin) > 1e-3;
            std::printf("  observability: none vs linear(2) at position 100   %s (|%.4f - %.4f|)\n",
                        sees ? "visible" : "*** VACUUM ***", (double) c_none, (double) c_lin);
            if (!sees) ++bad;
        }

        std::vector<float> ref2(x.size());
        for (int r = 0; r < rows; ++r) {
            const float* xr = &x[(size_t) r * head_dim];
            float* orow = &ref2[(size_t) r * head_dim];
            for (int d = 0; d < head_dim; ++d) orow[d] = xr[d];
            for (int i = 0; i < half; ++i) {
                float c = yc[(size_t) pos[(size_t) r] * half + i], s = ys[(size_t) pos[(size_t) r] * half + i];
                strata::kernels::rope_neox_pair(xr[i], xr[half + i], c, s, orow[i], orow[half + i]);
            }
        }
        check(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");
        check(cudaMemcpy(d_cos, yc.data(), yc.size() * sizeof(float), cudaMemcpyHostToDevice), "copy ycos");
        check(cudaMemcpy(d_sin, ys.data(), ys.size() * sizeof(float), cudaMemcpyHostToDevice), "copy ysin");
        check(cudaMemcpy(d_pos, pos.data(), pos.size() * sizeof(int), cudaMemcpyHostToDevice), "copy pos");
        strata::kernels::rope_neox_apply(d_x, d_out, rows, head_dim, n_rot, d_cos, d_sin, d_pos, nullptr);
        std::vector<float> got2(ref2.size());
        check(cudaMemcpy(got2.data(), d_out, got2.size() * sizeof(float), cudaMemcpyDeviceToHost), "back");
        long long rot2_bad = 0;
        double worst2 = 0.0;
        for (size_t i = 0; i < ref2.size(); ++i) {
            const double a = ref2[i], b = got2[i];
            const double rel = std::fabs(a - b) / row_scale[i / (size_t) head_dim];
            worst2 = std::max(worst2, rel);
            if (!(rel <= 1e-6)) ++rot2_bad;
        }
        std::printf("  rope rotation over the yarn table      %s (%lld of %zu over 1e-6, worst rel %.3e)\n",
                    rot2_bad ? "*** WRONG ***" : "agrees", rot2_bad, ref2.size(), worst2);
        bad += (int) rot2_bad;
    }

    {
        const int npos = 2048;
        strata::kernels::RopeScaling yarn;
        yarn.type = strata::kernels::RopeScalingType::YaRN;
        yarn.factor = 2.0;
        yarn.ext_factor = 1.0;
        std::vector<float> sc((size_t) npos * half), ss((size_t) npos * half);
        strata::kernels::build_rope_table(n_rot, yarn, npos, sc.data(), ss.data());
        std::mt19937 rng2(23);
        std::normal_distribution<float> gauss2(0.0f, 1.0f);
        const int nrows = 24 * 16;
        std::vector<float> x2((size_t) nrows * head_dim);
        for (auto& v : x2) v = gauss2(rng2);
        std::vector<int> pos2((size_t) nrows);
        for (int r = 0; r < nrows; ++r) pos2[(size_t) r] = (r * 127) % npos;

        float *d_x2 = nullptr, *d_t2 = nullptr, *d_n2 = nullptr, *d_c2 = nullptr, *d_s2 = nullptr;
        int* d_p2 = nullptr;
        check(cudaMalloc(&d_x2, x2.size() * sizeof(float)), "malloc x2");
        check(cudaMalloc(&d_t2, x2.size() * sizeof(float)), "malloc t2");
        check(cudaMalloc(&d_n2, x2.size() * sizeof(float)), "malloc n2");
        check(cudaMalloc(&d_c2, sc.size() * sizeof(float)), "malloc c2");
        check(cudaMalloc(&d_s2, ss.size() * sizeof(float)), "malloc s2");
        check(cudaMalloc(&d_p2, pos2.size() * sizeof(int)), "malloc p2");
        check(cudaMemcpy(d_x2, x2.data(), x2.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x2");
        check(cudaMemcpy(d_c2, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice), "copy c2");
        check(cudaMemcpy(d_s2, ss.data(), ss.size() * sizeof(float), cudaMemcpyHostToDevice), "copy s2");
        check(cudaMemcpy(d_p2, pos2.data(), pos2.size() * sizeof(int), cudaMemcpyHostToDevice), "copy p2");
        cudaStream_t cs5 = nullptr;
        check(cudaStreamCreate(&cs5), "stream5");
        strata::kernels::rope_neox_apply(d_x2, d_t2, nrows, head_dim, n_rot, d_c2, d_s2, d_p2, nullptr);
        strata::kernels::native_rope_apply(d_x2, d_n2, nrows, head_dim, n_rot, yarn, d_p2, cs5);
        check(cudaStreamSynchronize(cs5), "sync5");
        std::vector<float> got_t(x2.size()), got_n(x2.size());
        check(cudaMemcpy(got_t.data(), d_t2, got_t.size() * sizeof(float), cudaMemcpyDeviceToHost), "back t2");
        check(cudaMemcpy(got_n.data(), d_n2, got_n.size() * sizeof(float), cudaMemcpyDeviceToHost), "back n2");
        long long agree_bad = 0;
        double worst = 0.0;
        for (int r = 0; r < nrows; ++r) {
            double m = 0;
            for (int d = 0; d < head_dim; ++d) m = std::max(m, (double) std::fabs(x2[(size_t) r * head_dim + d]));
            const double scale = m > 1e-30 ? m : 1e-30;
            for (int d = 0; d < head_dim; ++d) {
                const double rel = std::fabs((double) got_t[(size_t) r * head_dim + d] -
                                             (double) got_n[(size_t) r * head_dim + d]) / scale;
                worst = std::max(worst, rel);
                if (!(rel <= 3e-3)) ++agree_bad;
            }
        }
        std::printf("  native path vs table path, yarn factor 2   %s (%lld of %d over 3e-3, worst rel %.3e)\n",
                    agree_bad ? "*** WRONG ***" : "agrees", agree_bad, nrows * head_dim, worst);
        bad += (int) agree_bad;

        strata::kernels::RopeScaling none5;
        strata::kernels::native_rope_apply(d_x2, d_n2, nrows, head_dim, n_rot, none5, d_p2, cs5);
        check(cudaStreamSynchronize(cs5), "sync5b");
        check(cudaMemcpy(got_n.data(), d_n2, got_n.size() * sizeof(float), cudaMemcpyDeviceToHost), "back n2b");
        std::vector<float> nc5((size_t) npos * half), ns5((size_t) npos * half);
        strata::kernels::build_rope_table(n_rot, none5, npos, nc5.data(), ns5.data());
        check(cudaMemcpy(d_c2, nc5.data(), nc5.size() * sizeof(float), cudaMemcpyHostToDevice), "copy c2b");
        check(cudaMemcpy(d_s2, ns5.data(), ns5.size() * sizeof(float), cudaMemcpyHostToDevice), "copy s2b");
        strata::kernels::rope_neox_apply(d_x2, d_t2, nrows, head_dim, n_rot, d_c2, d_s2, d_p2, nullptr);
        check(cudaMemcpy(got_t.data(), d_t2, got_t.size() * sizeof(float), cudaMemcpyDeviceToHost), "back t2b");
        long long none_bad5 = 0;
        double worst5 = 0.0;
        for (int r = 0; r < nrows; ++r) {
            double m = 0;
            for (int d = 0; d < head_dim; ++d) m = std::max(m, (double) std::fabs(x2[(size_t) r * head_dim + d]));
            const double scale = m > 1e-30 ? m : 1e-30;
            for (int d = 0; d < head_dim; ++d) {
                const double rel = std::fabs((double) got_t[(size_t) r * head_dim + d] -
                                             (double) got_n[(size_t) r * head_dim + d]) / scale;
                worst5 = std::max(worst5, rel);
                if (!(rel <= 3e-3)) ++none_bad5;
            }
        }
        std::printf("  native path vs table path, none            %s (%lld of %d over 3e-3, worst rel %.3e)\n",
                    none_bad5 ? "*** WRONG ***" : "agrees", none_bad5, nrows * head_dim, worst5);
        bad += (int) none_bad5;

        const bool run6 = strata::kernels::native_norm_rope_usable(256, 64);
        if (!run6)
            std::printf("  native_qsa_rms_norm_rope                   SKIPPED (the fused kernel is not enabled on this build)\n");
        for (int hd6 : {128, 256}) {
            if (!run6) break;
            const int nr6 = 64;
            const int rows6 = 96;
            std::vector<float> x6_strided((size_t) rows6 * 2 * hd6);
            std::vector<float> gamma6((size_t) hd6);
            std::vector<int> pos6((size_t) rows6);
            for (auto& v : x6_strided) v = gauss2(rng2);
            for (auto& g : gamma6) g = 0.5f + std::fabs(gauss2(rng2));
            for (int r = 0; r < rows6; ++r) pos6[(size_t) r] = (r * 53 + 1) % npos;

            float *d_xs6 = nullptr, *d_g6 = nullptr, *d_ref6 = nullptr, *d_fus6 = nullptr;
            int* d_pos6 = nullptr;
            check(cudaMalloc(&d_xs6, x6_strided.size() * sizeof(float)), "malloc xs6");
            check(cudaMalloc(&d_g6, gamma6.size() * sizeof(float)), "malloc g6");
            check(cudaMalloc(&d_ref6, (size_t) rows6 * hd6 * sizeof(float)), "malloc ref6");
            check(cudaMalloc(&d_fus6, (size_t) rows6 * hd6 * sizeof(float)), "malloc fus6");
            check(cudaMalloc(&d_pos6, pos6.size() * sizeof(int)), "malloc pos6");
            check(cudaMemcpy(d_xs6, x6_strided.data(), x6_strided.size() * sizeof(float), cudaMemcpyHostToDevice), "copy xs6");
            check(cudaMemcpy(d_g6, gamma6.data(), gamma6.size() * sizeof(float), cudaMemcpyHostToDevice), "copy g6");
            check(cudaMemcpy(d_pos6, pos6.data(), pos6.size() * sizeof(int), cudaMemcpyHostToDevice), "copy pos6");

            long long fbad = 0;
            for (const auto& sc6 : {none5, yarn}) {
                check(cudaMemcpy2DAsync(d_ref6, (size_t) hd6 * sizeof(float), d_xs6, (size_t) 2 * hd6 * sizeof(float),
                                        (size_t) hd6 * sizeof(float), (size_t) rows6, cudaMemcpyDeviceToDevice, cs5),
                      "split6");
                strata::kernels::native_qsa_rms_norm_weighted(d_ref6, d_g6, d_ref6, hd6, rows6, 1e-6f, cs5);
                strata::kernels::native_rope_apply(d_ref6, d_ref6, rows6, hd6, nr6, sc6, d_pos6, cs5);

                strata::kernels::native_qsa_rms_norm_rope(d_xs6, 2 * hd6, d_g6, d_fus6, rows6, hd6, nr6, 1e-6f, sc6,
                                                          d_pos6, cs5);
                check(cudaStreamSynchronize(cs5), "sync6a");
                std::vector<float> href((size_t) rows6 * hd6), hfus((size_t) rows6 * hd6);
                check(cudaMemcpy(href.data(), d_ref6, href.size() * sizeof(float), cudaMemcpyDeviceToHost), "back ref6a");
                check(cudaMemcpy(hfus.data(), d_fus6, hfus.size() * sizeof(float), cudaMemcpyDeviceToHost), "back fus6a");
                for (size_t i = 0; i < href.size(); ++i) {
                    if (std::memcmp(&href[i], &hfus[i], 4) != 0) ++fbad;
                }

                check(cudaMemcpy2DAsync(d_ref6, (size_t) hd6 * sizeof(float), d_xs6, (size_t) 2 * hd6 * sizeof(float),
                                        (size_t) hd6 * sizeof(float), (size_t) rows6, cudaMemcpyDeviceToDevice, cs5),
                      "contig6_ref");
                check(cudaMemcpy(d_fus6, d_ref6, (size_t) rows6 * hd6 * sizeof(float), cudaMemcpyDeviceToDevice),
                      "contig6_fus");
                strata::kernels::native_qsa_rms_norm_weighted(d_ref6, d_g6, d_ref6, hd6, rows6, 1e-6f, cs5);
                strata::kernels::native_rope_apply(d_ref6, d_ref6, rows6, hd6, nr6, sc6, d_pos6, cs5);
                strata::kernels::native_qsa_rms_norm_rope(d_fus6, hd6, d_g6, d_fus6, rows6, hd6, nr6, 1e-6f, sc6,
                                                          d_pos6, cs5);
                check(cudaStreamSynchronize(cs5), "sync6b");
                check(cudaMemcpy(href.data(), d_ref6, href.size() * sizeof(float), cudaMemcpyDeviceToHost), "back ref6b");
                check(cudaMemcpy(hfus.data(), d_fus6, hfus.size() * sizeof(float), cudaMemcpyDeviceToHost), "back fus6b");
                for (size_t i = 0; i < href.size(); ++i) {
                    if (std::memcmp(&href[i], &hfus[i], 4) != 0) ++fbad;
                }
            }
            std::printf("  native_qsa_rms_norm_rope hd=%3d nr=%2d      %s (%lld of %d elements differ)\n",
                        hd6, nr6, fbad ? "*** WRONG ***" : "bit-identical", fbad, rows6 * hd6 * 4);
            bad += (int) fbad;
            cudaFree(d_xs6);
            cudaFree(d_g6);
            cudaFree(d_ref6);
            cudaFree(d_fus6);
            cudaFree(d_pos6);
        }
    }

    std::printf("\nrope: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("rope_parity OK\n");
    return 0;
}
