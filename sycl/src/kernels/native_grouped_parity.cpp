#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/kernels/iq_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace strata::kernels {
void native_expert_set_kq_split(bool on);
}
namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(dpct::err0 e, const char *what) {
}

template<typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(DPCT_CHECK_ERROR(p = (T *)sycl::malloc_device(
                            n * sizeof(T) + 256, dpct::get_in_order_queue())),
       "malloc");
    ck(DPCT_CHECK_ERROR(
           (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memset(p, 0, n * sizeof(T) + 256).wait()),
       "memset");
    return p;
}

const char* name_of(int t) {
    switch (t) {
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 42: return "Q2_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        default: return "?";
    }
}
int block_values(int t) { return t == 20 || t == 7 || t == 8 ? 32 : t == 42 ? 64 : 256; }

std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        if (t == 29) {
            const uint8_t nib = (uint8_t) ((sgn(rng) ? 0x8 : 0x0) | (1 + (byte(rng) & 1)));
            w[o + 55] = (uint8_t) ((w[o + 55] & 0x0F) | (nib << 4));
        } else {
            const int e = (t == 12 || t == 13) ? 1 + ex(rng) % 4 : ex(rng);
            const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (e << 10) | man(rng));
            std::memcpy(&w[o + (t == 14 ? 208 : 0)], &h, 2);
            if (t == 12 || t == 13 || t == 7) {
                const int em = (t == 7) ? ex(rng) : 1 + ex(rng) % 4;
                const uint16_t m = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (em << 10) | man(rng));
                std::memcpy(&w[o + 2], &m, 2);
            }
        }
    }
    return w;
}

struct Setup {
    k::NativeExpertLayout L;
    int T = 0, K = 0, cap = 0, n_blobs = 0;
    size_t slot = 0;
    uint8_t* blobs = nullptr;
    uint8_t* xq = nullptr;
    uint8_t* scr = nullptr;
    size_t scr_bytes = 0;
    float* out = nullptr;
    size_t out_floats = 0;
    unsigned long long* ptr = nullptr;
    int32_t *start = nullptr, *n = nullptr, *dst = nullptr, *tok = nullptr;
    std::vector<std::vector<uint8_t>> hb;
    std::vector<uint8_t> h_xq;
    std::vector<int> h_blob;
    std::vector<int32_t> h_start, h_tok, h_dst;

    Setup(int gu, int dt, int64_t H, int64_t FF, int tokens, int k_per_token,
          int blobs_n, std::mt19937 &rng, dpct::queue_ptr s) {
        L = k::native_expert_layout(gu, dt, H, FF);
        T = tokens; K = k_per_token; cap = T * K; n_blobs = blobs_n;
        slot = (L.bytes + 255) & ~(size_t) 255;
        blobs = dalloc<uint8_t>(slot * (size_t) n_blobs);
        for (int b = 0; b < n_blobs; ++b) {
            auto blob = random_rows(gu, 2 * FF, H, rng);
            const auto down = random_rows(dt, H, FF, rng);
            blob.insert(blob.end(), down.begin(), down.end());
            hb.push_back(blob);
            if (blob.size() != L.bytes) { std::fprintf(stderr, "blob %zu != %zu bytes\n", blob.size(), L.bytes); std::exit(2); }
            ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                   blobs + slot * (size_t)b, blob.data(), blob.size()).wait()),
               "blob");
        }
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) T * H);
        for (auto& v : x) v = nd(rng);
        float* dx = dalloc<float>(x.size());
        ck(DPCT_CHECK_ERROR(
               (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(dx, x.data(), x.size() * 4).wait()),
           "x");
        xq = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
        k::quantize_q8_1_rows(dx, T, H, xq, s);
        h_xq.resize((size_t) T * (H / 32) * 36);
        s->memcpy(h_xq.data(), xq, h_xq.size()).wait();
        ck(DPCT_CHECK_ERROR(s->wait()), "quantize");
        sycl::free(dx, dpct::get_in_order_queue());
        scr_bytes = k::native_expert_scratch_bytes(cap, FF);
        scr = dalloc<uint8_t>(scr_bytes);
        out_floats = (size_t) cap * H;
        out = dalloc<float>(out_floats);
        ptr = dalloc<unsigned long long>(cap);
        start = dalloc<int32_t>(cap + 1);
        n = dalloc<int32_t>(1);
        dst = dalloc<int32_t>(cap);
        tok = dalloc<int32_t>(cap);
    }
    ~Setup() {
        sycl::free(blobs, dpct::get_in_order_queue());
            sycl::free(xq, dpct::get_in_order_queue());
            sycl::free(scr, dpct::get_in_order_queue());
            sycl::free(out, dpct::get_in_order_queue());
        sycl::free(ptr, dpct::get_in_order_queue());
            sycl::free(start, dpct::get_in_order_queue());
            sycl::free(n, dpct::get_in_order_queue());
            sycl::free(dst, dpct::get_in_order_queue());
            sycl::free(tok, dpct::get_in_order_queue());
    }
    int plan(int groups, int base, std::mt19937& rng) {
        std::uniform_int_distribution<int> size(1, T);
        std::vector<int> sizes;
        int used = base;
        for (int g = 0; g < groups; ++g) {
            const int m = std::min(size(rng), cap - used);
            if (m <= 0) break;
            sizes.push_back(m);
            used += m;
        }
        return plan_sizes(sizes, base, rng);
    }
    int plan_sizes(const std::vector<int>& sizes, int base, std::mt19937& rng) {
        std::uniform_int_distribution<int> tk(0, T - 1);
        std::vector<int> order(n_blobs);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<unsigned long long> p;
        std::vector<int32_t> st(1, base), tk_v, ds(cap);
        h_blob.clear();
        for (const int m : sizes) {
            h_blob.push_back(order[p.size() % order.size()]);
            p.push_back((unsigned long long) (blobs + slot * (size_t) order[p.size() % order.size()]));
            st.push_back(st.back() + m);
        }
        if (st.back() > cap) { std::fprintf(stderr, "plan: %d entries > cap %d\n", st.back(), cap); std::exit(2); }
        const int ng = (int) p.size();
        std::iota(ds.begin(), ds.end(), 0);
        std::shuffle(ds.begin(), ds.end(), rng);
        for (int e = 0; e < cap; ++e) tk_v.push_back(tk(rng));
        h_start = st; h_tok = tk_v; h_dst = ds;
        if (ng) ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                       ptr, p.data(), p.size() * 8).wait()),
                   "ptr");
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(start, st.data(),
                                                              st.size() * 4).wait()),
           "start");
        ck(DPCT_CHECK_ERROR(
               (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(n, &ng, 4).wait()),
           "n");
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(dst, ds.data(),
                                                              ds.size() * 4).wait()),
           "dst");
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(tok, tk_v.data(),
                                                              tk_v.size() * 4).wait()),
           "tok");
        return ng;
    }
    void call(int64_t grid_groups, dpct::queue_ptr s) {
        k::native_expert_grouped(L, ptr, start, n, dst, tok, cap, cap, xq, scr, out, s, grid_groups);
    }
    std::vector<uint32_t> result(bool v1, int64_t grid_groups, int junk,
                                 dpct::queue_ptr s) {
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memset(out, 0xFF, out_floats * 4)
                                .wait()),
           "memset");
        ck(DPCT_CHECK_ERROR(
               (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memset(scr, junk, scr_bytes).wait()),
           "memset");
        k::native_grouped_set_v1(v1);
        call(grid_groups, s);
        k::native_grouped_set_v1(false);
        ck(DPCT_CHECK_ERROR(s->wait()), "sync");
        std::vector<uint32_t> o(out_floats);
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(o.data(), out, o.size() * 4)
                                .wait()),
           "out");
        return o;
    }
};

void check(int gu, int dt, int64_t H, int64_t FF, dpct::queue_ptr s,
           std::mt19937 &rng) {
    Setup S(gu, dt, H, FF, 6, 4, 9, rng, s);
    int calls = 0, bad = 0;
    size_t written = 0;
    for (const int base : {0, 7}) {
        for (const int groups : {0, 1, 2, 3, 5, 8, 24}) {
            const int ng = S.plan(groups, base, rng);
            const auto ref = S.result(true, 0, 0x00, s);
            size_t w = 0;
            for (const uint32_t v : ref) w += v != 0xFFFFFFFFu;
            written += w;
            for (const int64_t gy : {(int64_t) 0, (int64_t) 1, (int64_t) 2, (int64_t) 3, (int64_t) 4, (int64_t) S.cap + 3}) {
                const auto got = S.result(false, gy, (calls & 1) ? 0x7F : 0x00, s);
                ++calls;
                size_t diff = 0;
                for (size_t i = 0; i < ref.size(); ++i) diff += ref[i] != got[i];
                if (diff) {
                    std::printf("  %-8s/%-7s base %d, %d groups, grid_groups %lld: %zu of %zu floats differ  FAIL\n",
                                name_of(gu), name_of(dt), base, ng, (long long) gy, diff, ref.size());
                    ++bad;
                }
            }
        }
    }
    std::printf("%-8s/%-7s %5lld x %4lld  %d calls: %s (%zu output floats written in all)\n", name_of(gu), name_of(dt),
                (long long) H, (long long) FF, calls, bad ? "FAIL" : "bitwise equal to v1", written);
    if (written == 0) { std::printf("  nothing was written: the check checked nothing  FAIL\n"); ++bad; }
    g_fail += bad;
}

float h2f(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return (float) sycl::bit_cast<sycl::half>(h);
}
void dq_block(int t, const uint8_t* b, float* y) {
    switch (t) {
        case 8: {
            const float d = h2f(b);
            for (int i = 0; i < 32; ++i) y[i] = d * (float) (int8_t) b[2 + i];
            break;
        }
        case 7: {
            const float d = h2f(b), m = h2f(b + 2);
            uint32_t qh;
            std::memcpy(&qh, b + 4, 4);
            const uint8_t* qs = b + 8;
            for (int j = 0; j < 16; ++j) {
                const uint8_t xh0 = ((qh >> j) << 4) & 0x10, xh1 = ((qh >> (j + 12))) & 0x10;
                y[j] = (float) ((qs[j] & 0x0F) | xh0) * d + m;
                y[j + 16] = (float) ((qs[j] >> 4) | xh1) * d + m;
            }
            break;
        }
        case 12: case 13: {
            const float d = h2f(b), dmin = h2f(b + 2);
            const uint8_t* sc = b + 4;
            const uint8_t* qh = b + 16;
            const uint8_t* ql = t == 12 ? b + 16 : b + 48;
            auto smk = [&](int j, uint8_t& s, uint8_t& m) {
                if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
                else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
            };
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s, m;
                smk(is, s, m);
                const float d1 = d * s, m1 = dmin * m;
                smk(is + 1, s, m);
                const float d2 = d * s, m2 = dmin * m;
                for (int l = 0; l < 32; ++l)
                    *y++ = d1 * (float) ((ql[l] & 0xF) + (t == 13 && (qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l)
                    *y++ = d2 * (float) ((ql[l] >> 4) + (t == 13 && (qh[l] & u2) ? 16 : 0)) - m2;
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
            break;
        }
        case 14: {
            const uint8_t* ql = b;
            const uint8_t* qh = b + 128;
            const int8_t* sc = (const int8_t*) (b + 192);
            const float d = h2f(b + 208);
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = (int8_t) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int8_t) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l] = d * sc[is] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
            break;
        }
        default: std::fprintf(stderr, "dq_block: type %d\n", t); std::exit(2);
    }
}
std::vector<float> dq_rows(int t, const uint8_t* w, int64_t rows, int64_t n) {
    const int bv = block_values(t);
    const size_t bs = k::iq_row_bytes(t, bv);
    std::vector<float> y((size_t) rows * n);
    for (size_t b = 0; b < y.size() / bv; ++b) dq_block(t, w + b * bs, &y[b * bv]);
    return y;
}
std::vector<float> reference(const Setup& S) {
    const int64_t H = S.L.n_embd, FF = S.L.n_ff;
    std::vector<float> ref(S.out_floats, std::nanf(""));
    std::vector<float> x(H);
    for (size_t g = 0; g + 1 < S.h_start.size(); ++g) {
        const auto& blob = S.hb[S.h_blob[g]];
        const auto G = dq_rows(S.L.gu_type, blob.data(), FF, H);
        const auto U = dq_rows(S.L.gu_type, blob.data() + S.L.up_off, FF, H);
        const auto D = dq_rows(S.L.d_type, blob.data() + S.L.down_off, H, FF);
        for (int e = S.h_start[g]; e < S.h_start[g + 1]; ++e) {
            const uint8_t* xb = &S.h_xq[(size_t) S.h_tok[e] * (H / 32) * 36];
            for (int64_t i = 0; i < H; ++i) x[i] = h2f(xb + (i / 32) * 36) * (float) (int8_t) xb[(i / 32) * 36 + 4 + i % 32];
            std::vector<float> h(FF);
            for (int64_t r = 0; r < FF; ++r) {
                double gs = 0, us = 0;
                for (int64_t i = 0; i < H; ++i) { gs += (double) G[r * H + i] * x[i]; us += (double) U[r * H + i] * x[i]; }
                h[r] = (float) (gs / (1.0 + std::exp(-gs)) * us);
            }
            for (int64_t r = 0; r < H; ++r) {
                double s = 0;
                for (int64_t i = 0; i < FF; ++i) s += (double) D[r * FF + i] * h[i];
                ref[(size_t) S.h_dst[e] * H + r] = (float) s;
            }
        }
    }
    return ref;
}
void check_kq(int gu, int dt, int64_t H, int64_t FF, dpct::queue_ptr s, std::mt19937& rng) {
    Setup S(gu, dt, H, FF, 6, 4, 9, rng, s);
    int calls = 0, bad = 0;
    double worst = 0;
    for (const int groups : {1, 2, 3, 5, 8}) {
        const int ng = S.plan(groups, 0, rng);
        k::native_expert_set_kq_split(false);
        const auto a = S.result(false, 0, 0x00, s);
        k::native_expert_set_kq_split(true);
        const auto b = S.result(false, 0, 0x7F, s);
        ++calls;
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
        if (diff) {
            std::printf("  %-6s/%-6s %d groups: split vs per-entry: %zu of %zu floats differ  FAIL\n", name_of(gu), name_of(dt),
                        ng, diff, a.size());
            ++bad;
        }
        const auto ref = reference(S);
        double amax = 0, emax = 0;
        size_t n = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (std::isnan(ref[i])) continue;
            float g;
            std::memcpy(&g, &b[i], 4);
            amax = std::max(amax, (double) std::fabs(ref[i]));
            emax = std::max(emax, (double) std::fabs(g - ref[i]));
            ++n;
        }
        const double rel = amax > 0 ? emax / amax : 1.0;
        worst = std::max(worst, rel);
        if (n == 0 || !(rel < 3e-2)) {
            std::printf("  %-6s/%-6s %d groups: GPU vs CPU reference: max err %.3g of %.3g (%zu values)  FAIL\n", name_of(gu),
                        name_of(dt), ng, emax, amax, n);
            ++bad;
        }
    }
    std::printf("%-6s/%-6s %5lld x %4lld  %d calls: split %s, CPU reference worst %.2e of the largest output\n", name_of(gu),
                name_of(dt), (long long) H, (long long) FF, calls, bad ? "FAIL" : "bitwise equal to per-entry", worst);
    g_fail += bad;
}

struct Layers {
    uint8_t* arena = nullptr;
    std::vector<unsigned long long*> ptr;
    Layers(Setup& S, int ng) {
        const int per = std::max(ng, 1);
        arena = dalloc<uint8_t>(S.slot * (size_t) (48 * per));
        for (int l = 0; l < 48; ++l) {
            std::vector<unsigned long long> p;
            for (int j = 0; j < per; ++j) {
                uint8_t* d = arena + S.slot * (size_t) (l * per + j);
                ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                       d,
                       S.blobs + S.slot * (size_t)((l * per + j) % S.n_blobs),
                       S.L.bytes).wait()),
                   "blob copy");
                p.push_back((unsigned long long) d);
            }
            unsigned long long* dp = dalloc<unsigned long long>(p.size());
            ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                   dp, p.data(), p.size() * 8).wait()),
               "ptr");
            ptr.push_back(dp);
        }
    }
    Layers(const Layers&) = delete;
    Layers& operator=(const Layers&) = delete;
    ~Layers() {
        for (auto *p : ptr)
            DPCT_CHECK_ERROR(sycl::free(p, dpct::get_in_order_queue()));
        sycl::free(arena, dpct::get_in_order_queue());
    }
};

dpct::experimental::command_graph_exec_ptr
make_graph(dpct::queue_ptr s, Setup &S, const Layers &Ls, bool v1, int64_t gy) {
    k::native_grouped_set_v1(v1);
    dpct::experimental::command_graph_ptr g;
    dpct::experimental::command_graph_exec_ptr ge;
    ck(DPCT_CHECK_ERROR(dpct::experimental::begin_recording(s)), "capture");
    for (int l = 0; l < 48; ++l)
        k::native_expert_grouped(S.L, Ls.ptr[l], S.start, S.n, S.dst, S.tok, S.cap, S.cap, S.xq, S.scr, S.out, s, gy);
    ck(DPCT_CHECK_ERROR(dpct::experimental::end_recording(s, &g)), "capture");
    ck(DPCT_CHECK_ERROR(
           ge = new sycl::ext::oneapi::experimental::command_graph<
               sycl::ext::oneapi::experimental::graph_state::executable>(
               g->finalize())),
       "instantiate");
    ck(DPCT_CHECK_ERROR(delete (g)), "graph");
    k::native_grouped_set_v1(false);
    return ge;
}

float launch_us(dpct::queue_ptr s,
                dpct::experimental::command_graph_exec_ptr ge,
                dpct::event_ptr e0, dpct::event_ptr e1) {
    ck(DPCT_CHECK_ERROR(dpct::sync_barrier(e0, s)), "record");
    ck(DPCT_CHECK_ERROR(s->ext_oneapi_graph(*ge)), "launch");
    ck(DPCT_CHECK_ERROR(dpct::sync_barrier(e1, s)), "record");
    ck(DPCT_CHECK_ERROR(e1->wait_and_throw()), "bench");
    float ms = 0;
    ck(DPCT_CHECK_ERROR(
           ms = (e1->get_profiling_info<
                     sycl::info::event_profiling::command_end>() -
                 e0->get_profiling_info<
                     sycl::info::event_profiling::command_start>()) /
                1000000.0f),
       "elapsed");
    return 1e3f * ms / 48.0f;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

constexpr int kWarmPairs = 20, kPairs = 40;

void bench(dpct::queue_ptr s, std::mt19937 &rng) {
    std::printf("\n--bench: microseconds per call, a window's 48 calls in a graph, each layer with its own experts (the\n"
                "weights stream from DRAM as in the engine); v1 / new (grid_groups): medians of %d launches each,\n"
                "alternating, after %d warm-up pairs - idle GPU assumed\n", kPairs, kWarmPairs);
    Setup S(21, 23, 2560, 768, 4, 10, 32, rng, s);
    std::vector<int> vram(16, 1);
    vram.insert(vram.end(), 12, 2);
    const struct { const char* what; std::vector<int> sizes; int64_t gy; } rows[] = {
        {"no group (the PCIe call at pcie_frac 0)", {}, 4},
        {"1 group of 2 entries (a PCIe call)", {2}, 4},
        {"28 groups, 40 entries (a VRAM call)", vram, 0},
    };
    dpct::event_ptr e0, e1;
    ck(DPCT_CHECK_ERROR(e0 = new sycl::event()), "event");
    ck(DPCT_CHECK_ERROR(e1 = new sycl::event()), "event");
    for (const auto& r : rows) {
        const int ng = S.plan_sizes(r.sizes, 0, rng);
        const Layers Ls(S, ng);
        dpct::experimental::command_graph_exec_ptr ga = make_graph(s, S, Ls,
                                                                   true, 0),
                                                   gb = make_graph(s, S, Ls,
                                                                   false, r.gy);
        std::vector<float> ta, tb;
        for (int i = 0; i < kWarmPairs + kPairs; ++i) {
            const bool a_first = i % 2 == 0;
            const float x = launch_us(s, a_first ? ga : gb, e0, e1), y = launch_us(s, a_first ? gb : ga, e0, e1);
            if (i < kWarmPairs) continue;
            ta.push_back(a_first ? x : y);
            tb.push_back(a_first ? y : x);
        }
        ck(DPCT_CHECK_ERROR(delete (ga)), "graph");
        ck(DPCT_CHECK_ERROR(delete (gb)), "graph");
        std::printf("  %-42s %8.2f / %8.2f us (grid_groups %lld)\n", r.what, median(ta), median(tb), (long long) r.gy);
    }
    dpct::destroy_event(e0);
    dpct::destroy_event(e1);
}

void kq_bench(dpct::queue_ptr s, std::mt19937& rng, int nl, bool host) {
    const int pairs[][2] = {{21, 20}, {23, 20}, {18, 42}, {12, 7}, {12, 8}, {13, 8},
#ifdef STRATA_Q6K_EXPERTS
                            {14, 8},
#endif
                            {8, 8}};
    std::vector<int> w1(10, 1), w2(12, 1), w4(16, 1);
    w2.insert(w2.end(), 4, 2);
    w4.insert(w4.end(), 12, 2);
    const struct { const char* what; int T; const std::vector<int>* sizes; } shapes[] = {
        {"1 token, 10x1", 1, &w1}, {"2 tokens, 16 groups / 20", 2, &w2}, {"4 tokens, 28 groups / 40", 4, &w4}};
    dpct::event_ptr e0 = new sycl::event(), e1 = new sycl::event();
    std::printf("\n--kqbench: %d layers per graph, each its own experts (%s); us per call (median of 40), expert MB per call, GB/s\n",
                nl, host ? "pinned host memory" : "device memory");
    for (const auto& pr : pairs) {
        for (const auto& sh : shapes) {
            Setup S(pr[0], pr[1], 2560, 640, sh.T, 10, 28, rng, s);
            const int ng = S.plan_sizes(*sh.sizes, 0, rng);
            uint8_t* arena = host ? (uint8_t*) sycl::malloc_host(S.slot * (size_t) (nl * ng) + 256, dpct::get_in_order_queue())
                                  : dalloc<uint8_t>(S.slot * (size_t) (nl * ng));
            std::vector<unsigned long long*> lp;
            for (int l = 0; l < nl; ++l) {
                std::vector<unsigned long long> p;
                for (int j = 0; j < ng; ++j) {
                    uint8_t* d = arena + S.slot * (size_t) (l * ng + j);
                    dpct::get_in_order_queue().memcpy(d, S.blobs + S.slot * (size_t) (j % S.n_blobs), S.L.bytes).wait();
                    p.push_back((unsigned long long) d);
                }
                unsigned long long* dp = dalloc<unsigned long long>(p.size());
                dpct::get_in_order_queue().memcpy(dp, p.data(), p.size() * 8).wait();
                lp.push_back(dp);
            }
            dpct::experimental::command_graph_ptr g;
            dpct::experimental::begin_recording(s);
            for (int l = 0; l < nl; ++l)
                k::native_expert_grouped(S.L, lp[l], S.start, S.n, S.dst, S.tok, S.cap, S.cap, S.xq, S.scr, S.out, s, 0);
            dpct::experimental::end_recording(s, &g);
            auto* ge = new sycl::ext::oneapi::experimental::command_graph<
                sycl::ext::oneapi::experimental::graph_state::executable>(g->finalize());
            delete g;
            std::vector<float> t;
            for (int i = 0; i < 60; ++i) {
                const float us = launch_us(s, ge, e0, e1) * 48.0f / (float) nl;
                if (i >= 20) t.push_back(us);
            }
            delete ge;
            const double mb = (double) ng * (double) S.L.bytes / 1e6, us = median(t);
            std::printf("  %-7s/%-6s %-26s %8.2f us  %6.2f MB  %6.1f GB/s\n", name_of(pr[0]), name_of(pr[1]), sh.what, us,
                        mb, mb * 1e3 / us);
            for (auto* p : lp) sycl::free(p, dpct::get_in_order_queue());
            sycl::free(arena, dpct::get_in_order_queue());
        }
    }
    dpct::destroy_event(e0);
    dpct::destroy_event(e1);
}

}

int main(int argc, char** argv) {
    const bool do_bench = argc > 1 && std::string(argv[1]) == "--bench";
    dpct::queue_ptr s;
    ck(DPCT_CHECK_ERROR(s = dpct::get_current_device().create_queue(true)),
       "stream");
    std::mt19937 rng(316);
    if (argc > 1 && std::string(argv[1]) == "--kqbench") {
        kq_bench(s, rng, argc > 2 ? std::atoi(argv[2]) : 16, argc > 3 && std::string(argv[3]) == "host");
        dpct::get_current_device().destroy_queue(s);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--kq") {
        const int pairs[][2] = {{12, 7}, {12, 8}, {13, 8}, {14, 8}, {8, 8}, {13, 7}};
        for (const auto& pr : pairs) check_kq(pr[0], pr[1], 2560, 640, s, rng);
        for (const auto& pr : pairs) check_kq(pr[0], pr[1], 512, 256, s, rng);
        std::printf("native_grouped_parity --kq: %d failures\n", g_fail);
        dpct::get_current_device().destroy_queue(s);
        return g_fail ? 1 : 0;
    }
    for (int gu : {16, 17, 18, 21, 22, 23, 29, 42, 12, 13,
#ifdef STRATA_Q6K_EXPERTS
                   14,
#endif
                   8})
        for (int dt : {20, 23, 42, 7, 8}) check(gu, dt, 512, 256, s, rng);
    check(21, 20, 2560, 640, s, rng);
    check(21, 23, 2560, 768, s, rng);
    if (do_bench) bench(s, rng);
    std::printf("native_grouped_parity: %d failures\n", g_fail);
    dpct::get_current_device().destroy_queue(s);
    return g_fail ? 1 : 0;
}
