#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/sycl_math.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/emulate.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

namespace {
inline void sampler_require_fp64([[maybe_unused]] const sycl::device& d) {
    if constexpr (std::is_same_v<strata::samp_acc_t, double>) dpct::has_capability_or_fail(d, {sycl::aspect::fp64});
}
}

namespace strata::kernels {
namespace {

__dpct_inline__ uint32_t philox4x32_round(uint32_t &c0, uint32_t &c1,
                                          uint32_t &c2, uint32_t &c3,
                                          uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = sycl::mul_hi<unsigned>(0x9E3779B9u, c0);
    const uint32_t hi1 = sycl::mul_hi<unsigned>(0xBB67AE85u, c2);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    return 0;
}

__dpct_inline__ float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        philox4x32_round(c0, c1, c2, c3, (uint32_t) i, 0u);
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

__dpct_inline__ int history_count(const int *__restrict__ h, int n, int v) {
    int c = 0;
#pragma unroll
    for (int i = 0; i < n; ++i) if (h[i] == v)++ c;
    return c;
}

__dpct_inline__ float apply_penalties(float logit, int count,
                                      const SamplerParams &p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

__dpct_inline__ void
sampler_greedy_kernel(const float *__restrict__ logits, int n_vocab,
                      const int *__restrict__ history, int history_len,
                      const SamplerParams p, int pmin, int plen,
                      int *__restrict__ out, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2);
    const float* l = logits + (size_t) t * n_vocab;
    (void) pmin;
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = plen < history_len ? plen : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;
    }

    auto penal_bits = (unsigned int *)dpct_local;
    const int bits_words = (int) ((n_vocab + 31) / 32);
    const bool use_bits = hrow != nullptr && hlen > 0 && bits_words > 0;
    if (use_bits) {
#pragma unroll
        for (int w = item_ct1.get_local_id(2); w < bits_words;
             w += item_ct1.get_local_range(2)) penal_bits[w] = 0u;
        item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < hlen;
             i += item_ct1.get_local_range(2))
            if (hrow[i] >= 0 && hrow[i] < n_vocab)
                dpct::atomic_fetch_or<
                    sycl::access::address_space::generic_space>(
                    &penal_bits[hrow[i] >> 5], 1u << (hrow[i] & 31));
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }
    auto hit_count = [&](int v, uint8_t *dpct_local) -> int {
        if (!use_bits || !(penal_bits[v >> 5] & (1u << (v & 31)))) return 0;
        return history_count(hrow, hlen, v);
    };

    float bv = sycl::bit_cast<float, int>(0xff800000);
    int best = n_vocab;
    for (int v = item_ct1.get_local_id(2); v < n_vocab;
         v += item_ct1.get_local_range(2)) {
        const float s = apply_penalties(l[v], hit_count(v, dpct_local), p);
        if (s > bv) { bv = s; best = v; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = dpct::experimental::shift_sub_group_left(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), bv,
            off);
        const int oi = dpct::experimental::shift_sub_group_left(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            best, off);
        if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
    }
    auto &sv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &si = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int warp = (int)(item_ct1.get_local_id(2) >> 5),
              lane = (int)(item_ct1.get_local_id(2) & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = best; }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (warp == 0) {
        const int nw = (int)((item_ct1.get_local_range(2) + 31) >> 5);
        float wv =
            lane < nw ? sv[lane] : sycl::bit_cast<float, int>(0xff800000);
        int wi = lane < nw ? si[lane] : n_vocab;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = dpct::experimental::shift_sub_group_left(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                wv, off);
            const int oi = dpct::experimental::shift_sub_group_left(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) out[t] = (wi < n_vocab) ? wi : 0;
    }
}

#if !defined(__HIPCC__)
constexpr int kAmCtas = 8;
constexpr int kAmThreads = 1024;
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 900
#define STRATA_AM_CLUSTER 1
#else
#define STRATA_AM_CLUSTER 0
#endif
#if STRATA_AM_CLUSTER
__dpct_inline__ void am_take(float s, int v, float &bv, int &best) {
    if (s > bv) { bv = s; best = v; }
}
__dpct_inline__ void am_merge(float ov, int oi, float &bv, int &best) {
    if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
}
#endif
void sampler_greedy_cluster_kernel(const float* __restrict__ logits,
                                                                            int n_vocab, int* __restrict__ out) {
#if STRATA_AM_CLUSTER
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &si = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &cv =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kAmCtas]>(
            sycl::ext::oneapi::this_work_item::get_work_group<
                3>());
    auto &ci =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kAmCtas]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    unsigned rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    const float *l = logits + (size_t)item_ct1.get_group(1) * n_vocab;
    float bv = sycl::bit_cast<float, int>(
        0xff800000);
    int best = n_vocab;
    constexpr int S = kAmCtas * kAmThreads;
    int v = (int)rank * kAmThreads + (int)item_ct1.get_local_id(2);
    for (; v + 3 * S < n_vocab; v += 4 * S) {
        const float x0 = l[v], x1 = l[v + S], x2 = l[v + 2 * S], x3 = l[v + 3 * S];
        am_take(x0, v, bv, best);
        am_take(x1, v + S, bv, best);
        am_take(x2, v + 2 * S, bv, best);
        am_take(x3, v + 3 * S, bv, best);
    }
#pragma unroll
    for (; v < n_vocab; v += S) am_take(l[v], v, bv, best);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        am_merge(
            dpct::experimental::shift_sub_group_left(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bv, off),
            dpct::experimental::shift_sub_group_left(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                best, off),
            bv, best);
    const int warp = (int)(item_ct1.get_local_id(2) >> 5),
              lane = (int)(item_ct1.get_local_id(2) & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = best; }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (warp == 0) {
        bv = sv[lane];
        best = si[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            am_merge(dpct::experimental::shift_sub_group_left(
                         0xFFFFFFFFu,
                         sycl::ext::oneapi::this_work_item::get_sub_group(), bv,
                         off),
                     dpct::experimental::shift_sub_group_left(
                         0xFFFFFFFFu,
                         sycl::ext::oneapi::this_work_item::get_sub_group(),
                         best, off),
                     bv, best);
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::
                     : "memory");
    if (item_ct1.get_local_id(2) == 0) {
        uint64_t a;
        asm volatile("mapa.u64 %0, %1, %2;\n"
                     : "=l"(a)
                     : "l"((uint64_t)&cv[rank]), "r"(0u));
        *reinterpret_cast<float*>(a) = bv;
        asm volatile("mapa.u64 %0, %1, %2;\n"
                     : "=l"(a)
                     : "l"((uint64_t)&ci[rank]), "r"(0u));
        *reinterpret_cast<int*>(a) = best;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    if (rank != 0) return;
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (warp == 0) {
        bv = lane < kAmCtas ? cv[lane] : sycl::bit_cast<float, int>(0xff800000);
        best = lane < kAmCtas ? ci[lane] : n_vocab;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            am_merge(dpct::experimental::shift_sub_group_left(
                         0xFFFFFFFFu,
                         sycl::ext::oneapi::this_work_item::get_sub_group(), bv,
                         off),
                     dpct::experimental::shift_sub_group_left(
                         0xFFFFFFFFu,
                         sycl::ext::oneapi::this_work_item::get_sub_group(),
                         best, off),
                     bv, best);
        if (lane == 0) out[item_ct1.get_group(1)] = (best < n_vocab) ? best : 0;
    }
#else
    (void) logits; (void) n_vocab; (void) out;
    __trap();
#endif
}
#endif

__dpct_inline__ void sampler_kernel(const float *__restrict__ logits,
                                    int n_vocab, int n_tokens,
                                    const int *__restrict__ history,
                                    int history_len, const SamplerParams p,
                                    int *__restrict__ out,
                                    uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2);
    if (t >= n_tokens) return;
    const float* l = logits + (size_t) t * n_vocab;

    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;

    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;
    }

    auto penal_bits = (unsigned int *)dpct_local;
    const int bits_words = (int) ((n_vocab + 31) / 32);
    const bool use_bits = hrow != nullptr && hlen > 0 && bits_words > 0;
    if (use_bits) {
#pragma unroll
        for (int w = item_ct1.get_local_id(2); w < bits_words;
             w += item_ct1.get_local_range(2)) penal_bits[w] = 0u;
        item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < hlen;
             i += item_ct1.get_local_range(2))
            if (hrow[i] >= 0 && hrow[i] < n_vocab)
                dpct::atomic_fetch_or<
                    sycl::access::address_space::generic_space>(
                    &penal_bits[hrow[i] >> 5], 1u << (hrow[i] & 31));
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }
    auto hit_count = [&](int v, uint8_t *dpct_local) -> int {
        if (!use_bits || !(penal_bits[v >> 5] & (1u << (v & 31)))) return 0;
        return history_count(hrow, hlen, v);
    };

    const int KMAX = 64;
    int k = (p.top_k > 0 && p.top_k < KMAX) ? p.top_k : KMAX;
    if (k > n_vocab) k = n_vocab;

    auto &sel_ids =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[KMAX]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sel_logit =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[KMAX]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &si = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    for (int i = 0; i < k; ++i) {
        float bv = sycl::bit_cast<float, int>(0xff800000);
        int best = n_vocab;
        for (int v = item_ct1.get_local_id(2); v < n_vocab;
             v += item_ct1.get_local_range(2)) {
            bool taken = false;
#pragma unroll
            for (int j = 0; j < i; ++j) if (sel_ids[j] == v) {
                taken = true; break;
            }
            if (taken) continue;
            const float s = apply_penalties(l[v], hit_count(v, dpct_local), p);
            if (s > bv) { bv = s; best = v; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = dpct::experimental::shift_sub_group_left(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bv, off);
            const int oi = dpct::experimental::shift_sub_group_left(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                best, off);
            if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
        }
        const int warp = (int)(item_ct1.get_local_id(2) >> 5),
                  lane = (int)(item_ct1.get_local_id(2) & 31);
        if (lane == 0) { sv[warp] = bv; si[warp] = best; }
        item_ct1.barrier(sycl::access::fence_space::local_space);
        if (warp == 0) {
            const int nw = (int)((item_ct1.get_local_range(2) + 31) >> 5);
            float wv =
                lane < nw ? sv[lane] : sycl::bit_cast<float, int>(0xff800000);
            int wi = lane < nw ? si[lane] : n_vocab;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = dpct::experimental::shift_sub_group_left(
                    0xFFFFFFFFu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), wv,
                    off);
                const int oi = dpct::experimental::shift_sub_group_left(
                    0xFFFFFFFFu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), wi,
                    off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) { sel_ids[i] = (wi < n_vocab) ? wi : 0; sel_logit[i] = wv; }
        }
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }

    int n_keep = k;
    float mx = sel_logit[0];
#pragma unroll
    for (int i = 1; i < k; ++i) mx = sycl::fmax(mx, sel_logit[i]);
    if (p.top_p < 1.0f) {
        strata::samp_acc_t sum = 0.0;
#pragma unroll
        for (int i = 0; i < k; ++i) sum +=
            sycl::exp((strata::samp_acc_t)sel_logit[i] - (strata::samp_acc_t)mx);
        strata::samp_acc_t cum = 0.0;
        int cut = k;
#pragma unroll
        for (int i = 0; i < k; ++i) {
            cum += sycl::exp((strata::samp_acc_t)sel_logit[i] - (strata::samp_acc_t)mx) / sum;
            if (cum >= (strata::samp_acc_t) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel_logit[0] + sycl::log((float)(p.min_p));
#pragma unroll
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[i] < thresh) { n_keep = i; break; }
    }
    auto scaled = [&](int i) { return sel_logit[i] * inv_t; };
    float smx = scaled(0);
#pragma unroll
    for (int i = 1; i < n_keep; ++i) smx = sycl::fmax(smx, scaled(i));
    strata::samp_acc_t sum = 0.0;
#pragma unroll
    for (int i = 0; i < n_keep; ++i) sum +=
        sycl::exp((strata::samp_acc_t)scaled(i) - (strata::samp_acc_t)smx);
    const float u = philox_uniform(p.seed, p.counter + (uint64_t) t);
    strata::samp_acc_t cum = 0.0;
    int pick = sel_ids[n_keep - 1];
#pragma unroll
    for (int i = 0; i < n_keep; ++i) {
        cum += sycl::exp((strata::samp_acc_t)scaled(i) - (strata::samp_acc_t)smx) / sum;
        if ((strata::samp_acc_t) u < cum) { pick = sel_ids[i]; break; }
    }
    if (item_ct1.get_local_id(2) == 0) out[t] = pick;
}

constexpr int kSelMax = 64;
constexpr unsigned kFullMask = 0xFFFFFFFFu;

__dpct_inline__ int sampled_k(int top_k, int n_vocab) {
    int k = (top_k > 0 && top_k < kSelMax) ? top_k : kSelMax;
    return k > n_vocab ? n_vocab : k;
}

__dpct_inline__ void take_first(float &bv, int &bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

__dpct_inline__ void warp_first(float &bv, int &bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = dpct::experimental::permute_sub_group_by_xor(
            kFullMask, sycl::ext::oneapi::this_work_item::get_sub_group(), bv,
            off);
        const int oi = dpct::experimental::permute_sub_group_by_xor(
            kFullMask, sycl::ext::oneapi::this_work_item::get_sub_group(), bi,
            off);
        take_first(bv, bi, ov, oi);
    }
}

template <bool kProb = false>
inline void sampled_tail_warp(const int *sel_ids, const float *sel_logit, int k,
                              const SamplerParams &p, int t,
                              int *__restrict__ out, strata::samp_acc_t *ex,
                              float *prob_out = nullptr) {
    const int lane =
        (int)(sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(
                  2) &
              31);
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    int n_keep = k;
    float mx = sel_logit[0];
#pragma unroll
    for (int i = 1; i < k; ++i) mx = sycl::fmax(mx, sel_logit[i]);
    if (p.top_p < 1.0f) {
#pragma unroll
        for (int i = lane; i < k; i += 32)
            ex[i] = sycl::exp((strata::samp_acc_t)sel_logit[i] - (strata::samp_acc_t)mx);
        sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
        strata::samp_acc_t sum = 0.0;
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < k; ++i) sum += ex[i];
        sum = dpct::experimental::select_from_sub_group(
            kFullMask, sycl::ext::oneapi::this_work_item::get_sub_group(), sum,
            0);
        sycl::group_barrier(sycl::ext::oneapi::this_work_item::
                                get_sub_group());
#pragma unroll
        for (int i = lane; i < k; i += 32) ex[i] = ex[i] / sum;
        sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
        int cut = k;
        if (lane == 0) {
            strata::samp_acc_t cum = 0.0;
#pragma unroll
            for (int i = 0; i < k; ++i) {
                cum += ex[i];
                if (cum >= (strata::samp_acc_t) p.top_p) { cut = i + 1; break; }
            }
        }
        cut = dpct::experimental::select_from_sub_group(
            kFullMask, sycl::ext::oneapi::this_work_item::get_sub_group(), cut,
            0);
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
        sycl::group_barrier(sycl::ext::oneapi::this_work_item::
                                get_sub_group());
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel_logit[0] + sycl::log((float)(p.min_p));
#pragma unroll
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[i] < thresh) { n_keep = i; break; }
    }
    float smx = sel_logit[0] * inv_t;
#pragma unroll
    for (int i = 1; i < n_keep; ++i)
        smx = sycl::fmax(smx, sel_logit[i] * inv_t);
#pragma unroll
    for (int i = lane; i < n_keep; i += 32)
        ex[i] = sycl::exp((strata::samp_acc_t)(sel_logit[i] * inv_t) - (strata::samp_acc_t)smx);
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
    strata::samp_acc_t sum = 0.0;
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < n_keep; ++i) sum += ex[i];
    sum = dpct::experimental::select_from_sub_group(
        kFullMask, sycl::ext::oneapi::this_work_item::get_sub_group(), sum, 0);
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
#pragma unroll
    for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
    if (lane == 0) {
        const float u = philox_uniform(p.seed, p.counter + (uint64_t) t);
        strata::samp_acc_t cum = 0.0;
        int pi = n_keep > 0 ? n_keep - 1 : 0;
        int pick = sel_ids[pi];
#pragma unroll
        for (int i = 0; i < n_keep; ++i) {
            cum += ex[i];
            if ((strata::samp_acc_t) u < cum) { pick = sel_ids[i]; pi = i; break; }
        }
        out[t] = pick;
        if constexpr (kProb) *prob_out = n_keep > 0 ? (float) ex[pi] : 1.0f;
    }
}

__dpct_inline__ void
sampler_one_block_kernel(const float *__restrict__ logits, int n_vocab,
                         const int *__restrict__ history, int history_len,
                         const SamplerParams p, int *__restrict__ out,
                         uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2);
    const float* l = logits + (size_t) t * n_vocab;

    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;
    }
    auto penal_bits = (unsigned int *)dpct_local;
    const int bits_words = (int) ((n_vocab + 31) / 32);
    const bool use_bits = hrow != nullptr && hlen > 0 && bits_words > 0;
    if (use_bits) {
#pragma unroll
        for (int w = item_ct1.get_local_id(2); w < bits_words;
             w += item_ct1.get_local_range(2)) penal_bits[w] = 0u;
        item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < hlen;
             i += item_ct1.get_local_range(2))
            if (hrow[i] >= 0 && hrow[i] < n_vocab)
                dpct::atomic_fetch_or<
                    sycl::access::address_space::generic_space>(
                    &penal_bits[hrow[i] >> 5], 1u << (hrow[i] & 31));
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }
    auto hit_count = [&](int v, uint8_t *dpct_local) -> int {
        if (!use_bits || !(penal_bits[v >> 5] & (1u << (v & 31)))) return 0;
        return history_count(hrow, hlen, v);
    };

    const int k = sampled_k(p.top_k, n_vocab);
    auto &sel_ids =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kSelMax]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sel_logit =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSelMax]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &ex =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<strata::samp_acc_t[kSelMax]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &si = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int warp = (int)(item_ct1.get_local_id(2) >> 5),
              lane = (int)(item_ct1.get_local_id(2) & 31);
    float prev_v = sycl::bit_cast<float>(
        0x7f800000);
    int prev_i = -1;
    for (int i = 0; i < k; ++i) {
        float bv = sycl::bit_cast<float, int>(0xff800000);
        int best = n_vocab;
        for (int v = item_ct1.get_local_id(2); v < n_vocab;
             v += item_ct1.get_local_range(2)) {
            const float s = apply_penalties(l[v], hit_count(v, dpct_local), p);
            if ((s < prev_v || (s == prev_v && v > prev_i)) && s > bv) { bv = s; best = v; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = dpct::experimental::shift_sub_group_left(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bv, off);
            const int oi = dpct::experimental::shift_sub_group_left(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                best, off);
            if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = best; }
        item_ct1.barrier(sycl::access::fence_space::local_space);
        if (warp == 0) {
            const int nw = (int)((item_ct1.get_local_range(2) + 31) >> 5);
            float wv =
                lane < nw ? sv[lane] : sycl::bit_cast<float, int>(0xff800000);
            int wi = lane < nw ? si[lane] : n_vocab;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = dpct::experimental::shift_sub_group_left(
                    0xFFFFFFFFu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), wv,
                    off);
                const int oi = dpct::experimental::shift_sub_group_left(
                    0xFFFFFFFFu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), wi,
                    off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) { sel_ids[i] = (wi < n_vocab) ? wi : 0; sel_logit[i] = wv; }
        }
        item_ct1.barrier(sycl::access::fence_space::local_space);
        prev_v = sel_logit[i];
        prev_i = sel_ids[i];
    }
    if (warp != 0) return;
    sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex);
}

constexpr int kSplitPerLane = 32;
constexpr int kSplitWarpSpan = 32 * kSplitPerLane;
constexpr int kSplitWarps = 4;
constexpr int kSplitBlockSpan = kSplitWarps * kSplitWarpSpan;
constexpr int kSplitMaxBlocks = 64;
constexpr int kSplitMaxRows = 64;

template <typename Sink>
__dpct_inline__ void warp_merge_lists(const sycl::int2 *lists, int nl,
                                      int stride, int k, int n_vocab,
                                      Sink &&sink) {
    const int lane =
        (int)(sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(
                  2) &
              31);
    float hv[2];
    int hi[2], pos[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int L = lane + 32 * m;
        pos[m] = 0;
        hv[m] = sycl::bit_cast<float, int>(0xff800000);
        hi[m] = n_vocab;
        if (L < nl) {
            const sycl::int2 c = lists[(size_t)L * stride];
            hi[m] = c.x();
            hv[m] = sycl::bit_cast<float>(c.y());
        }
    }
    for (int i = 0; i < k; ++i) {
        float bv = hv[0];
        int bi = hi[0];
        take_first(bv, bi, hv[1], hi[1]);
        warp_first(bv, bi);
        sink(i, bv, bi);
        if (bi < n_vocab) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                if (hi[m] != bi) continue;
                if (++pos[m] < k) {
                    const sycl::int2 c =
                        lists[(size_t)(lane + 32 * m) * stride + pos[m]];
                    hi[m] = c.x();
                    hv[m] = sycl::bit_cast<float>(c.y());
                } else {
                    hi[m] = n_vocab;
                    hv[m] = sycl::bit_cast<float, int>(0xff800000);
                }
            }
        }
    }
}

__dpct_inline__ void
sampler_split_part_kernel(const float *__restrict__ logits, int n_vocab,
                          const int *__restrict__ history, int history_len,
                          const SamplerParams p, int k, int n_blocks,
                          sycl::int2 *__restrict__ cand) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(1);
    const float* l = logits + (size_t) t * n_vocab;
    const int warp = (int)(item_ct1.get_local_id(2) >> 5),
              lane = (int)(item_ct1.get_local_id(2) & 31);
    const int blo = (int)item_ct1.get_group(2) * kSplitBlockSpan;

    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;
    }
    auto &bits = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned int[kSplitBlockSpan / 32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
#pragma unroll
        for (int w = item_ct1.get_local_id(2); w < kSplitBlockSpan / 32;
             w += item_ct1.get_local_range(2)) bits[w] = 0u;
        item_ct1.barrier(sycl::access::fence_space::local_space);
        for (int i = item_ct1.get_local_id(2); i < hlen;
             i += item_ct1.get_local_range(2)) {
            const int h = hrow[i];
            if (h >= 0 && h < n_vocab && h >= blo && h - blo < kSplitBlockSpan)
                dpct::atomic_fetch_or<
                    sycl::access::address_space::generic_space>(
                    &bits[(h - blo) >> 5], 1u << ((h - blo) & 31));
        }
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }

    const int lo = blo + warp * kSplitWarpSpan;
    float s[kSplitPerLane];
#pragma unroll
    for (int j = 0; j < kSplitPerLane; ++j) {
        const int v = lo + 32 * j + lane;
        s[j] = v < n_vocab ? l[v] : sycl::bit_cast<float, int>(0xff800000);
    }
    if (use_bits) {
#pragma unroll
        for (int j = 0; j < kSplitPerLane; ++j) {
            const int v = lo + 32 * j + lane, b = v - blo;
            if (v < n_vocab && (bits[b >> 5] & (1u << (b & 31))))
                s[j] = apply_penalties(s[j], history_count(hrow, hlen, v), p);
        }
    }

    auto &wl = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::int2[kSplitWarps][kSelMax]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    float prev_v = sycl::bit_cast<float>(
        0x7f800000);
    int prev_i = -1;
    int i = 0;
    for (; i < k; ++i) {
        float b0 = sycl::bit_cast<float, int>(0xff800000),
              b1 = sycl::bit_cast<float, int>(0xff800000);
        int i0 = n_vocab, i1 = n_vocab;
#pragma unroll
        for (int j = 0; j < kSplitPerLane; j += 2) {
            const int v0 = lo + 32 * j + lane, v1 = v0 + 32;
            const float x0 = s[j], x1 = s[j + 1];
            if ((x0 < prev_v || (x0 == prev_v && v0 > prev_i)) && x0 > b0) { b0 = x0; i0 = v0; }
            if ((x1 < prev_v || (x1 == prev_v && v1 > prev_i)) && x1 > b1) { b1 = x1; i1 = v1; }
        }
        take_first(b0, i0, b1, i1);
        warp_first(b0, i0);
        if (i0 >= n_vocab) break;
        if (lane == 0) wl[warp][i] = sycl::int2(i0, sycl::bit_cast<int>(b0));
        prev_v = b0;
        prev_i = i0;
    }
#pragma unroll
    for (int r = i + lane; r < k; r += 32)
        wl[warp][r] = sycl::int2(n_vocab, (int)0xff800000u);
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (warp == 0) {
        sycl::int2 *dst =
            cand + ((size_t)t * n_blocks + item_ct1.get_group(2)) * k;
        warp_merge_lists(&wl[0][0], kSplitWarps, kSelMax, k, n_vocab, [&](int r, float v, int id) {
            if (lane == 0) dst[r] = sycl::int2(id, sycl::bit_cast<int>(v));
        });
    }
}

__dpct_inline__ void
sampler_split_merge_kernel(const sycl::int2 *__restrict__ cand, int n_blocks,
                           int n_vocab, const SamplerParams p, int k,
                           int *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2);
    const int lane = (int)item_ct1.get_local_id(2);
    auto &lists = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::int2[kSplitMaxBlocks * kSelMax]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sel_ids =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kSelMax]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sel_logit =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSelMax]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &ex =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<strata::samp_acc_t[kSelMax]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const sycl::int2 *src = cand + (size_t)t * n_blocks * k;
#pragma unroll
    for (int e = lane; e < n_blocks * k; e += 32) lists[e] = src[e];
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
    warp_merge_lists(lists, n_blocks, k, k, n_vocab, [&](int i, float v, int id) {
        if (lane == 0) { sel_ids[i] = id < n_vocab ? id : 0; sel_logit[i] = v; }
    });
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
    sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex);
}

__dpct_inline__ void coupled_stage_kernel(const SamplerParams *__restrict__ mp,
                                          const int *__restrict__ mh,
                                          SamplerParams *__restrict__ dp,
                                          int *__restrict__ ring, int cap) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const volatile int *s = (const volatile int *)mp;
    int* d = (int*) dp;
#pragma unroll
    for (int i = item_ct1.get_local_id(2);
         i < (int)(sizeof(SamplerParams) / sizeof(int));
         i += item_ct1.get_local_range(2)) d[i] = s[i];
    const int h = strata::core::coupled_hist_len(((const volatile SamplerParams*) mp)->penalty_last_n, cap);
    const volatile int* vh = (const volatile int*) mh;
#pragma unroll
    for (int i = cap - h + (int)item_ct1.get_local_id(2); i < cap;
         i += item_ct1.get_local_range(2)) ring[i] = vh[i];
}

__dpct_inline__ void coupled_penalize_kernel(
    float *__restrict__ logits, int nv, const int *__restrict__ id_to_sub,
    int id_vocab, const SamplerParams *__restrict__ dp,
    const int *__restrict__ ring, int cap, int j, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const SamplerParams p = *dp;
    const int h = strata::core::coupled_hist_len(p.penalty_last_n, cap);
    if (h <= 0) return;
    const int* hrow = ring + strata::core::coupled_hist_start(cap, j, h);
    auto seen = (unsigned int *)dpct_local;
    const int words = (nv + 31) / 32;
#pragma unroll
    for (int w = item_ct1.get_local_id(2); w < words;
         w += item_ct1.get_local_range(2)) seen[w] = 0u;
    item_ct1.barrier();
    for (int i = item_ct1.get_local_id(2); i < h;
         i += item_ct1.get_local_range(2)) {
        const int v = hrow[i];
        if (v < 0 || v >= id_vocab) continue;
        const int s = id_to_sub != nullptr ? id_to_sub[v] : v;
        if (s < 0 || s >= nv) continue;
        const unsigned bit = 1u << (s & 31);
        if (dpct::atomic_fetch_or<sycl::access::address_space::generic_space>(
                &seen[s >> 5], bit) &
            bit) continue;
        logits[s] = apply_penalties(logits[s], history_count(hrow, h, v), p);
    }
}

__dpct_inline__ void coupled_merge_kernel(
    const sycl::int2 *__restrict__ cand, int n_blocks, int nv, int kpart,
    const SamplerParams *__restrict__ dp, const int *__restrict__ step_rec,
    const int *__restrict__ sub_to_id, int *__restrict__ ring, int cap, int j,
    int *__restrict__ out_id, float *__restrict__ out_prob) {
    const int lane =
        (int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(
            2);
    SamplerParams p = *dp;
    p.counter = strata::core::coupled_draft_counter((int64_t) step_rec[0]);
    const int k = sampled_k(p.top_k, nv);
    auto &lists = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::int2[kSplitMaxBlocks * kSelMax]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sel_ids =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kSelMax]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sel_logit =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSelMax]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &ex =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<strata::samp_acc_t[kSelMax]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &pick = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[1]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &prob = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
#pragma unroll
    for (int e = lane; e < n_blocks * kpart; e += 32) lists[e] = cand[e];
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
    warp_merge_lists(lists, n_blocks, kpart, k, nv, [&](int i, float v, int id) {
        if (lane == 0) { sel_ids[i] = id < nv ? id : 0; sel_logit[i] = v; }
    });
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
    if (p.greedy || p.temperature <= 0.0f) {
        if (lane == 0) { pick[0] = sel_ids[0]; prob[0] = 1.0f; }
    } else {
        sampled_tail_warp<true>(sel_ids, sel_logit, k, p, 0, pick, ex, prob);
    }
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
    if (lane == 0) {
        const int s = pick[0];
        const int id = sub_to_id != nullptr ? sub_to_id[s] : s;
        *out_id = id;
        *out_prob = prob[0];
        ring[cap + j] = id;
    }
}

enum class SampledPath { Split, OneBlock, Old };

bool env_flag(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
}

SampledPath sampled_path() {
    static const SampledPath path = env_flag("STRATA_OLD_SAMPLER")         ? SampledPath::Old
                                    : env_flag("STRATA_SAMPLER_ONE_BLOCK") ? SampledPath::OneBlock
                                                                           : SampledPath::Split;
    return path;
}

bool stream_capturing(void *stream) try {
    if (stream == nullptr) return false;
    sycl::ext::oneapi::experimental::queue_state st =
        sycl::ext::oneapi::experimental::queue_state::executing;
    if (DPCT_CHECK_ERROR(
            (st = strata::q_of(stream)->ext_oneapi_get_state())) != 0) {
        (void)0;
        return true;
    }
    return st != sycl::ext::oneapi::experimental::queue_state::executing;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

sycl::int2 *split_scratch(void *stream, size_t entries) {
    struct Slot {
        int device;
        void* stream;
        sycl::int2 *ptr;
        size_t entries;
        size_t failed;
    };
    static std::mutex mu;
    static std::vector<Slot> slots;
    static std::vector<sycl::int2 *> retired;
    int device = 0;
    if (DPCT_CHECK_ERROR(device = dpct::get_current_device_id()) != 0) {
        (void)0;
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mu);
    Slot* slot = nullptr;
    for (Slot& s : slots)
        if (s.device == device && s.stream == stream) slot = &s;
    if (slot == nullptr) {
        slots.push_back({device, stream, nullptr, 0, 0});
        slot = &slots.back();
    }
    if (slot->entries >= entries) return slot->ptr;
    if (slot->failed != 0 && entries >= slot->failed) return nullptr;
    constexpr size_t kCap = (size_t) kSplitMaxRows * kSplitMaxBlocks * kSelMax;
    size_t want = 2 * slot->entries < kCap ? 2 * slot->entries : kCap;
    if (want < entries) want = entries;
    sycl::int2 *ptr = nullptr;
    if (DPCT_CHECK_ERROR(ptr = sycl::malloc_device<sycl::int2>(
                             want, dpct::get_in_order_queue())) != 0) {
        (void)0;
        want = entries;
        if (DPCT_CHECK_ERROR(ptr = sycl::malloc_device<sycl::int2>(
                                 want, dpct::get_in_order_queue())) != 0) {
            (void)0;
            slot->failed = entries;
            return nullptr;
        }
    }
    if (slot->ptr != nullptr) retired.push_back(slot->ptr);
    slot->ptr = ptr;
    slot->entries = want;
    return ptr;
}

}

bool sample_greedy_cluster(const float *logits, int n_tokens, int n_vocab,
                           int *out, void *stream) try {
#if 1
    (void) logits; (void) n_tokens; (void) n_vocab; (void) out; (void) stream;
    return false;
#else
    if (n_tokens <= 0 || n_vocab <= 0) return true;
    if (n_tokens > 65535) return false;
    static int ok[64] = {};
    int dev = 0;
    if (DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) != 0 || dev < 0 ||
        dev >= 64) {
        ; return false;
    }
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = kAmCtas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dpct::dim3(kAmCtas, 1, 1);
    cfg.blockDim = dpct::dim3(kAmThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = strata::q_of(stream);
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (ok[dev] == 0) {
        int major = 0, clusters = 0;
        dpct::kernel_function_info fa{};
        const bool runs =
            DPCT_CHECK_ERROR(
                major = dpct::get_device(dev).get_major_version()) == 0 &&
            strata::cc_major_of(major) >= 9 &&
            DPCT_CHECK_ERROR(dpct::get_kernel_function_info(
                &fa, (const void *)sampler_greedy_cluster_kernel)) == 0 &&
            fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
            cudaOccupancyMaxActiveClusters(
                &clusters, sampler_greedy_cluster_kernel, &cfg) == 0 &&
            clusters >= 1;
        ok[dev] = runs ? 1 : 2;
    }
    if (ok[dev] != 1) return false;
    cfg.gridDim = dpct::dim3(kAmCtas, (unsigned)n_tokens, 1);
    const dpct::err0 e = cudaLaunchKernelEx(&cfg, sampler_greedy_cluster_kernel,
                                            logits, n_vocab, out);

    return true;
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p, int* out, void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0)) {
        std::fprintf(stderr, "sample_tokens: penalty_last_n %d needs a history (got %p, len %d)\n",
                     p.penalty_last_n, (const void*) history, history_len);
        std::exit(1);
    }
    const unsigned shmem =
        (history != nullptr && history_len > 0 && p.penalty_last_n > 0)
            ? (unsigned)((n_vocab + 31) / 32) *
                  sizeof(unsigned)
            : 0;
    if (p.greedy || p.temperature <= 0.0f) {
        static const bool multi = [] {
            const char* v = std::getenv("STRATA_ARGMAX_MULTI");
            return !v || std::atoi(v) != 0;
        }();
        const int gthreads = 1024;
        if (!(multi && shmem == 0 && sample_greedy_cluster(logits, n_tokens, n_vocab, out, stream)))
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            strata::q_of(stream)
                ->submit([&](sycl::handler &cgh) {
                    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                        sycl::range(shmem), cgh);

                    cgh.parallel_for<
                        dpct_kernel_name<class sampler_greedy_kernel_5b2c3f>>(
                        sycl::nd_range<3>(
                            sycl::range(1, 1, (unsigned)n_tokens) *
                                sycl::range(1, 1, gthreads),
                            sycl::range(1, 1, gthreads)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                sampler_greedy_kernel(
                                    logits, n_vocab, history, history_len, p,
                                    p.penalty_last_n, p.penalty_last_n, out,
                                    dpct_local_acc_ct1
                                        .get_multi_ptr<
                                            sycl::access::decorated::no>()
                                        .get());
                            });
                });
        }
    } else if (sampled_path() == SampledPath::Old) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        sampler_require_fp64(strata::q_of(stream)->get_device());

        strata::q_of(stream)
            ->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(shmem), cgh);

                cgh.parallel_for<dpct_kernel_name<class sampler_kernel_ebb5aa>>(
                    sycl::nd_range<3>(sycl::range(1, 1, (unsigned)n_tokens) *
                                          sycl::range(1, 1, 1024),
                                      sycl::range(1, 1, 1024)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        sampler_kernel(
                            logits, n_vocab, n_tokens, history, history_len, p,
                            out,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
    } else {
        const int k = sampled_k(p.top_k, n_vocab);
        const int n_blocks = (n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan;
        sycl::int2 *scratch = nullptr;
        if (sampled_path() == SampledPath::Split && n_blocks <= kSplitMaxBlocks && n_tokens <= kSplitMaxRows &&
            !stream_capturing(stream))
            scratch = split_scratch(stream, (size_t) (n_tokens > 16 ? n_tokens : 16) * n_blocks * kSelMax);
        if (scratch != nullptr) {
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                strata::q_of(stream)
                    ->parallel_for<dpct_kernel_name<
                        class sampler_split_part_kernel_cc5673>>(
                        sycl::nd_range<3>(
                            sycl::range(1, (unsigned)n_tokens,
                                        (unsigned)n_blocks) *
                                sycl::range(1, 1, kSplitWarps * 32),
                            sycl::range(1, 1, kSplitWarps * 32)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                sampler_split_part_kernel(
                                    logits, n_vocab, history, history_len, p, k,
                                    n_blocks, scratch);
                            });
            }
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};
                sampler_require_fp64(strata::q_of(stream)->get_device());

                strata::q_of(stream)
                    ->parallel_for<dpct_kernel_name<
                        class sampler_split_merge_kernel_b17bd4>>(
                        sycl::nd_range<3>(
                            sycl::range(1, 1, (unsigned)n_tokens) *
                                sycl::range(1, 1, 32),
                            sycl::range(1, 1, 32)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                sampler_split_merge_kernel(scratch, n_blocks,
                                                           n_vocab, p, k, out);
                            });
            }
        } else {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            sampler_require_fp64(strata::q_of(stream)->get_device());

            strata::q_of(stream)
                ->submit([&](sycl::handler &cgh) {
                    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                        sycl::range(shmem), cgh);

                    cgh.parallel_for<dpct_kernel_name<
                        class sampler_one_block_kernel_79fa88>>(
                        sycl::nd_range<3>(
                            sycl::range(1, 1, (unsigned)n_tokens) *
                                sycl::range(1, 1, 1024),
                            sycl::range(1, 1, 1024)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                sampler_one_block_kernel(
                                    logits, n_vocab, history, history_len, p,
                                    out,
                                    dpct_local_acc_ct1
                                        .get_multi_ptr<
                                            sycl::access::decorated::no>()
                                        .get());
                            });
                });
        }
    }
    const dpct::err0 e = 0;

    if (stream == nullptr) dpct::get_current_device().queues_wait_and_throw();
}

namespace {
int coupled_blocks(int nv) { return (nv + kSplitBlockSpan - 1) / kSplitBlockSpan; }
int coupled_kpart(int nv) { return nv < kSelMax ? nv : kSelMax; }
void coupled_check(const char* what) {
    const dpct::err0 e = 0;
}
}

size_t coupled_draft_scratch_bytes(int nv) {
    if (nv <= 0 || coupled_blocks(nv) > kSplitMaxBlocks) return 0;
    return (size_t)coupled_blocks(nv) * (size_t)kSelMax * sizeof(sycl::int2);
}

void coupled_draft_stage(const SamplerParams* mapped_params, const int32_t* mapped_hist, SamplerParams* params,
                         int32_t* ring, int cap, void* stream) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class coupled_stage_kernel_113245>>(
                sycl::nd_range<3>(sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    coupled_stage_kernel(mapped_params, mapped_hist, params,
                                         ring, cap);
                });
    }
    coupled_check("coupled_draft_stage");
}

void coupled_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                          const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                          void* scratch, int32_t* out_id, float* out_prob, void* stream) {
    const dpct::queue_ptr s = strata::q_of(stream);
    const int n_blocks = coupled_blocks(nv), kpart = coupled_kpart(nv);
    if (nv <= 0 || n_blocks > kSplitMaxBlocks || scratch == nullptr) {
        std::fprintf(stderr, "coupled_draft_sample: %d logits need scratch and at most %d blocks\n", nv, kSplitMaxBlocks);
        std::exit(1);
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range((unsigned)((nv + 31) / 32) * sizeof(unsigned)),
                cgh);

            cgh.parallel_for<
                dpct_kernel_name<class coupled_penalize_kernel_6ca8a2>>(
                sycl::nd_range<3>(sycl::range(1, 1, 1024),
                                  sycl::range(1, 1, 1024)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    coupled_penalize_kernel(
                        logits, nv, id_to_sub, id_vocab, params, ring, cap, j,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    }
    coupled_check("coupled_penalize");
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<
            dpct_kernel_name<class sampler_split_part_kernel_cc5674>>(
            sycl::nd_range<3>(sycl::range(1, 1u, (unsigned)n_blocks) *
                                  sycl::range(1, 1, kSplitWarps * 32),
                              sycl::range(1, 1, kSplitWarps * 32)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                sampler_split_part_kernel(logits, nv, nullptr, 0,
                                          SamplerParams{}, kpart, n_blocks,
                                          (sycl::int2 *)scratch);
            });
    }
    coupled_check("coupled_draft split part");
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        sampler_require_fp64(s->get_device());

        s->parallel_for<dpct_kernel_name<class coupled_merge_kernel_1fbeb1>>(
            sycl::nd_range<3>(sycl::range(1, 1, 32), sycl::range(1, 1, 32)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                coupled_merge_kernel((const sycl::int2 *)scratch, n_blocks, nv,
                                     kpart, params, step_rec, sub_to_id, ring,
                                     cap, j, out_id, out_prob);
            });
    }
    coupled_check("coupled_draft merge");
}

}
