#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/sycl_doorbell.hpp"
#include "strata/kernels/router_top10.hpp"

#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int RT_MAX_THREADS = 512;

template <bool FORCE_SERIAL>
void launch_sycl_fast(sycl::queue& q, const float* logits, int n_tokens, int n_expert, int k,
                      int* ids, float* weights) {
    const int threads = (std::min(n_expert, RT_MAX_THREADS) + 31) & ~31;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<double, 1> s_ex(sycl::range<1>(n_expert), h);
        sycl::local_accessor<float, 1> s_red(sycl::range<1>(RT_MAX_THREADS / 32), h);
        sycl::local_accessor<double, 1> s_dred(sycl::range<1>(RT_MAX_THREADS / 32), h);
        sycl::local_accessor<float, 1> s_inv(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)n_tokens * threads),
                                        sycl::range<1>(threads)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const auto sg = it.get_sub_group();
                const int t = it.get_group(0), tid = it.get_local_id(0);
                const int lane = tid & 31, warp = tid >> 5;
                const int nt = it.get_local_range(0), nw = (nt + 31) >> 5;
                const float* l = logits + (size_t)t * n_expert;
                auto bar = [&] { sycl::group_barrier(it.get_group()); };
                float mx = -INFINITY;
                for (int e = tid; e < n_expert; e += nt) mx = sycl::fmax(mx, l[e]);
                for (int off = 16; off > 0; off >>= 1)
                    mx = sycl::fmax(mx, sycl::shift_group_left(sg, mx, off));
                if (lane == 0) s_red[warp] = mx;
                bar();
                if (tid < 32) {
                    float v = tid < nw ? s_red[tid] : -INFINITY;
                    for (int off = 16; off > 0; off >>= 1)
                        v = sycl::fmax(v, sycl::shift_group_left(sg, v, off));
                    if (tid == 0) s_red[0] = v;
                }
                bar();
                mx = s_red[0];
                double part = 0.0;
                for (int e = tid; e < n_expert; e += nt) {
                    const double x = sycl::exp((double)l[e] - (double)mx);
                    s_ex[e] = x;
                    part += x;
                }
                for (int off = 16; off > 0; off >>= 1)
                    part += sycl::permute_group_by_xor(sg, part, off);
                if (lane == 0) s_dred[warp] = part;
                bar();
                double tot = 0.0;
                for (int w = 0; w < nw; ++w) tot += s_dred[w];
                const double lo = tot * (1.0 - 0x1p-40), hi = tot * (1.0 + 0x1p-40);
                const float f_lo = (float)(1.0 / hi), f_hi = (float)(1.0 / lo);
                float inv;
                if (!FORCE_SERIAL && tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
                    inv = f_lo;
                } else {
                    if (tid == 0) {
                        double sum = 0.0;
                        for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
                        s_inv[0] = (float)(1.0 / sum);
                    }
                    bar();
                    inv = s_inv[0];
                }
                if (warp != 0) return;
                constexpr int PER = 16;
                float pv[PER];
                unsigned live = 0;
                for (int j = 0; j < PER; ++j) {
                    const int e = lane + 32 * j;
                    pv[j] = -INFINITY;
                    if (e < n_expert) { pv[j] = (float)(s_ex[e] * inv); live |= 1u << j; }
                }
                float my_w = 0.0f;
                int my_id = 0, nsel = 0;
                for (int i = 0; i < k; ++i) {
                    float bv = -INFINITY;
                    int bi = n_expert;
                    for (int j = 0; j < PER; ++j)
                        if (((live >> j) & 1u) && pv[j] > bv) { bv = pv[j]; bi = lane + 32 * j; }
                    for (int off = 16; off > 0; off >>= 1) {
                        const float ov = sycl::permute_group_by_xor(sg, bv, off);
                        const int oi = sycl::permute_group_by_xor(sg, bi, off);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (bi >= n_expert) break;
                    if ((bi & 31) == lane) live &= ~(1u << (bi >> 5));
                    if (lane == i) { my_w = bv; my_id = bi; }
                    nsel = i + 1;
                }
                if (nsel == k) {
                    double s = 0.0;
                    for (int i = 0; i < k; ++i) s += (double)sycl::select_from_group(sg, my_w, i);
                    const double sc = sycl::fmax(s, 6.103515625e-05);
                    if (lane < k) {
                        ids[(size_t)t * k + lane] = my_id;
                        weights[(size_t)t * k + lane] = (float)((double)my_w / sc);
                    }
                } else {
                    if (lane < nsel) { ids[(size_t)t * k + lane] = my_id; weights[(size_t)t * k + lane] = my_w; }
                    sycl::group_barrier(sg);
                    if (lane == 0) {
                        double s = 0.0;
                        for (int i = 0; i < k; ++i) s += (double)weights[(size_t)t * k + i];
                        const double sc = sycl::fmax(s, 6.103515625e-05);
                        for (int i = 0; i < k; ++i)
                            weights[(size_t)t * k + i] = (float)((double)weights[(size_t)t * k + i] / sc);
                    }
                }
            });
    });
}

__dpct_inline__ void router_top10_kernel(const float *__restrict__ logits,
                                         int n_tokens, int n_expert, int k,
                                         int *__restrict__ ids,
                                         float *__restrict__ weights,
                                         uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto s_raw = (unsigned char *)dpct_local;
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    unsigned char* s_taken = s_raw;
    double* s_ex = (double*) (s_raw + taken_bytes);
    auto &s_red = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[RT_MAX_THREADS / 32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_rid = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        int[RT_MAX_THREADS / 32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_sum = *sycl::ext::oneapi::group_local_memory_for_overwrite<double>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());

    const int t = item_ct1.get_group(2);
    if (t >= n_tokens) return;
    const int tid = item_ct1.get_local_id(2);
    const int nt = item_ct1.get_local_range(2);
    const float* l = logits + (size_t) t * n_expert;

    float mx = -INFINITY;
#pragma unroll
    for (int e = tid; e < n_expert; e += nt) mx = sycl::fmax(mx, l[e]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = sycl::fmax(
        mx, dpct::experimental::shift_sub_group_left(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                mx, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = mx;
    item_ct1.barrier();
    if (tid < 32) {
        const int nw = (nt + 31) >> 5;
        float v = (tid < nw) ? s_red[tid] : -INFINITY;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = sycl::fmax(
            v, dpct::experimental::shift_sub_group_left(
                   0xffffffffu,
                   sycl::ext::oneapi::this_work_item::get_sub_group(), v, off));
        if (tid == 0) s_red[0] = v;
    }
    item_ct1.barrier();
    mx = s_red[0];

#pragma unroll
    for (int e = tid; e < n_expert; e += nt)
        s_ex[e] = sycl::exp((double)l[e] - (double)mx);
    item_ct1.barrier();

    if (tid == 0) {
        double sum = 0.0;
#pragma unroll
        for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
        s_sum = sum;
    }
    item_ct1.barrier();
    const float inv = (float) (1.0 / s_sum);

    float* s_p = (float*) (s_ex + n_expert);
#pragma unroll
    for (int e = tid; e < n_expert; e += nt) s_p[e] = (float)(s_ex[e] * inv);
    item_ct1.barrier();

#pragma unroll
    for (int e = tid; e < n_expert; e += nt) s_taken[e] = 0;
    item_ct1.barrier();

    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
        for (int e = tid; e < n_expert; e += nt) {
            if (s_taken[e]) continue;
            const float pe = s_p[e];
            if (pe > bv) { bv = pe; bi = e; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = dpct::experimental::shift_sub_group_left(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bv, off);
            const int oi = dpct::experimental::shift_sub_group_left(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { s_red[tid >> 5] = bv; s_rid[tid >> 5] = bi; }
        item_ct1.barrier();
        if (tid < 32) {
            const int nw = (nt + 31) >> 5;
            float v = (tid < nw) ? s_red[tid] : -INFINITY;
            int ix = (tid < nw) ? s_rid[tid] : n_expert;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = dpct::experimental::shift_sub_group_left(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), v, off);
                const int oi = dpct::experimental::shift_sub_group_left(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), ix,
                    off);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (tid == 0 && ix < n_expert) {
                ids[(size_t) t * k + i] = ix;
                weights[(size_t) t * k + i] = v;
                s_taken[ix] = 1;
            }
        }
        item_ct1.barrier();
    }
    item_ct1.barrier();

    if (tid == 0) {
        double s = 0.0;
#pragma unroll
        for (int i = 0; i < k; ++i) s += (double)weights[(size_t)t * k + i];
        const double sc = sycl::fmax(s, 6.103515625e-05);
#pragma unroll
        for (int i = 0; i < k; ++i)
            weights[(size_t) t * k + i] = (float) ((double) weights[(size_t) t * k + i] / sc);
    }
}


#if defined(STRATA_HIP_GFX906)
constexpr int RW_PER = 8;
__global__ void __launch_bounds__(64) router_top10_wave_kernel(const float* __restrict__ logits, int n_tokens,
                                                               int n_expert, int k, int* __restrict__ ids,
                                                               float* __restrict__ weights) {
    __shared__ double s_ex[64 * RW_PER];
    __shared__ double s_sum;
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int lane = threadIdx.x;
    const float* l = logits + (size_t) t * n_expert;
    float lv[RW_PER];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < RW_PER; ++j) {
        const int e = lane + 64 * j;
        lv[j] = e < n_expert ? l[e] : -INFINITY;
        mx = fmaxf(mx, lv[j]);
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 64));
#pragma unroll
    for (int j = 0; j < RW_PER; ++j) {
        const int e = lane + 64 * j;
        if (e < n_expert) s_ex[e] = exp((double) lv[j] - (double) mx);
    }
    __syncthreads();
    if (lane == 0) {
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
        s_sum = sum;
    }
    __syncthreads();
    const float inv = (float) (1.0 / s_sum);
    float p[RW_PER];
#pragma unroll
    for (int j = 0; j < RW_PER; ++j) {
        const int e = lane + 64 * j;
        p[j] = e < n_expert ? (float) (s_ex[e] * inv) : -INFINITY;
    }
    unsigned taken = 0;
    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
#pragma unroll
        for (int j = 0; j < RW_PER; ++j) {
            const int e = lane + 64 * j;
            if (e >= n_expert || (taken >> j & 1u)) continue;
            if (p[j] > bv || (p[j] == bv && e < bi)) { bv = p[j]; bi = e; }
        }
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 64);
            const int oi = __shfl_xor(bi, off, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi >= n_expert) break;
        if ((bi & 63) == lane) taken |= 1u << (bi >> 6);
        if (lane == 0) { ids[(size_t) t * k + i] = bi; weights[(size_t) t * k + i] = bv; }
    }
    if (lane == 0) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) s += (double) weights[(size_t) t * k + i];
        const double sc = fmax(s, 6.103515625e-05);
        for (int i = 0; i < k; ++i)
            weights[(size_t) t * k + i] = (float) ((double) weights[(size_t) t * k + i] / sc);
    }
}
#endif

#if defined(__HIPCC__)
template <bool FORCE_SERIAL>
__global__ void router_top10_fast_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                                         int* __restrict__ ids, float* __restrict__ weights) {
    extern __shared__ unsigned char s_raw[];
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    double* s_ex = (double*) (s_raw + taken_bytes);
    __shared__ float s_red[RT_MAX_THREADS / 32];
    __shared__ double s_dred[RT_MAX_THREADS / 32];
    __shared__ float s_inv;
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nt = blockDim.x, nw = (nt + 31) >> 5;
    const float* l = logits + (size_t) t * n_expert;
    float mx = -INFINITY;
    for (int e = tid; e < n_expert; e += nt) mx = fmaxf(mx, l[e]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < nw) ? s_red[tid] : -INFINITY;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (tid == 0) s_red[0] = v;
    }
    __syncthreads();
    mx = s_red[0];
    double part = 0.0;
    for (int e = tid; e < n_expert; e += nt) {
        const double x = exp((double) l[e] - (double) mx);
        s_ex[e] = x;
        part += x;
    }
    for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
    if (lane == 0) s_dred[warp] = part;
    __syncthreads();
    double tot = 0.0;
    for (int w = 0; w < nw; ++w) tot += s_dred[w];
    const double lo = tot * (1.0 - 0x1p-40), hi = tot * (1.0 + 0x1p-40);
    const float f_lo = (float) (1.0 / hi), f_hi = (float) (1.0 / lo);
    float inv;
    if (!FORCE_SERIAL && tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
        inv = f_lo;
    } else {
        if (tid == 0) {
            double sum = 0.0;
            for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
            s_inv = (float) (1.0 / sum);
        }
        __syncthreads();
        inv = s_inv;
    }
    if (warp != 0) return;
    constexpr int PER = 16;
    float pv[PER];
    unsigned live = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = lane + 32 * j;
        pv[j] = -INFINITY;
        if (e < n_expert) { pv[j] = (float) (s_ex[e] * inv); live |= 1u << j; }
    }
    float my_w = 0.0f;
    int my_id = 0, nsel = 0;
    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (((live >> j) & 1u) && pv[j] > bv) { bv = pv[j]; bi = lane + 32 * j; }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi >= n_expert) break;
        if ((bi & 31) == lane) live &= ~(1u << (bi >> 5));
        if (lane == i) { my_w = bv; my_id = bi; }
        nsel = i + 1;
    }
    if (nsel == k) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) s += (double) __shfl_sync(0xffffffffu, my_w, i);
        const double sc = fmax(s, 6.103515625e-05);
        if (lane < k) {
            ids[(size_t) t * k + lane] = my_id;
            weights[(size_t) t * k + lane] = (float) ((double) my_w / sc);
        }
    } else {
        if (lane < nsel) { ids[(size_t) t * k + lane] = my_id; weights[(size_t) t * k + lane] = my_w; }
        __threadfence();
        if (lane == 0) {
            double s = 0.0;
            for (int i = 0; i < k; ++i) s += (double) weights[(size_t) t * k + i];
            const double sc = fmax(s, 6.103515625e-05);
            for (int i = 0; i < k; ++i)
                weights[(size_t) t * k + i] = (float) ((double) weights[(size_t) t * k + i] / sc);
        }
    }
}

void launch_generic(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights, void* stream,
                    int mode) {
    int threads = n_expert < RT_MAX_THREADS ? n_expert : RT_MAX_THREADS;
    threads = (threads + 31) & ~31;
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    const size_t smem = taken_bytes + (size_t) n_expert * sizeof(double) + (size_t) n_expert * sizeof(float);
    if (mode == 1) {
        router_top10_fast_kernel<false><<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
        return;
    }
    if (mode == 2) {
        router_top10_fast_kernel<true><<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
        return;
    }
    router_top10_kernel<<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
        logits, n_tokens, n_expert, k, ids, weights);
}
#endif

}

bool router_top10_variant(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                          void* stream, int variant) {
#if defined(__HIPCC__)
    if (n_tokens <= 0 || n_expert <= 64 || n_expert > 512 || k <= 0 || k > 32) return false;
    if (variant < 0 || variant > 2) return false;
    launch_generic(logits, n_tokens, n_expert, k, ids, weights, stream, variant);
    return cudaGetLastError() == cudaSuccess;
#else
    if (n_tokens <= 0 || n_expert <= 64 || n_expert > 512 || k <= 0 || k > 32 || variant < 0 || variant > 2)
        return false;
    auto& q = *strata::q_of(stream);
    if (variant == 1) launch_sycl_fast<false>(q, logits, n_tokens, n_expert, k, ids, weights);
    else if (variant == 2) launch_sycl_fast<true>(q, logits, n_tokens, n_expert, k, ids, weights);
    else {
        const int threads = (std::min(n_expert, RT_MAX_THREADS) + 31) & ~31;
        const size_t taken_bytes = ((size_t)n_expert + 15u) & ~size_t(15);
        const size_t smem = taken_bytes + n_expert * (sizeof(double) + sizeof(float));
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> local(sycl::range<1>(smem), h);
            h.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, (size_t)n_tokens * threads),
                                             sycl::range<3>(1, 1, threads)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                    router_top10_kernel(logits, n_tokens, n_expert, k, ids, weights,
                        local.get_multi_ptr<sycl::access::decorated::no>().get());
                });
        });
    }
    if (stream == nullptr) q.wait_and_throw();
    return true;
#endif
}

void router_top10(const float *logits, int n_tokens, int n_expert, int k,
                  int *ids, float *weights, void *stream) try {
    if (strata::a770_fast() && n_tokens > 0 && n_expert > 64 && n_expert <= 512 && k > 0 && k <= 32) {
        auto& q = *strata::q_of(stream);
        launch_sycl_fast<false>(q, logits, n_tokens, n_expert, k, ids, weights);
        if (stream == nullptr) q.wait_and_throw();
        return;
    }
#if defined(__HIPCC__)
    {
#if defined(STRATA_HIP_GFX906)
        static const bool old = std::getenv("STRATA_HIP_ROUTER_FAST") == nullptr;
#else
        static const bool old = std::getenv("STRATA_HIP_ROUTER_OLD") != nullptr;
#endif
        if (!old && n_tokens > 0 && n_expert > 64 && n_expert <= 512 && k > 0 && k <= 32) {
            launch_generic(logits, n_tokens, n_expert, k, ids, weights, stream, 1);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::fprintf(stderr, "router_top10 launch: %s\n", cudaGetErrorString(e));
                std::exit(1);
            }
            if (stream == nullptr) {
                const cudaError_t s = cudaDeviceSynchronize();
                if (s != cudaSuccess) {
                    std::fprintf(stderr, "router_top10: %s\n", cudaGetErrorString(s));
                    std::exit(1);
                }
            }
            return;
        }
    }
#endif
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;
    if (k > 64) {
        std::fprintf(stderr, "router_top10: k %d exceeds the kernel's 64\n", k);
        std::exit(1);
    }
    if (n_expert > RT_MAX_THREADS * 64) {
        std::fprintf(stderr, "router_top10: n_expert %d is past the kernel's %d\n", n_expert,
                     RT_MAX_THREADS * 64);
        std::exit(1);
    }
#if defined(STRATA_HIP_GFX906)
    if (n_expert <= 64 * RW_PER && !std::getenv("STRATA_ROUTER_BLOCK")) {
        router_top10_wave_kernel<<<(unsigned) n_tokens, 64, 0, (cudaStream_t) stream>>>(logits, n_tokens, n_expert, k,
                                                                                       ids, weights);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "router_top10 launch: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        if (stream == nullptr && cudaDeviceSynchronize() != cudaSuccess) std::exit(1);
        return;
    }
#endif
    int threads = n_expert < RT_MAX_THREADS ? n_expert : RT_MAX_THREADS;
    threads = (threads + 31) & ~31;
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    const size_t smem =
        taken_bytes + (size_t)n_expert * sizeof(double) +
        (size_t)n_expert * sizeof(float);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            strata::q_of(stream)->get_device(),
            {sycl::aspect::fp64});

        strata::q_of(stream)
            ->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(smem), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class router_top10_kernel_3e0655>>(
                    sycl::nd_range<3>(sycl::range(1, 1, (unsigned)n_tokens) *
                                          sycl::range(1, 1, threads),
                                      sycl::range(1, 1, threads)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        router_top10_kernel(
                            logits, n_tokens, n_expert, k, ids, weights,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
    }
    const dpct::err0 e = 0;

    if (stream == nullptr) {
        const dpct::err0 s = DPCT_CHECK_ERROR(
            dpct::get_current_device().queues_wait_and_throw());
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}
