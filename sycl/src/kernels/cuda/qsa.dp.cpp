#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/core/emulate.hpp"
#include "strata/kernels/qsa.hpp"

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/mrope.hpp"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int THREADS = 128;

void fail(const char* what) {
    std::fprintf(stderr, "qsa: %s\n", what);
    std::exit(1);
}

void check_launch(const char* what) {
    const dpct::err0 e = 0;
}

void check_sync(const char *what) try {
    const dpct::err0 e =
        DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw());
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void validate(const QsaShapes& s, const char* who) {
    if (s.n_head <= 0 || s.n_head_kv <= 0 || s.head_dim <= 0 || s.idx_dim <= 0 || s.idx_n_head <= 0 ||
        s.idx_block < 2 || s.page_size < 1) {
        std::fprintf(stderr, "qsa: %s: geometry is not set up\n", who);
        std::exit(1);
    }
    if (s.n_head % s.n_head_kv != 0) {
        std::fprintf(stderr, "qsa: %s: n_head %lld is not a multiple of n_head_kv %lld\n", who,
                     (long long) s.n_head, (long long) s.n_head_kv);
        std::exit(1);
    }
    if (s.head_dim % 4 != 0) {
        std::fprintf(stderr, "qsa: %s: head_dim %lld must be a multiple of 4 (the gather copies uint2)\n", who,
                     (long long) s.head_dim);
        std::exit(1);
    }
    if (s.n_rot <= 0 || s.n_rot % 2 != 0 || s.n_rot > s.head_dim || s.n_rot > s.idx_dim) {
        std::fprintf(stderr, "qsa: %s: n_rot %lld must be even and <= head_dim %lld and idx_dim %lld\n", who,
                     (long long) s.n_rot, (long long) s.head_dim, (long long) s.idx_dim);
        std::exit(1);
    }
    if (s.idx_n_head > 32) {
        std::fprintf(stderr, "qsa: %s: idx_n_head %lld > 32 (one warp per indexer head)\n", who,
                     (long long) s.idx_n_head);
        std::exit(1);
    }
}

__dpct_inline__ float h2f(uint16_t bits) { return f32_from_f16(bits); }

__dpct_inline__ void
kv_append_kernel(uint16_t *__restrict__ k_pool, uint16_t *__restrict__ v_pool,
                 const int32_t *__restrict__ table,
                 const int32_t *__restrict__ step,
                 const float *__restrict__ kcur, const float *__restrict__ vcur,
                 int kv_heads, int head_dim, int page_size, KvHostPools host) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long pos = (long long)*(step + kStepPos);
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= kv_heads * head_dim) return;
    const int h = i / head_dim, d = i - h * head_dim;
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        k_pool[row * head_dim + d] = f16_from_f32(kcur[i]);
        v_pool[row * head_dim + d] = f16_from_f32(vcur[i]);
    }
    if (host.k_pool != nullptr) {
        const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        host.k_pool[row * head_dim + d] = f16_from_f32(kcur[i]);
        host.v_pool[row * head_dim + d] = f16_from_f32(vcur[i]);
    }
}

__dpct_inline__ void indexer_key_append_kernel(
    const float *__restrict__ raw, const int32_t *__restrict__ pos_dev,
    int pos_base, const float *__restrict__ w_k_norm, float eps,
    float *__restrict__ tail, float *__restrict__ dead,
    float *__restrict__ pooled, int32_t *__restrict__ block_pos, int idx_dim,
    int r, int n_rot, const float *__restrict__ cos_tab,
    const float *__restrict__ sin_tab, const int32_t *__restrict__ mtab,
    uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto s_mean = (double *)dpct_local;
    const int d = item_ct1.get_local_id(2);
    const int pos = (int)*pos_dev;
    const int slot = pos % r;

    if (slot < r - 1) tail[(size_t) slot * idx_dim + d] = raw[d];

    if (pos == 0) {
        double p = (double) raw[d];
        double ss = 0.0;
        for (int i = 0; i < idx_dim; ++i) {
            const double v = (double) raw[i];
            ss = ss + v * v;
        }
        const double inv = 1.0 / sycl::sqrt(ss / (double)idx_dim + (double)eps);
        float y = (float) (p * inv * (double) w_k_norm[d]);
        if (d < n_rot) y *= cos_tab[d % (n_rot / 2)];
        dead[d] = y;
        pooled[d] = y;
    }

    if (slot != r - 1) return;
    item_ct1.barrier();

    double m = 0.0;
#pragma unroll
    for (int j = 0; j < r - 1; ++j)
        m = m + (double)tail[(size_t)j * idx_dim + d];
    m = m + (double)raw[d];
    m = m / (double) r;
    s_mean[d] = m;
    item_ct1.barrier();

    double ss = 0.0;
#pragma unroll
    for (int i = 0; i < idx_dim; ++i) ss = ss + s_mean[i] * s_mean[i];
    const double inv = 1.0 / sycl::sqrt(ss / (double)idx_dim + (double)eps);

    const int b = pos / r;
    pooled[(size_t) b * idx_dim + d] = (float) (m * inv * (double) w_k_norm[d]);
    pooled[(size_t) (b + 1) * idx_dim + d] = dead[d];
    if (d == 0) *block_pos = (int32_t) (pos_base + b * r);
    item_ct1.barrier();

    const int half = n_rot / 2;
    if (d < half) {
        float* row = pooled + (size_t) b * idx_dim;
        const size_t toff = (size_t) mrope_pos(mtab, pos_base + b * r, d) * half;
        rope_neox_pair(row[d], row[half + d], cos_tab[toff + d], sin_tab[toff + d], row[d], row[half + d]);
    }
}

__dpct_inline__ void qsa_index_kernel(const float *__restrict__ pooled,
                                      const float *__restrict__ q_idx,
                                      const float *__restrict__ bias,
                                      int idx_n_head, int idx_dim, long long r,
                                      const int32_t *__restrict__ step,
                                      float *__restrict__ cell_scores) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long n_bid = (long long)*(step + kStepNBid);
    const long long n_kv = (long long)*(step + kStepNKv);
    auto &s_dot =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<double[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const long long b = item_ct1.get_group(2);
    if (b > n_bid) return;
    const int wid = item_ct1.get_local_id(2) >> 5,
              lane = item_ct1.get_local_id(2) & 31;
    if (wid == 0) s_dot[lane] = 0.0;
    item_ct1.barrier(sycl::access::fence_space::local_space);

    double acc = 0.0;
#pragma unroll
    for (int d = lane; d < idx_dim; d += 32)
        acc = acc + (double)pooled[(size_t)b * idx_dim + d] *
                        (double)q_idx[(size_t)wid * idx_dim + d];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc =
        acc + dpct::experimental::permute_sub_group_by_xor(
                  0xffffffffu,
                  sycl::ext::oneapi::this_work_item::get_sub_group(), acc, o);
    if (lane == 0) s_dot[wid] = acc;
    item_ct1.barrier(sycl::access::fence_space::local_space);

    if (item_ct1.get_local_id(2) != 0) return;
    double score = 0.0;
#pragma unroll
    for (int h = 0; h < idx_n_head; ++h) score +=
        (s_dot[h] > 0.0) ? s_dot[h] : 0.0;
    if (bias != nullptr) score += (double) bias[b];
    long long lo = b * r, hi = lo + r;
    if (b == n_bid) hi = n_kv;
    if (hi > n_kv) hi = n_kv;
    float sc = (float) score;
    if (b == n_bid && n_kv % r != 0) sc += 1e9f;
#pragma unroll
    for (long long j = lo; j < hi; ++j) cell_scores[j] = sc;
}

__dpct_inline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b;
    memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

constexpr int TOPK_THREADS = 256;

__dpct_inline__ void topk_kernel(const float *__restrict__ scores,
                                 const int32_t *__restrict__ step,
                                 int *__restrict__ out_ids) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long n_kv = (long long)*(step + kStepNKv);
    const long long width = (long long)*(step + kStepWidth);
    auto &s_a =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[TOPK_THREADS]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_b =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[TOPK_THREADS]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_cgt =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<long long>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_local_id(2);
    const long long chunk = (n_kv + TOPK_THREADS - 1) / TOPK_THREADS;
    const long long lo = (long long) t * chunk;
    long long hi = lo + chunk;
    if (hi > n_kv) hi = n_kv;

    uint32_t v = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = v | (1u << bit);
        int c = 0;
#pragma unroll
        for (long long j = lo; j < hi;
             ++j) if (order_key(scores[j]) >= cand)++ c;
        s_a[t] = c;
        item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int s = TOPK_THREADS / 2; s > 0; s >>= 1) {
            if (t < s) s_a[t] += s_a[t + s];
            item_ct1.barrier(sycl::access::fence_space::local_space);
        }
        const int tot = s_a[0];
        item_ct1.barrier(
            sycl::access::fence_space::local_space);
        if (tot >= (int) width) v = cand;
    }
    const uint32_t thr = v;

    int gt = 0, eq = 0;
    for (long long j = lo; j < hi; ++j) {
        const uint32_t k = order_key(scores[j]);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (t == 0) {
        long long ag = 0, ae = 0;
        for (int i = 0; i < TOPK_THREADS; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = (int) ag;
            s_b[i] = (int) ae;
            ag += g;
            ae += e;
        }
        s_cgt = ag;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const long long off_eq = s_b[t];
    const long long eq_budget = width - s_cgt;

    int sel = 0;
    {
        long long e = off_eq;
        for (long long j = lo; j < hi; ++j) {
            const uint32_t k = order_key(scores[j]);
            if (k > thr) ++sel;
            else if (k == thr && e < eq_budget) { ++sel; ++e; }
        }
    }
    s_a[t] = sel;
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (t == 0) {
        long long a = 0;
        for (int i = 0; i < TOPK_THREADS; ++i) {
            const int c = s_a[i];
            s_a[i] = (int) a;
            a += c;
        }
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);

    long long w = s_a[t];
    long long e = off_eq;
    for (long long j = lo; j < hi; ++j) {
        const uint32_t k = order_key(scores[j]);
        if (k > thr) out_ids[w++] = (int) j;
        else if (k == thr && e < eq_budget) { ++e; out_ids[w++] = (int) j; }
    }
}

__dpct_inline__ void kv_gather_kernel(
    const uint16_t *__restrict__ k_pool, const uint16_t *__restrict__ v_pool,
    const int32_t *__restrict__ table, const int32_t *__restrict__ ids,
    const int32_t *__restrict__ step, int kv_heads, int head_dim, int page_size,
    uint16_t *__restrict__ k_scratch, uint16_t *__restrict__ v_scratch) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long n_ids = (long long)*(step + kStepWidth);
    const int per = head_dim / 4;
    const long long total = n_ids * kv_heads * per;
    const long long i =
        item_ct1.get_group(2) * (long long)item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const int rem = (int) (i % (kv_heads * (long long) per));
    const int h = rem / per, q = rem - h * per;
    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long src = ((page * kv_heads + h) * page_size + (cell % page_size)) * (long long) per + q;
    const long long dst = (id * kv_heads + h) * (long long) per + q;
    reinterpret_cast<sycl::uint2 *>(k_scratch)[dst] =
        reinterpret_cast<const sycl::uint2 *>(k_pool)[src];
    reinterpret_cast<sycl::uint2 *>(v_scratch)[dst] =
        reinterpret_cast<const sycl::uint2 *>(v_pool)[src];
}

__dpct_inline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = sycl::fmax(
        v, dpct::experimental::permute_sub_group_by_xor(
               0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
               v, o));
    return v;
}

__dpct_inline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v +=
        dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            o);
    return v;
}

__dpct_inline__ void qsa_attend_kernel(
    const float *__restrict__ q, const uint16_t *__restrict__ k_scratch,
    const uint16_t *__restrict__ v_scratch, const int32_t *__restrict__ step,
    int n_head, int n_head_kv, int head_dim, float *__restrict__ attn,
    float *__restrict__ weights, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long n_ids = (long long)*(step + kStepWidth);
    auto s_w = (float *)dpct_local;
    float* red = s_w;
    float* w = s_w + 32;
    const int h = item_ct1.get_group(2);
    const int d = item_ct1.get_local_id(2);
    if (n_ids == 0) {
#pragma unroll
        for (int i = d; i < head_dim; i += item_ct1.get_local_range(2))
            attn[(size_t)h * head_dim + i] = 0.0f;
        return;
    }
    const int kv = h / (n_head / n_head_kv);
    const float scale = 1.0f / sycl::sqrt((float)head_dim);
    const int lane = d & 31, wid = d >> 5,
              nwarp = (int)((item_ct1.get_local_range(2) + 31) >> 5);

    for (long long j = d; j < n_ids; j += item_ct1.get_local_range(2)) {
        const uint16_t* krow = k_scratch + (j * n_head_kv + kv) * head_dim;
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < head_dim; ++i) acc +=
            h2f(krow[i]) * q[(size_t)h * head_dim + i];
        w[j] = acc * scale;
    }
    item_ct1.barrier();

    float mx = -FLT_MAX;
#pragma unroll
    for (long long j = d; j < n_ids; j += item_ct1.get_local_range(2))
        mx = sycl::fmax(mx, w[j]);
    mx = warp_max(mx);
    if (lane == 0) red[wid] = mx;
    item_ct1.barrier();
    if (wid == 0) {
        mx = (lane < nwarp) ? red[lane] : -FLT_MAX;
        mx = warp_max(mx);
        if (lane == 0) red[0] = mx;
    }
    item_ct1.barrier();
    mx = red[0];
    item_ct1.barrier();

    float sum = 0.0f;
    for (long long j = d; j < n_ids; j += item_ct1.get_local_range(2)) {
        const float e = sycl::native::exp(w[j] - mx);
        w[j] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    if (lane == 0) red[wid] = sum;
    item_ct1.barrier();
    if (wid == 0) {
        sum = (lane < nwarp) ? red[lane] : 0.0f;
        sum = warp_sum(sum);
        if (lane == 0) red[0] = 1.0f / sum;
    }
    item_ct1.barrier();
    const float inv = red[0];
    item_ct1.barrier();

    float acc = 0.0f;
#pragma unroll
    for (long long j = 0; j < n_ids; ++j)
        acc += (w[j] * inv) * h2f(v_scratch[(j * n_head_kv + kv) * head_dim + d]);
    attn[(size_t) h * head_dim + d] = acc;
    if (weights != nullptr) {
#pragma unroll
        for (long long j = d; j < n_ids; j += item_ct1.get_local_range(2))
            weights[(size_t)h * n_ids + j] = w[j] * inv;
    }
}

__dpct_inline__ void qsa_gate_apply_kernel(const float *__restrict__ attn,
                                           const float *__restrict__ q_full,
                                           int n_head, int head_dim,
                                           uint16_t *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long i =
        item_ct1.get_group(2) * (long long)item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i >= (long long) n_head * head_dim) return;
    const int h = (int) (i / head_dim), d = (int) (i % head_dim);
    const double g = (double) q_full[((size_t) h * 2 * head_dim) + head_dim + d];
    const double sig = 1.0 / (1.0 + sycl::exp(-g));
    out[i] = f16_from_f32((float) ((double) attn[i] * sig));
}

inline unsigned grid_for(long long n, int threads) {
    return (unsigned) ((n + threads - 1) / threads);
}

}

namespace {

int32_t *step_scratch() try {
    static int32_t* d_step = nullptr;
    if (d_step == nullptr) {
        if (DPCT_CHECK_ERROR(
                d_step = (int32_t *)sycl::malloc_device(
                    qsa_step_bytes(), dpct::get_in_order_queue())) != 0) {
            std::fprintf(stderr, "qsa: step upload: cudaMalloc failed\n");
            std::exit(1);
        }
    }
    return d_step;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void step_upload_raw(const int32_t *h_step) try {
    int32_t* d = step_scratch();
    if (DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
            d, h_step, qsa_step_bytes()).wait()) != 0) {
        std::fprintf(stderr, "qsa: step upload: cudaMemcpy failed\n");
        std::exit(1);
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

const int32_t* step_upload(int64_t pos, int64_t n_kv_hint, const QsaShapes& s) {
    int32_t h[kStepCount];
    qsa_step_fill(h, pos, s);
    if (n_kv_hint >= 0 && n_kv_hint != (int64_t) h[kStepNKv]) {
        std::fprintf(stderr, "qsa: step upload: n_kv %lld disagrees with pos+1 = %d\n", (long long) n_kv_hint,
                     h[kStepNKv]);
        std::exit(1);
    }
    step_upload_raw(h);
    return step_scratch();
}

const int32_t* step_upload_width(int64_t width, const QsaShapes& s) {
    int32_t h[kStepCount];
    for (int i = 0; i < kStepCount; ++i) h[i] = 0;
    h[kStepWidth] = (int32_t) width;
    (void) s;
    step_upload_raw(h);
    return step_scratch();
}

}

void kv_append_step(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* step,
                    const float* kcur, const float* vcur, const QsaShapes& s, void* stream, const KvHostPools* host) {
    validate(s, "kv_append");
    if (step == nullptr) fail("kv_append: step is null");
    const long long n = s.n_head_kv * s.head_dim;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->submit([&](sycl::handler &cgh) {
                KvHostPools host_host_KvHostPools_ct9 =
                    host ? *host : KvHostPools{};

                cgh.parallel_for<
                    dpct_kernel_name<class kv_append_kernel_19f129>>(
                    sycl::nd_range<3>(sycl::range(1, 1, grid_for(n, THREADS)) *
                                          sycl::range(1, 1, THREADS),
                                      sycl::range(1, 1, THREADS)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        kv_append_kernel(k_pool, v_pool, page_table, step, kcur,
                                         vcur, (int)s.n_head_kv,
                                         (int)s.head_dim, (int)s.page_size,
                                         host_host_KvHostPools_ct9);
                    });
            });
    }
    check_launch("kv_append");
    if (stream == nullptr) check_sync("kv_append");
}

void qsa_index_step(const float* pooled, const float* q_idx, const float* bias, const QsaShapes& s,
                    const int32_t* step, int64_t max_blocks, float* cell_scores, void* stream) {
    validate(s, "qsa_index");
    if (step == nullptr) fail("qsa_index: step is null");
    if (max_blocks <= 0) fail("qsa_index: max_blocks must be positive");
    const int threads = 32 * (int) s.idx_n_head;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            strata::q_of(stream)->get_device(),
            {sycl::aspect::fp64});

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class qsa_index_kernel_bb65cd>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)max_blocks) *
                                      sycl::range(1, 1, threads),
                                  sycl::range(1, 1, threads)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        qsa_index_kernel(pooled, q_idx, bias, (int)s.idx_n_head,
                                         (int)s.idx_dim, s.idx_block, step,
                                         cell_scores);
                    });
    }
    check_launch("qsa_index");
    if (stream == nullptr) check_sync("qsa_index");
}

void topk_512_step(const float* cell_scores, const QsaShapes& s, int64_t cap, const int32_t* step,
                   int32_t* ids, void* stream) {
    validate(s, "topk_512");
    if (step == nullptr) fail("topk_512: step is null");
    const int64_t width_max = qsa_selection_width(kTopkMaxCells, s);
    if (cap < width_max) {
        std::fprintf(stderr, "qsa: topk_512: cap %lld < the largest possible selection width %lld\n",
                     (long long) cap, (long long) width_max);
        std::exit(1);
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class topk_kernel_97d5c9>>(
                sycl::nd_range<3>(sycl::range(1, 1, TOPK_THREADS),
                                  sycl::range(1, 1, TOPK_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    topk_kernel(cell_scores, step, ids);
                });
    }
    check_launch("topk_512");
    if (stream == nullptr) check_sync("topk_512");
}

void kv_gather_step(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                    const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                    uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather");
    if (step == nullptr) fail("kv_gather: step is null");
    if (max_ids <= 0) return;
    const long long total = max_ids * s.n_head_kv * (s.head_dim / 4);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class kv_gather_kernel_3473e7>>(
                sycl::nd_range<3>(sycl::range(1, 1, grid_for(total, 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    kv_gather_kernel(k_pool, v_pool, page_table, ids, step,
                                     (int)s.n_head_kv, (int)s.head_dim,
                                     (int)s.page_size, k_scratch, v_scratch);
                });
    }
    check_launch("kv_gather");
    if (stream == nullptr) check_sync("kv_gather");
}

void qsa_attend_step(const float *q, const uint16_t *k_scratch,
                     const uint16_t *v_scratch, const int32_t *step,
                     int64_t max_ids, const QsaShapes &s, float *attn,
                     float *weights, void *stream) try {
    validate(s, "qsa_attend");
    if (step == nullptr) fail("qsa_attend: step is null");
    if (max_ids <= 0) fail("qsa_attend: max_ids must be positive");
    const size_t smem = (size_t)(max_ids + 32) * sizeof(float);
    static size_t s_configured_dev[64] = {};
    int cur_dev = 0;
    cur_dev = dpct::get_current_device_id();
    size_t& s_configured = s_configured_dev[(cur_dev >= 0 && cur_dev < 64) ? cur_dev : 0];
    if (smem > s_configured) {
        int dev = 0, max_shared = 0;
        dev = dpct::get_current_device_id();
        max_shared = dpct::get_device(dev).get_local_mem_size();
        max_shared = strata::smem_optin_of(max_shared);
        if ((int) smem > max_shared) {
            std::fprintf(stderr, "qsa: qsa_attend: max_ids %lld needs %zu B of shared, over the %d B limit\n",
                         (long long) max_ids, smem, max_shared);
            std::exit(1);
        }
        const dpct::err0 e =
            0;

        s_configured = smem;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(smem), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class qsa_attend_kernel_6a355d>>(
                    sycl::nd_range<3>(
                        sycl::range(1, 1, (unsigned)s.n_head) *
                            sycl::range(1, 1, (unsigned)s.head_dim),
                        sycl::range(1, 1, (unsigned)s.head_dim)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        qsa_attend_kernel(
                            q, k_scratch, v_scratch, step, (int)s.n_head,
                            (int)s.n_head_kv, (int)s.head_dim, attn, weights,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
    }
    check_launch("qsa_attend");
    if (stream == nullptr) check_sync("qsa_attend");
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void qsa_step_fill(int32_t* host_step, int64_t pos, const QsaShapes& s) {
    if (host_step == nullptr) return;
    if (pos < 0) fail("qsa_step_fill: pos < 0");
    const int64_t n_kv = pos + 1;
    host_step[kStepPos] = (int32_t) pos;
    host_step[kStepNKv] = (int32_t) n_kv;
    host_step[kStepNBid] = (int32_t) (n_kv / s.idx_block);
    host_step[kStepWidth] = (int32_t) qsa_selection_width(n_kv, s);
}

void kv_append(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, int64_t pos,
               const float* kcur, const float* vcur, const QsaShapes& s, void* stream) {
    if (pos < 0) { validate(s, "kv_append"); fail("kv_append: pos < 0"); }
    kv_append_step(k_pool, v_pool, page_table, step_upload(pos, -1, s), kcur, vcur, s, stream);
}

void indexer_key_append(const float* raw, const int32_t* pos_dev, int32_t pos_base, const float* w_k_norm,
                        float eps, const QsaIndexerBuffers& b, const QsaShapes& s, const float* cos_tab,
                        const float* sin_tab, void* stream) {
    validate(s, "indexer_key_append");
    if (pos_dev == nullptr) fail("indexer_key_append: pos_dev is null");
    if (b.tail == nullptr || b.dead == nullptr || b.pooled == nullptr || b.block_pos == nullptr)
        fail("indexer_key_append: the indexer buffers are not all set (tail/dead/pooled/block_pos)");
    const int threads = (int) s.idx_dim;
    const size_t smem = (size_t)s.idx_dim * sizeof(double);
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

                auto mrope_table_ct14 = mrope_table();

                cgh.parallel_for<
                    dpct_kernel_name<class indexer_key_append_kernel_9e74e0>>(
                    sycl::nd_range<3>(sycl::range(1, 1, threads),
                                      sycl::range(1, 1, threads)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        indexer_key_append_kernel(
                            raw, pos_dev, (int)pos_base, w_k_norm, eps, b.tail,
                            b.dead, b.pooled, b.block_pos, (int)s.idx_dim,
                            (int)s.idx_block, (int)s.n_rot, cos_tab, sin_tab,
                            mrope_table_ct14,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
    }
    check_launch("indexer_key_append");
    if (stream == nullptr) check_sync("indexer_key_append");
}

void qsa_index(const float* pooled, int64_t n_bid, const float* q_idx, const float* bias, const QsaShapes& s,
               int64_t n_kv, float* cell_scores, void* stream) {
    validate(s, "qsa_index");
    if (n_bid < 0 || n_kv <= 0) fail("qsa_index: n_bid < 0 or n_kv <= 0");
    if ((n_kv / s.idx_block) != n_bid) {
        std::fprintf(stderr, "qsa: qsa_index: n_bid %lld is not n_kv %lld / r %lld\n", (long long) n_bid,
                     (long long) n_kv, (long long) s.idx_block);
        std::exit(1);
    }
    qsa_index_step(pooled, q_idx, bias, s, step_upload(n_kv - 1, n_kv, s), n_bid + 1, cell_scores, stream);
}

void topk_512(const float* cell_scores, int64_t n_kv, const QsaShapes& s, int64_t cap, int32_t* ids,
              void* stream) {
    validate(s, "topk_512");
    if (n_kv <= 0) return;
    if (n_kv > kTopkMaxCells) {
        std::fprintf(stderr, "qsa: topk_512: n_kv %lld > kTopkMaxCells %lld (one block; phase 3 replaces this)\n",
                     (long long) n_kv, (long long) kTopkMaxCells);
        std::exit(1);
    }
    topk_512_step(cell_scores, s, cap, step_upload(n_kv - 1, n_kv, s), ids, stream);
}

void kv_gather(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* ids,
               int64_t n_ids, const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather");
    if (n_ids <= 0) return;
    kv_gather_step(k_pool, v_pool, page_table, ids, step_upload_width(n_ids, s), n_ids, s, k_scratch,
                   v_scratch, stream);
}

void qsa_attend(const float* q, const uint16_t* k_scratch, const uint16_t* v_scratch, int64_t n_ids,
                const QsaShapes& s, float* attn, float* weights, void* stream) {
    validate(s, "qsa_attend");
    if (n_ids < 0) fail("qsa_attend: n_ids < 0");
    if (n_ids == 0) {
        qsa_attend_step(q, k_scratch, v_scratch, step_upload_width(0, s),
                        qsa_selection_width(kTopkMaxCells, s), s, attn, weights, stream);
        return;
    }
    qsa_attend_step(q, k_scratch, v_scratch, step_upload_width(n_ids, s), n_ids, s, attn, weights, stream);
}

__dpct_inline__ void qsa_gate_apply_f32_kernel(const float *__restrict__ attn,
                                               const float *__restrict__ q_full,
                                               int n_head, int head_dim,
                                               float *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long i =
        item_ct1.get_group(2) * (long long)item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i >= (long long) n_head * head_dim) return;
    const int h = (int) (i / head_dim), d = (int) (i % head_dim);
    const double g = (double) q_full[((size_t) h * 2 * head_dim) + head_dim + d];
    const double sig = 1.0 / (1.0 + sycl::exp(-g));
    out[i] = (float) ((double) attn[i] * sig);
}

void qsa_gate_apply_f32(const float* attn, const float* q_full, const QsaShapes& s, float* out, void* stream) {
    validate(s, "qsa_gate_apply_f32");
    const long long n = s.n_head * s.head_dim;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            strata::q_of(stream)->get_device(),
            {sycl::aspect::fp64});

        strata::q_of(stream)
            ->parallel_for<
                dpct_kernel_name<class qsa_gate_apply_f32_kernel_7cff4f>>(
                sycl::nd_range<3>(sycl::range(1, 1, grid_for(n, 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    qsa_gate_apply_f32_kernel(attn, q_full, (int)s.n_head,
                                              (int)s.head_dim, out);
                });
    }
    check_launch("qsa_gate_apply_f32");
    if (stream == nullptr) check_sync("qsa_gate_apply_f32");
}

void qsa_gate_apply(const float* attn, const float* q_full, const QsaShapes& s, uint16_t* out, void* stream) {
    validate(s, "qsa_gate_apply");
    const long long n = s.n_head * s.head_dim;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            strata::q_of(stream)->get_device(),
            {sycl::aspect::fp64});

        strata::q_of(stream)
            ->parallel_for<
                dpct_kernel_name<class qsa_gate_apply_kernel_650dec>>(
                sycl::nd_range<3>(sycl::range(1, 1, grid_for(n, 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    qsa_gate_apply_kernel(attn, q_full, (int)s.n_head,
                                          (int)s.head_dim, out);
                });
    }
    check_launch("qsa_gate_apply");
    if (stream == nullptr) check_sync("qsa_gate_apply");
}

}
