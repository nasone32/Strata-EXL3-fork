#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/native_gr_postops.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
bool fp32_activations = false;
bool native_mmvf = false;

__dpct_inline__ uint16_t f32_to_bf16_bits(float f) { return bf16_from_f32(f); }
__dpct_inline__ float bf16_bits_to_f32(uint16_t h) { return f32_from_bf16(h); }
__dpct_inline__ float activation_f32(float x) { return x; }
__dpct_inline__ float activation_f32(uint16_t x) { return bf16_bits_to_f32(x); }
__dpct_inline__ void store_activation(float *dst, int i, float x) {
    dst[i] = x;
}
__dpct_inline__ void store_activation(uint16_t *dst, int i, float x) {
    dst[i] = f32_to_bf16_bits(x);
}

__dpct_inline__ float silu_f(float x) {
    return x / (1.0f + sycl::native::exp(-x));
}
__dpct_inline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + sycl::native::exp(-x));
}

__dpct_inline__ double warp_sum(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v +=
        dpct::experimental::shift_sub_group_left(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            off);
    return dpct::experimental::select_from_sub_group(
        0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), v, 0);
}

__dpct_inline__ float warp_sumf(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v +=
        dpct::experimental::shift_sub_group_left(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            off);
    return dpct::experimental::select_from_sub_group(
        0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), v, 0);
}

inline float block_sumf(float v, double *scratch_raw) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    float *scratch = (float *)scratch_raw;
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    v = warp_sumf(v);
    if (lane == 0) scratch[warp] = v;
    item_ct1.barrier();
    const int nw = ((int)item_ct1.get_local_range(2) + 31) >> 5;
    v = (item_ct1.get_local_id(2) < nw) ? scratch[item_ct1.get_local_id(2)]
                                        : 0.0f;
    if (warp == 0) v = warp_sumf(v);
    if (item_ct1.get_local_id(2) == 0) scratch[0] = v;
    item_ct1.barrier();
    return scratch[0];
}

double block_sum(double v, double* scratch) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    v = warp_sum(v);
    if (lane == 0) scratch[warp] = v;
    item_ct1.barrier();
    const int nw = ((int)item_ct1.get_local_range(2) + 31) >> 5;
    v = (item_ct1.get_local_id(2) < nw) ? scratch[item_ct1.get_local_id(2)]
                                        : 0.0;
    if (warp == 0) v = warp_sum(v);
    if (item_ct1.get_local_id(2) == 0) scratch[0] = v;
    item_ct1.barrier();
    return scratch[0];
}

template <bool FP32_ACT>
__dpct_inline__ void gr_norm_kernel(const float *__restrict__ R,
                                    const float *__restrict__ w_norm, float eps,
                                    int n_embd, float *__restrict__ xn,
                                    uint16_t *__restrict__ xq) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &scratch = *sycl::ext::oneapi::group_local_memory_for_overwrite<double[8]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int c = item_ct1.get_group(2);
    const float* Rc = R + (size_t) c * n_embd;
    float* xnc = xn + (size_t) c * n_embd;
    uint16_t* xqc = xq + (size_t) c * n_embd;

    float ss = 0.0f;
    for (int d = item_ct1.get_local_id(2); d < n_embd;
         d += item_ct1.get_local_range(2)) {
        const float v = Rc[d];
        ss += v * v;
    }
    const float ms = block_sumf(ss, scratch) / (float) n_embd;
    const float rs = sycl::rsqrt(ms + eps);
    for (int d = item_ct1.get_local_id(2); d < n_embd;
         d += item_ct1.get_local_range(2)) {
        const float x = Rc[d] * rs * w_norm[(size_t) c * n_embd + d];
        xnc[d] = x;
        if constexpr (!FP32_ACT) xqc[d] = f32_to_bf16_bits(x);
    }
}

template <typename Activation>
__dpct_inline__ void gr_down_kernel(const Activation *__restrict__ xq,
                                    const uint16_t *__restrict__ w_down,
                                    int hc_dim, int hc_lr, int hc,
                                    Activation *__restrict__ lq) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int k = item_ct1.get_group(2);
    if (k >= hc_lr) return;
    const int lane = item_ct1.get_local_id(2) & 31;
    const int warp = item_ct1.get_local_id(2) >> 5;
    const int nw = (int)(item_ct1.get_local_range(2) >>
                         5);
    const uint16_t* row = w_down + (size_t) k * hc_dim;
    float acc = 0.0f;
#pragma unroll
    for (int i = warp * 32 + lane; i < hc_dim; i += nw * 32)
        acc += activation_f32(xq[i]) * bf16_bits_to_f32(row[i]);
    acc = warp_sumf(acc);

    auto &part =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[WARPS]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (lane == 0) part[warp] = acc;
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (warp == 0) {
        float t = (lane < nw) ? part[lane] : 0.0f;
        t = warp_sumf(t);
        if (lane == 0) store_activation(lq, k, silu_f(t / (float) hc));
    }
}

template <typename Activation>
__dpct_inline__ void gr_gate_kernel(const Activation *__restrict__ lq,
                                    const uint16_t *__restrict__ w_up,
                                    const float *__restrict__ xn, int hc_dim,
                                    int hc_lr, float *__restrict__ gated) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i =
        item_ct1.get_group(2) * WARPS + (item_ct1.get_local_id(2) >> 5);
    if (i >= hc_dim) return;
    const int lane = item_ct1.get_local_id(2) & 31;
    const uint16_t* row = w_up + (size_t) i * hc_lr;
    float acc = 0.0f;
#pragma unroll
    for (int k = lane; k < hc_lr; k += 32)
        acc += activation_f32(lq[k]) * bf16_bits_to_f32(row[k]);
    acc = warp_sumf(acc);
    if (lane == 0) gated[i] = xn[i] * sigmoid_f(acc);
}

__dpct_inline__ void gr_mean_kernel(const float *__restrict__ gated, int n_embd,
                                    int hc, float *__restrict__ mixed) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int d = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (d >= n_embd) return;
    float m = 0.0f;
#pragma unroll
    for (int c = 0; c < hc; ++c) m += gated[(size_t)c * n_embd + d];
    mixed[d] = m / (float) hc;
}

template <typename Activation>
__dpct_inline__ void gr_inject_kernel(const Activation *__restrict__ xq,
                                      const uint16_t *__restrict__ w_inject,
                                      int hc_dim, int hc,
                                      float *__restrict__ inject) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int c = item_ct1.get_local_id(2) >> 5;
    if (c >= hc) return;
    const int lane = item_ct1.get_local_id(2) & 31;
    const uint16_t* row = w_inject + (size_t) c * hc_dim;
    float acc = 0.0f;
#pragma unroll
    for (int i = lane; i < hc_dim; i += 32)
        acc += activation_f32(xq[i]) * bf16_bits_to_f32(row[i]);
    acc = warp_sumf(acc);
    if (lane == 0) inject[c] = acc;
}

__dpct_inline__ void gr_write_kernel(const float *__restrict__ R,
                                     const float *__restrict__ block_out,
                                     const float *__restrict__ inject,
                                     int n_embd, int hc,
                                     float *__restrict__ out,
                                     uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto smem_raw = (unsigned char *)dpct_local;
    float* w = (float*) smem_raw;
    if ((int)item_ct1.get_local_id(2) < hc) w[item_ct1.get_local_id(2)] =
        2.0f * sigmoid_f(inject[item_ct1.get_local_id(2)] / (float)hc);
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const long long n = (long long) hc * n_embd;
    for (long long i =
             (long long)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
             item_ct1.get_local_id(2);
         i < n; i += (long long)item_ct1.get_group_range(2) *
                     item_ct1.get_local_range(2)) {
        const int c = (int) (i / n_embd), d = (int) (i % n_embd);
        out[i] = R[i] + block_out[d] * w[c];
    }
}

}

void gr_set_fp32_activations(bool enabled) { fp32_activations = enabled; }
void gr_set_native_mmvf(bool enabled) { native_mmvf = enabled; }

size_t gr_workspace_init(const GrShapes& s, void* base, GrWorkspace& out) {
    const size_t hc_dim = (size_t) s.hc * (size_t) s.n_embd;
    const size_t sz[5] = {
        hc_dim * sizeof(float),
        hc_dim * sizeof(uint16_t),
        (size_t) s.hc_lr * sizeof(uint16_t),
        hc_dim * sizeof(float),
        (size_t) s.hc_lr * sizeof(float),
    };
    size_t al[5], bytes = 0;
    for (int k = 0; k < 5; ++k) {
        al[k] = (sz[k] + 15) & ~(size_t) 15;
        bytes += al[k];
    }
    out.bytes = bytes;
    if (base != nullptr) {
        unsigned char* p = (unsigned char*) base;
        void* ptr[5];
        for (int k = 0; k < 5; ++k) {
            ptr[k] = p;
            p += al[k];
        }
        out.xn = (float*) ptr[0];
        out.xq = (uint16_t*) ptr[1];
        out.lq = (uint16_t*) ptr[2];
        out.gated = (float*) ptr[3];
        out.lo = (float*) ptr[4];
    }
    return bytes;
}

void gr_read(const float *R, const float *w_norm, const uint16_t *w_down,
             const uint16_t *w_up, const uint16_t *w_inject, float eps,
             const GrShapes &s, const GrWorkspace &ws, float *mixed,
             float *inject, void *stream) try {
    if (s.n_embd <= 0 || s.hc <= 0 || s.hc_lr <= 0) return;
    if (ws.xn == nullptr || ws.xq == nullptr || ws.lq == nullptr || ws.gated == nullptr || ws.lo == nullptr) {
        std::fprintf(stderr, "gr_read: GrWorkspace is not initialised (see gr_workspace_init)\n");
        std::exit(1);
    }
    if (ws.bytes < gr_workspace_bytes(s)) {
        std::fprintf(stderr, "gr_read: GrWorkspace is %zu bytes but this geometry needs %zu\n",
                     ws.bytes, gr_workspace_bytes(s));
        std::exit(1);
    }
    const int n_embd = (int) s.n_embd, hc = (int) s.hc, hc_lr = (int) s.hc_lr;
    const int hc_dim = (int) (s.hc * s.n_embd);
    dpct::queue_ptr st = strata::q_of(stream);

    const bool use_native = native_mmvf;
    const bool use_fp32 = fp32_activations || use_native;
    if (use_native) {
        if ((hc_dim & 1) != 0 || (hc_lr & 1) != 0)
            throw std::invalid_argument("gr_read native MMVF requires even hc*n_embd and hc_lr");
        native_gr_rms_norm_weighted(R, w_norm, ws.xn, n_embd, hc, eps, stream);
        bf16_gemv_fp32_mmvf(ws.xn, w_down, ws.lo, hc_dim, hc_lr, stream);
        native_gr_down_silu(ws.lo, hc_lr, hc, stream);
        bf16_gemv_fp32_mmvf(ws.lo, w_up, ws.gated, hc_lr, hc_dim, stream);
        native_gr_pre_gated(ws.xn, ws.gated, mixed, n_embd, hc, w_inject != nullptr, stream);
    } else if (use_fp32) {
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(st->get_device(),
                                         {sycl::aspect::fp64});

            st->parallel_for<dpct_kernel_name<class gr_norm_kernel_588e81,
                                              dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(sycl::range(1, 1, hc) *
                                      sycl::range(1, 1, THREADS),
                                  sycl::range(1, 1, THREADS)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        gr_norm_kernel<true>(R, w_norm, eps, n_embd, ws.xn,
                                             ws.xq);
                    });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            st->parallel_for<
                dpct_kernel_name<class gr_down_kernel_6ff92b, float>>(
                sycl::nd_range<3>(sycl::range(1, 1, hc_lr) *
                                      sycl::range(1, 1, THREADS),
                                  sycl::range(1, 1, THREADS)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        gr_down_kernel<float>(ws.xn, w_down, hc_dim, hc_lr, hc,
                                              ws.lo);
                    });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            st->parallel_for<
                dpct_kernel_name<class gr_gate_kernel_abf73c, float>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (hc_dim + WARPS - 1) / WARPS) *
                        sycl::range(1, 1, THREADS),
                    sycl::range(1, 1, THREADS)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        gr_gate_kernel<float>(ws.lo, w_up, ws.xn, hc_dim, hc_lr,
                                              ws.gated);
                    });
        }
    } else {
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(st->get_device(),
                                         {sycl::aspect::fp64});

            st->parallel_for<dpct_kernel_name<class gr_norm_kernel_70bea5,
                                              dpct_kernel_scalar<false>>>(
                sycl::nd_range<3>(sycl::range(1, 1, hc) *
                                      sycl::range(1, 1, THREADS),
                                  sycl::range(1, 1, THREADS)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        gr_norm_kernel<false>(R, w_norm, eps, n_embd, ws.xn,
                                              ws.xq);
                    });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            st->parallel_for<
                dpct_kernel_name<class gr_down_kernel_518fbb, uint16_t>>(
                sycl::nd_range<3>(sycl::range(1, 1, hc_lr) *
                                      sycl::range(1, 1, THREADS),
                                  sycl::range(1, 1, THREADS)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        gr_down_kernel<uint16_t>(ws.xq, w_down, hc_dim, hc_lr,
                                                 hc, ws.lq);
                    });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            st->parallel_for<
                dpct_kernel_name<class gr_gate_kernel_feafeb, uint16_t>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (hc_dim + WARPS - 1) / WARPS) *
                        sycl::range(1, 1, THREADS),
                    sycl::range(1, 1, THREADS)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        gr_gate_kernel<uint16_t>(ws.lq, w_up, ws.xn, hc_dim,
                                                 hc_lr, ws.gated);
                    });
        }
    }
    if (!use_native)
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        st->parallel_for<dpct_kernel_name<class gr_mean_kernel_f4c4e8>>(
            sycl::nd_range<3>(
                sycl::range(1, 1, (n_embd + THREADS - 1) / THREADS) *
                    sycl::range(1, 1, THREADS),
                sycl::range(1, 1, THREADS)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                gr_mean_kernel(ws.gated, n_embd, hc, mixed);
            });
    }
    if (w_inject != nullptr) {
        const int nthreads = 32 * hc;
        if (use_native)
            bf16_gemv_fp32_mmvf(ws.xn, w_inject, inject, hc_dim, hc, stream);
        else if (use_fp32)
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            st->parallel_for<
                dpct_kernel_name<class gr_inject_kernel_569ce0, float>>(
                sycl::nd_range<3>(sycl::range(1, 1, nthreads),
                                  sycl::range(1, 1, nthreads)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        gr_inject_kernel<float>(ws.xn, w_inject, hc_dim, hc,
                                                inject);
                    });
        } else
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            st->parallel_for<
                dpct_kernel_name<class gr_inject_kernel_d9aa02, uint16_t>>(
                sycl::nd_range<3>(sycl::range(1, 1, nthreads),
                                  sycl::range(1, 1, nthreads)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        gr_inject_kernel<uint16_t>(ws.xq, w_inject, hc_dim, hc,
                                                   inject);
                    });
        }
    }

    const dpct::err0 e = 0;

    if (stream == nullptr) {
        const dpct::err0 se = DPCT_CHECK_ERROR(
            dpct::get_current_device().queues_wait_and_throw());
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static bool no_multi_gr() {
    static const bool off = [] {
        const char* v = std::getenv("STRATA_NO_MULTI_GR");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return off;
}

void gr_read_multi(const float *R, const float *w_norm, const uint16_t *w_down,
                   const uint16_t *w_up, const uint16_t *w_inject, float eps,
                   const GrShapes &s, const GrWorkspace &ws, float *xn_multi,
                   float *lo_multi, float *gated_multi, float *mixed,
                   float *inject, int n_tok, void *stream) try {
    if (n_tok <= 0 || s.n_embd <= 0 || s.hc <= 0 || s.hc_lr <= 0) return;
    if (!no_multi_gr() && native_mmvf && n_tok > 1 && xn_multi != nullptr && lo_multi != nullptr && gated_multi != nullptr) {
        const int n_embd = (int) s.n_embd, hc = (int) s.hc, hc_lr = (int) s.hc_lr;
        const int hc_dim = (int) (s.hc * s.n_embd);
        if ((hc_dim & 1) != 0 || (hc_lr & 1) != 0)
            throw std::invalid_argument("gr_read native MMVF requires even hc*n_embd and hc_lr");
        native_gr_rms_norm_weighted_multi(R, w_norm, xn_multi, n_embd, hc, n_tok, eps, stream);
        bf16_gemv_fp32_mmvf_multi(xn_multi, hc_dim, w_down, lo_multi, hc_lr, hc_dim, hc_lr, n_tok, stream);
        native_gr_down_silu(lo_multi, hc_lr * n_tok, hc, stream);
        bf16_gemv_fp32_mmvf_multi(lo_multi, hc_lr, w_up, gated_multi, hc_dim, hc_lr, hc_dim, n_tok, stream);
        native_gr_pre_gated_multi(xn_multi, gated_multi, mixed, n_embd, hc, n_tok, w_inject != nullptr, stream);
        if (w_inject != nullptr)
            bf16_gemv_fp32_mmvf_multi(xn_multi, hc_dim, w_inject, inject, hc, hc_dim, hc, n_tok, stream);
        const dpct::err0 e = 0;

        if (stream == nullptr) {
            const dpct::err0 se = DPCT_CHECK_ERROR(
                dpct::get_current_device().queues_wait_and_throw());
        }
        return;
    }
    const size_t hc_dim = (size_t) s.hc * (size_t) s.n_embd;
    for (int t = 0; t < n_tok; ++t) {
        gr_read(R + (size_t) t * hc_dim, w_norm, w_down, w_up, w_inject, eps, s, ws,
                mixed + (size_t) t * s.n_embd, inject ? inject + (size_t) t * s.hc : nullptr, stream);
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void gr_write(const float *R, const float *block_out, const float *inject,
              const GrShapes &s, float *R_out, void *stream) try {
    if (s.n_embd <= 0 || s.hc <= 0) return;
    const long long n = (long long) s.hc * s.n_embd;
    const int blocks = (int) ((n + THREADS - 1) / THREADS);
    if (native_mmvf)
        native_gr_post(R, block_out, inject, R_out, (int) s.n_embd, (int) s.hc, stream);
    else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range((size_t)s.hc * sizeof(float)), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class gr_write_kernel_bd7975>>(
                    sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                          sycl::range(1, 1, THREADS),
                                      sycl::range(1, 1, THREADS)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        gr_write_kernel(
                            R, block_out, inject, (int)s.n_embd, (int)s.hc,
                            R_out,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
    }
    if (stream == nullptr) {
        const dpct::err0 e = DPCT_CHECK_ERROR(
            dpct::get_current_device().queues_wait_and_throw());
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void gr_write_multi(const float *R, const float *block_out, const float *inject,
                    const GrShapes &s, float *R_out, int n_tok,
                    void *stream) try {
    if (n_tok <= 0 || s.n_embd <= 0 || s.hc <= 0) return;
    if (!no_multi_gr() && native_mmvf && n_tok > 1) {
        native_gr_post_multi(R, block_out, inject, R_out, (int) s.n_embd, (int) s.hc, n_tok, stream);
        if (stream == nullptr) {
            const dpct::err0 e = DPCT_CHECK_ERROR(
                dpct::get_current_device().queues_wait_and_throw());
        }
        return;
    }
    const size_t hc_dim = (size_t) s.hc * (size_t) s.n_embd;
    for (int t = 0; t < n_tok; ++t) {
        gr_write(R + (size_t) t * hc_dim, block_out + (size_t) t * s.n_embd, inject + (size_t) t * s.hc, s,
                 R_out + (size_t) t * hc_dim, stream);
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}
