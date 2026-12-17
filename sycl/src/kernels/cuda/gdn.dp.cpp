#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/kernels/gdn.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int JTHREADS = 32;
constexpr int MAX_H = 1;

__dpct_inline__ float softplus_f(float x) {
    return x > 20.0f ? x : sycl::log1p(sycl::native::exp(x));
}
__dpct_inline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + sycl::native::exp(-x));
}

__dpct_inline__ void
gdn_step_kernel(float *__restrict__ state, const float *__restrict__ q,
                const float *__restrict__ k, const float *__restrict__ v,
                const float *__restrict__ gate, const float *__restrict__ beta,
                float *__restrict__ o, int S, int h_k, int h_v) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &ks =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MAX_H][128]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &qs =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MAX_H][128]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &dec_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MAX_H]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &beta_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MAX_H]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());

    const int h0 = item_ct1.get_group(1) * MAX_H;
    const int nh = sycl::min(MAX_H, h_v - h0);
    const int j = item_ct1.get_group(2) * JTHREADS + item_ct1.get_local_id(2);

    for (int hi = 0; hi < nh; ++hi) {
        const int h = h0 + hi;
        const int src = h % h_k;
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < S; i += JTHREADS) {
            ks[hi][i] = k[src * S + i];
            qs[hi][i] = q[src * S + i];
        }
        if (item_ct1.get_local_id(2) == 0) {
            dec_s[hi] = sycl::native::exp(gate[h]);
            beta_s[hi] = beta[h];
        }
    }
    item_ct1.barrier();
    if (j >= S) return;

    for (int hi = 0; hi < nh; ++hi) {
        const int h = h0 + hi;
        const float dec = dec_s[hi], b = beta_s[hi];
        float* col = state + (size_t) h * S + j;
        const size_t stride = (size_t) h_v * S;

        float sk = 0.0f;
        for (int i = 0; i < S; ++i) {
            const float s = col[(size_t) i * stride] * dec;
            col[(size_t) i * stride] = s;
            sk += s * ks[hi][i];
        }
        const float d = (v[(size_t) h * S + j] - sk) * b;
        float dot = 0.0f;
        for (int i = 0; i < S; ++i) {
            const float s = col[(size_t) i * stride] + ks[hi][i] * d;
            col[(size_t) i * stride] = s;
            dot += s * qs[hi][i];
        }
        o[(size_t) h * S + j] = dot;
    }
}

__dpct_inline__ void gdn_conv_kernel(float *__restrict__ cs,
                                     const float *__restrict__ x,
                                     const float *__restrict__ kW,
                                     float *__restrict__ out, int C, int dc) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int c = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (c >= C) return;
    float* st = cs + (size_t) c * (dc - 1);
    const float* w = kW + (size_t) c * dc;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < dc - 1; ++i) acc +=
        st[i] * w[i];
    acc += x[c] * w[dc - 1];
    out[c] = acc;
#pragma unroll
    for (int i = 0; i < dc - 2; ++i)
        st[i] = st[i + 1];
    st[dc - 2] = x[c];
}

__dpct_inline__ void gdn_l2_kernel(float *__restrict__ x, int cols, float eps) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int row = item_ct1.get_group(2);
    float* p = x + (size_t) row * cols;
    double acc = 0.0;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < cols;
         i += item_ct1.get_local_range(2)) acc += (double)p[i] * (double)p[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc +=
        dpct::experimental::shift_sub_group_left(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            acc, off);
    auto &ssum = *sycl::ext::oneapi::group_local_memory_for_overwrite<double>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) == 0) ssum = acc;
    item_ct1.barrier();
    const float inv = (float)(1.0 / sycl::sqrt(ssum + (double)eps));
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < cols;
         i += item_ct1.get_local_range(2)) p[i] *= inv;
}

__dpct_inline__ void gdn_out_norm_kernel(const float *__restrict__ o,
                                         const float *__restrict__ z,
                                         const float *__restrict__ ssm_norm,
                                         float *__restrict__ y, int S,
                                         float eps) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int h = item_ct1.get_group(2);
    const float* po = o + (size_t) h * S;
    const float* pz = z + (size_t) h * S;
    float* py = y + (size_t) h * S;
    double acc = 0.0;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < S;
         i += item_ct1.get_local_range(2)) acc += (double)po[i] * (double)po[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc +=
        dpct::experimental::shift_sub_group_left(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            acc, off);
    auto &ssum = *sycl::ext::oneapi::group_local_memory_for_overwrite<double>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) == 0) ssum = acc;
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const float inv = (float)(1.0 / sycl::sqrt(ssum / (double)S + (double)eps));
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < S;
         i += item_ct1.get_local_range(2))
        py[i] = po[i] * inv * ssm_norm[i] * sigmoid_f(pz[i]);
}

}

void gdn_step(float *state, const float *q, const float *k, const float *v,
              const float *gate, const float *beta, float *o,
              const GdnShapes &s, void *stream) try {
    if (s.S <= 0 || s.h_k <= 0 || s.h_v <= 0) return;
    if (s.S > 128) {
        std::fprintf(stderr, "gdn_step: S = %lld exceeds the staged 128 (`ks`/`qs` are [8][128])\n",
                     (long long) s.S);
        std::exit(1);
    }
    const dpct::dim3 grid((unsigned)((s.S + JTHREADS - 1) / JTHREADS),
                          (unsigned)((s.h_v + MAX_H - 1) / MAX_H));
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class gdn_step_kernel_34b62e>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, JTHREADS),
                                  sycl::range(1, 1, JTHREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gdn_step_kernel(state, q, k, v, gate, beta, o, (int)s.S,
                                    (int)s.h_k, (int)s.h_v);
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

void gdn_conv_step(float *conv_state, const float *x, const float *kW,
                   float *out, int64_t channels, int64_t d_conv,
                   void *stream) try {
    if (channels <= 0 || d_conv < 1) return;
    const int blocks = (int) ((channels + 255) / 256);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class gdn_conv_kernel_b12e73>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gdn_conv_kernel(conv_state, x, kW, out, (int)channels,
                                    (int)d_conv);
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

void gdn_l2_norm(float *x, int64_t rows, int64_t cols, float eps,
                 void *stream) try {
    if (rows <= 0 || cols <= 0) return;
    if (cols > 1024) {
        std::fprintf(stderr, "gdn_l2_norm: cols = %lld exceeds the 1024-wide warp reduction\n", (long long) cols);
        std::exit(1);
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            strata::q_of(stream)->get_device(),
            {sycl::aspect::fp64});

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class gdn_l2_kernel_fcfb3d>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)rows) *
                                      sycl::range(1, 1, 32),
                                  sycl::range(1, 1, 32)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        gdn_l2_kernel(x, (int)cols, eps);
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

__dpct_inline__ void gdn_beta_gate_kernel(float *__restrict__ beta, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i < n) beta[i] = sigmoid_f(beta[i]);
}

void gdn_beta_gate(float *beta, int64_t h_v, void *stream) try {
    if (beta == nullptr || h_v <= 0) return;
    const int n = (int) h_v;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class gdn_beta_gate_kernel_e2ab3e>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (unsigned)((n + 127) / 128)) *
                        sycl::range(1, 1, 128),
                    sycl::range(1, 1, 128)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gdn_beta_gate_kernel(beta, n);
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

void gdn_out_norm(const float *o, const float *z, const float *ssm_norm,
                  float *y, int64_t h_v, int64_t S, float eps,
                  void *stream) try {
    if (h_v <= 0 || S <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            strata::q_of(stream)->get_device(),
            {sycl::aspect::fp64});

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class gdn_out_norm_kernel_9883e0>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)h_v) *
                                      sycl::range(1, 1, 32),
                                  sycl::range(1, 1, 32)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        gdn_out_norm_kernel(o, z, ssm_norm, y, (int)S, eps);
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

}
