#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/kernels/s_gemv.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int QK_S2 = 64;
constexpr int MAX_SHARED_HALVES = 4096;

inline dpct::constant_memory<float, 2>& c_codes = *new dpct::constant_memory<float, 2>(256, 4);

bool g_lut_ready[64] = {};

void ensure_lut() try {
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) dev = 0;
    if (g_lut_ready[dev]) return;
    float host[256][4];
    for (int b = 0; b < 256; ++b) {
        for (int k = 0; k < 4; ++k) {
            host[b][k] = (float) (((b >> (2 * k)) & 3) - 1);
        }
    }
    const dpct::err0 e =
        DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                             .memcpy(c_codes.get_ptr(), host, sizeof(host))
                             .wait());

    g_lut_ready[dev] = true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

template <bool STAGE_X>
__dpct_inline__ void s2_gemv_fast_kernel(
    const uint16_t *__restrict__ x, const uint8_t *__restrict__ codes,
    const float *__restrict__ scales, float *__restrict__ y, long long n_in,
    long long n_out, int threads_per_row, uint8_t *dpct_local,
    dpct::accessor<float, dpct::constant, 2> c_codes) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto smem = (float *)dpct_local;
    sycl::half *sx = reinterpret_cast<sycl::half *>(
        smem);
    float* partial = smem + (STAGE_X ? (MAX_SHARED_HALVES / 2) : 0);

    const long long o = item_ct1.get_group(2);
    if (o >= n_out) return;
    const int tid = item_ct1.get_local_id(2);

    if (STAGE_X) {
        const sycl::half *xh = reinterpret_cast<const sycl::half *>(x);
#pragma unroll
        for (long long i = tid; i < n_in; i += threads_per_row) sx[i] = xh[i];
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }

    const long long n_quads = n_in / 4;
    const uint8_t* c = codes + o * n_quads;
    const float* s = scales + o * (n_in / QK_S2);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (long long q = tid; q < n_quads; q += threads_per_row) {
        const uint8_t byte = c[q];
        const float d = s[q >> 4];
        const sycl::float4 cv = *reinterpret_cast<const sycl::float4 *>(
            &c_codes[byte][0]);
        if (STAGE_X) {
            const sycl::half2 h01 =
                *reinterpret_cast<const sycl::half2 *>(&sx[q * 4]);
            const sycl::half2 h23 =
                *reinterpret_cast<const sycl::half2 *>(&sx[q * 4 + 2]);
            a0 += cv.x() * d * h01[0];
            a1 += cv.y() * d * h01[1];
            a2 += cv.z() * d * h23[0];
            a3 += cv.w() * d * h23[1];
        } else {
            const sycl::uint2 xw2 =
                *reinterpret_cast<const sycl::uint2 *>(x + q * 4);
            const sycl::half2 h01 =
                *reinterpret_cast<const sycl::half2 *>(&xw2.x());
            const sycl::half2 h23 =
                *reinterpret_cast<const sycl::half2 *>(&xw2.y());
            a0 += cv.x() * d * h01[0];
            a1 += cv.y() * d * h01[1];
            a2 += cv.z() * d * h23[0];
            a3 += cv.w() * d * h23[1];
        }
    }
    partial[tid] = (a0 + a1) + (a2 + a3);
    item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
    for (int step = threads_per_row / 2; step > 0; step >>= 1) {
        if (tid < step) partial[tid] += partial[tid + step];
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }
    if (tid == 0) y[o] = partial[0];
}

}

void s2_gemv_fast(const uint16_t *x, const uint8_t *codes, const float *scales,
                  float *y, int64_t n_in, int64_t n_out, int threads_per_row,
                  bool stage_x) try {
    if (n_in <= 0 || n_out <= 0) return;
    if (n_in % 4 != 0 || n_in % QK_S2 != 0) {
        std::fprintf(stderr, "s2_gemv_fast: n_in %lld must be a multiple of %d\n", (long long) n_in, QK_S2);
        std::exit(1);
    }
    ensure_lut();
    if (stage_x && n_in > MAX_SHARED_HALVES) {
        std::fprintf(stderr, "s2_gemv_fast: n_in %lld exceeds the %d-half shared staging limit\n",
                     (long long) n_in, MAX_SHARED_HALVES);
        std::exit(1);
    }
    const size_t smem = (stage_x ? MAX_SHARED_HALVES * sizeof(sycl::half) : 0) +
                        (size_t)threads_per_row * sizeof(float);
    if (stage_x) {
        c_codes.init();

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(dpct::get_in_order_queue().get_device(),
                                     {sycl::aspect::fp16});

        dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(smem), cgh);
            auto c_codes_acc_ct1 = c_codes.get_access(cgh);

            cgh.parallel_for<dpct_kernel_name<class s2_gemv_fast_kernel_3b9618,
                                              dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)n_out) *
                                      sycl::range(1, 1, threads_per_row),
                                  sycl::range(1, 1, threads_per_row)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    s2_gemv_fast_kernel<true>(
                        x, codes, scales, y, n_in, n_out, threads_per_row,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        c_codes_acc_ct1);
                });
        });
    } else {
        c_codes.init();

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(dpct::get_in_order_queue().get_device(),
                                     {sycl::aspect::fp16});

        dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(smem), cgh);
            auto c_codes_acc_ct1 = c_codes.get_access(cgh);

            cgh.parallel_for<dpct_kernel_name<class s2_gemv_fast_kernel_61f77f,
                                              dpct_kernel_scalar<false>>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)n_out) *
                                      sycl::range(1, 1, threads_per_row),
                                  sycl::range(1, 1, threads_per_row)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    s2_gemv_fast_kernel<false>(
                        x, codes, scales, y, n_in, n_out, threads_per_row,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        c_codes_acc_ct1);
                });
        });
    }
    const dpct::err0 e =
        DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw());
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}
