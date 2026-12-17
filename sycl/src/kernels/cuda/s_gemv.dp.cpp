#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/kernels/s_gemv.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

const signed char kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                1,    13,   25,  38,  53,  69,  89,  113};

template <int CODE_BITS>
__dpct_inline__ float decode(int code, int bias, int codebook) {
    if (codebook == (int) Codebook::Iq4Nl) return (float) kIq4Nl[code & 0x0F];
    return (float) (code + bias);
}

template <int CODE_BITS>
__dpct_inline__ float decode_tbl(int code, int bias, int codebook,
                                 const signed char *tbl) {
    if (codebook == (int) Codebook::Iq4Nl) return (float) tbl[code & 0x0F];
    return (float) (code + bias);
}

constexpr int Q8K_BLOCK_BYTES = 292;
constexpr int Q8K_BLOCK_ELEMS = 256;

__dpct_inline__ float q8k_at(const uint8_t *__restrict__ x, long long i) {
    const uint8_t* blk = x + (i / Q8K_BLOCK_ELEMS) * Q8K_BLOCK_BYTES;
    const float d = *(const float*) blk;
    const int8_t q = ((const int8_t*) (blk + 4))[i % Q8K_BLOCK_ELEMS];
    return d * (float) q;
}

constexpr int Q8_0_BLOCK_BYTES = 34;
constexpr int Q8_0_BLOCK_ELEMS = 32;

__dpct_inline__ float q8_0_at(const uint8_t *__restrict__ x, long long i) {
    const uint8_t* blk = x + (i / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
    const float d =
        sycl::vec<sycl::half, 1>(
            sycl::bit_cast<sycl::half, unsigned short>(*(const uint16_t *)blk))
            .convert<float, sycl::rounding_mode::automatic>()[0];
    const int8_t q = ((const int8_t*) (blk + 2))[i % Q8_0_BLOCK_ELEMS];
    return d * (float) q;
}

template <int CODE_BITS>
__dpct_inline__ void s_gemv_q8k_kernel(const uint8_t *__restrict__ x,
                                       const uint8_t *__restrict__ codes,
                                       const float *__restrict__ scales,
                                       const float *__restrict__ offset,
                                       float *__restrict__ y, long long n_in,
                                       long long n_out, int bias, int codebook,
                                       int group_elems, int has_offset) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_iq4nl =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<signed char[16]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) < 16) s_iq4nl[item_ct1.get_local_id(2)] =
        kIq4Nl[item_ct1.get_local_id(2)];
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const long long o =
        (long long)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (o >= n_out) return;

    constexpr int PER_BYTE = 8 / CODE_BITS;
    const long long n_groups = n_in / group_elems;
    const long long codes_per_row = n_in / PER_BYTE;
    const uint8_t* c = codes + o * codes_per_row;
    const float* s = scales + o * n_groups;
    const float* off = has_offset ? offset + o * n_groups : nullptr;

    float acc = 0.0f;
    for (long long g = 0; g < n_groups; ++g) {
        const float d = s[g];
        const float b = off ? off[g] : 0.0f;
        const long long base = g * (long long) group_elems;
        for (int j = 0; j < group_elems; ++j) {
            const long long i = base + j;
            const int code = (c[i / PER_BYTE] >> ((int) (i % PER_BYTE) * CODE_BITS)) & ((1 << CODE_BITS) - 1);
            const float w = decode_tbl<CODE_BITS>(code, bias, codebook, s_iq4nl) * d + b;
            acc += w * q8k_at(x, i);
        }
    }
    y[o] = acc;
}

template <int CODE_BITS, bool Q8K>
__dpct_inline__ void s_gemv_q8_split_kernel(
    const uint8_t *__restrict__ x, const uint8_t *__restrict__ codes,
    const float *__restrict__ scales, const float *__restrict__ offset,
    float *__restrict__ y, long long n_in, long long n_out, int bias,
    int codebook, int group_shift, int has_offset) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int PER_BYTE = 8 / CODE_BITS;
    const int warps_per_block = (int)(item_ct1.get_local_range(2) >> 5);
    const long long o = (long long)item_ct1.get_group(2) * warps_per_block +
                        (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31;

    auto &s_iq4nl =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<signed char[16]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) < 16) s_iq4nl[item_ct1.get_local_id(2)] =
        kIq4Nl[item_ct1.get_local_id(2)];
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (o >= n_out) return;

    const long long n_groups = n_in >> group_shift;
    const long long codes_per_row = n_in / PER_BYTE;
    const uint8_t* c = codes + o * codes_per_row;
    const float* s = scales + o * n_groups;
    const float* off = has_offset ? offset + o * n_groups : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    float acc8 = 0.0f, acc9 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    float acc12 = 0.0f, acc13 = 0.0f, acc14 = 0.0f, acc15 = 0.0f;
    constexpr int QE = 16;
    constexpr int QW = 4 * CODE_BITS / 8;
    constexpr unsigned MASK = (1u << CODE_BITS) - 1u;
    long long i = (long long) lane * QE;
    for (; i + QE <= n_in; i += 32 * QE) {
        const long long g = i >> group_shift;
        const float d = s[g];
        const float b = off ? off[g] : 0.0f;
        const uint8_t* cp = c + i / PER_BYTE;
        unsigned v, v2, v3, v4;
        if (QW == 1) { v = cp[0]; v2 = cp[1]; v3 = cp[2]; v4 = cp[3]; }
        else if (QW == 2) { v = *(const uint16_t*) cp; v2 = *(const uint16_t*) (cp + 2);
                            v3 = *(const uint16_t*) (cp + 4); v4 = *(const uint16_t*) (cp + 6); }
        else { v = *(const uint32_t*) cp; v2 = *(const uint32_t*) (cp + 4);
               v3 = *(const uint32_t*) (cp + 8); v4 = *(const uint32_t*) (cp + 12); }
        const int blk_elems = Q8K ? Q8K_BLOCK_ELEMS : Q8_0_BLOCK_ELEMS;
        const uint8_t* xb = x + (i / blk_elems) * (Q8K ? Q8K_BLOCK_BYTES : Q8_0_BLOCK_BYTES);
        const int xi = (int) (i % blk_elems);
        const float xd =
            Q8K ? *(const float*) xb
                : sycl::vec<sycl::half, 1>(
                      sycl::bit_cast<sycl::half, unsigned short>(
                          *(const uint16_t *)xb))
                      .convert<float, sycl::rounding_mode::automatic>()[0];
        const int8_t* xq = (const int8_t*) (xb + (Q8K ? 4 : 2)) + xi;

        const float w0 = decode_tbl<CODE_BITS>((int) (v & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w1 = decode_tbl<CODE_BITS>((int) ((v >> CODE_BITS) & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w2 = decode_tbl<CODE_BITS>((int) ((v >> (2 * CODE_BITS)) & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w3 = decode_tbl<CODE_BITS>((int) ((v >> (3 * CODE_BITS)) & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w4 = decode_tbl<CODE_BITS>((int) (v2 & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w5 = decode_tbl<CODE_BITS>((int) ((v2 >> CODE_BITS) & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w6 = decode_tbl<CODE_BITS>((int) ((v2 >> (2 * CODE_BITS)) & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w7 = decode_tbl<CODE_BITS>((int) ((v2 >> (3 * CODE_BITS)) & MASK), bias, codebook, s_iq4nl) * d + b;
        acc0 += w0 * (xd * (float) xq[0]);
        acc1 += w1 * (xd * (float) xq[1]);
        acc2 += w2 * (xd * (float) xq[2]);
        acc3 += w3 * (xd * (float) xq[3]);
        acc4 += w4 * (xd * (float) xq[4]);
        acc5 += w5 * (xd * (float) xq[5]);
        acc6 += w6 * (xd * (float) xq[6]);
        acc7 += w7 * (xd * (float) xq[7]);
        const float w8  = decode_tbl<CODE_BITS>((int) (v3 & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w9  = decode_tbl<CODE_BITS>((int) ((v3 >> CODE_BITS) & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w10 = decode_tbl<CODE_BITS>((int) ((v3 >> (2 * CODE_BITS)) & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w11 = decode_tbl<CODE_BITS>((int) ((v3 >> (3 * CODE_BITS)) & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w12 = decode_tbl<CODE_BITS>((int) (v4 & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w13 = decode_tbl<CODE_BITS>((int) ((v4 >> CODE_BITS) & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w14 = decode_tbl<CODE_BITS>((int) ((v4 >> (2 * CODE_BITS)) & MASK), bias, codebook, s_iq4nl) * d + b;
        const float w15 = decode_tbl<CODE_BITS>((int) ((v4 >> (3 * CODE_BITS)) & MASK), bias, codebook, s_iq4nl) * d + b;
        acc8  += w8  * (xd * (float) xq[8]);
        acc9  += w9  * (xd * (float) xq[9]);
        acc10 += w10 * (xd * (float) xq[10]);
        acc11 += w11 * (xd * (float) xq[11]);
        acc12 += w12 * (xd * (float) xq[12]);
        acc13 += w13 * (xd * (float) xq[13]);
        acc14 += w14 * (xd * (float) xq[14]);
        acc15 += w15 * (xd * (float) xq[15]);
    }
    for (; i < n_in; i += 32 * QE) {
        for (int k = 0; k < QE && i + k < n_in; ++k) {
            const long long e = i + k;
            const long long g = e >> group_shift;
            const int code = (c[e / PER_BYTE] >> ((int) (e % PER_BYTE) * CODE_BITS)) & MASK;
            acc0 += (decode_tbl<CODE_BITS>(code, bias, codebook, s_iq4nl) * s[g] + (off ? off[g] : 0.0f)) * (Q8K ? q8k_at(x, e) : q8_0_at(x, e));
        }
    }
    float acc = (((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7))) +
                (((acc8 + acc9) + (acc10 + acc11)) + ((acc12 + acc13) + (acc14 + acc15)));
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) acc +=
        dpct::experimental::shift_sub_group_left(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            acc, step);
    if (lane == 0) y[o] = acc;
}

template <int CODE_BITS>
__dpct_inline__ void
s_gemv_kernel(const uint16_t *__restrict__ x, const uint8_t *__restrict__ codes,
              const float *__restrict__ scales,
              const float *__restrict__ offset, float *__restrict__ y,
              long long n_in, long long n_out, int bias, int codebook,
              int group_elems, int has_offset) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_iq4nl =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<signed char[16]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) < 16) s_iq4nl[item_ct1.get_local_id(2)] =
        kIq4Nl[item_ct1.get_local_id(2)];
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const long long o =
        (long long)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (o >= n_out) return;

    constexpr int PER_BYTE = 8 / CODE_BITS;
    const long long n_groups = n_in / group_elems;
    const long long codes_per_row = n_in / PER_BYTE;
    const uint8_t* c = codes + o * codes_per_row;
    const float* s = scales + o * n_groups;
    const float* off = has_offset ? offset + o * n_groups : nullptr;

    float acc = 0.0f;
    for (long long g = 0; g < n_groups; ++g) {
        const float d = s[g];
        const float b = off ? off[g] : 0.0f;
        const long long base = g * (long long) group_elems;
        for (int j = 0; j < group_elems; ++j) {
            const long long i = base + j;
            const int code = (c[i / PER_BYTE] >> ((int) (i % PER_BYTE) * CODE_BITS)) & ((1 << CODE_BITS) - 1);
            const float w = decode_tbl<CODE_BITS>(code, bias, codebook, s_iq4nl) * d + b;
            acc += w * sycl::vec<sycl::half, 1>(
                           sycl::bit_cast<sycl::half, unsigned short>(x[i]))
                           .convert<float, sycl::rounding_mode::automatic>()[0];
        }
    }
    y[o] = acc;
}

}

void s_gemv(const uint16_t *x, const uint8_t *codes, const float *scales,
            const float *offset, float *y, int64_t n_in, int64_t n_out,
            const SForm &form) try {
    if (n_in <= 0 || n_out <= 0) return;
    if (form.group_elems <= 0 || n_in % form.group_elems != 0) {
        std::fprintf(stderr, "s_gemv: n_in %lld is not a multiple of group_elems %d\n", (long long) n_in,
                     form.group_elems);
        std::exit(1);
    }
    if (form.has_offset && offset == nullptr) {
        std::fprintf(stderr, "s_gemv: form says has_offset but offset is null\n");
        std::exit(1);
    }
    const int threads = 128;
    const long long blocks = (n_out + threads - 1) / threads;
    const int cb = (int) form.codebook;
    switch (form.code_bits) {
    case 2: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        dpct::get_in_order_queue()
            .parallel_for<dpct_kernel_name<class s_gemv_kernel_4f63f9,
                                           dpct_kernel_scalar<2>>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)blocks) *
                                      sycl::range(1, 1, threads),
                                  sycl::range(1, 1, threads)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    s_gemv_kernel<2>(x, codes, scales, offset, y, n_in, n_out,
                                     form.code_bias, cb, form.group_elems,
                                     form.has_offset ? 1 : 0);
                });
    } break;
    case 4: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        dpct::get_in_order_queue()
            .parallel_for<dpct_kernel_name<class s_gemv_kernel_9c529a,
                                           dpct_kernel_scalar<4>>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)blocks) *
                                      sycl::range(1, 1, threads),
                                  sycl::range(1, 1, threads)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    s_gemv_kernel<4>(x, codes, scales, offset, y, n_in, n_out,
                                     form.code_bias, cb, form.group_elems,
                                     form.has_offset ? 1 : 0);
                });
    } break;
    case 8: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        dpct::get_in_order_queue()
            .parallel_for<dpct_kernel_name<class s_gemv_kernel_e40e1f,
                                           dpct_kernel_scalar<8>>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)blocks) *
                                      sycl::range(1, 1, threads),
                                  sycl::range(1, 1, threads)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    s_gemv_kernel<8>(x, codes, scales, offset, y, n_in, n_out,
                                     form.code_bias, cb, form.group_elems,
                                     form.has_offset ? 1 : 0);
                });
    } break;
        default:
            std::fprintf(stderr, "s_gemv: unsupported code_bits %d\n", form.code_bits);
            std::exit(1);
    }
    const dpct::err0 e =
        DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw());
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

namespace {

template <int CODE_BITS>
__dpct_inline__ void s_gemv_split_kernel(
    const uint16_t *__restrict__ x, const uint8_t *__restrict__ codes,
    const float *__restrict__ scales, const float *__restrict__ offset,
    float *__restrict__ y, long long n_in, long long n_out, int bias,
    int codebook, int group_elems, int group_shift, int has_offset,
    int threads_per_row, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto partial = (float *)dpct_local;
    auto &s_iq4nl =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<signed char[16]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) < 16) s_iq4nl[item_ct1.get_local_id(2)] =
        kIq4Nl[item_ct1.get_local_id(2)];
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const long long o = item_ct1.get_group(2);
    if (o >= n_out) return;
    const int tid = item_ct1.get_local_id(2);

    constexpr int PER_BYTE = 8 / CODE_BITS;
    const long long n_groups = n_in / group_elems;
    const uint8_t* c = codes + o * (n_in / PER_BYTE);
    const float* s = scales + o * n_groups;
    const float* off = has_offset ? offset + o * n_groups : nullptr;

    constexpr int QE = 4;
    constexpr int QB = QE * CODE_BITS / 8;
    constexpr unsigned MASK = (1u << CODE_BITS) - 1u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    long long i = (long long) tid * QE;
    for (; i + QE <= n_in; i += (long long) threads_per_row * QE) {
        const long long g = i >> group_shift;
        const float d = s[g];
        const float b = off ? off[g] : 0.0f;
        const uint8_t* cp = c + i / PER_BYTE;
        unsigned v;
        if (QB == 1) v = cp[0];
        else if (QB == 2) v = *(const uint16_t*) cp;
        else v = *(const uint32_t*) cp;
        const sycl::float2 f01 =
            (*reinterpret_cast<const sycl::half2 *>(x + i))
                .template convert<float, sycl::rounding_mode::automatic>();
        const sycl::float2 f23 =
            (*reinterpret_cast<const sycl::half2 *>(x + i + 2))
                .template convert<float, sycl::rounding_mode::automatic>();
        acc0 +=
            (decode_tbl<CODE_BITS>((int)(v & MASK), bias, codebook, s_iq4nl) *
                 d +
             b) *
            f01.x();
        acc1 += (decode_tbl<CODE_BITS>((int)((v >> CODE_BITS) & MASK), bias,
                                       codebook, s_iq4nl) *
                     d +
                 b) *
                f01.y();
        acc2 += (decode_tbl<CODE_BITS>((int)((v >> (2 * CODE_BITS)) & MASK),
                                       bias, codebook, s_iq4nl) *
                     d +
                 b) *
                f23.x();
        acc3 += (decode_tbl<CODE_BITS>((int)((v >> (3 * CODE_BITS)) & MASK),
                                       bias, codebook, s_iq4nl) *
                     d +
                 b) *
                f23.y();
    }
    for (; i < n_in; i += (long long) threads_per_row * QE) {
        for (int k = 0; k < QE && i + k < n_in; ++k) {
            const long long e = i + k;
            const long long g = e >> group_shift;
            const int code = (c[e / PER_BYTE] >> ((int) (e % PER_BYTE) * CODE_BITS)) & MASK;
            acc0 +=
                (decode_tbl<CODE_BITS>(code, bias, codebook, s_iq4nl) * s[g] +
                 (off ? off[g] : 0.0f)) *
                sycl::vec<sycl::half, 1>(
                    sycl::bit_cast<sycl::half, unsigned short>(x[e]))
                    .convert<float, sycl::rounding_mode::automatic>()[0];
        }
    }
    partial[tid] = (acc0 + acc1) + (acc2 + acc3);
    item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
    for (int step = threads_per_row / 2; step > 0; step >>= 1) {
        if (tid < step) partial[tid] += partial[tid + step];
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }
    if (tid == 0) y[o] = partial[0];
}

}

static void s_gemv_split_impl(const uint16_t *x, const uint8_t *codes,
                              const float *scales, const float *offset,
                              float *y, int64_t n_in, int64_t n_out,
                              const SForm &form, int threads_per_row,
                              dpct::queue_ptr stream, bool sync) try {
    if (n_in <= 0 || n_out <= 0) return;
    if (threads_per_row < 1 || (threads_per_row & (threads_per_row - 1)) != 0 || threads_per_row > 1024) {
        std::fprintf(stderr, "s_gemv_split: threads_per_row must be a power of two in 1..1024, got %d\n",
                     threads_per_row);
        std::exit(1);
    }
    const int cb = (int) form.codebook;
    if (form.group_elems <= 0 || (form.group_elems & (form.group_elems - 1)) != 0) {
        std::fprintf(stderr, "s_gemv_split: group_elems must be a power of two, got %d\n", form.group_elems);
        std::exit(1);
    }
    if (form.group_elems % 4 != 0) {
        std::fprintf(stderr, "s_gemv_split: group_elems %d is not a multiple of 4\n", form.group_elems);
        std::exit(1);
    }
    int group_shift = 0;
    while ((1 << group_shift) < form.group_elems) ++group_shift;
    const size_t smem = (size_t)threads_per_row * sizeof(float);
    const unsigned grid = (unsigned) n_out;
    switch (form.code_bits) {
        case 2:
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(stream->get_device(),
                                         {sycl::aspect::fp16});

            stream->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(smem), cgh);

                cgh.parallel_for<dpct_kernel_name<
                    class s_gemv_split_kernel_8538ef, dpct_kernel_scalar<2>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, grid) *
                                          sycl::range(1, 1, threads_per_row),
                                      sycl::range(1, 1, threads_per_row)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        s_gemv_split_kernel<2>(
                            x, codes, scales, offset, y, n_in, n_out,
                            form.code_bias, cb, form.group_elems, group_shift,
                            form.has_offset ? 1 : 0, threads_per_row,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        }
            break;
        case 4:
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(stream->get_device(),
                                         {sycl::aspect::fp16});

            stream->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(smem), cgh);

                cgh.parallel_for<dpct_kernel_name<
                    class s_gemv_split_kernel_6cb7af, dpct_kernel_scalar<4>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, grid) *
                                          sycl::range(1, 1, threads_per_row),
                                      sycl::range(1, 1, threads_per_row)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        s_gemv_split_kernel<4>(
                            x, codes, scales, offset, y, n_in, n_out,
                            form.code_bias, cb, form.group_elems, group_shift,
                            form.has_offset ? 1 : 0, threads_per_row,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        }
            break;
        case 8:
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(stream->get_device(),
                                         {sycl::aspect::fp16});

            stream->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(smem), cgh);

                cgh.parallel_for<dpct_kernel_name<
                    class s_gemv_split_kernel_63886c, dpct_kernel_scalar<8>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, grid) *
                                          sycl::range(1, 1, threads_per_row),
                                      sycl::range(1, 1, threads_per_row)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        s_gemv_split_kernel<8>(
                            x, codes, scales, offset, y, n_in, n_out,
                            form.code_bias, cb, form.group_elems, group_shift,
                            form.has_offset ? 1 : 0, threads_per_row,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        }
            break;
        default:
            std::fprintf(stderr, "s_gemv_split: unsupported code_bits %d\n", form.code_bits);
            std::exit(1);
    }
    if (sync) {
        const dpct::err0 e = DPCT_CHECK_ERROR(
            dpct::get_current_device().queues_wait_and_throw());
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void s_gemv_split(const uint16_t* x, const uint8_t* codes, const float* scales, const float* offset,
                  float* y, int64_t n_in, int64_t n_out, const SForm& form, int threads_per_row) {
    s_gemv_split_impl(x, codes, scales, offset, y, n_in, n_out, form,
                      threads_per_row,
                      (dpct::queue_ptr)&dpct::get_in_order_queue(), true);
}

void s_gemv_split_async(const uint16_t* x, const uint8_t* codes, const float* scales, const float* offset,
                        float* y, int64_t n_in, int64_t n_out, const SForm& form, int threads_per_row,
                        void* stream) {
    s_gemv_split_impl(x, codes, scales, offset, y, n_in, n_out, form,
                      threads_per_row, strata::q_of(stream), false);
}

namespace {

bool q8k_form_ok(const SForm& form, int64_t n_in, const char* who) {
    if (form.group_elems <= 0 || n_in % form.group_elems != 0) {
        std::fprintf(stderr, "%s: n_in %lld is not a multiple of group_elems %d\n", who, (long long) n_in,
                     form.group_elems);
        return false;
    }
    if (n_in % Q8K_BLOCK_ELEMS != 0) {
        std::fprintf(stderr, "%s: n_in %lld is not a multiple of the Q8_K block %d\n", who, (long long) n_in,
                     Q8K_BLOCK_ELEMS);
        return false;
    }
    return true;
}

void finish(const char *who, void *stream) try {
    const dpct::err0 e = 0;

    if (stream != nullptr) return;
    const dpct::err0 s =
        DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw());
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}

void s_gemv_q8k(const uint8_t* x_q8k, const uint8_t* codes, const float* scales, const float* offset, float* y,
                int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    if (!q8k_form_ok(form, n_in, "s_gemv_q8k")) std::exit(1);
    const int threads = 128;
    const unsigned blocks = (unsigned) ((n_out + threads - 1) / threads);
    const int cb = (int) form.codebook;
    const int ho = form.has_offset ? 1 : 0;
    switch (form.code_bits) {
    case 4: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class s_gemv_q8k_kernel_9b1637,
                                            dpct_kernel_scalar<4>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, threads),
                                  sycl::range(1, 1, threads)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    s_gemv_q8k_kernel<4>(x_q8k, codes, scales, offset, y, n_in,
                                         n_out, form.code_bias, cb,
                                         form.group_elems, ho);
                });
    } break;
    case 8: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class s_gemv_q8k_kernel_adeed5,
                                            dpct_kernel_scalar<8>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, threads),
                                  sycl::range(1, 1, threads)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    s_gemv_q8k_kernel<8>(x_q8k, codes, scales, offset, y, n_in,
                                         n_out, form.code_bias, cb,
                                         form.group_elems, ho);
                });
    } break;
        default:
            std::fprintf(stderr, "s_gemv_q8k: code_bits %d has no Q8_K contract "
                                 "(S2 uses Q8_0; see docs/activation-contract.md)\n", form.code_bits);
            std::exit(1);
    }
    finish("s_gemv_q8k", stream);
}

void s_gemv_q8k_split(const uint8_t* x_q8k, const uint8_t* codes, const float* scales, const float* offset,
                      float* y, int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    if (!q8k_form_ok(form, n_in, "s_gemv_q8k_split")) std::exit(1);
    int group_shift = 0;
    while ((1 << group_shift) < form.group_elems) ++group_shift;
    if ((1 << group_shift) != form.group_elems) {
        std::fprintf(stderr, "s_gemv_q8k_split: group_elems %d is not a power of two\n", form.group_elems);
        std::exit(1);
    }
    if (form.group_elems % 16 != 0) {
        std::fprintf(stderr, "s_gemv_q8k_split: group_elems %d is not a multiple of 16\n", form.group_elems);
        std::exit(1);
    }
    const int threads = 256;
    const int warps = threads / 32;
    const unsigned blocks = (unsigned) ((n_out + warps - 1) / warps);
    const int cb = (int) form.codebook;
    const int ho = form.has_offset ? 1 : 0;
    switch (form.code_bits) {
    case 4: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class s_gemv_q8_split_kernel_19ad26,
                                            dpct_kernel_scalar<4>,
                                            dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, threads),
                                  sycl::range(1, 1, threads)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        s_gemv_q8_split_kernel<4, true>(
                            x_q8k, codes, scales, offset, y, n_in, n_out,
                            form.code_bias, cb, group_shift, ho);
                    });
    } break;
    case 8: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class s_gemv_q8_split_kernel_4da4f5,
                                            dpct_kernel_scalar<8>,
                                            dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, threads),
                                  sycl::range(1, 1, threads)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        s_gemv_q8_split_kernel<8, true>(
                            x_q8k, codes, scales, offset, y, n_in, n_out,
                            form.code_bias, cb, group_shift, ho);
                    });
    } break;
        default:
            std::fprintf(stderr, "s_gemv_q8k_split: code_bits %d has no Q8_K contract\n", form.code_bits);
            std::exit(1);
    }
    finish("s_gemv_q8k_split", stream);
}

void s_gemv_q8_0_split(const uint8_t* x_q8_0, const uint8_t* codes, const float* scales, const float* offset,
                       float* y, int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    if (n_in % Q8_0_BLOCK_ELEMS != 0) {
        std::fprintf(stderr, "s_gemv_q8_0_split: n_in %lld is not a multiple of %d\n", (long long) n_in,
                     Q8_0_BLOCK_ELEMS);
        std::exit(1);
    }
    if (form.group_elems <= 0 || (form.group_elems & (form.group_elems - 1)) != 0) {
        std::fprintf(stderr, "s_gemv_q8_0_split: group_elems must be a power of two, got %d\n",
                     form.group_elems);
        std::exit(1);
    }
    if (form.group_elems % 16 != 0) {
        std::fprintf(stderr, "s_gemv_q8_0_split: group_elems %d is not a multiple of 16\n", form.group_elems);
        std::exit(1);
    }
    int group_shift = 0;
    while ((1 << group_shift) < form.group_elems) ++group_shift;

    const int threads = 256;
    const int warps = threads / 32;
    const unsigned blocks = (unsigned) ((n_out + warps - 1) / warps);
    const int cb = (int) form.codebook;
    const int ho = form.has_offset ? 1 : 0;
    switch (form.code_bits) {
    case 4: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class s_gemv_q8_split_kernel_147ee4,
                                            dpct_kernel_scalar<4>,
                                            dpct_kernel_scalar<false>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, threads),
                                  sycl::range(1, 1, threads)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        s_gemv_q8_split_kernel<4, false>(
                            x_q8_0, codes, scales, offset, y, n_in, n_out,
                            form.code_bias, cb, group_shift, ho);
                    });
    } break;
    case 8: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::q_of(stream)
            ->parallel_for<dpct_kernel_name<class s_gemv_q8_split_kernel_bac5c0,
                                            dpct_kernel_scalar<8>,
                                            dpct_kernel_scalar<false>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, threads),
                                  sycl::range(1, 1, threads)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        s_gemv_q8_split_kernel<8, false>(
                            x_q8_0, codes, scales, offset, y, n_in, n_out,
                            form.code_bias, cb, group_shift, ho);
                    });
    } break;
        default:
            std::fprintf(stderr, "s_gemv_q8_0_split: code_bits %d has no Q8_0 contract\n", form.code_bits);
            std::exit(1);
    }
    finish("s_gemv_q8_0_split", stream);
}

}
