#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/s_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cmath>
#include <climits>
#include <cstdio>
#include <string>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int THREADS = 128;
bool native_bf16 = false;

__dpct_inline__ void swiglu_kernel(const float *__restrict__ gate,
                                   const float *__restrict__ up,
                                   float *__restrict__ out, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= n) return;
    const double x = (double) gate[i];
    out[i] = (float)(x / (1.0 + sycl::exp(-x))) * up[i];
}

__dpct_inline__ void native_swiglu_kernel(const float *gate, const float *up,
                                          float *out, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= n) return;
    out[i] = gate[i] / (1.0f + sycl::native::exp(-gate[i])) * up[i];
}


void to_f16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i < n) out[i] = f16_from_f32(in[i]);
}

__dpct_inline__ double warp_sum_d(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v +=
        dpct::experimental::shift_sub_group_left(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            off);
    return dpct::experimental::select_from_sub_group(
        0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), v, 0);
}

__dpct_inline__ void scalar_gate_kernel(const uint16_t *__restrict__ x_bf16,
                                        const uint16_t *__restrict__ w_bf16,
                                        float *__restrict__ out, int n_embd) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &scratch = *sycl::ext::oneapi::group_local_memory_for_overwrite<double[8]>(
    sycl::ext::oneapi::this_work_item::get_work_group<
        3>());
    double acc = 0.0;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < n_embd;
         i += item_ct1.get_local_range(2))
        acc += (double) f32_from_bf16(x_bf16[i]) * (double) f32_from_bf16(w_bf16[i]);
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    acc = warp_sum_d(acc);
    if (lane == 0) scratch[warp] = acc;
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const int nw = ((int)item_ct1.get_local_range(2) + 31) >> 5;
    if (warp == 0) {
        acc = (item_ct1.get_local_id(2) < nw)
                  ? scratch[item_ct1.get_local_id(2)]
                  : 0.0;
        acc = warp_sum_d(acc);
        if (item_ct1.get_local_id(2) == 0) out[0] =
            (float)(1.0 / (1.0 + sycl::exp(-acc)));
    }
}

__dpct_inline__ void scale_kernel(float *__restrict__ out,
                                  const float *__restrict__ g, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i < n) out[i] *= g[0];
}

__dpct_inline__ void native_scalar_sigmoid_kernel(float *gate) {
    gate[0] = 1.0f / (1.0f + sycl::native::exp(-gate[0]));
}
void native_scalar_sigmoid_multi_kernel(float* gate) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    gate[item_ct1.get_local_id(2)] =
        1.0f / (1.0f + sycl::native::exp(-gate[item_ct1.get_local_id(2)]));
}

__dpct_inline__ void moe_combine_kernel(const float *__restrict__ parts,
                                        const float *__restrict__ weights,
                                        const float *__restrict__ shared,
                                        float *__restrict__ y, int n_embd,
                                        int k, int has_shared) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int j = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (j >= n_embd) return;
    double acc = 0.0;
#pragma unroll
    for (int e = 0; e < k; ++e) acc +=
        (double)weights[e] * (double)parts[(size_t)e * n_embd + j];
    if (has_shared) acc += (double) shared[j];
    y[j] = (float) acc;
}

}

void shared_expert_set_native_bf16(bool enabled) { native_bf16 = enabled; }
bool shared_expert_native_bf16_enabled() { return native_bf16; }

namespace {
__dpct_inline__ void scale_rows_kernel(float *__restrict__ out,
                                       const float *__restrict__ g, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(1);
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i < n) out[(size_t) t * n + i] *= g[t];
}

__dpct_inline__ void sigmoid_scale_rows_kernel(float *__restrict__ out,
                                               const float *__restrict__ g,
                                               int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(1);
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i < n) {
        const float gt = 1.0f / (1.0f + sycl::native::exp(-g[t]));
        out[(size_t) t * n + i] *= gt;
    }
}

__dpct_inline__ void
sigmoid_scale_rows_vec4_kernel(sycl::float4 *__restrict__ out4,
                               const float *__restrict__ g, int n4) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(1);
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i < n4) {
        const float gt = 1.0f / (1.0f + sycl::native::exp(-*(g + t)));
        sycl::float4 v = out4[(size_t)t * n4 + i];
        v.x() *= gt;
        v.y() *= gt;
        v.z() *= gt;
        v.w() *= gt;
        out4[(size_t) t * n4 + i] = v;
    }
}

void launch_sigmoid_scale_rows(float *out, const float *g, int n_embd,
                               int n_tok, dpct::queue_ptr cs) {
    if ((n_embd & 3) == 0 && ((uintptr_t) out & 15u) == 0) {
        const int n4 = n_embd >> 2;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            cs->parallel_for<
                dpct_kernel_name<class sigmoid_scale_rows_vec4_kernel_723a94>>(
                sycl::nd_range<3>(
                    sycl::range(1, (unsigned)n_tok,
                                (unsigned)((n4 + THREADS - 1) / THREADS)) *
                        sycl::range(1, 1, THREADS),
                    sycl::range(1, 1, THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    sigmoid_scale_rows_vec4_kernel(
                        reinterpret_cast<sycl::float4 *>(out), g, n4);
                });
        }
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        cs->parallel_for<
            dpct_kernel_name<class sigmoid_scale_rows_kernel_26f4a0>>(
            sycl::nd_range<3>(
                sycl::range(1, (unsigned)n_tok,
                            (unsigned)((n_embd + THREADS - 1) / THREADS)) *
                    sycl::range(1, 1, THREADS),
                sycl::range(1, 1, THREADS)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                sigmoid_scale_rows_kernel(out, g, n_embd);
            });
    }
}

bool fused_swiglu_q81_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_FUSED_SWIGLU_Q81");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
}

void shared_expert_multi(int n_tok, const float* x, const uint16_t* x_bf16, const NativeSharedWeights& nw,
                         const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
                         int64_t n_ff, void* stream, const void* x_q8_1_ready, int lfuse) {
    const bool gate_deferred = (lfuse & 1) != 0, pair = (lfuse & 2) != 0;
    if (n_tok < 1 || n_tok > 8 || !nw.q8_1 || !nw.gate_data || !nw.up_data || !nw.down_data || !stream)
        throw std::invalid_argument("shared_expert_multi: needs 1..8 tokens, native weights, scratch and a stream");
    dpct::queue_ptr cs = strata::q_of(stream);
    const void* x_q8_1 = x_q8_1_ready ? x_q8_1_ready : nw.x_q8_1;
    if (!x_q8_1) {
        native_quantize_q8_1(x, nw.q8_1, (int) n_embd, n_tok, stream);
        x_q8_1 = nw.q8_1;
    }
    if (!(pair && nw.gate_type == nw.up_type &&
          native_mmvq_pair(nw.gate_type, nw.gate_data, nw.up_data, x_q8_1, gate, up, (int) n_embd, (int) n_ff, n_tok, stream))) {
        native_mmvq(nw.gate_type, nw.gate_data, x_q8_1, gate, (int) n_embd, (int) n_ff, n_tok, stream);
        native_mmvq(nw.up_type, nw.up_data, x_q8_1, up, (int) n_embd, (int) n_ff, n_tok, stream);
    }
    const int n = (int) (n_ff * n_tok);
    if (fused_swiglu_q81_enabled()) {
        native_swiglu_quantize_q8_1(gate, up, nw.q8_1, (int) n_ff, n_tok, stream);
    } else {
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            cs->parallel_for<
                dpct_kernel_name<class native_swiglu_kernel_c4e755>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (unsigned)((n + THREADS - 1) / THREADS)) *
                        sycl::range(1, 1, THREADS),
                    sycl::range(1, 1, THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    native_swiglu_kernel(gate, up, gate, n);
                });
        }
        native_quantize_q8_1(gate, nw.q8_1, (int) n_ff, n_tok, stream);
    }
    native_mmvq(nw.down_type, nw.down_data, nw.q8_1, out, (int) n_ff, (int) n_embd, n_tok, stream);
    if (gate_deferred) {
        const dpct::err0 e = 0;
        if (e !=
            0) throw std::runtime_error(std::string("shared_expert_multi: ") +
                                        dpct::get_error_string_dummy(e));
        return;
    }
    static const bool batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    if (native_bf16 && batch && n_tok > 1) {
        bf16_gemv_fp32_mmvf_multi(x, n_embd, gate_inp_bf16, g, 1, n_embd, 1, n_tok, stream);
        launch_sigmoid_scale_rows(out, g, (int) n_embd, n_tok, cs);
    } else if (native_bf16 && n_tok == 1) {
        bf16_gemv_fp32_mmvf(x, gate_inp_bf16, g, n_embd, 1, stream);
        launch_sigmoid_scale_rows(out, g, (int) n_embd, 1, cs);
    } else {
        for (int t = 0; t < n_tok; ++t) {
            if (native_bf16) {
                bf16_gemv_fp32_mmvf(x + (size_t) t * n_embd, gate_inp_bf16, g + t, n_embd, 1, stream);
                {
                    auto exp_props =
                        sycl::ext::oneapi::experimental::properties{
                            sycl::ext::oneapi::experimental::use_root_sync};

                    cs->submit([&](sycl::handler &cgh) {
                        auto g_t_ct0 = g + t;

                        cgh.parallel_for<dpct_kernel_name<
                            class native_scalar_sigmoid_kernel_9552ea>>(
                            sycl::nd_range<3>(sycl::range(1, 1, 1),
                                              sycl::range(1, 1, 1)),
                            exp_props, [=](sycl::nd_item<3> item_ct1) {
                                native_scalar_sigmoid_kernel(g_t_ct0);
                            });
                    });
                }
            } else {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};
                dpct::has_capability_or_fail(cs->get_device(),
                                             {sycl::aspect::fp64});

                cs->submit([&](sycl::handler &cgh) {
                    auto x_bf16_size_t_t_n_embd_ct0 =
                        x_bf16 + (size_t)t * n_embd;
                    auto g_t_ct2 = g + t;

                    cgh.parallel_for<
                        dpct_kernel_name<class scalar_gate_kernel_76bc5d>>(
                        sycl::nd_range<3>(sycl::range(1, 1, 256),
                                          sycl::range(1, 1, 256)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                scalar_gate_kernel(x_bf16_size_t_t_n_embd_ct0,
                                                   gate_inp_bf16, g_t_ct2,
                                                   (int)n_embd);
                            });
                });
            }
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            cs->parallel_for<dpct_kernel_name<class scale_rows_kernel_4f17ec>>(
                sycl::nd_range<3>(
                    sycl::range(1, (unsigned)n_tok,
                                (unsigned)((n_embd + THREADS - 1) / THREADS)) *
                        sycl::range(1, 1, THREADS),
                    sycl::range(1, 1, THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    scale_rows_kernel(out, g, (int)n_embd);
                });
        }
    }
    const dpct::err0 e = 0;
    if (e != 0) throw std::runtime_error(std::string("shared_expert_multi: ") +
                                         dpct::get_error_string_dummy(e));
}

uint64_t shared_expert_scratch_bytes(int64_t n_ff) {
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    return a * 2 + q0 + qk + 32;
}

void shared_expert(const uint8_t *x_q8_0, const uint8_t *x_q8k,
                   const uint16_t *x_bf16, const SForm &gate_form,
                   const uint8_t *gate_codes, const float *gate_scales,
                   const float *gate_off, const SForm &up_form,
                   const uint8_t *up_codes, const float *up_scales,
                   const float *up_off, const SForm &down_form,
                   const uint8_t *down_codes, const float *down_scales,
                   const float *down_off, const uint16_t *gate_inp_bf16,
                   float *scratch, float *out, int64_t n_embd, int64_t n_ff,
                   int tpr, void *stream, const float *x_f32,
                   const NativeSharedWeights *native) try {
    if (n_embd <= 0 || n_ff <= 0) return;
    const bool use_native = native_bf16;
    const bool native_gate = native && native->gate_data && native_mmvq_supported(native->gate_type);
    const bool native_up = native && native->up_data && native_mmvq_supported(native->up_type);
    const bool native_down = native && native->down_data && native_mmvq_supported(native->down_type);
    const bool native_projection = native_gate || native_up || native_down;
    if ((use_native || native_gate || native_up) && !x_f32)
        throw std::invalid_argument("shared_expert native input projection requires unrounded x_f32");
    if (native_projection) {
        if (!native->q8_1 || !stream || n_embd > INT_MAX || n_ff > INT_MAX)
            throw std::invalid_argument("shared_expert native projections require scratch, stream and int32 dimensions");
        if (native_gate) native_mmvq_weight_bytes(native->gate_type, (int) n_embd, (int) n_ff);
        if (native_up) native_mmvq_weight_bytes(native->up_type, (int) n_embd, (int) n_ff);
        if (native_down) native_mmvq_weight_bytes(native->down_type, (int) n_ff, (int) n_embd);
    }
    if (scratch == nullptr) {
        std::fprintf(stderr, "shared_expert: scratch is null; the caller owns it "
                             "(see shared_expert_scratch_bytes)\n");
        std::exit(1);
    }
    uint8_t* p = (uint8_t*) scratch;
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    float* gate = (float*) p;
    float* up = (float*) (p + a);
    uint8_t* h_q8_0 = (uint8_t*) (p + a * 2);
    uint8_t* h_q8k = (uint8_t*) (p + a * 2 + q0);
    float* g = (float*) (p + a * 2 + q0 + qk);

    auto gemv = [&](const SForm& f, const uint8_t* codes, const float* scales, const float* off,
                    const uint8_t* act80, const uint8_t* actq8k, float* y, int64_t nin, int64_t nout) {
        if (f.code_bits == 2) {
            s2_gemv_q8(act80, codes, scales, y, nin, nout, tpr, stream);
        } else if (f.act_kind == 1) {
            s_gemv_q8k_split(actq8k, codes, scales, off, y, nin, nout, f, stream);
        } else {
            s_gemv_q8_0_split(act80, codes, scales, off, y, nin, nout, f, stream);
        }
    };

    const unsigned g_ff = (unsigned) ((n_ff + THREADS - 1) / THREADS);
    const unsigned g_embd = (unsigned) ((n_embd + THREADS - 1) / THREADS);

    if (native_gate || native_up)
        native_quantize_q8_1(x_f32, native->q8_1, (int) n_embd, 1, stream);
    if (native_gate)
        native_mmvq(native->gate_type, native->gate_data, native->q8_1, gate, (int) n_embd, (int) n_ff, 1, stream);
    else
        gemv(gate_form, gate_codes, gate_scales, gate_off, x_q8_0, x_q8k, gate, n_embd, n_ff);
    if (native_up)
        native_mmvq(native->up_type, native->up_data, native->q8_1, up, (int) n_embd, (int) n_ff, 1, stream);
    else
        gemv(up_form, up_codes, up_scales, up_off, x_q8_0, x_q8k, up, n_embd, n_ff);
    if (native_projection && native_down && fused_swiglu_q81_enabled()) {
        native_swiglu_quantize_q8_1(gate, up, native->q8_1, (int) n_ff, 1, stream);
        native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
    } else {
        if (native_projection)
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            strata::q_of(stream)
                ->parallel_for<
                    dpct_kernel_name<class native_swiglu_kernel_75dcdc>>(
                    sycl::nd_range<3>(sycl::range(1, 1, g_ff) *
                                          sycl::range(1, 1, THREADS),
                                      sycl::range(1, 1, THREADS)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        native_swiglu_kernel(gate, up, gate, (int)n_ff);
                    });
        } else {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(
                strata::q_of(stream)->get_device(),
                {sycl::aspect::fp64});

            strata::q_of(stream)
                ->parallel_for<dpct_kernel_name<class swiglu_kernel_fbfcfe>>(
                    sycl::nd_range<3>(sycl::range(1, 1, g_ff) *
                                          sycl::range(1, 1, THREADS),
                                      sycl::range(1, 1, THREADS)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        swiglu_kernel(gate, up, gate, (int)n_ff);
                    });
        }

        if (native_down) {
            native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
            native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
        } else if (down_form.act_kind == 1) {
            if (n_ff % 256 != 0) {
                std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                     "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
                std::exit(1);
            }
            quantize_q8_K(gate, h_q8k, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        } else if (down_form.code_bits == 2) {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        }
    }

    if (use_native) {
        bf16_gemv_fp32_mmvf(x_f32, gate_inp_bf16, g, n_embd, 1, stream);
        launch_sigmoid_scale_rows(out, g, (int)n_embd, 1,
                                  strata::q_of(stream));
    } else {
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(
                strata::q_of(stream)->get_device(),
                {sycl::aspect::fp64});

            strata::q_of(stream)
                ->parallel_for<
                    dpct_kernel_name<class scalar_gate_kernel_82de77>>(
                    sycl::nd_range<3>(sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            scalar_gate_kernel(x_bf16, gate_inp_bf16, g,
                                               (int)n_embd);
                        });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            strata::q_of(stream)
                ->parallel_for<dpct_kernel_name<class scale_kernel_a41a71>>(
                    sycl::nd_range<3>(sycl::range(1, 1, g_embd) *
                                          sycl::range(1, 1, THREADS),
                                      sycl::range(1, 1, THREADS)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        scale_kernel(out, g, (int)n_embd);
                    });
        }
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

void moe_combine(const float *parts, const float *weights, const float *shared,
                 float *y, int64_t n_embd, int64_t k, void *stream) try {
    if (n_embd <= 0 || k <= 0) return;
    if (k > 64) {
        std::fprintf(stderr, "moe_combine: k = %lld exceeds 64\n", (long long) k);
        std::exit(1);
    }
    const unsigned grid = (unsigned) ((n_embd + THREADS - 1) / THREADS);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            strata::q_of(stream)->get_device(),
            {sycl::aspect::fp64});

        strata::q_of(stream)
            ->submit([&](sycl::handler &cgh) {
                int shared_nullptr_ct6 = shared != nullptr;

                cgh.parallel_for<
                    dpct_kernel_name<class moe_combine_kernel_c03916>>(
                    sycl::nd_range<3>(sycl::range(1, 1, grid) *
                                          sycl::range(1, 1, THREADS),
                                      sycl::range(1, 1, THREADS)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        moe_combine_kernel(parts, weights, shared, y,
                                           (int)n_embd, (int)k,
                                           shared_nullptr_ct6);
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

}
