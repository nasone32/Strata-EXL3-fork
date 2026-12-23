#pragma once

#ifdef STRATA_M5_TURBO
constexpr float kM5FuseGridStep = 1.f;
#else
constexpr float kM5FuseGridStep = 4.0f * 887.0f / 131072.0f;
#endif

struct M5BatchGdpPtrs {
    float *ssm, *cq, *ck, *cv;
};
struct M5BatchMeta {
    int32_t slot_ids[4];
    int32_t pos[4];
};

__global__ void __launch_bounds__(256) k_m5_wide_read_rms_fast(
    const float* __restrict__ streams,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int dim, int nstreams, float eps,
    const uint16_t* __restrict__ suh_opt = nullptr,
    float* __restrict__ xrot_opt = nullptr) {
    __shared__ float sred[8];
    __shared__ float sfac[8];
    __shared__ float s_h128[256];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if ((int)tid < nstreams && tid < 8) sfac[tid] = sigmoid_d(read_logit[tid]);
    __syncthreads();

    const float* row_s = streams + (size_t)row * nstreams * dim;
    float* dst = out + (size_t)row * dim;
    if (dim == 3072 && nstreams == 3) {
        const float f0 = sfac[0], f1 = sfac[1], f2 = sfac[2];
        float xv[12];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            const int d = tid + i * 256;
            float mix = 0.0f;
            mix = fmaf(f0, row_s[d], mix);
            mix = fmaf(f1, row_s[3072 + d], mix);
            mix = fmaf(f2, row_s[6144 + d], mix);
            const float x = bf16_round_d(mix);
            xv[i] = x;
            sq = fmaf(x, x, sq);
        }
        const float tot = block_sum_256(sq, sred);
        const float inv = rsqrtf(tot / 3072.0f + eps);
        if (!suh_opt) {
#pragma unroll
            for (int i = 0; i < 12; ++i) {
                const int d = tid + i * 256;
                dst[d] = bf16_round_d(xv[i] * inv * norm_w[d]);
            }
        } else {

            float* xr_row = xrot_opt + (size_t)row * 3072;
            const uint32_t h_tid = (uint32_t)(tid & 127);
            float* v_grp = s_h128 + (tid & 128);
#pragma unroll
            for (int i = 0; i < 12; ++i) {
                const int d = tid + i * 256;
                const float yn = bf16_round_d(xv[i] * inv * norm_w[d]);
                dst[d] = yn;
                s_h128[tid] = __fmul_rn(yn, f16_to_f32_d(suh_opt[d]));
                __syncthreads();
#pragma unroll
                for (int h = 1; h < 128; h <<= 1) {
                    if (h_tid < 64u) {
                        const int blk = (int)h_tid / h;
                        const int rem = (int)h_tid % h;
                        const int base = blk * (2 * h) + rem;
                        const float a = v_grp[base];
                        const float b = v_grp[base + h];
                        v_grp[base] = a + b;
                        v_grp[base + h] = a - b;
                    }
                    __syncthreads();
                }
                xr_row[d] = v_grp[h_tid] * 0.08838834764831845f;
                __syncthreads();
            }
        }
        return;
    }

    float sq = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        float mix = 0.0f;
        for (int s = 0; s < nstreams; ++s) mix += sfac[s] * row_s[(size_t)s * dim + d];
        const float x = bf16_round_d(mix);
        sq = fmaf(x, x, sq);
    }
    const float tot = block_sum_256(sq, sred);
    const float inv = rsqrtf(tot / (float)dim + eps);
    for (int d = tid; d < dim; d += 256) {
        float mix = 0.0f;
        for (int s = 0; s < nstreams; ++s) mix += sfac[s] * row_s[(size_t)s * dim + d];
        const float x = bf16_round_d(mix);
        dst[d] = bf16_round_d(x * inv * norm_w[d]);
    }
}

__global__ void __launch_bounds__(256) k_m5_wide_read_rms_dual(
    const float* __restrict__ streams,
    const float* __restrict__ read_a, const float* __restrict__ norm_a, float* __restrict__ out_a,
    const float* __restrict__ read_b, const float* __restrict__ norm_b, float* __restrict__ out_b,
    int dim, float eps,
    const uint16_t* __restrict__ suh_b = nullptr, float* __restrict__ xrot_b = nullptr) {
    __shared__ float sred[8];
    __shared__ float sfac[6];
    __shared__ float s_h128[256];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid < 3) {
        sfac[tid] = sigmoid_d(read_a[tid]);
        sfac[tid + 3] = sigmoid_d(read_b[tid]);
    }
    __syncthreads();

    const float* row_s = streams + (size_t)row * 3 * dim;
    const float fa0 = sfac[0], fa1 = sfac[1], fa2 = sfac[2];
    const float fb0 = sfac[3], fb1 = sfac[4], fb2 = sfac[5];
    float xa[12], xb[12];
    float sqa = 0.0f, sqb = 0.0f;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = tid + i * 256;
        const float s0 = row_s[d], s1 = row_s[3072 + d], s2 = row_s[6144 + d];
        float ma = 0.0f, mb = 0.0f;
        ma = fmaf(fa0, s0, ma); ma = fmaf(fa1, s1, ma); ma = fmaf(fa2, s2, ma);
        mb = fmaf(fb0, s0, mb); mb = fmaf(fb1, s1, mb); mb = fmaf(fb2, s2, mb);
        const float va = bf16_round_d(ma);
        const float vb = bf16_round_d(mb);
        xa[i] = va;
        xb[i] = vb;
        sqa = fmaf(va, va, sqa);
        sqb = fmaf(vb, vb, sqb);
    }
    const float inv_a = rsqrtf(block_sum_256(sqa, sred) / 3072.0f + eps);
    const float inv_b = rsqrtf(block_sum_256(sqb, sred) / 3072.0f + eps);
    float* dsta = out_a + (size_t)row * dim;
    float* dstb = out_b + (size_t)row * dim;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = tid + i * 256;
        dsta[d] = bf16_round_d(xa[i] * inv_a * norm_a[d]);
    }
    if (!suh_b) {
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            const int d = tid + i * 256;
            dstb[d] = bf16_round_d(xb[i] * inv_b * norm_b[d]);
        }
    } else {
        float* xr_row = xrot_b + (size_t)row * 3072;
        const uint32_t h_tid = (uint32_t)(tid & 127);
        float* v_grp = s_h128 + (tid & 128);
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            const int d = tid + i * 256;
            const float yn = bf16_round_d(xb[i] * inv_b * norm_b[d]);
            dstb[d] = yn;
            s_h128[tid] = __fmul_rn(yn, f16_to_f32_d(suh_b[d]));
            __syncthreads();
#pragma unroll
            for (int h = 1; h < 128; h <<= 1) {
                if (h_tid < 64u) {
                    const int blk = (int)h_tid / h;
                    const int rem = (int)h_tid % h;
                    const int base = blk * (2 * h) + rem;
                    const float a = v_grp[base];
                    const float b = v_grp[base + h];
                    v_grp[base] = a + b;
                    v_grp[base + h] = a - b;
                }
                __syncthreads();
            }
            xr_row[d] = v_grp[h_tid] * 0.08838834764831845f;
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(128) k_m5_out_h128_act_rot(
    const float* __restrict__ partial,
    const uint16_t* __restrict__ svh1,
    const uint16_t* __restrict__ suh2,
    float* __restrict__ xrot2,
    int Npad, float clamp_scale) {
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float v[128];
    const int col = g * 128 + tid;
    v[tid] = partial[(size_t)row * Npad + col] * kM5FuseGridStep;
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    float val = bf16_round_d(__fmul_rn(v[tid], f16_to_f32_d(svh1[col])));
    const float c = clamp_scale * tanhf(val / clamp_scale);
    const float r = c > 0.0f ? c : 0.0f;
    val = bf16_round_d(r * r);
    v[tid] = __fmul_rn(val, f16_to_f32_d(suh2[col]));
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    xrot2[(size_t)row * Npad + col] = v[tid];
}

template <class Mat, class Output>
__global__ void __launch_bounds__(128) k_m5_out_h128_expert_act_rot(
    const float* __restrict__ partial,
    const Mat* __restrict__ mats1,
    const Mat* __restrict__ mats2,
    const int32_t* __restrict__ row_expert,
    Output* __restrict__ xrot2,
    int Npad, float clamp_scale) {
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int e = row_expert[row];
    if (e < 0) return;
    const int tid = threadIdx.x;
    __shared__ float v[128];
    const int col = g * 128 + tid;
    v[tid] = partial[(size_t)row * Npad + col] * kM5FuseGridStep;
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    float val = post_out_value(v[tid], mats1[e].svh + col, true, clamp_scale);
    v[tid] = __fmul_rn(val, f16_to_f32_d(mats2[e].suh[col]));
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    if constexpr (sizeof(Output) == 2) xrot2[(size_t)row * Npad + col] = f32_to_f16_d(v[tid]);
    else xrot2[(size_t)row * Npad + col] = v[tid];
}

__global__ void __launch_bounds__(128) k_m5_out_h128_wide_write(
    const float* __restrict__ partial,
    const uint16_t* __restrict__ svh,
    const float* __restrict__ extra_update,
    float* __restrict__ streams,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget, int dim, int nstreams) {
    __shared__ float v[128];
    __shared__ float sw[8];
    __shared__ float sr[8];
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    if ((int)tid < nstreams && tid < 8) {
        sw[tid] = 2.0f * sigmoid_d(write_logit[tid]);
        sr[tid] = 1.0f - max_forget * sigmoid_d(-retention_logit[tid]);
    }
    const int col = g * 128 + tid;
    v[tid] = partial[(size_t)row * dim + col] * kM5FuseGridStep;
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    if (col < dim) {
        float u = bf16_round_d(__fmul_rn(v[tid], f16_to_f32_d(svh[col])));
        if (extra_update) u = bf16_round_d(u + extra_update[(size_t)row * dim + col]);
        float* row_s = streams + (size_t)row * nstreams * dim;
        for (int s = 0; s < nstreams; ++s) {
            const size_t idx = (size_t)s * dim + col;
            row_s[idx] = __fmaf_rn(row_s[idx], sr[s], __fmul_rn(u, sw[s]));
        }
    }
}

__global__ void __launch_bounds__(256) k_m5_combine_rmsnorm(
    const float* __restrict__ route_out,
    const float* __restrict__ weights,
    const float* __restrict__ norm_w,
    float* __restrict__ latent_normed,
    int topk, int dim, float eps) {
    __shared__ float sred[8];
    __shared__ float sw[16];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if ((int)tid < topk && tid < 16) sw[tid] = weights[(size_t)row * topk + tid];
    __syncthreads();

    if (dim == 768) {
        float lv[3];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int d = tid + i * 256;
            float acc = 0.0f;
            for (int k = 0; k < topk; ++k)
                acc = fmaf(sw[k], route_out[((size_t)row * topk + k) * 768 + d], acc);
            const float x = bf16_round_d(acc);
            lv[i] = x;
            sq = fmaf(x, x, sq);
        }
        const float inv = rsqrtf(block_sum_256(sq, sred) / 768.0f + eps);
        float* dst = latent_normed + (size_t)row * 768;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int d = tid + i * 256;
            dst[d] = bf16_round_d(lv[i] * inv * norm_w[d]);
        }
        return;
    }

    float sq = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        float acc = 0.0f;
        for (int k = 0; k < topk; ++k)
            acc = fmaf(sw[k], route_out[((size_t)row * topk + k) * dim + d], acc);
        const float x = bf16_round_d(acc);
        sq = fmaf(x, x, sq);
    }
    const float inv = rsqrtf(block_sum_256(sq, sred) / (float)dim + eps);
    float* dst = latent_normed + (size_t)row * dim;
    for (int d = tid; d < dim; d += 256) {
        float acc = 0.0f;
        for (int k = 0; k < topk; ++k)
            acc = fmaf(sw[k], route_out[((size_t)row * topk + k) * dim + d], acc);
        const float x = bf16_round_d(acc);
        dst[d] = bf16_round_d(x * inv * norm_w[d]);
    }
}

__global__ void __launch_bounds__(256) k_m5_gdp_conv_qkv(
    float* __restrict__ hq, const float* __restrict__ xq, const float* __restrict__ wq, float* __restrict__ oq, float* __restrict__ sq,
    float* __restrict__ hk, const float* __restrict__ xk, const float* __restrict__ wk, float* __restrict__ ok, float* __restrict__ sk,
    float* __restrict__ hv, const float* __restrict__ xv, const float* __restrict__ wv, float* __restrict__ ov, float* __restrict__ sv,
    int rows, int qdim, int kdim, int vdim) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    float* hist;
    const float* x;
    const float* wconv;
    float* out;
    float* snap;
    int c, channels;
    if (idx < qdim) {
        c = idx; channels = qdim;
        hist = hq; x = xq; wconv = wq; out = oq; snap = sq;
    } else if (idx < qdim + kdim) {
        c = idx - qdim; channels = kdim;
        hist = hk; x = xk; wconv = wk; out = ok; snap = sk;
    } else if (idx < qdim + kdim + vdim) {
        c = idx - qdim - kdim; channels = vdim;
        hist = hv; x = xv; wconv = wv; out = ov; snap = sv;
    } else {
        return;
    }
    const int snap_stride = channels * 3;
    const float w0 = wconv[c * 4 + 0], w1 = wconv[c * 4 + 1], w2 = wconv[c * 4 + 2], w3 = wconv[c * 4 + 3];
    float s0 = hist[c * 3 + 0], s1 = hist[c * 3 + 1], s2 = hist[c * 3 + 2];
    for (int t = 0; t < rows; ++t) {
        const float val = x[(size_t)t * channels + c];
        float y = __fmaf_rn(val, w3, __fmaf_rn(s2, w2, __fmaf_rn(s1, w1, __fmul_rn(s0, w0))));
        y = bf16_round_d(y);
        out[(size_t)t * channels + c] = bf16_round_d(silu_d(y));
        s0 = s1; s1 = s2; s2 = bf16_round_d(val);
        if (snap) {
            float* sp = snap + (size_t)t * snap_stride + c * 3;
            sp[0] = s0; sp[1] = s1; sp[2] = s2;
        }
    }
    hist[c * 3 + 0] = s0; hist[c * 3 + 1] = s1; hist[c * 3 + 2] = s2;
}

__global__ void __launch_bounds__(128) k_m5_gdp_onorm_rot(
    const float* __restrict__ rec,
    const float* __restrict__ gate,
    const float* __restrict__ norm_w,
    const uint16_t* __restrict__ wo_suh,
    float* __restrict__ xrot,
    int heads, float eps) {

    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int h_local = tid >> 6;
    const int d = tid & 63;
    const int head = g * 2 + h_local;
    __shared__ float red[4];
    __shared__ float v[128];

    const size_t base = ((size_t)row * heads + head) * 64;
    const float zv = rec[base + d] * silu_d(gate[base + d]);
    float sq = zv * zv;
    sq += __shfl_xor_sync(0xffffffffu, sq, 16);
    sq += __shfl_xor_sync(0xffffffffu, sq, 8);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) red[wid] = sq;
    __syncthreads();
    const float total = red[h_local * 2] + red[h_local * 2 + 1];
    const float inv = rsqrtf(total / 64.0f + eps);
    const int col = g * 128 + tid;
    const float yn = bf16_round_d(zv * inv * norm_w[col]);
    v[tid] = __fmul_rn(yn, f16_to_f32_d(wo_suh[col]));
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    xrot[(size_t)row * (heads * 64) + col] = v[tid];
}

__global__ void __launch_bounds__(128) k_m5_rotate_input_4(
    const float* __restrict__ x, int Kpad, int x_stride,
    const uint16_t* __restrict__ suh0, float* __restrict__ xrot0,
    const uint16_t* __restrict__ suh1, float* __restrict__ xrot1,
    const uint16_t* __restrict__ suh2, float* __restrict__ xrot2,
    const uint16_t* __restrict__ suh3, float* __restrict__ xrot3) {
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float v[128];
    const int col = g * 128 + tid;
    const float xv = (col < x_stride) ? x[(size_t)row * x_stride + col] : 0.0f;
    const size_t off = (size_t)row * Kpad + col;

    v[tid] = __fmul_rn(xv, f16_to_f32_d(suh0[col]));
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    xrot0[off] = v[tid];

    v[tid] = __fmul_rn(xv, f16_to_f32_d(suh1[col]));
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    xrot1[off] = v[tid];

    v[tid] = __fmul_rn(xv, f16_to_f32_d(suh2[col]));
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    xrot2[off] = v[tid];

    if (suh3) {
        v[tid] = __fmul_rn(xv, f16_to_f32_d(suh3[col]));
        __syncthreads();
        fwht128_smem(v, (uint32_t)tid);
        xrot3[off] = v[tid];
    }
}

template <int BLOCK_SIZE, int NT, int RPB, bool BF16_OUT>
__global__ void __launch_bounds__(BLOCK_SIZE) k_m5_bf16_mmvf_rows(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy,
    int n_in, int n_out, int n_tok) {
    const int t = threadIdx.x;
    const int o0 = blockIdx.x * RPB;
    __shared__ float partials[RPB][NT][32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32) {
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t] = 0.0f;
        }
        __syncthreads();
    }
    float acc[RPB][NT];
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;

    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (k < n_tok) in[k] = __ldg(reinterpret_cast<const float2*>(x + (size_t)k * ldx) + pair);
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            if (o0 + r >= n_out) break;
            const uint32_t weight = __ldg(reinterpret_cast<const uint32_t*>(w + (size_t)(o0 + r) * n_in) + pair);
            const float w0 = bf16_to_f32_d((uint16_t)weight);
            const float w1 = bf16_to_f32_d((uint16_t)(weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (k < n_tok) {
                    acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                    acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPB; ++r) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            float v = acc[r][k];
            v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
            v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
            v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
            v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
            v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
            acc[r][k] = v;
        }
    }
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0) {
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t / 32] = acc[r][k];
        }
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    float v = partials[r][k][t];
                    v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
                    v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
                    v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
                    v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
                    v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
                    acc[r][k] = v;
                }
            }
        }
    }
    if (t == 0) {
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            if (o0 + r < n_out) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    if (k < n_tok) {
                        const float out_v = BF16_OUT ? bf16_round_d(acc[r][k]) : acc[r][k];
                        y[(size_t)k * ldy + o0 + r] = out_v;
                    }
                }
            }
        }
    }
}

template <int BLOCK_SIZE, int NT, int RPB>
__global__ void __launch_bounds__(BLOCK_SIZE) k_m5_bf16_mmvf_dual(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ wa, float* __restrict__ ya, int n_out_a, bool bf16_a,
    const uint16_t* __restrict__ wb, float* __restrict__ yb, int n_out_b, bool bf16_b,
    int n_in, int n_tok) {
    const int blocks_a = (n_out_a + RPB - 1) / RPB;
    const bool is_b = (int)blockIdx.x >= blocks_a;
    const uint16_t* w = is_b ? wb : wa;
    float* y = is_b ? yb : ya;
    const int n_out = is_b ? n_out_b : n_out_a;
    const bool bf16_out = is_b ? bf16_b : bf16_a;
    const int o0 = (is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x) * RPB;
    const int t = threadIdx.x;

    __shared__ float partials[RPB][NT][32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32) {
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t] = 0.0f;
        }
        __syncthreads();
    }
    float acc[RPB][NT];
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;

    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (k < n_tok) in[k] = __ldg(reinterpret_cast<const float2*>(x + (size_t)k * ldx) + pair);
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            if (o0 + r >= n_out) break;
            const uint32_t weight = __ldg(reinterpret_cast<const uint32_t*>(w + (size_t)(o0 + r) * n_in) + pair);
            const float w0 = bf16_to_f32_d((uint16_t)weight);
            const float w1 = bf16_to_f32_d((uint16_t)(weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (k < n_tok) {
                    acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                    acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPB; ++r) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            float v = acc[r][k];
            v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
            v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
            v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
            v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
            v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
            acc[r][k] = v;
        }
    }
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0) {
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t / 32] = acc[r][k];
        }
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    float v = partials[r][k][t];
                    v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
                    v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
                    v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
                    v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
                    v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
                    acc[r][k] = v;
                }
            }
        }
    }
    if (t == 0) {
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            if (o0 + r < n_out) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    if (k < n_tok) {
                        const float out_v = bf16_out ? bf16_round_d(acc[r][k]) : acc[r][k];
                        y[(size_t)k * n_out + o0 + r] = out_v;
                    }
                }
            }
        }
    }
}

template <int BLOCK_SIZE, int NT>
__global__ void __launch_bounds__(BLOCK_SIZE) k_m5_gdp_decay_beta_gates(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w_decay,
    const uint16_t* __restrict__ w_beta,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ log_decay,
    float* __restrict__ beta_out,
    int n_in, int heads, int n_tok) {

    const int h = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float partials[4][NT][32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32) {
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t] = 0.0f;
        }
        __syncthreads();
    }
    float acc[4][NT];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;

    const uint32_t* wd = reinterpret_cast<const uint32_t*>(w_decay + (size_t)h * n_in);
    const uint32_t* wb0 = reinterpret_cast<const uint32_t*>(w_beta + (size_t)(h * 3 + 0) * n_in);
    const uint32_t* wb1 = reinterpret_cast<const uint32_t*>(w_beta + (size_t)(h * 3 + 1) * n_in);
    const uint32_t* wb2 = reinterpret_cast<const uint32_t*>(w_beta + (size_t)(h * 3 + 2) * n_in);

    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (k < n_tok) in[k] = __ldg(reinterpret_cast<const float2*>(x + (size_t)k * ldx) + pair);
        const uint32_t pw[4] = {__ldg(wd + pair), __ldg(wb0 + pair), __ldg(wb1 + pair), __ldg(wb2 + pair)};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float w0 = bf16_to_f32_d((uint16_t)pw[r]);
            const float w1 = bf16_to_f32_d((uint16_t)(pw[r] >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (k < n_tok) {
                    acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                    acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            float v = acc[r][k];
            v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
            v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
            v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
            v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
            v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
            acc[r][k] = v;
        }
    }
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0) {
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t / 32] = acc[r][k];
        }
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    float v = partials[r][k][t];
                    v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
                    v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
                    v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
                    v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
                    v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
                    acc[r][k] = v;
                }
            }
        }
    }
    if (t == 0) {
        const float al = a_log[h];
        const float db = dt_bias[h];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (k < n_tok) {
                const float dlog = bf16_round_d(acc[0][k]);
                const size_t i = (size_t)k * heads + h;
                log_decay[i] = -__expf(al) * softplus_d(dlog + db);
                beta_out[i * 3 + 0] = sigmoid_d(bf16_round_d(acc[1][k]));
                beta_out[i * 3 + 1] = sigmoid_d(bf16_round_d(acc[2][k]));
                beta_out[i * 3 + 2] = sigmoid_d(bf16_round_d(acc[3][k]));
            }
        }
    }
}

struct M5GdpSnapPtrs {
    float *ssm, *snap_ssm;
    float *cq, *snap_q;
    float *ck, *snap_k;
    float *cv, *snap_v;
};

__global__ void __launch_bounds__(256) k_m5_commit_gdp_snaps(
    const M5GdpSnapPtrs* __restrict__ layers,
    int win_row, int ssm_n, int q_n, int k_n, int v_n) {
    const M5GdpSnapPtrs L = layers[blockIdx.y];
    const int total = ssm_n + q_n + k_n + v_n;
    for (int idx = blockIdx.x * 256 + threadIdx.x; idx < total; idx += gridDim.x * 256) {
        if (idx < ssm_n) {
            L.ssm[idx] = L.snap_ssm[(size_t)win_row * ssm_n + idx];
        } else if (idx < ssm_n + q_n) {
            const int j = idx - ssm_n;
            L.cq[j] = L.snap_q[(size_t)win_row * q_n + j];
        } else if (idx < ssm_n + q_n + k_n) {
            const int j = idx - ssm_n - q_n;
            L.ck[j] = L.snap_k[(size_t)win_row * k_n + j];
        } else {
            const int j = idx - ssm_n - q_n - k_n;
            L.cv[j] = L.snap_v[(size_t)win_row * v_n + j];
        }
    }
}

template<bool Batch = false>
__global__ void __launch_bounds__(128) k_m5_gdp_out_h128_conv_qkvg(
    const float* __restrict__ pq, const uint16_t* __restrict__ svhq,
    float* __restrict__ hq, const float* __restrict__ wq_c, float* __restrict__ oq, float* __restrict__ sq,
    const float* __restrict__ pk, const uint16_t* __restrict__ svhk,
    float* __restrict__ hk, const float* __restrict__ wk_c, float* __restrict__ ok, float* __restrict__ sk,
    const float* __restrict__ pv, const uint16_t* __restrict__ svhv,
    float* __restrict__ hv, const float* __restrict__ wv_c, float* __restrict__ ov, float* __restrict__ sv,
    const float* __restrict__ pg, const uint16_t* __restrict__ svhg, float* __restrict__ og,
    int rows, int qdim, int kdim, int vdim, int gdim,
    const M5BatchGdpPtrs* table = nullptr, const M5BatchMeta* meta = nullptr, int layer = 0, int layers = 0) {
    if constexpr (Batch) {
        const int a = blockIdx.y, r = a * rows;
        const auto& gp = table[meta->slot_ids[a] * layers + layer];
        hq = gp.cq; hk = gp.ck; hv = gp.cv;
        pq += r * qdim; pk += r * kdim; pv += r * vdim; pg += r * gdim;
        oq += r * qdim; ok += r * kdim; ov += r * vdim; og += r * gdim;
        if (sq) sq += r * qdim * 3;
        if (sk) sk += r * kdim * 3;
        if (sv) sv += r * vdim * 3;
    }
    __shared__ float v[128];
    const int tid = (int)threadIdx.x;
    const int idx = (int)blockIdx.x * 128 + tid;
    const float* part_p;
    const uint16_t* svh_p;
    float* hist_p = nullptr;
    const float* wconv_p = nullptr;
    float* out_p;
    float* snap_p = nullptr;
    int c, channels;
    bool is_gate = false;
    if (idx < qdim) {
        c = idx; channels = qdim;
        part_p = pq; svh_p = svhq; hist_p = hq; wconv_p = wq_c; out_p = oq; snap_p = sq;
    } else if (idx < qdim + kdim) {
        c = idx - qdim; channels = kdim;
        part_p = pk; svh_p = svhk; hist_p = hk; wconv_p = wk_c; out_p = ok; snap_p = sk;
    } else if (idx < qdim + kdim + vdim) {
        c = idx - qdim - kdim; channels = vdim;
        part_p = pv; svh_p = svhv; hist_p = hv; wconv_p = wv_c; out_p = ov; snap_p = sv;
    } else {
        c = idx - qdim - kdim - vdim; channels = gdim;
        part_p = pg; svh_p = svhg; out_p = og;
        is_gate = true;
    }
    const float svh_v = f16_to_f32_d(svh_p[c]);
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    if (!is_gate) {
        w0 = wconv_p[c * 4 + 0];
        w1 = wconv_p[c * 4 + 1];
        w2 = wconv_p[c * 4 + 2];
        w3 = wconv_p[c * 4 + 3];
        s0 = hist_p[c * 3 + 0];
        s1 = hist_p[c * 3 + 1];
        s2 = hist_p[c * 3 + 2];
    }
    const int snap_stride = channels * 3;
    for (int t = 0; t < rows; ++t) {
        if (t > 0) __syncthreads();
        v[tid] = part_p[(size_t)t * channels + c] * kM5FuseGridStep;
        __syncthreads();
        fwht128_smem(v, (uint32_t)tid);
        const float val = bf16_round_d(__fmul_rn(v[tid], svh_v));
        if (is_gate) {
            out_p[(size_t)t * channels + c] = val;
        } else {
            float y = __fmaf_rn(val, w3, __fmaf_rn(s2, w2, __fmaf_rn(s1, w1, __fmul_rn(s0, w0))));
            y = bf16_round_d(y);
            out_p[(size_t)t * channels + c] = bf16_round_d(silu_d(y));
            s0 = s1;
            s1 = s2;
            s2 = val;
            if (snap_p) {
                float* sp = snap_p + (size_t)t * snap_stride + c * 3;
                sp[0] = s0;
                sp[1] = s1;
                sp[2] = s2;
            }
        }
    }
    if (!is_gate) {
        hist_p[c * 3 + 0] = s0;
        hist_p[c * 3 + 1] = s1;
        hist_p[c * 3 + 2] = s2;
    }
}
