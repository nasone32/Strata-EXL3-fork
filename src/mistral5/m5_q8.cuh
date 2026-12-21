#pragma once

struct M5Q8Group {
    int8_t code[64];
    uint16_t scale;
};
static_assert(sizeof(M5Q8Group) == 66);

__device__ __forceinline__ void m5_h64(float& a, float& b) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        const float x = __shfl_xor_sync(0xffffffffu, a, bit);
        const float y = __shfl_xor_sync(0xffffffffu, b, bit);
        a = (lane & bit) ? x - a : a + x;
        b = (lane & bit) ? y - b : b + y;
    }
    const float sum = a + b;
    b = (a - b) * 0.125f;
    a = sum * 0.125f;
}

template<bool Round>
__global__ void __launch_bounds__(32) k_m5_rotate64(float* values) {
    float* p = values + (size_t)blockIdx.x * 64 + threadIdx.x;
    float a = p[0], b = p[32];
    m5_h64(a, b);
    p[0] = Round ? bf16_round_d(a) : a;
    p[32] = Round ? bf16_round_d(b) : b;
}

__device__ __forceinline__ void m5_quant_pair(float a, float b, int32_t* status,
                                              uint16_t& bits, int8_t& c0, int8_t& c1) {
    m5_h64(a, b);
    float peak = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int bit = 16; bit; bit >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, bit));
    bits = f32_to_f16_d(peak / 127.0f);
    const float scale = f16_to_f32_d(bits);
    if (!isfinite(a) || !isfinite(b) || !isfinite(scale)) {
        atomicExch(status, 1);
        a = b = 0;
    }
    c0 = scale > 0 ? (int8_t)fminf(127.f, fmaxf(-127.f, rintf(a / scale))) : 0;
    c1 = scale > 0 ? (int8_t)fminf(127.f, fmaxf(-127.f, rintf(b / scale))) : 0;
}

__global__ void __launch_bounds__(256) k_m5_index_append(
        const float* x, const float* gamma, const float* bias, float eps,
        M5Q8Group* dst, int32_t* status, const int* live) {

    __shared__ float red[16];
    const int t=threadIdx.x, row=blockIdx.x;
    x += (size_t)row*128;
    const float a=t<128 ? x[t] : 0.f;
    const float mean=block_sum_256(a,red)/128.f;
    const float d=t<128 ? a-mean : 0.f;
    const float inv=rsqrtf(block_sum_256(d*d,red+8)/128.f+eps);
    if (t>=64) return;
    const int lane=t&31, group=t>>5, j=group*64+lane;
    const float u=bf16_round_d((x[j]-mean)*inv*gamma[j]+bias[j]);
    const float v=bf16_round_d((x[j+32]-mean)*inv*gamma[j+32]+bias[j+32]);
    auto& out=dst[(size_t)(row+(live ? *live : 0))*2+group];
    uint16_t bits;
    m5_quant_pair(u,v,status,bits,out.code[lane],out.code[lane+32]);
    if (!lane) out.scale=bits;
}

__global__ void __launch_bounds__(32) k_m5_cache_q8(
    const float* src, M5Q8Group* dst, int32_t* status,
    const int* live_pos = nullptr, int groups = 0,
    M5Q8Group* dst_ring = nullptr, int ring_cap = 0, int pos0 = 0, int min_ring_pos = 0) {
    const int lane = threadIdx.x;
    const float* p = src + (size_t)blockIdx.x * 64 + lane;
    uint16_t bits;
    int8_t c0,c1;
    m5_quant_pair(p[0],p[32],status,bits,c0,c1);
    if (dst_ring && ring_cap > 0 && groups > 0) {
        const int row = (int)blockIdx.x / groups;
        const int g = (int)blockIdx.x - row * groups;
        const int pos = (live_pos ? *live_pos : pos0) + row;
        if (pos >= min_ring_pos) {
            M5Q8Group& rout = dst_ring[(size_t)(pos % ring_cap) * (size_t)groups + (size_t)g];
            if (!lane) rout.scale = bits;
            rout.code[lane] = c0;
            rout.code[lane + 32] = c1;
        }
        M5Q8Group& out = dst[(size_t)pos * (size_t)groups + (size_t)g];
        if (!lane) out.scale = bits;
        out.code[lane] = c0;
        out.code[lane + 32] = c1;
        return;
    }
    M5Q8Group& out = dst[blockIdx.x + (live_pos ? (size_t)*live_pos * groups : 0)];
    if (!lane) out.scale = bits;
    out.code[lane] = c0;
    out.code[lane + 32] = c1;
}

__device__ __forceinline__ float m5_cache_get(const float* cache, size_t i) {
    return cache[i];
}
__device__ __forceinline__ float m5_cache_get(const M5Q8Group* cache, size_t i) {
    const M5Q8Group& g = cache[i >> 6];
    return (float)g.code[i & 63] * f16_to_f32_d(g.scale);
}

__global__ void __launch_bounds__(128) k_m5_dsa_out_h128_qkv_q8(
    const float* __restrict__ pq, const uint16_t* __restrict__ svhq, float* __restrict__ dq_rot,
    const float* __restrict__ pk, const uint16_t* __restrict__ svhk, M5Q8Group* __restrict__ dst_k,
    const float* __restrict__ pv, const uint16_t* __restrict__ svhv, M5Q8Group* __restrict__ dst_v,
    int32_t* __restrict__ status, const int* __restrict__ live_pos,
    int qdim, int kvhd, int k_groups,
    M5Q8Group* __restrict__ dst_ring_k = nullptr,
    M5Q8Group* __restrict__ dst_ring_v = nullptr,
    int ring_cap = 0, int pos0 = 0) {
    __shared__ float v[128];
    const int g = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int gq = qdim >> 7;
    const int gk = kvhd >> 7;

    const float* part_p;
    const uint16_t* svh_p;
    int c, dim, kind, local_g;
    if (g < gq) {
        kind = 0; local_g = g; dim = qdim;
        part_p = pq; svh_p = svhq;
    } else if (g < gq + gk) {
        kind = 1; local_g = g - gq; dim = kvhd;
        part_p = pk; svh_p = svhk;
    } else {
        kind = 2; local_g = g - gq - gk; dim = kvhd;
        part_p = pv; svh_p = svhv;
    }
    c = local_g * 128 + tid;
    constexpr float kGridStep = 4.0f * 887.0f / 131072.0f;
    v[tid] = part_p[(size_t)row * dim + c] * kGridStep;
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    v[tid] = bf16_round_d(__fmul_rn(v[tid], f16_to_f32_d(svh_p[c])));
    __syncthreads();

    const int wid = tid >> 5;
    if (wid >= 2) return;
    const int lane = tid & 31;
    float a = v[wid * 64 + lane];
    float b = v[wid * 64 + lane + 32];
    m5_h64(a, b);
    if (kind == 0) {
        float* q_dst = dq_rot + (size_t)row * qdim + local_g * 128 + wid * 64 + lane;
        q_dst[0] = a;
        q_dst[32] = b;
        return;
    }
    float peak = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int bit = 16; bit; bit >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, bit));
    const uint16_t bits = f32_to_f16_d(peak / 127.0f);
    const float scale = f16_to_f32_d(bits);
    if (!isfinite(a) || !isfinite(b) || !isfinite(scale)) {
        atomicExch(status, 1);
        a = b = 0.0f;
    }
    const int8_t c0 = scale > 0.0f ? (int8_t)fminf(127.f, fmaxf(-127.f, rintf(a / scale))) : 0;
    const int8_t c1 = scale > 0.0f ? (int8_t)fminf(127.f, fmaxf(-127.f, rintf(b / scale))) : 0;
    M5Q8Group* dst = (kind == 1) ? dst_k : dst_v;
    M5Q8Group* rdst = (kind == 1) ? dst_ring_k : dst_ring_v;
    if (rdst && ring_cap > 0) {
        const int pos = (live_pos ? *live_pos : pos0) + row;
        const size_t g_in_row = (size_t)local_g * 2 + (size_t)wid;
        M5Q8Group& rout = rdst[(size_t)(pos % ring_cap) * (size_t)k_groups + g_in_row];
        if (!lane) rout.scale = bits;
        rout.code[lane] = c0;
        rout.code[lane + 32] = c1;
        M5Q8Group& out = dst[(size_t)pos * (size_t)k_groups + g_in_row];
        if (!lane) out.scale = bits;
        out.code[lane] = c0;
        out.code[lane + 32] = c1;
        return;
    }
    const size_t grp = (size_t)row * k_groups + (size_t)local_g * 2 + (size_t)wid +
                       (live_pos ? (size_t)*live_pos * (size_t)k_groups : 0);
    M5Q8Group& out = dst[grp];
    if (!lane) out.scale = bits;
    out.code[lane] = c0;
    out.code[lane + 32] = c1;
}
