#pragma once
#include "m5_dense6.cuh"

__global__ __launch_bounds__(128) void k_m5_moe_plan_small(
    const int32_t* __restrict__ ids, int routes, int top_k,
    int32_t* __restrict__ sb_expert, int32_t* __restrict__ sb_start,
    int32_t* __restrict__ sb_rows, int32_t* __restrict__ sb_count,
    int32_t* __restrict__ sorted_expert, int32_t* __restrict__ sorted_token,
    int32_t* __restrict__ sorted_orig) {
    __shared__ int32_t s_id[80];
    __shared__ int32_t s_cnt[80];
    __shared__ int32_t s_rank[80];
    __shared__ int32_t s_first[80];
    __shared__ int32_t s_grp[80];
    __shared__ int32_t s_total;
    const int tid = threadIdx.x;
    if (tid < routes) s_id[tid] = ids[tid];
    __syncthreads();
    if (tid < routes) {
        const int e = s_id[tid];
        int first = -1, cnt = 0, rank = 0;
        if (e >= 0) {
            for (int j = 0; j < routes; ++j) {
                if (s_id[j] == e) {
                    if (first < 0) first = j;
                    if (j < tid) ++rank;
                    ++cnt;
                }
            }
        }
        s_first[tid] = first;
        s_cnt[tid] = (first == tid) ? cnt : 0;
        s_rank[tid] = rank;
    }
    __syncthreads();
    if (tid == 0) {
        int pos = 0, ng = 0;
        for (int i = 0; i < routes; ++i) {
            const int c = s_cnt[i];
            if (c > 0) {
                sb_expert[ng] = s_id[i];
                sb_start[ng] = pos;
                sb_rows[ng] = c;
                s_grp[i] = pos;
                pos += c;
                ++ng;
            }
        }
        *sb_count = ng;
        s_total = pos;
    }
    __syncthreads();
    if (tid < routes) {
        const int first = s_first[tid];
        if (first >= 0) {
            const int dst = s_grp[first] + s_rank[tid];
            sorted_expert[dst] = s_id[tid];
            sorted_token[dst] = tid / top_k;
            sorted_orig[dst] = tid;
        }
        if (tid >= s_total) sorted_expert[tid] = -1;
    }
}

template <int WORDS>
__device__ __forceinline__ void m5_moe_decode8(uint32_t w0, uint32_t w1, uint32_t w2, int d_base, float (&qv)[8]) {
    static_assert(WORDS == 48 || WORDS == 56 || WORDS == 96);
    if constexpr (WORDS == 48) {
        const uint32_t r0 = m5_extract_u32_msb(w0, w1, w2, d_base);
        const uint32_t r1 = m5_extract_u32_msb(w0, w1, w2, d_base + 12);
        qv[0] = (float)m5_decode_mul24_state(r0 >> 16);
        qv[1] = (float)m5_decode_mul24_state(r0 >> 13);
        qv[2] = (float)m5_decode_mul24_state(r0 >> 10);
        qv[3] = (float)m5_decode_mul24_state(r0 >> 7);
        qv[4] = (float)m5_decode_mul24_state(r1 >> 16);
        qv[5] = (float)m5_decode_mul24_state(r1 >> 13);
        qv[6] = (float)m5_decode_mul24_state(r1 >> 10);
        qv[7] = (float)m5_decode_mul24_state(r1 >> 7);
    } else if constexpr (WORDS == 56) {
        const uint32_t r0 = m5_extract_u32_msb(w0, w1, w2, d_base);
        const uint32_t r1 = m5_extract_u32_msb(w0, w1, w2, d_base + 14);
        qv[0] = (float)m5_decode_mul24_state(r0 >> 16);
        qv[1] = (float)m5_decode_mul24_state(r0 >> 12);
        qv[2] = (float)m5_decode_mul24_state(r0 >> 9);
        qv[3] = (float)m5_decode_mul24_state(r0 >> 5);
        qv[4] = (float)m5_decode_mul24_state(r1 >> 16);
        qv[5] = (float)m5_decode_mul24_state(r1 >> 12);
        qv[6] = (float)m5_decode_mul24_state(r1 >> 9);
        qv[7] = (float)m5_decode_mul24_state(r1 >> 5);
    } else {
        const uint32_t r0 = m5_extract_u32_msb(w0, w1, w2, d_base);
        const uint32_t r1 = m5_extract_u32_msb(w0, w1, w2, d_base + 18);
        const uint32_t r2 = m5_extract_u32_msb(w0, w1, w2, d_base + 36);
        qv[0] = (float)m5_decode_mul24_state(r0 >> 16);
        qv[1] = (float)m5_decode_mul24_state(r0 >> 10);
        qv[2] = (float)m5_decode_mul24_state(r0 >> 4);
        qv[3] = (float)m5_decode_mul24_state(r1 >> 16);
        qv[4] = (float)m5_decode_mul24_state(r1 >> 10);
        qv[5] = (float)m5_decode_mul24_state(r1 >> 4);
        qv[6] = (float)m5_decode_mul24_state(r2 >> 16);
        qv[7] = (float)m5_decode_mul24_state(r2 >> 10);
    }
}

template <class Mat, int WORDS, int PARTS, int TILES, int DEPTH>
__global__ __launch_bounds__(PARTS * TILES * 32) void k_m5_moe_t1_pf(
    const Mat* __restrict__ mats,
    const int32_t* __restrict__ row_expert,
    const float* __restrict__ xrot,
    float* __restrict__ partial,
    int Kpad, int Npad, int nj) {
    static_assert((PARTS == 1 && TILES >= 1) || (TILES == 1 && PARTS > 1));
    const int row = blockIdx.y;
    const int e = row_expert[row];
    if (e < 0) return;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nt = (PARTS == 1) ? (blockIdx.x * TILES + wid) : blockIdx.x;
    if (nt >= nj) return;
    const int part = (PARTS == 1) ? 0 : wid;

    const Mat* mp = &mats[e];
    const int ki = mp->ki;
    const int kt0 = (ki * part) / PARTS;
    const int kt1 = (ki * (part + 1)) / PARTS;
    constexpr int nwu = WORDS >> 1;
    constexpr int nbits = WORDS << 4;
    constexpr int rate_x2 = WORDS >> 3;
    const uint32_t t0 = (uint32_t)(lane << 3);
    uint32_t p0 = (((t0 + 1u) * (uint32_t)rate_x2) >> 1) + (uint32_t)nbits - 16u;
    if (p0 >= (uint32_t)nbits) p0 -= (uint32_t)nbits;
    const int i0 = (int)(p0 >> 5);
    const int i1 = (i0 + 1 == nwu) ? 0 : i0 + 1;
    const int i2 = (i1 + 1 == nwu) ? 0 : i1 + 1;
    const int d_base = (int)(p0 & 31u);
    const int ri0 = (lane >> 4) << 3;
    const int stride_kt = nj * nwu;

    float acc = 0.0f;
    const uint32_t* tile = mp->trellis + ((size_t)kt0 * nj + nt) * nwu;
    int kt = kt0;
    for (; kt + DEPTH <= kt1; kt += DEPTH) {
        uint32_t w0[DEPTH], w1[DEPTH], w2[DEPTH];
        float4 xa[DEPTH], xb[DEPTH];
#pragma unroll
        for (int u = 0; u < DEPTH; ++u) {
            const uint32_t* tu = tile + (size_t)u * stride_kt;
            w0[u] = m5_load_nt_u32(tu + i0);
            w1[u] = m5_load_nt_u32(tu + i1);
            w2[u] = m5_load_nt_u32(tu + i2);
            const float* xp = xrot + (size_t)row * Kpad + (size_t)(kt + u) * 16 + ri0;
            xa[u] = __ldg(reinterpret_cast<const float4*>(xp));
            xb[u] = __ldg(reinterpret_cast<const float4*>(xp + 4));
        }
#pragma unroll
        for (int u = 0; u < DEPTH; ++u) {
            float qv[8];
            m5_moe_decode8<WORDS>(w0[u], w1[u], w2[u], d_base, qv);
            acc = fmaf(xa[u].x, qv[0], acc); acc = fmaf(xa[u].y, qv[1], acc);
            acc = fmaf(xa[u].z, qv[2], acc); acc = fmaf(xa[u].w, qv[3], acc);
            acc = fmaf(xb[u].x, qv[4], acc); acc = fmaf(xb[u].y, qv[5], acc);
            acc = fmaf(xb[u].z, qv[6], acc); acc = fmaf(xb[u].w, qv[7], acc);
        }
        tile += (size_t)DEPTH * stride_kt;
    }
    for (; kt < kt1; ++kt) {
        const uint32_t a = m5_load_nt_u32(tile + i0);
        const uint32_t b = m5_load_nt_u32(tile + i1);
        const uint32_t c = m5_load_nt_u32(tile + i2);
        float qv[8];
        m5_moe_decode8<WORDS>(a, b, c, d_base, qv);
        const float* xp = xrot + (size_t)row * Kpad + (size_t)kt * 16 + ri0;
        const float4 l = __ldg(reinterpret_cast<const float4*>(xp));
        const float4 h = __ldg(reinterpret_cast<const float4*>(xp + 4));
        acc = fmaf(l.x, qv[0], acc); acc = fmaf(l.y, qv[1], acc);
        acc = fmaf(l.z, qv[2], acc); acc = fmaf(l.w, qv[3], acc);
        acc = fmaf(h.x, qv[4], acc); acc = fmaf(h.y, qv[5], acc);
        acc = fmaf(h.z, qv[6], acc); acc = fmaf(h.w, qv[7], acc);
        tile += stride_kt;
    }
    acc += m5_xor_f32_16(acc);
    if constexpr (PARTS == 1) {
        if (lane < 16) partial[(size_t)row * Npad + nt * 16 + lane] = acc;
    } else {
        __shared__ float sm[PARTS][16];
        if (lane < 16) sm[part][lane] = acc;
        __syncthreads();
        if (part == 0 && lane < 16) {
            float sum = sm[0][lane];
#pragma unroll
            for (int p = 1; p < PARTS; ++p) sum += sm[p][lane];
            partial[(size_t)row * Npad + nt * 16 + lane] = sum;
        }
    }
}

template <class Mat, int WORDS, int PARTS, int TILES, int DEPTH>
__global__ __launch_bounds__(PARTS * TILES * 32) void k_m5_moe_grouped_mr4(
    const Mat* __restrict__ mats,
    const int32_t* __restrict__ sb_expert,
    const int32_t* __restrict__ sb_start,
    const int32_t* __restrict__ sb_rows,
    const int32_t* __restrict__ sb_count,
    const float* __restrict__ xrot,
    float* __restrict__ partial,
    int Kpad, int Npad, int nj) {
    static_assert((PARTS == 1 && TILES >= 1) || (TILES == 1 && PARTS > 1));
    const int g = blockIdx.y;
    if (g >= *sb_count) return;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nt = (PARTS == 1) ? (blockIdx.x * TILES + wid) : blockIdx.x;
    if (nt >= nj) return;
    const int part = (PARTS == 1) ? 0 : wid;

    const Mat* mp = &mats[sb_expert[g]];
    const int start_row = sb_start[g];
    const int nrows = sb_rows[g];
    const int ki = mp->ki;
    const int kt0 = (ki * part) / PARTS;
    const int kt1 = (ki * (part + 1)) / PARTS;

    constexpr int nwu = WORDS >> 1;
    constexpr int nbits = WORDS << 4;
    constexpr int rate_x2 = WORDS >> 3;
    const uint32_t t0 = (uint32_t)(lane << 3);
    uint32_t p0 = (((t0 + 1u) * (uint32_t)rate_x2) >> 1) + (uint32_t)nbits - 16u;
    if (p0 >= (uint32_t)nbits) p0 -= (uint32_t)nbits;
    const int i0 = (int)(p0 >> 5);
    const int i1 = (i0 + 1 == nwu) ? 0 : i0 + 1;
    const int i2 = (i1 + 1 == nwu) ? 0 : i1 + 1;
    const int d_base = (int)(p0 & 31u);
    const int ri0 = (lane >> 4) << 3;
    const int stride_kt = nj * nwu;

    auto run_m = [&]<int M>(int row0, int valid_m) {
        float acc[M];
#pragma unroll
        for (int r = 0; r < M; ++r) acc[r] = 0.0f;
        const uint32_t* tile = mp->trellis + ((size_t)kt0 * nj + nt) * nwu;
        int kt = kt0;
        for (; kt + DEPTH <= kt1; kt += DEPTH) {
            uint32_t w0[DEPTH], w1[DEPTH], w2[DEPTH];
            float4 xa[DEPTH][M], xb[DEPTH][M];
#pragma unroll
            for (int u = 0; u < DEPTH; ++u) {
                const uint32_t* tu = tile + (size_t)u * stride_kt;
                w0[u] = m5_load_nt_u32(tu + i0);
                w1[u] = m5_load_nt_u32(tu + i1);
                w2[u] = m5_load_nt_u32(tu + i2);
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    const int rr = (r < valid_m) ? (row0 + r) : row0;
                    const float* xp = xrot + (size_t)rr * Kpad + (size_t)(kt + u) * 16 + ri0;
                    xa[u][r] = __ldg(reinterpret_cast<const float4*>(xp));
                    xb[u][r] = __ldg(reinterpret_cast<const float4*>(xp + 4));
                }
            }
#pragma unroll
            for (int u = 0; u < DEPTH; ++u) {
                float qv[8];
                m5_moe_decode8<WORDS>(w0[u], w1[u], w2[u], d_base, qv);
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    acc[r] = fmaf(xa[u][r].x, qv[0], acc[r]);
                    acc[r] = fmaf(xa[u][r].y, qv[1], acc[r]);
                    acc[r] = fmaf(xa[u][r].z, qv[2], acc[r]);
                    acc[r] = fmaf(xa[u][r].w, qv[3], acc[r]);
                    acc[r] = fmaf(xb[u][r].x, qv[4], acc[r]);
                    acc[r] = fmaf(xb[u][r].y, qv[5], acc[r]);
                    acc[r] = fmaf(xb[u][r].z, qv[6], acc[r]);
                    acc[r] = fmaf(xb[u][r].w, qv[7], acc[r]);
                }
            }
            tile += (size_t)DEPTH * stride_kt;
        }
        for (; kt < kt1; ++kt) {
            const uint32_t a = m5_load_nt_u32(tile + i0);
            const uint32_t b = m5_load_nt_u32(tile + i1);
            const uint32_t c = m5_load_nt_u32(tile + i2);
            float qv[8];
            m5_moe_decode8<WORDS>(a, b, c, d_base, qv);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const int rr = (r < valid_m) ? (row0 + r) : row0;
                const float* xp = xrot + (size_t)rr * Kpad + (size_t)kt * 16 + ri0;
                const float4 l = __ldg(reinterpret_cast<const float4*>(xp));
                const float4 h = __ldg(reinterpret_cast<const float4*>(xp + 4));
                acc[r] = fmaf(l.x, qv[0], acc[r]); acc[r] = fmaf(l.y, qv[1], acc[r]);
                acc[r] = fmaf(l.z, qv[2], acc[r]); acc[r] = fmaf(l.w, qv[3], acc[r]);
                acc[r] = fmaf(h.x, qv[4], acc[r]); acc[r] = fmaf(h.y, qv[5], acc[r]);
                acc[r] = fmaf(h.z, qv[6], acc[r]); acc[r] = fmaf(h.w, qv[7], acc[r]);
            }
            tile += stride_kt;
        }
#pragma unroll
        for (int r = 0; r < M; ++r) acc[r] += m5_xor_f32_16(acc[r]);
        if constexpr (PARTS == 1) {
            if (lane < 16) {
#pragma unroll
                for (int r = 0; r < M; ++r)
                    if (r < valid_m) partial[(size_t)(row0 + r) * Npad + nt * 16 + lane] = acc[r];
            }
        } else {
            __shared__ float sm[4][PARTS][16];
            if (lane < 16) {
#pragma unroll
                for (int r = 0; r < M; ++r) sm[r][part][lane] = acc[r];
            }
            __syncthreads();
            if ((int)threadIdx.x < valid_m * 16) {
                const int r = threadIdx.x >> 4, col = threadIdx.x & 15;
                float sum = sm[r][0][col];
#pragma unroll
                for (int p = 1; p < PARTS; ++p) sum += sm[r][p][col];
                partial[(size_t)(row0 + r) * Npad + nt * 16 + col] = sum;
            }
            __syncthreads();
        }
    };

    if (nrows == 1) {
        run_m.template operator()<1>(start_row, 1);
    } else if (nrows == 2) {
        run_m.template operator()<2>(start_row, 2);
    } else if (nrows <= 4) {
        run_m.template operator()<4>(start_row, nrows);
    } else {
        for (int off = 0; off < nrows; off += 4)
            run_m.template operator()<4>(start_row + off, min(4, nrows - off));
    }
}
