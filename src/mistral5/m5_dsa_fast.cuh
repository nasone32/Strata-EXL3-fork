#pragma once

constexpr int kM5HotRows = 2048;
struct M5HotPage {
    int tag;
    M5Q8Group k[4], v[4];
};
struct M5BatchDsaPtrs {
    M5Q8Group *q8_k, *q8_v, *q8_idx, *gtt_k, *gtt_v;
    float *kcache, *vcache, *idx_kcache;
    M5HotPage* hot = nullptr;
};

#if defined(STRATA_WMMA_GFX11)

__global__ void __launch_bounds__(256) k_m5_hot_fill(
        const int* ids, const int* counts, const M5BatchDsaPtrs* table,
        const M5BatchMeta* meta, int window, int layer, int layers, int ring,
        M5HotPage* hot, const M5Q8Group* gk, const M5Q8Group* gv, int pos, const int* live) {
    const int a = blockIdx.y, row = a * window;
    if (table) {
        pos = meta->pos[a];
        const auto& d = table[meta->slot_ids[a] * layers + layer];
        hot = d.hot; gk = d.gtt_k; gv = d.gtt_v;
    } else if (live) pos = *live;
    const int lo = pos + 8 - ring;
    if (lo <= 0 || !hot) return;
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= counts[row]) return;
    const int j = ids[row * 2048 + i];
    if (j >= lo) return;
    auto& p = hot[j & (kM5HotRows - 1)];
    int own = 0;
    if (lane == 0) {
        int old = atomicAdd(&p.tag, 0);
        if (old != j && old != -2) own = atomicCAS(&p.tag, old, -2) == old;
    }
    if (!__shfl_sync(0xffffffffu, own, 0)) return;

    for (int x = lane; x < 66; x += 32) {
        reinterpret_cast<uint32_t*>(p.k)[x] = reinterpret_cast<const uint32_t*>(gk + 4*j)[x];
        reinterpret_cast<uint32_t*>(p.v)[x] = reinterpret_cast<const uint32_t*>(gv + 4*j)[x];
    }
    __threadfence();
    __syncwarp();
    if (!lane) atomicExch(&p.tag, j);
}
#endif

__device__ __forceinline__ void m5_index_wave(const float* dq, const float* dw,
        const M5Q8Group* cache, float* scores, int row, int valid, int stride) {
    const int lane = threadIdx.x & 31;
    float q[4][4], weight[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        weight[h] = dw[row * 4 + h] * rsqrtf(512.f);
#pragma unroll
        for (int i = 0; i < 4; ++i) q[h][i] = dq[(row * 4 + h) * 128 + i * 32 + lane];
    }
    for (int j = blockIdx.x * 8 + (threadIdx.x >> 5); j < valid; j += gridDim.x * 8) {
        float k[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) k[i] = m5_cache_get(cache, (size_t)j * 128 + i * 32 + lane);
        float result = 0;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(q[h][i], k[i], dot);
#pragma unroll
            for (int s = 16; s; s >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, s);
            result = fmaf(weight[h], dot > 0 ? dot : 0.f, result);
        }
        if (!lane) scores[(size_t)row * stride + j] = result;
    }
}

__device__ __forceinline__ uint64_t dsa_key64(float score, int j) {
    const uint32_t u = __float_as_uint(score);
    const uint32_t ordered = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return ((uint64_t)ordered << 32) | (uint64_t)(uint32_t)(~j);
}

__device__ __forceinline__ void m5_select_keys(const float* scores, int* topk_idx, int* topk_cnt,
        int row, int valid_len, int topk, int stride, bool fast) {
    const int tid = threadIdx.x;
    if (valid_len <= topk) {
        for (int m = tid; m < valid_len; m += 256) topk_idx[(size_t)row * topk + m] = m;
        if (tid == 0) topk_cnt[row] = valid_len;
        return;
    }
    __shared__ int hist[256];
    __shared__ uint64_t s_prefix;
    __shared__ int s_rem;
    __shared__ int s_count;
    __shared__ int scan_offsets[8];
    __shared__ int scan_tile_base;
    if (tid == 0) { s_prefix = 0; s_rem = topk; s_count = 0; }
    __syncthreads();
    for (int shift = 56; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint64_t prefix = s_prefix;
        for (int j = tid; j < valid_len; j += 256) {
            const uint64_t key = dsa_key64(scores[(size_t)row * stride + j], j);
            if (shift == 56 || (key >> (shift + 8)) == (prefix >> (shift + 8))) {
                const int b = (int)((key >> shift) & 0xffu);
                atomicAdd(&hist[b], 1);
            }
        }
        __syncthreads();
        if (fast) {

            if (tid < 32) {
                const int first = 255 - tid * 8;
                int bins[8], count = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) { bins[i] = hist[first - i]; count += bins[i]; }
                int end = count;
#pragma unroll
                for (int s = 1; s < 32; s *= 2) {
                    const int prev = __shfl_up_sync(0xffffffffu, end, s);
                    if (tid >= s) end += prev;
                }
                const int need = s_rem;
                if (end - count < need && end >= need) {
                    int rem = need - (end - count);
                    for (int i = 0; i < 8; ++i) {
                        if (rem <= bins[i]) {
                            s_prefix = prefix | ((uint64_t)(first - i) << shift);

                            s_rem = rem == bins[i] ? 0 : rem;
                            break;
                        }
                        rem -= bins[i];
                    }
                }
            }
        } else if (tid == 0) {
            int rem = s_rem;
            int chosen = 0;
            int cum = 0;
            for (int b = 255; b >= 0; --b) {
                if (cum + hist[b] >= rem) { chosen = b; rem -= cum; break; }
                cum += hist[b];
            }
            s_prefix = prefix | ((uint64_t)(uint32_t)chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
        if (fast && !s_rem) break;
    }
    const uint64_t threshold = s_prefix;

    for (int base = 0; base < valid_len; base += 256) {
        const int j = base + tid;
        const bool selected = j < valid_len &&
            dsa_key64(scores[(size_t)row * stride + j], j) >= threshold;
        const unsigned mask = __ballot_sync(0xffffffffu, selected);
        const int lane = tid & 31, wid = tid >> 5;
        const unsigned long long lower = (1ULL << lane) - 1ULL;
        const int prefix = __popc((unsigned)(mask & (unsigned)lower));
        if (lane == 31) scan_offsets[wid] = __popc(mask);
        __syncthreads();
        if (tid == 0) {
            int sum = 0;
            for (int w = 0; w < 8; ++w) {
                const int n = scan_offsets[w];
                scan_offsets[w] = sum;
                sum += n;
            }
            scan_tile_base = s_count;
            s_count += sum;
        }
        __syncthreads();
        if (selected) {
            const int pos = scan_tile_base + scan_offsets[wid] + prefix;
            if (pos < topk) topk_idx[(size_t)row * topk + pos] = j;
        }
        __syncthreads();
    }
    if (tid == 0) topk_cnt[row] = s_count < topk ? s_count : topk;
}

#if defined(STRATA_WMMA_GFX11)
__device__ __forceinline__ strata::m5_pf::m5_h16 m5_q8_frag(const M5Q8Group& g, int offset) {
    using Bytes = signed char __attribute__((ext_vector_type(16)));
    Bytes x;

    __builtin_memcpy(&x, g.code + offset, sizeof(x));
    return __builtin_convertvector(x, strata::m5_pf::m5_h16) * (_Float16)f16_to_f32_d(g.scale);
}

__global__ void __launch_bounds__(128) k_m5_index_tile(
    const float* dq, const float* dw, const M5Q8Group* cache, float* scores,
    int rows, int pos, int stride) {
    using namespace strata::m5_pf;
    const int lane = threadIdx.x & 15, hi = (threadIdx.x >> 4) & 1;
    const int base = blockIdx.y * 16, row = min(base + lane, rows - 1);
    const int j = blockIdx.x * 64 + (threadIdx.x >> 5) * 16 + lane;
    const int limit = pos + min(base + 16, rows);
    if (j - lane >= limit) return;
    const M5Q8Group* key = cache + 2 * min(j, limit - 1);
    m5_f8 total = {};
    for (int h = 0; h < 4; ++h) {
        m5_f8 dot = {};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            m5_h16 q;
#pragma unroll
            for (int d = 0; d < 16; ++d) q[d] = (_Float16)dq[(row * 4 + h) * 128 + t * 16 + d];
            dot = m5_wmma_f16(q, m5_q8_frag(key[t / 4], (t & 3) * 16), dot);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = min(base + strata::kernels::rdna_wmma_row(e, hi), rows - 1);
            total[e] = fmaf(dw[r * 4 + h] * rsqrtf(512.f), fmaxf(0.f, dot[e]), total[e]);
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = base + strata::kernels::rdna_wmma_row(e, hi);
        if (r < rows && j <= pos + r) scores[(size_t)r * stride + j] = total[e];
    }
}

struct M5AttnTile { float v[256], peak, sum; };
constexpr int kM5AttnRows = 16;
constexpr size_t kM5AttnTileBytes = kM5AttnRows * 16 * 32 * sizeof(M5AttnTile);
template<bool Compact = true, bool Hot = false>
__global__ void __launch_bounds__(256) k_m5_attn_tile(
    const float* q, const M5Q8Group* k, const M5Q8Group* v,
    const int* ids, const int* counts, M5AttnTile* partial, int row0,
    const M5Q8Group* gk, const M5Q8Group* gv, int ring, int pos, const int* live,
    int window, const M5BatchDsaPtrs* table, const M5BatchMeta* meta, int layer, int layers,
    const M5HotPage* hot = nullptr) {
    using namespace strata::m5_pf;
    const int local = Compact && !table ? gridDim.y - 1 - blockIdx.y : blockIdx.y;
    const int row = row0 + local, start = blockIdx.x * 64;
    const int n = min(64, counts[row] - start);
    if (n <= 0) return;
    if (table) {
        const int a = row / window;
        const auto& d = table[meta->slot_ids[a] * layers + layer];
        k = d.q8_k; v = d.q8_v; gk = d.gtt_k; gv = d.gtt_v; pos = meta->pos[a];
        if constexpr (Hot) hot = d.hot;
    }
    const int lo = ring ? (live ? *live : pos) + max(window, 8) - ring : 0;
    const int t = threadIdx.x, lane = t & 15, hi = (t >> 4) & 1;

    struct SmemW {
        float weight[16][65];
        int offsets[64];
    };
    __shared__ SmemW sm;
    __shared__ const M5Q8Group* values[Compact ? 1 : 64];
    __shared__ float peaks[Compact ? 1 : 16], sums[Compact ? 1 : 16];
    auto& weight = sm.weight;
    if (t < 128) {
        const int col = (t >> 5) * 16 + lane;
        const int j = ids[row * 2048 + start + min(col, n - 1)];
        const bool cold = j < lo;
        const int ix = 4 * (ring && !cold ? j % ring : j);
        const auto* key = (cold ? gk : k) + ix;
        int offset = cold ? ~ix : ix;
        if constexpr (Hot) {
            const int page = j & (kM5HotRows - 1);
            if (cold && hot && hot[page].tag == j) {
                key = hot[page].k;
                offset = 0x40000000 + page;
            }
        }
        if (!hi) {
            if constexpr (Compact) sm.offsets[col] = offset;
            else values[col] = (cold ? gv : v) + ix;
        }
        m5_f8 dot = {};
#pragma unroll 4
        for (int b = 0; b < 16; ++b) {
            m5_h16 query;
#pragma unroll
            for (int i = 0; i < 16; ++i) query[i] = (_Float16)q[(row * 16 + lane) * 256 + b * 16 + i];
            dot = m5_wmma_f16(query, m5_q8_frag(key[b / 4], (b & 3) * 16), dot);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e)
            weight[strata::kernels::rdna_wmma_row(e, hi)][col] = col < n ? dot[e] * 0.0625f : -INFINITY;
    }
    __syncthreads();
    const int h = t / 16;
    float a[4], peak = -INFINITY, sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { a[i] = weight[h][lane + 16*i]; peak = fmaxf(peak, a[i]); }
#pragma unroll
    for (int s = 8; s; s >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, s));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float p = __expf(a[i] - peak);
        weight[h][lane + 16*i] = p;
        sum += p;
    }
#pragma unroll
    for (int s = 8; s; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
    if (!lane) {
        if constexpr (Compact) {
            auto& dst = partial[(local * 16 + h) * 32 + blockIdx.x];
            dst.peak = peak; dst.sum = sum;
        } else { peaks[h] = peak; sums[h] = sum; }
    }
    __syncthreads();
    float acc[16] = {};
#pragma unroll 4
    for (int i = 0; i < 64; ++i) {
        const M5Q8Group* ptr;
        if constexpr (Compact) {
            const int ix = sm.offsets[i];
            if constexpr (Hot) {
                ptr = ix >= 0x40000000 ? hot[ix - 0x40000000].v : (ix < 0 ? gv + (~ix) : v + ix);
            } else ptr = ix < 0 ? gv + (~ix) : v + ix;
        } else ptr = values[i];
        const auto& g = ptr[t >> 6];
        const float val = float(g.code[t & 63]) * f16_to_f32_d(g.scale);
#pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = fmaf(weight[j][i], val, acc[j]);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        auto& dst = partial[(local * 16 + j) * 32 + blockIdx.x];
        dst.v[t] = acc[j];
        if constexpr (!Compact) if (!t) { dst.peak = peaks[j]; dst.sum = sums[j]; }
    }
}

__global__ void __launch_bounds__(256) k_m5_attn_merge(
    const M5AttnTile* partial, const int* counts, float* out) {
    const int t = threadIdx.x, n = (counts[blockIdx.x / 16] + 63) / 64;
    const auto* src = partial + blockIdx.x * 32;
    __shared__ float coeff[32];
    if (t < 32) {
        const float p = t < n ? src[t].peak : -INFINITY;
        float m = p;
#pragma unroll
        for (int s = 16; s; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
        const float w = __expf(p - m);
        float l = t < n ? w * src[t].sum : 0.f;
#pragma unroll
        for (int s = 16; s; s >>= 1) l += __shfl_xor_sync(0xffffffffu, l, s);
        coeff[t] = w / l;
    }
    __syncthreads();
    float acc = 0;
#pragma unroll 4
    for (int i = 0; i < n; ++i) acc = fmaf(coeff[i], src[i].v[t], acc);
    out[blockIdx.x * 256 + t] = acc;
}
#endif
