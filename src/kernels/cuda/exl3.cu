// src/kernels/cuda/exl3.cu - EXL3 GPU reconstruct (docs/EXL3.md).
//
// Mirrors ExLlamaV3's reconstruct_had: decode the trellis tiles, apply the 128-point Hadamard on both
// dimensions, and fold in the suh/svh factors.  The codebook is procedural (decode_3inst), computed
// per window with no lookup table, exactly like the reference kernels.  This first version materializes
// W to fp16; the fused decode-GEMV is the follow-up (see docs/EXL3.md, "Decode optimizations").
#include "strata/kernels/exl3.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <atomic>
#include <mutex>
#if defined(STRATA_WMMA_GFX11)
#include "strata/kernels/gfx_arch.hpp"
#include <unordered_map>
#endif

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <cublas_v2.h>
#include <stdexcept>
#include <type_traits>

namespace strata::kernels {
namespace {
__global__ void peer_output_signal_kernel(uint32_t* ready,uint32_t sequence) {
    __threadfence_system();
    *(volatile uint32_t*)ready=sequence;
}
__global__ void peer_output_wait_kernel(const Exl3PeerOutputRecord* frame,const uint32_t* skip,uint32_t ring) {
    if(skip && *(const volatile uint32_t*)skip==ring) return;
    const auto* f=(const volatile Exl3PeerOutputRecord*)frame;
    while(f->ready<f->expected && !f->aborted) {}
    __threadfence_system();
}
__global__ void peer_output_copy_kernel(const Exl3PeerOutputRecord* frame,const uint16_t* rows,
                                       float* parts,int routes,int embd,const uint32_t* skip,uint32_t ring) {
    if(skip && *(const volatile uint32_t*)skip==ring) return;
    if(((const volatile Exl3PeerOutputRecord*)frame)->aborted) return;
    const long i=(long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=(long)routes*embd) return;
    const int source=frame->rank[i/embd];
    if(source>=0) parts[i]=__half2float(__ushort_as_half(rows[(long)source*embd+i%embd]));
}
// The upstream host doorbell already published the per-route index. Only
// blocks that actually read the peer payload need the second doorbell.
__global__ void peer_output_wait_scatter_kernel(const Exl3PeerOutputRecord* frame, const uint16_t* rows,
                                              float* parts, int embd, const uint32_t* skip, uint32_t ring) {
    if (skip && *(const volatile uint32_t*)skip == ring) return;
    const int route = blockIdx.x;
    const auto* f = (const volatile Exl3PeerOutputRecord*)frame;
    __shared__ int src;
    if (threadIdx.x == 0) {
        const int rank = f->rank[route];
        if (rank >= 0) {
            const uint32_t expected = f->expected;
            while (f->ready < expected && !f->aborted) {
#if defined(__HIP_PLATFORM_AMD__)
                __builtin_amdgcn_s_sleep(1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(64);
#endif
            }
            __threadfence_system();
        }
        src = f->aborted ? -1 : rank;
    }
    __syncthreads();
    if (src < 0) return;
    const uint16_t* in = rows + (size_t)src * embd;
    float* out = parts + (size_t)route * embd;
    for (int i = threadIdx.x; i < embd; i += blockDim.x)
        out[i] = __half2float(__ushort_as_half(in[i]));
}
__global__ void peer_output_transfer_kernel(const uint4* source,uint4* target,long vectors,
                                           uint32_t* ready,uint32_t sequence,int* arrivals) {
    const long i=(long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<vectors) target[i]=source[i];
    __threadfence_system();
    __syncthreads();
    if(threadIdx.x==0 && atomicAdd(arrivals,1)==(int)gridDim.x-1) {
        *arrivals=0;
        __threadfence_system();
        *(volatile uint32_t*)ready=sequence;
    }
}
}
void exl3_peer_output_signal(uint32_t* ready,uint32_t sequence,void* stream) {
    peer_output_signal_kernel<<<1,1,0,(cudaStream_t)stream>>>(ready,sequence);
}
void exl3_peer_output_transfer(const uint16_t* source,uint16_t* target,int64_t elements,
                               uint32_t* ready,uint32_t sequence,int* arrivals,void* stream) {
    const long vectors=(long)elements/8;
    peer_output_transfer_kernel<<<(unsigned)((vectors+255)/256),256,0,(cudaStream_t)stream>>>(
        (const uint4*)source,(uint4*)target,vectors,ready,sequence,arrivals);
}
void exl3_peer_output_copy(const Exl3PeerOutputRecord* frame,const uint16_t* rows,float* parts,
                          int routes,int embd,const uint32_t* skip,uint32_t ring,void* stream,bool fused) {
    if (fused) {
        peer_output_wait_scatter_kernel<<<routes, 256, 0, (cudaStream_t)stream>>>(frame,rows,parts,embd,skip,ring);
        return;
    }
    peer_output_wait_kernel<<<1,1,0,(cudaStream_t)stream>>>(frame,skip,ring);
    peer_output_copy_kernel<<<(unsigned)(((long)routes*embd+255)/256),256,0,(cudaStream_t)stream>>>(
        frame,rows,parts,routes,embd,skip,ring);
}

namespace {
__device__ __forceinline__ void p2p_sleep(uint32_t iter = 0, bool adaptive = false) {
#if defined(__HIP_PLATFORM_AMD__)
    if (adaptive) {
        if (iter < 256u) __builtin_amdgcn_s_sleep(1);
        else __builtin_amdgcn_s_sleep(4);
    } else {
        __builtin_amdgcn_s_sleep(2);
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep((adaptive && iter >= 256u) ? 256 : 128);
#else
    (void) iter; (void) adaptive;
#endif
}
static bool p2p_spin_backoff_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_P2P_SPIN_BACKOFF");
        return !e || !*e || std::atoi(e) != 0;
    }();
    return on;
}
__device__ __forceinline__ uint32_t p2p_load32_acq(const uint32_t* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    const uint32_t v = *(const volatile uint32_t*)p;
    __threadfence_system();
    return v;
#endif
}
// A word the other GPU writes while this kernel runs. A plain load from a `const __restrict__` pointer at a
// wave-uniform address may be emitted as a scalar load (s_load), which reads through the scalar cache; the
// acquire above invalidates only the vector caches on gfx11, so the scalar cache can still hold the last round's
// value. A relaxed system-scope atomic is always a vector load.
__device__ __forceinline__ uint32_t p2p_load32_rlx(const uint32_t* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *(const volatile uint32_t*)p;
#endif
}
__device__ __forceinline__ void p2p_store32_rel(uint32_t* p, uint32_t v) {
#if defined(__HIP_PLATFORM_AMD__)
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    __threadfence_system();
    *(volatile uint32_t*)p = v;
#endif
}

__global__ void p2p_latch_window_gen_kernel(const uint32_t* mapped_gen, uint32_t* dev_gen) {
    if (threadIdx.x == 0) *dev_gen = *(const volatile uint32_t*)mapped_gen;
}

__global__ __launch_bounds__(1024) void p2p_publish_x16_kernel(
        const float* __restrict__ xm, const int32_t* __restrict__ ids, int n_elems, int n_routes,
        uint16_t* __restrict__ prim_x16_uncached, uint16_t* __restrict__ peer_x16_uncached,
        uint32_t* __restrict__ peer_x_seq_uncached, const uint32_t* __restrict__ dev_gen,
        int32_t* __restrict__ mapped_ids, uint32_t* __restrict__ mapped_seq, uint32_t ring) {
    const int tid = (int)threadIdx.x;
    const int n_vec8 = n_elems >> 3;
    const auto* xm4 = reinterpret_cast<const float4*>(xm);
    auto* prim4 = reinterpret_cast<uint4*>(prim_x16_uncached);
    auto* peer4 = reinterpret_cast<uint4*>(peer_x16_uncached);
    for (int i = tid; i < n_vec8; i += 1024) {
        const float4 a = xm4[2 * i + 0];
        const float4 b = xm4[2 * i + 1];
        alignas(16) uint16_t h[8];
        h[0] = __half_as_ushort(__float2half_rn(a.x));
        h[1] = __half_as_ushort(__float2half_rn(a.y));
        h[2] = __half_as_ushort(__float2half_rn(a.z));
        h[3] = __half_as_ushort(__float2half_rn(a.w));
        h[4] = __half_as_ushort(__float2half_rn(b.x));
        h[5] = __half_as_ushort(__float2half_rn(b.y));
        h[6] = __half_as_ushort(__float2half_rn(b.z));
        h[7] = __half_as_ushort(__float2half_rn(b.w));
        const uint4 packed = *reinterpret_cast<const uint4*>(h);
        prim4[i] = packed;
        peer4[i] = packed;
    }
    if (tid < n_routes) mapped_ids[tid] = ids[tid];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const uint32_t g = *dev_gen;
        __threadfence_system();
        p2p_store32_rel(peer_x_seq_uncached, g);
        *(volatile uint32_t*)mapped_seq = ring;
        __threadfence_system();
    }
}

__global__ __launch_bounds__(1024) void p2p_wait_stage_x16_kernel(
        const uint16_t* __restrict__ peer_x16_uncached, uint16_t* __restrict__ peer_x16_cached,
        int n_elems, const uint32_t* __restrict__ peer_x_seq_uncached, uint32_t win_gen,
        const uint32_t* __restrict__ mapped_abort, bool adaptive_backoff = false) {
    __shared__ int aborted;
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        int ab = 0;
        uint32_t iter = 0;
        while (p2p_load32_acq(peer_x_seq_uncached) != win_gen) {
            if (((++iter) & 4095u) == 0u && mapped_abort &&
                *(const volatile uint32_t*)mapped_abort == UINT32_MAX) {
                ab = 1;
                break;
            }
            p2p_sleep(iter, adaptive_backoff);
        }
        __threadfence_system();
        aborted = ab;
    }
    __syncthreads();
    if (aborted) return;
    const int n_vec8 = n_elems >> 3;
    const auto* src4 = reinterpret_cast<const uint4*>(peer_x16_uncached);
    auto* dst4 = reinterpret_cast<uint4*>(peer_x16_cached);
    for (int i = tid; i < n_vec8; i += 1024) dst4[i] = src4[i];
}

__global__ __launch_bounds__(256) void p2p_push_f16_signal_kernel(
        const uint16_t* __restrict__ src_rows16, const int32_t* __restrict__ d_row_of,
        int embd, uint16_t* __restrict__ prim_parts16_uncached, uint32_t* __restrict__ peer_blk_cnt,
        uint32_t* __restrict__ primary_peer_done_uncached, uint32_t win_gen) {
    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int dst_slot = d_row_of[r];
    const int n_vec8 = embd >> 3;
    const auto* src4 = reinterpret_cast<const uint4*>(src_rows16 + (size_t)r * embd);
    auto* dst4 = reinterpret_cast<uint4*>(prim_parts16_uncached + (size_t)dst_slot * embd);
    for (int i = tid; i < n_vec8; i += 256) dst4[i] = src4[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        bool last = true;
        if (gridDim.x > 1) {
            const uint32_t prev = atomicAdd(peer_blk_cnt, 1u);
            if (prev + 1u == gridDim.x) *peer_blk_cnt = 0u;
            else last = false;
        }
        if (last) {
            __threadfence_system();
            p2p_store32_rel(primary_peer_done_uncached, win_gen);
        }
    }
}

// Single-wave doorbell wait on the verifier graph stream: zero CU contention while GPU 0's
// external compute stream executes primary expert GEMVs, and zero PCIe polling in normal runs.
__global__ __launch_bounds__(32) void p2p_verify_wait_kernel(
        const uint32_t* __restrict__ prim_done_uncached,
        const uint32_t* __restrict__ peer_done_uncached,
        const uint32_t* __restrict__ dev_gen,
        const uint32_t* __restrict__ mapped_flag) {
    if (threadIdx.x != 0) return;
    const uint32_t g = *dev_gen;
    uint32_t iter = 0;
    for (;;) {
        if (p2p_load32_acq(prim_done_uncached) == g &&
            p2p_load32_acq(peer_done_uncached) == g) {
            break;
        }
        if (((++iter) & 4095u) == 0u && mapped_flag &&
            *(const volatile uint32_t*)mapped_flag == UINT32_MAX) {
            break;
        }
        p2p_sleep();
    }
    __threadfence_system();
}

// Runs on the verifier graph stream immediately AFTER p2p_verify_wait_kernel completes:
// reads coherent uncached FP16 rows (both primary and peer routes) and writes all `routes_cap`
// FP32 rows of `parts_out` on `cs_` itself, preserving full GL0/GL1/GL2 coherence for combine.
__global__ __launch_bounds__(256) void p2p_widen_parts_kernel(
        const uint16_t* __restrict__ prim_parts16_uncached, int embd, float* __restrict__ parts_out) {
    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int n_vec8 = embd >> 3;
    const auto* src4 = reinterpret_cast<const uint4*>(prim_parts16_uncached + (size_t)r * embd);
    auto* dst4 = reinterpret_cast<float4*>(parts_out + (size_t)r * embd);
    for (int i = tid; i < n_vec8; i += 256) {
        const uint4 u = src4[i];
        const auto* h = reinterpret_cast<const uint16_t*>(&u);
        float4 a, b;
        a.x = __half2float(__ushort_as_half(h[0]));
        a.y = __half2float(__ushort_as_half(h[1]));
        a.z = __half2float(__ushort_as_half(h[2]));
        a.w = __half2float(__ushort_as_half(h[3]));
        b.x = __half2float(__ushort_as_half(h[4]));
        b.y = __half2float(__ushort_as_half(h[5]));
        b.z = __half2float(__ushort_as_half(h[6]));
        b.w = __half2float(__ushort_as_half(h[7]));
        dst4[2 * i + 0] = a;
        dst4[2 * i + 1] = b;
    }
}
}  // namespace

void exl3_p2p_latch_window_gen(const uint32_t* mapped_gen, uint32_t* dev_gen, void* stream) {
    p2p_latch_window_gen_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(mapped_gen, dev_gen);
}
void exl3_p2p_publish_x16(const float* xm, const int32_t* ids, int n_elems, int n_routes,
                          uint16_t* prim_x16_uncached, uint16_t* peer_x16_uncached,
                          uint32_t* peer_x_seq_uncached, const uint32_t* dev_gen,
                          int32_t* mapped_ids, uint32_t* mapped_seq, uint32_t ring, void* stream) {
    p2p_publish_x16_kernel<<<1, 1024, 0, (cudaStream_t)stream>>>(
        xm, ids, n_elems, n_routes, prim_x16_uncached, peer_x16_uncached,
        peer_x_seq_uncached, dev_gen, mapped_ids, mapped_seq, ring);
}
void exl3_p2p_wait_stage_x16(const uint16_t* peer_x16_uncached, uint16_t* peer_x16_cached, int n_elems,
                             const uint32_t* peer_x_seq_uncached, uint32_t win_gen,
                             const uint32_t* mapped_abort, void* stream) {
    p2p_wait_stage_x16_kernel<<<1, 1024, 0, (cudaStream_t)stream>>>(
        peer_x16_uncached, peer_x16_cached, n_elems, peer_x_seq_uncached, win_gen, mapped_abort,
        p2p_spin_backoff_enabled());
}
void exl3_p2p_push_f16_signal(const uint16_t* src_rows16, const int32_t* d_row_of, int count, int embd,
                              uint16_t* prim_parts16_uncached, uint32_t* peer_blk_cnt,
                              uint32_t* primary_peer_done_uncached, uint32_t win_gen, void* stream) {
    if (count < 1) return;
    p2p_push_f16_signal_kernel<<<(unsigned)count, 256, 0, (cudaStream_t)stream>>>(
        src_rows16, d_row_of, embd, prim_parts16_uncached, peer_blk_cnt, primary_peer_done_uncached, win_gen);
}
void exl3_p2p_verify_join_scatter(const uint16_t* prim_parts16_uncached, const uint32_t* prim_done_uncached,
                                  const uint32_t* peer_done_uncached, const uint32_t* dev_gen,
                                  const uint32_t* mapped_flag, int routes_cap, int embd,
                                  float* parts_out, void* stream) {
    if (routes_cap < 1) return;
    const auto st = (cudaStream_t)stream;
    p2p_verify_wait_kernel<<<1, 1, 0, st>>>(prim_done_uncached, peer_done_uncached, dev_gen, mapped_flag);
    p2p_widen_parts_kernel<<<(unsigned)routes_cap, 256, 0, st>>>(prim_parts16_uncached, embd, parts_out);
}

namespace {
constexpr uint32_t kP2pProbeMaxSpins = 400000u;

__global__ __launch_bounds__(256) void p2p_probe_ping_kernel(
        uint4* __restrict__ peer_buf_uncached, int act_vec4, uint32_t* __restrict__ peer_seq_uncached,
        const uint4* __restrict__ prim_ret_uncached, int ret_vec4, const uint32_t* __restrict__ prim_seq_uncached,
        uint32_t* __restrict__ prim_ok_uncached, uint32_t r_begin, uint32_t r_end) {
    __shared__ int s_abort;
    const int tid = (int)threadIdx.x;
    for (uint32_t round = r_begin; round < r_end; ++round) {
        const uint32_t seed = 0x9E3779B9u ^ (round * 0x85EBCA6Bu);
        for (int i = tid; i < act_vec4; i += 256) {
            const uint32_t v = seed ^ (uint32_t)i;
            peer_buf_uncached[i] = make_uint4(v, v ^ 1u, v ^ 2u, v ^ 3u);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            int ab = 0;
            __threadfence_system();
            p2p_store32_rel(peer_seq_uncached, round);
            uint32_t spins = 0;
            while (p2p_load32_acq(prim_seq_uncached) != round) {
                if (++spins > kP2pProbeMaxSpins) {
                    p2p_store32_rel(prim_ok_uncached, 0u);
                    ab = 1;
                    break;
                }
                p2p_sleep();
            }
            if (!ab) {
                __threadfence_system();
                const uint32_t u0 = p2p_load32_rlx(&prim_ret_uncached[0].x);
                const uint32_t u1 = p2p_load32_rlx(&prim_ret_uncached[ret_vec4 - 1].x);
                const uint32_t want0 = seed ^ 0xA5A55A5Au;
                const uint32_t want1 = (seed ^ (uint32_t)(ret_vec4 - 1)) ^ 0xA5A55A5Au;
                if (u0 != want0 || u1 != want1) {
                    p2p_store32_rel(prim_ok_uncached, 0u);
                    ab = 1;
                }
            }
            s_abort = ab;
        }
        __syncthreads();
        if (s_abort) return;
    }
}

__global__ __launch_bounds__(256) void p2p_probe_pong_kernel(
        const uint4* __restrict__ peer_buf_uncached, int act_vec4, const uint32_t* __restrict__ peer_seq_uncached,
        uint4* __restrict__ prim_ret_uncached, int ret_vec4, uint32_t* __restrict__ prim_seq_uncached,
        uint32_t r_begin, uint32_t r_end) {
    __shared__ uint32_t s_seed;
    __shared__ int s_ok;
    const int tid = (int)threadIdx.x;
    for (uint32_t round = r_begin; round < r_end; ++round) {
        if (tid == 0) {
            uint32_t spins = 0;
            int ok = 1;
            while (p2p_load32_acq(peer_seq_uncached) != round) {
                if (++spins > kP2pProbeMaxSpins) { ok = 0; break; }
                p2p_sleep();
            }
            __threadfence_system();
            if (ok) {
                const uint32_t b0 = p2p_load32_rlx(&peer_buf_uncached[0].x);
                const uint32_t b1 = p2p_load32_rlx(&peer_buf_uncached[act_vec4 - 1].x);
                s_seed = (b1 == (b0 ^ (uint32_t)(act_vec4 - 1))) ? b0 : 0u;
            }
            s_ok = ok;
        }
        __syncthreads();
        if (!s_ok) return;
        const uint32_t base = s_seed;
        for (int i = tid; i < ret_vec4; i += 256) {
            const uint32_t v = (base ^ (uint32_t)i) ^ 0xA5A55A5Au;
            prim_ret_uncached[i] = make_uint4(v, v ^ 1u, v ^ 2u, v ^ 3u);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            p2p_store32_rel(prim_seq_uncached, round);
        }
        __syncthreads();
    }
}
}  // namespace

void exl3_p2p_probe_ping(uint16_t* peer_buf_uncached, int act_vec4, uint32_t* peer_seq_uncached,
                         const uint16_t* prim_ret_uncached, int ret_vec4, const uint32_t* prim_seq_uncached,
                         uint32_t* prim_ok_uncached, uint32_t r_begin, uint32_t r_end, void* stream) {
    p2p_probe_ping_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<uint4*>(peer_buf_uncached), act_vec4, peer_seq_uncached,
        reinterpret_cast<const uint4*>(prim_ret_uncached), ret_vec4, prim_seq_uncached,
        prim_ok_uncached, r_begin, r_end);
}

void exl3_p2p_probe_pong(const uint16_t* peer_buf_uncached, int act_vec4, const uint32_t* peer_seq_uncached,
                         uint16_t* prim_ret_uncached, int ret_vec4, uint32_t* prim_seq_uncached,
                         uint32_t r_begin, uint32_t r_end, void* stream) {
    p2p_probe_pong_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const uint4*>(peer_buf_uncached), act_vec4, peer_seq_uncached,
        reinterpret_cast<uint4*>(prim_ret_uncached), ret_vec4, prim_seq_uncached, r_begin, r_end);
}
namespace {

constexpr int HAD = 128;

__device__ __forceinline__ float dh2f(uint16_t h) {
    unsigned sign = (unsigned)(h >> 15) << 31, exp = (h >> 10) & 0x1F, man = h & 0x3FF, f;
    if (exp == 0) {
        if (!man) f = sign;
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; --exp; } man &= 0x3FF; f = sign | (exp << 23) | (man << 13); }
    } else if (exp == 0x1F) {
        f = sign | 0x7F800000u | (man << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float o; __builtin_memcpy(&o, &f, 4); return o;
}

__device__ __forceinline__ uint32_t lop3(uint32_t a, uint32_t b, uint32_t c, uint32_t imm) {
    uint32_t r = 0;
    for (int i = 0; i < 8; ++i) {
        uint32_t t = ((imm >> i) & 1) ? 0xFFFFFFFFu : 0u;
        uint32_t ta = (i & 4) ? a : ~a, tb = (i & 2) ? b : ~b, tc = (i & 1) ? c : ~c;
        r |= t & ta & tb & tc;
    }
    return r;
}

// The bit the window of stored position `pos` ENDS at inside the tile ring: uniform (pos+1)*K for an
// integer bitrate; for the half-integer K = KA + 0.5 (exllamav3 frac.cuh) the steps alternate
// KA / KA+1 bits per position within each group of 16 (MASK 0xAAAA, odd positions wider), so a group
// spans 16*KA+8 bits and pos, m = pos%16 into its group, ends at (pos/16)*(16*KA+8)+KA*(m+1)+(m+1)/2.
__device__ __forceinline__ int window_end(int pos, int bits, int frac) {
    if (frac == 0) return (pos + 1) * bits;
    const int m = pos & 15;
    return (pos >> 4) * (16 * bits + 8) + bits * (m + 1) + ((m + 1) >> 1);
}

// The window for stored position `pos`: the 16 bits ending at window_end(pos), read with ExLlamaV3's
// funnel shift over the packed uint32 words (unpack_trellis / unpack_trellis_frac / dq).  NOT a linear
// LSB read - the encoder packs per 16-value span, MSB-first, then byte-swaps.
__device__ __forceinline__ uint16_t read_window(const uint16_t* __restrict__ tw, int pos, int bits,
                                                int frac) {
    const uint32_t* p32 = (const uint32_t*) tw;
    const int nw = (16 * bits + 8 * frac) / 2;          // ring bits / 32
    const int b0 = window_end(pos, bits, frac) - 16 + nw * 32;   // + ring keeps b0 positive
    const int b2 = b0 + 16;
    const int i0r = b0 >> 5, i1r = (b2 - 1) >> 5;
    const int s1 = (i1r + 1) * 32 - b2;
    const uint32_t a = p32[i0r % nw], b = p32[i1r % nw];
    const unsigned long long m = ((unsigned long long) a << 32) | (unsigned long long) b;
    return (uint16_t)((m >> s1) & 0xFFFF);
}

// mul1 codebook, folded to pure ALU.  decode_window computes h2f(bytesum(w*C)+0x6400) with the software
// fp16->fp32 helper, but that intermediate always has exponent 25 (s in [0x6400,0x67FC]) so it is exactly
// the integer 1024+(s&0x3FF); the two h2f constants fold to plain floats.  This removes the fp16 helper
// and its denormal loop from the GEMV's innermost op.
__device__ __forceinline__ float decode_mul1(uint32_t w) {
    uint32_t x = w * 0x83DCD12Du;
    uint32_t s = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24) + 0x6400u;
    return (float)(1024 + (int)(s & 0x3FFu)) * 0.00676727294921875f - 10.3828125f;
}

__device__ __forceinline__ uint16_t decode_window(int cb, uint16_t w) {    uint32_t x = w;
    if (cb == 2) {
        x *= 0x83DCD12Du;
        uint32_t s = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF) + 0x6400u;
        float h = dh2f((uint16_t)(s & 0xFFFF));
        return __half_as_ushort(__float2half_rn(__fmaf_rn(h, dh2f(0x1EEEu), dh2f(0xC931u))));
    }
    x = (cb == 1) ? x * 0xCBAC1FEDu : x * 89226354u + 64248484u;
    x = lop3(x, 0x8FFF8FFFu, 0x3B603B60u, 0x6Au);
    return __half_as_ushort(__float2half_rn(dh2f((uint16_t)(x & 0xFFFF)) + dh2f((uint16_t)(x >> 16))));
}

#include "exl3_rdna_native.cuh"

// One block per (nj, ki) tile grid; 256 threads, thread t decodes stored position t and writes it to
// its row-major destination inside the tile (tensor_core_perm: group g = t/8, slot = t%8).
template <bool Band8 = false>
__global__ void decode_kernel(const uint16_t* __restrict__ trellis, int ki, int nj, int words, int bits,
                              int frac, int cb, uint16_t* __restrict__ what, int n) {
    int i = blockIdx.y, j = blockIdx.x, t = threadIdx.x; (void)ki;
    const uint16_t* tw;
    if constexpr (Band8) tw = trellis + (((size_t) (j / 8) * ki + i) * 8 + j % 8) * words;
    else tw = trellis + (long)(i * nj + j) * words;
    unsigned v = read_window(tw, t, bits, frac);
    int g = t >> 3, s = t & 7;
    int r0 = (g % 4) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9, c0 = g / 4, c1 = c0 + 8;
    int r = (s & 3) == 0 ? r0 : (s & 3) == 1 ? r1 : (s & 3) == 2 ? r2 : r3;
    int c = s < 4 ? c0 : c1;
    what[(long)(i * 16 + r) * n + j * 16 + c] = decode_window(cb, (uint16_t)v);
}

__global__ void widen_kernel(const uint16_t* __restrict__ s, float* __restrict__ d, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = dh2f(s[i]);
}

__global__ void had_rows_kernel(float* __restrict__ w, int k, int n) {
    (void)k;
    // The vocabulary/head output dimension can exceed CUDA's grid.y limit of 65535.
    int rb = blockIdx.y, c = blockIdx.x;
    float b[HAD];
    for (int i = 0; i < HAD; ++i) b[i] = w[(long)(rb * HAD + i) * n + c];
    for (int step = 1; step < HAD; step <<= 1)
        for (int i = 0; i < HAD; ++i)
            if ((i & step) == 0) { float a = b[i], d = b[i | step]; b[i] = a + d; b[i | step] = a - d; }
    const float inv = 0.08838834764831845f;
    for (int i = 0; i < HAD; ++i) w[(long)(rb * HAD + i) * n + c] = b[i] * inv;
}

__global__ void had_cols_kernel(float* __restrict__ w, int k, int n) {
    (void)k;
    int r = blockIdx.x, cblk = blockIdx.y;
    float b[HAD];
    long base = (long)r * n + cblk * HAD;
    for (int j = 0; j < HAD; ++j) b[j] = w[base + j];
    for (int step = 1; step < HAD; step <<= 1)
        for (int j = 0; j < HAD; ++j)
            if ((j & step) == 0) { float a = b[j], d = b[j | step]; b[j] = a + d; b[j | step] = a - d; }
    const float inv = 0.08838834764831845f;
    for (int j = 0; j < HAD; ++j) w[base + j] = b[j] * inv;
}

__global__ void scale_rows_kernel(float* __restrict__ w, int n, const uint16_t* __restrict__ suh) {
    int i = blockIdx.x;
    float s = dh2f(suh[i]);
    for (int c = threadIdx.x; c < n; c += blockDim.x) w[(long)i * n + c] *= s;
}

__global__ void scale_cols_kernel(float* __restrict__ w, int k, int n, const uint16_t* __restrict__ svh) {
    int c = blockIdx.x;
    float s = dh2f(svh[c]);
    for (int r = threadIdx.x; r < k; r += blockDim.x) w[(long)r * n + c] *= s;
}

__global__ void f32_to_f16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half_as_ushort(__float2half_rn(in[i]));
}

}  // namespace

template <bool Band8 = false>
static void reconstruct_weight_impl(const uint16_t* trellis, int ki, int nj, int bits, int cb,
                             const uint16_t* suh, const uint16_t* svh, uint16_t* out, void* stream,
                             int frac) {
    if (ki <= 0 || nj <= 0 || (ki * 16) % HAD || (nj * 16) % HAD) {
        std::fprintf(stderr, "exl3_reconstruct_weight: dims must be multiples of %d\n", HAD);
        std::abort();
    }
    cudaStream_t st = (cudaStream_t)stream;
    int k = ki * 16, n = nj * 16, words = 16 * bits + 8 * frac;
    long nelem = (long)k * n;
    uint16_t* d_what = nullptr;
    float* d_w = nullptr;
    if (cudaMalloc(&d_what, (size_t)nelem * 2) != cudaSuccess ||
        cudaMalloc(&d_w, (size_t)nelem * 4) != cudaSuccess) {
        std::fprintf(stderr, "exl3_reconstruct_weight: cudaMalloc failed\n");
        std::abort();
    }
    auto check_launch = [](const char* name) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "exl3_reconstruct_weight %s: %s\n", name, cudaGetErrorString(e));
            std::abort();
        }
    };
    decode_kernel<Band8><<<dim3(nj, ki), 256, 0, st>>>(trellis, ki, nj, words, bits, frac, cb, d_what, n);
    check_launch("decode_kernel");
    widen_kernel<<<(int)((nelem + 255) / 256), 256, 0, st>>>(d_what, d_w, nelem);
    check_launch("widen_kernel");
    had_rows_kernel<<<dim3(n, k / HAD), 1, 0, st>>>(d_w, k, n);
    check_launch("had_rows_kernel");
    had_cols_kernel<<<dim3(k, n / HAD), 1, 0, st>>>(d_w, k, n);
    check_launch("had_cols_kernel");
    scale_rows_kernel<<<dim3(k), 128, 0, st>>>(d_w, n, suh);
    check_launch("scale_rows_kernel");
    scale_cols_kernel<<<dim3(n), 128, 0, st>>>(d_w, k, n, svh);
    check_launch("scale_cols_kernel");
    f32_to_f16_kernel<<<(int)((nelem + 255) / 256), 256, 0, st>>>(d_w, out, nelem);
    check_launch("f32_to_f16_kernel");
    (void)cudaFree(d_what);
    (void)cudaFree(d_w);
}

void exl3_reconstruct_weight(const uint16_t* trellis, int ki, int nj, int bits, int cb,
                             const uint16_t* suh, const uint16_t* svh, uint16_t* out, void* stream, int frac) {
    reconstruct_weight_impl<>(trellis, ki, nj, bits, cb, suh, svh, out, stream, frac);
}

namespace {
// Band8 admission, shared by the experimental entries and the normal entries' .layout routing:
// the TAG must say Band8 (an untagged packed view is refused - the metadata is the contract),
// the physical format requires nj % 8 (the permutation is bijective only then) and 4-byte tile
// alignment, and only the VERIFIED rates run it: cb=mul1 K2/K2.5/K3/K4 at H128-multiple dims.
// Everything else keeps the established native paths, which still accept their old ranges.
bool band8_matrix_valid(const Exl3Mat& m) {
    return m.layout == Exl3TrellisLayout::Band8 &&
        m.trellis && m.suh && m.svh && ((uintptr_t) m.trellis % 4 == 0) &&
        m.ki > 0 && m.ki <= INT32_MAX / 16 && m.nj > 0 && m.nj <= INT32_MAX / 16 &&
        m.ki % 8 == 0 && m.nj % 8 == 0 && m.cb == 2 &&
        (((m.bits >= 2 && m.bits <= 4) && (m.frac == 0 || m.frac == 1)) ||
         (m.bits == 5 && m.frac == 0));
}
// Host-side layout dispatch helper: runs `body` with std::true_type/std::false_type so the
// kernel template's Band8 instantiation is selected ON THE HOST at the launch site - the
// per-weight device loop carries no new runtime branch (Band8 folds into the tile address).
template <typename F>
void band8_dispatch(bool band8, F&& body) {
    if (band8) body(std::true_type{});
    else body(std::false_type{});
}
// Layout validation for a HOST trio array (one projection set per element): every mat of every
// expert must carry the SAME tag.  Returns the common tag; mixed tags throw BEFORE anything is
// uploaded or launched (packed bytes must never reach a native reader through the back door).
Exl3TrellisLayout checked_uniform_layout(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                                         int count, const char* what) {
    const Exl3TrellisLayout layout = gate[0].layout;
    for (int e = 0; e < count; ++e)
        for (const Exl3Mat* m : {&gate[e], &up[e], &down[e]})
            if (m->layout != layout)
                throw std::invalid_argument(std::string("exl3: mixed trellis layout tags in ") + what +
                                            " (every projection must declare the same physical format)");
    return layout;
}
}

bool exl3_experimental_band8_reconstruct(const Exl3Mat& packed, uint16_t* out, void* stream) {
    if (!out || !band8_matrix_valid(packed)) return false;
    reconstruct_weight_impl<true>(packed.trellis, packed.ki, packed.nj, packed.bits, packed.cb,
                                  packed.suh, packed.svh, out, stream, packed.frac);
    return true;
}

namespace {

__global__ void prescale_had_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ suh,
                                    float* __restrict__ out) {
    __shared__ float b[HAD];
    int t = threadIdx.x, idx = blockIdx.x * HAD + t;
    b[t] = dh2f(x[idx]) * dh2f(suh[idx]);
    __syncthreads();
    for (int step = 1; step < HAD; step <<= 1) {
        if ((t & step) == 0) { float a = b[t], d = b[t | step]; b[t] = a + d; b[t | step] = a - d; }
        __syncthreads();
    }
    out[idx] = b[t] * 0.08838834764831845f;
}

// One block per (output 16-column tile, k-group); 128 threads = 16 columns x 8 k-subchunks.  Thread
// (c, sub) accumulates output column c over its k-slice, the 8 partials are summed in shared, and one
// atomicAdd per column folds the block's k-group into z.  This replaced 16-thread blocks that
// atomicAdd-ed per k-tile: 16-thread blocks cap at ~24 blocks/CU (≈19% occupancy) and every k-tile
// serialized on the same z, which is what pinned the GEMV at ~11 tok/s.
// **4 OUTPUT TILES PER BLOCK, MEASURED.**  The expert FFN is 48 layers x (gate, up, down) over 10 experts
// and it was the largest compute block of a saturated token (18.5 ms/token).  Sweeping the tiles per block on
// the real layer (`strata-exl3-moe`, layer 0, 10 experts): T=1 0.534 ms/layer, T=2 0.385 (the old value),
// T=3 0.321, **T=4 0.308**, T=5 0.319, T=6 0.327, T=7 0.342, T=8 0.325.  Sweeping the k-group count up from
// (ki+15)/16 only lost (x2 0.330, x4 0.543).  So 4, and the split stays as it is: -20% on the expert FFN,
// 3.7 ms/token, on every machine.
constexpr int GEMV_T = 4;

// The dense (single-matrix) GEMV: 256 threads (16 sub-groups of 16 output columns) and `GEMV_T` output
// tiles per block, like the batched kernel, but with the matrix's geometry as scalars.
//
// **THE WINDOW GEOMETRY IS HOISTED OUT OF THE k LOOP.**  The two words a 16-bit window touches and the shift
// between them depend only on the thread's 16 row positions (`tt[r]`, fixed for the block) and `bits`, not on
// the tile the loop is walking.  Computing them per weight costs 3 multiplies and two integer modulos, and
// with ~20 weights per thread (the old 8-way k split over 128 threads) that dominated the kernel: it ran at
// 40-115 GB/s against the ~700 GB/s the card has.  Packed into one int per row: word0 | word1 << 8 | shift << 16.
__global__ void __launch_bounds__(256, 6) gemv_kernel(const float* __restrict__ xh, const uint16_t* __restrict__ trellis,
                                                      int ki, int nj, int words, int bits, int frac, int cb,
                                                      const int* __restrict__ pinv, float* __restrict__ z) {
    int c = threadIdx.x & 15, sub = threadIdx.x >> 4;
    int ns = gridDim.y * 16;
    int cid = blockIdx.y * 16 + sub;
    int k0 = (ki * cid) / ns, k1 = (ki * (cid + 1)) / ns;
    int tt[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) tt[r] = pinv[r * 16 + c];
    const int nw = (16 * bits + 8 * frac) / 2;
    int wo[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int b0 = window_end(tt[r], bits, frac) - 16 + nw * 32;
        const int b2 = b0 + 16;
        const int i0 = b0 >> 5, i1 = (b2 - 1) >> 5;
        wo[r] = (i0 % nw) | ((i1 % nw) << 8) | (((i1 + 1) * 32 - b2) << 16);
    }
    float acc[GEMV_T];
    #pragma unroll
    for (int t = 0; t < GEMV_T; ++t) acc[t] = 0;
    for (int i = k0; i < k1; ++i) {
        const uint32_t* twp[GEMV_T];
        #pragma unroll
        for (int t = 0; t < GEMV_T; ++t) {
            int j = blockIdx.x + t * gridDim.x;
            twp[t] = (j < nj) ? (const uint32_t*) (trellis + (long) (i * nj + j) * words) : nullptr;
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float xr = xh[i * 16 + r];
            const int g = wo[r];
            #pragma unroll
            for (int t = 0; t < GEMV_T; ++t) {
                if (twp[t] == nullptr) continue;
                const uint64_t m = ((uint64_t) twp[t][g & 255] << 32) | twp[t][(g >> 8) & 255];
                const uint16_t win = (uint16_t) (m >> (g >> 16));
                const float wv = cb == 2 ? decode_mul1(win)
                                         : __half2float(__ushort_as_half(decode_window(cb, win)));
                acc[t] += xr * wv;
            }
        }
    }
    __shared__ float red[GEMV_T][16][16];
    #pragma unroll
    for (int t = 0; t < GEMV_T; ++t) red[t][sub][c] = acc[t];
    __syncthreads();
    if (sub == 0) {
        #pragma unroll
        for (int t = 0; t < GEMV_T; ++t) {
            const int j = blockIdx.x + t * gridDim.x;
            if (j >= nj) break;
            float s = 0;
            #pragma unroll
            for (int k2 = 0; k2 < 16; ++k2) s += red[t][k2][c];
            atomicAdd(&z[j * 16 + c], s);
        }
    }
}

__global__ void had_postscale_kernel(const float* __restrict__ z, const uint16_t* __restrict__ svh,
                                     uint16_t* __restrict__ y) {
    __shared__ float b[HAD];
    int t = threadIdx.x, idx = blockIdx.x * HAD + t;
    b[t] = z[idx];
    __syncthreads();
    for (int step = 1; step < HAD; step <<= 1) {
        if ((t & step) == 0) { float a = b[t], d = b[t | step]; b[t] = a + d; b[t | step] = a - d; }
        __syncthreads();
    }
    y[idx] = __half_as_ushort(__float2half_rn(b[t] * 0.08838834764831845f * dh2f(svh[idx])));
}

void build_pinv(int* pinv) {
    for (int t = 0; t < 256; ++t) {
        int g = t >> 3, s = t & 7;
        int r0 = (g % 4) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9, c0 = g / 4, c1 = c0 + 8;
        int r = (s & 3) == 0 ? r0 : (s & 3) == 1 ? r1 : (s & 3) == 2 ? r2 : r3;
        int c = s < 4 ? c0 : c1;
        pinv[r * 16 + c] = t;
    }
}

// The GEMV body, with the three scratch buffers supplied so a caller can reuse them across launches.
void gemv_launch(const uint16_t* x, const uint16_t* suh, const uint16_t* svh, const uint16_t* trellis,
                 int ki, int nj, int bits, int cb, uint16_t* y, float* d_xh, float* d_z,
                 const int* d_pinv, cudaStream_t st, int frac = 0) {
    int k = ki * 16, n = nj * 16, words = 16 * bits + 8 * frac;
    prescale_had_kernel<<<k / HAD, HAD, 0, st>>>(x, suh, d_xh);
    // A k split so the block count fills the machine: at least ~256 blocks, and never more than one row per
    // sub.  gy = 1 (each sub walks ki/16 rows) is the fast case for the big matrices; the small ones (the
    // shared expert's 40 output tiles) need the split or they run on 5k threads.
    int gy = 1;
    while (gy < 16 && ((nj + GEMV_T - 1) / GEMV_T) * gy < 256 && ki >= (gy + 1) * 16) ++gy;
    // STRATA_EXL3_GEMV_GY (opt-in experiment knob): force the k split for the M = 1 dense GEMV -
    // the rule above stops at ~256 blocks, which leaves the big decode shapes (the MiMo q_proj's
    // 384) latency-bound at a fraction of the card's bandwidth.  1..16; unset = the rule.  The
    // kernel takes any split (an empty k range just contributes zeros), so this only moves work.
    static const int gy_env = [] {
        const char* e = std::getenv("STRATA_EXL3_GEMV_GY");
        const int v = e != nullptr ? std::atoi(e) : 0;
        return v >= 1 && v <= 16 ? v : 0;
    }();
    if (gy_env != 0 && gy_env > gy) gy = gy_env;
    (void) cudaMemsetAsync(d_z, 0, (size_t)n * 4, st);
    gemv_kernel<<<dim3((nj + GEMV_T - 1) / GEMV_T, gy), 256, 0, st>>>(d_xh, trellis, ki, nj, words, bits, frac, cb, d_pinv, d_z);
    had_postscale_kernel<<<n / HAD, HAD, 0, st>>>(d_z, svh, y);
}

}  // namespace

namespace {
// Persistent GEMV workspace, allocated before any graph capture (cudaMalloc is illegal inside a capture).
struct GemvWs { float* xh = nullptr; float* z = nullptr; int* pinv = nullptr; uint16_t* x16 = nullptr; uint16_t* y16 = nullptr;
                int cxh = 0, cz = 0, cx16 = 0, cy16 = 0; };
GemvWs g_ws;
}  // namespace

// out[o][i] = in[i][o]: a 32x32 tiled transpose, both sides coalesced.  The reconstruct hands back the weight
// in the original basis as [in][out] (the GEMV's `y[j] = sum_i x[i] W[i][j]`), while a ggml block quant - and
// `native_mmvq` - stores a row of `n_in` per output, so the loader transposes before it quantizes.
__global__ void transpose_f16_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int rows, int cols) {
    __shared__ uint16_t tile[32][33];
    const int x = blockIdx.x * 32 + threadIdx.x;      // column in `in` == row in `out`
    const int y = blockIdx.y * 32 + threadIdx.y;      // row in `in` == column in `out`
    if (x < cols && y < rows) tile[threadIdx.y][threadIdx.x] = in[(size_t) y * cols + x];
    __syncthreads();
    const int ox = blockIdx.y * 32 + threadIdx.x;     // column in `out` == row in `in`
    const int oy = blockIdx.x * 32 + threadIdx.y;     // row in `out` == column in `in`
    if (ox < rows && oy < cols) out[(size_t) oy * rows + ox] = tile[threadIdx.x][threadIdx.y];
}

void exl3_transpose_f16(const uint16_t* in, uint16_t* out, int rows, int cols, void* stream) {
    dim3 block(32, 32);
    dim3 grid((cols + 31) / 32, (rows + 31) / 32);
    transpose_f16_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(in, out, rows, cols);
}

void exl3_gemv_reserve(int max_k, int max_n) {
    if (max_k > g_ws.cxh) { (void) cudaFree(g_ws.xh); g_ws.xh = nullptr; if (cudaMalloc(&g_ws.xh, (size_t) max_k * 4) != cudaSuccess) std::abort(); g_ws.cxh = max_k; }
    if (max_n > g_ws.cz) { (void) cudaFree(g_ws.z); g_ws.z = nullptr; if (cudaMalloc(&g_ws.z, (size_t) max_n * 4) != cudaSuccess) std::abort(); g_ws.cz = max_n; }
    if (max_k > g_ws.cx16) { (void) cudaFree(g_ws.x16); g_ws.x16 = nullptr; if (cudaMalloc(&g_ws.x16, (size_t) max_k * 2) != cudaSuccess) std::abort(); g_ws.cx16 = max_k; }
    if (max_n > g_ws.cy16) { (void) cudaFree(g_ws.y16); g_ws.y16 = nullptr; if (cudaMalloc(&g_ws.y16, (size_t) max_n * 2) != cudaSuccess) std::abort(); g_ws.cy16 = max_n; }
    if (g_ws.pinv == nullptr) {
        if (cudaMalloc(&g_ws.pinv, 256 * 4) != cudaSuccess) std::abort();
        int p[256]; build_pinv(p); (void) cudaMemcpy(g_ws.pinv, p, 256 * 4, cudaMemcpyHostToDevice);
    }
}

void exl3_gemv(const uint16_t* x, const uint16_t* suh, const uint16_t* svh, const uint16_t* trellis,
               int ki, int nj, int bits, int cb, uint16_t* y, void* stream, int frac) {
    if (ki <= 0 || nj <= 0 || (ki * 16) % HAD || (nj * 16) % HAD) {
        std::fprintf(stderr, "exl3_gemv: dims must be multiples of %d\n", HAD);
        std::abort();
    }
    cudaStream_t st = (cudaStream_t)stream;
    exl3_gemv_reserve(ki * 16, nj * 16);
    gemv_launch(x, suh, svh, trellis, ki, nj, bits, cb, y, g_ws.xh, g_ws.z, g_ws.pinv, st, frac);
}

namespace {

__global__ void f32_to_f16_out_kernel(const float* __restrict__ a, uint16_t* __restrict__ o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = __half_as_ushort(__float2half_rn(a[i]));
}

__global__ void f16_to_f32_kernel(const uint16_t* __restrict__ h, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = dh2f(h[i]);
}

// ---- batched (all-experts) variants: blockIdx.z = expert ----
//
// The engine runs one layer's routed experts per token; doing them one at a time left the GPU idle - each
// expert's prescale->gemv->postscale->silu->down->accum chain is a serial dependency and same-stream
// kernels do not overlap, so throughput scaled exactly linearly with expert count (0.139 ms at k=1 ->
// 1.237 ms at k=10) while the GPU sat ~98% idle.  Making the expert the z dimension lets all experts run
// concurrently inside one kernel and cuts the launch count from 14/expert to ~14/layer.

template <bool Masked = false>
__global__ void prescale_batched_kernel(const uint16_t* __restrict__ x, long x_stride,
                                        const Exl3Mat* __restrict__ mats, float* __restrict__ xh, int k,
                                        float* __restrict__ zero, long nz, const int* input_rows = nullptr,
                                        uint16_t* __restrict__ xh16 = nullptr) {
    __shared__ float b[HAD];
    int e = blockIdx.y, t = threadIdx.x, idx = blockIdx.x * HAD + t;
    if constexpr (Masked) { if (mats[e].trellis == nullptr) return; }
    // **THE ZEROING RIDES ALONG WITH THE PRESCALE.**  The GEMV accumulates with atomics, so its output must be
    // zeroed first, and that was a `cudaMemsetAsync` of its own: a small kernel costs ~14 us of launch and
    // execution, measured as part of the expert FFN's 0.083 ms/layer fixed cost (a quarter of the whole).
    // The prescale already runs immediately before the GEMV on the same stream, so the zeroing is one more
    // strided store here.
    if (zero != nullptr) {
        const long stride = (long) gridDim.x * gridDim.y * HAD;
        for (long i = (long) (blockIdx.y * gridDim.x + blockIdx.x) * HAD + t; i < nz; i += stride) zero[i] = 0.0f;
    }
    const long input_row = input_rows ? input_rows[e] : e;
    b[t] = dh2f(x[input_row * x_stride + idx]) * dh2f(mats[e].suh[idx]);
    __syncthreads();
    for (int step = 1; step < HAD; step <<= 1) {
        if ((t & step) == 0) { float a = b[t], d = b[t | step]; b[t] = a + d; b[t | step] = a - d; }
        __syncthreads();
    }
    const float v = b[t] * 0.08838834764831845f;
    xh[(long)e * k + idx] = v;
    // the fp16 twin for STRATA_EXL3_RDNA=2's fdot2 path (same value rounded once; the fp32 store
    // above is unchanged so every other consumer keeps its exact bytes)
    if (xh16 != nullptr) xh16[(long)e * k + idx] = __half_as_ushort(__float2half_rn(v));
}

template <int T, bool Partials = false, bool Masked = false, bool Band8 = false>
__global__ void __launch_bounds__(256, 6) gemv_batched_kernel(const float* __restrict__ xh, const Exl3Mat* __restrict__ mats,
                                     const int* __restrict__ pinv, float* __restrict__ z) {
    int e = blockIdx.z;
    if constexpr (Masked) { if (mats[e].trellis == nullptr) return; }
    int c = threadIdx.x & 15, sub = threadIdx.x >> 4;
    int ki = mats[e].ki, nj = mats[e].nj, bits = mats[e].bits, frac = mats[e].frac, cb = mats[e].cb;
    int words = 16 * bits + 8 * frac;
    int ns = gridDim.y * 16;
    int cid = blockIdx.y * 16 + sub;
    int k0 = (ki * cid) / ns, k1 = (ki * (cid + 1)) / ns;
    const uint16_t* trellis = mats[e].trellis;
    const float* xhe = xh + (long)e * (ki * 16);
    int tt[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) tt[r] = pinv[r * 16 + c];
    // the window geometry for this thread's 16 rows: fixed for the whole k loop (see gemv_kernel)
    const int nw = (16 * bits + 8 * frac) / 2;
    int wo[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int b0 = window_end(tt[r], bits, frac) - 16 + nw * 32;
        const int b2 = b0 + 16;
        const int i0 = b0 >> 5, i1 = (b2 - 1) >> 5;
        wo[r] = (i0 % nw) | ((i1 % nw) << 8) | (((i1 + 1) * 32 - b2) << 16);
    }
    float acc[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0;
    for (int i = k0; i < k1; ++i) {
        const uint32_t* twp[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            int j = blockIdx.x + t * gridDim.x;
            // Band8: tile (kt,nt) at (((nt/8)*ki+kt)*8+nt%8)*words - ONLY the address changes;
            // the window read, decode and accumulation are this kernel's own (size_t-safe math).
            if constexpr (Band8)
                twp[t] = (j < nj) ? (const uint32_t*) (trellis + (((size_t) (j / 8) * ki + i) * 8 + j % 8) * words) : nullptr;
            else
                twp[t] = (j < nj) ? (const uint32_t*) (trellis + (long)(i * nj + j) * words) : nullptr;
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float xr = xhe[i * 16 + r];
            const int g = wo[r];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                if (!twp[t]) continue;
                const uint64_t m = ((uint64_t) twp[t][g & 255] << 32) | twp[t][(g >> 8) & 255];
                const uint16_t win = (uint16_t) (m >> (g >> 16));
                float wv = cb == 2 ? decode_mul1(win) : __half2float(__ushort_as_half(decode_window(cb, win)));
                acc[t] += xr * wv;
            }
        }
    }
    __shared__ float red[T][16][16];
    #pragma unroll
    for (int t = 0; t < T; ++t) red[t][sub][c] = acc[t];
    __syncthreads();
    if (sub == 0) {
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            int j = blockIdx.x + t * gridDim.x;
            if (j >= nj) break;
            float s = 0;
            #pragma unroll
            for (int k2 = 0; k2 < 16; ++k2) s += red[t][k2][c];
            if constexpr (Partials)
                z[((long) e * gridDim.y + blockIdx.y) * (nj * 16) + j * 16 + c] = s;
            else atomicAdd(&z[(long)e * (nj * 16) + j * 16 + c], s);
        }
    }
}

template <bool Masked = false>
__global__ void postscale_batched_kernel(const float* __restrict__ z, const Exl3Mat* __restrict__ mats,
                                         uint16_t* __restrict__ y, int n, int parts = 1) {
    __shared__ float b[HAD];
    int e = blockIdx.y, t = threadIdx.x, idx = blockIdx.x * HAD + t;
    if constexpr (Masked) { if (mats[e].trellis == nullptr) return; }
    float value = z[(long) e * parts * n + idx];
    for (int p = 1; p < parts; ++p) value += z[((long) e * parts + p) * n + idx];
    b[t] = value;
    __syncthreads();
    for (int step = 1; step < HAD; step <<= 1) {
        if ((t & step) == 0) { float a = b[t], d = b[t | step]; b[t] = a + d; b[t | step] = a - d; }
        __syncthreads();
    }
    y[(long)e * n + idx] = __half_as_ushort(__float2half_rn(b[t] * 0.08838834764831845f * dh2f(mats[e].svh[idx])));
}

template <bool Masked = false>
__global__ void silu_batched_kernel(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
                                    uint16_t* __restrict__ h, long total,
                                    const Exl3Mat* mats = nullptr, int ff = 0) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    if constexpr (Masked) { if (mats[i / ff].trellis == nullptr) return; }
    float gv = __half2float(__ushort_as_half(g[i]));
    float s = gv / (1.0f + expf(-gv));
    h[i] = __half_as_ushort(__float2half_rn(s * __half2float(__ushort_as_half(u[i]))));
}

#if defined(STRATA_WMMA_GFX11)
// ---- RDNA3 instruction-level decode port (opt-in, STRATA_EXL3_RDNA) ----
//
// ExLlamaV3's rdna "tiles" core (exl3_gemv_tiles_rdna.cuh) beats the scalar decode by (a) loading ONE
// 2-dword funnel per run of consecutive stored positions instead of 2 dwords per weight, (b) hashing
// with v_pk_mul_lo_u16 + v_mad_u32_u16 (two full-rate ops replacing the quarter-rate v_mul_lo_u32),
// (c) summing bytes with sad_u8/sad_hi_u8 (full rate, the pair comes out pre-packed for an hfma2),
// and (d) folding the product into v_dot2_f32_f16.  Strata's (c, sub) thread geometry keeps its own
// output/reduction layout; what carries over is the RUN structure: for a fixed output column c, the
// 16 logical rows of a tile sit at stored positions that fall in 4 runs of 4 consecutive positions,
//     run q = rows {2q, 2q+1, 2q+8, 2q+9}  ->  t0 + j,  t0 = 32*(c&7) + 8*q + 4*(c>>3),  j = 0..3
// (build_pinv's tensor_core_perm: g = 4*(c&7) + q, s = j (+4 when c >= 8)).  A run's four 16-bit
// windows live in ring bits [B(t0), B(t0)+3K+16), which is <= 32 bits for K <= 5, so ONE
// v_alignbit_b32 funnel from the two span dwords decodes the whole run; K >= 6 uses two pair
// funnels.  The span/funnel geometry was validated exhaustively against read_window() for every
// K in 1..8 (200k random tiles per K) before this kernel was written.
//
// STRATA_EXL3_RDNA=1 keeps decode_mul1's exact fp32 arithmetic (bit-identical output to the scalar
// kernel: the hash and byte sum are integer-exact replacements, the float expression is the same
// text).  =2 additionally decodes weight PAIRS with sad_u8/sad_hi_u8 + hfma2 and accumulates with
// v_dot2_f32_f16 over fp16 activations (the reference engine's native arithmetic; not bit-identical
// to the fp32 path).

namespace {

__device__ __forceinline__ uint32_t rdna_hash16_lo(uint32_t src) {
    // src's LOW 16 bits times 0x83DCD12D mod 2^32: x*C = x*C_lo16 + ((x * C_hi16) mod 2^16) << 16
    uint32_t r, p;
    asm ("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r) : "v"(src), "s"(0x83DC0000u));
    asm ("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(p) : "v"(src), "s"(0xD12Du), "v"(r));
    return p;
}

__device__ __forceinline__ uint32_t rdna_funnel(uint32_t lo, uint32_t hi, uint32_t shift) {
    // ((hi << 32) | lo) >> shift, low 32 bits, one v_alignbit_b32
    return __funnelshift_r(lo, hi, shift);
}

// mul1 decode's byte sum, one v_sudot4 (identical integers to the shift/add chain)
__device__ __forceinline__ uint32_t rdna_bytesum(uint32_t x) {
    return (uint32_t) __builtin_amdgcn_sudot4(false, x, false, 0x01010101u, 0x6400u, false);
}

// Two hashed windows -> the decoded fp16 weight pair: sad_u8 emits [0x6400+s0 | 0] (the sum fits 16
// bits, so no carry), sad_hi_u8 folds the second sum into the high half, and one hfma2 applies the
// codebook scale/bias to both halves at once (exl3_decode_pair<cb==2>).
__device__ __forceinline__ __half2 rdna_mul1_pair(uint32_t p0, uint32_t p1) {
    uint32_t s = __builtin_amdgcn_sad_u8(p0, 0u, 0x64006400u);
    s = __builtin_amdgcn_sad_hi_u8(p1, 0u, s);
    union { uint32_t u; __half2 h; } v; v.u = s;
    return __hfma2(v.h, __half2half2(__ushort_as_half((uint16_t) 0x1eee)),
                        __half2half2(__ushort_as_half((uint16_t) 0xc931)));
}

__device__ __forceinline__ float rdna_fdot2(__half2 a, __half2 b, float c) {
    if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_fdot2))
        return __builtin_amdgcn_fdot2(a, b, c, false);
    float lo = __half2float(__low2half(a)) * __half2float(__low2half(b));
    return fmaf(__half2float(__high2half(a)), __half2float(__high2half(b)), c + lo);
}

// Run geometry: per run q, the funnel's two dword indices (ring) and base shift, packed like wo[]
// above (wlo | whi << 8 | sh << 16).  K <= 5: one funnel per run; K >= 6: two pair funnels.
struct RdnaRun { int wlo, whi, sh; };

// STRATA_EXL3_RDNA's level, read once (gfx11 builds only; see the kernel comments below): shared
// by the indexed twin and the grouped twin's dispatcher.
inline int rdna_level() {
#if defined(STRATA_WMMA_GFX11)
    static const int v = [] {
        const char* value = std::getenv("STRATA_EXL3_RDNA");
        return value ? std::max(0, std::min(2, std::atoi(value))) : 0;
    }();
    return v;
#else
    return 0;
#endif
}

__device__ __forceinline__ RdnaRun rdna_span(const int nw, int b_first, int b_last) {
    const int dlo = b_first >> 5, dhi = (b_last + 15) >> 5;
    return { dlo % nw, dhi % nw, 32 * dhi + 16 - b_last };
}

// The half-integer run geometry (K = KA + 0.5, MASK 0xAAAA): the run's four windows end at
// window_end(p0 + j) instead of (p0 + j + 1) * KA, so the span and the extraction shifts are the
// S() prefix sums - identical integers to the uniform form when frac == 0 (verified
// position-for-position against read_window on the host for KA 2..4 before landing; KA = 5 can
// exceed the single funnel's 32 bits, so the host gates the frac twin to bits <= 4).
__device__ __forceinline__ int rdna_run_first(int t0_run, int q) { return t0_run + 8 * q; }
__device__ __forceinline__ int rdna_run_shift(int p0, int j, int bits, int frac) {
    if (frac == 0) return bits * (3 - j);
    return window_end(p0 + 3, bits, 1) - window_end(p0 + j, bits, 1);
}

// gemv_batched_kernel's RDNA twin: same grid, same 256-thread (c, sub) geometry, same shared-tile
// reduction and Partials output, same per-(i, r, t) FMA ORDER for RDNA == 1 - only the loads (one
// 2-dword funnel per run of 4 rows instead of 2 dwords per row) and the integer decode change.
// RDNA == 2 walks runs q-major (4 live funnels instead of 16) and is free to do so because its
// hfma2/fdot2 arithmetic is not order-matched to the scalar kernel anyway.
//
// FusedIn (STRATA_EXL3_FUSE, indexed/Partials path only) folds prescale_batched_kernel into this
// kernel's prologue - the block Hadamards its OWN k-slice into shared memory instead of reading a
// separate kernel's global buffer, exactly the reference's exl3_gemv_rotate_in idea.  The butterfly
// arithmetic is prescale_batched_kernel's own, so the activations (and therefore RDNA == 1 outputs)
// stay bit-identical.  The ride-along z zeroing is dropped with it: the Partials path never reads z
// (each partition fully writes its own slot), and that zeroing was already dead work on this path.
// Shared budget: red[T][16][16] static (4 KB) + dynamic slice (<= (ki/gy+1)*16 floats) + butterfly.
//
// FusedOut (STRATA_EXL3_FUSE=2; implies FusedIn) additionally folds postscale_batched_kernel into
// the epilogue, the reference's exl3_gemv_fused_epilogue pattern: tiles become CONTIGUOUS per
// block (j = blockIdx.x*T + t - output values are unchanged, each tile's partials are the same
// numbers whatever block computes them), every block arrives at its (expert, 128-column segment)'s
// counter, and the last of the 2*gy arrivals sums the partials in partition order, Hadamards and
// svh-scales the segment exactly as postscale_batched_kernel does, and writes the fp16 row.  The
// counter self-resets, so the workspace buffer only needs zeroing when it grows.
template <int T, bool Partials, int RDNA, bool FusedIn = false, bool FusedOut = false,
          bool FusedSilu = false, bool Masked = false, bool Band8 = false>
__global__ void __launch_bounds__(256, 4) gemv_batched_rdna_kernel(const float* __restrict__ xh,
                                   const uint16_t* __restrict__ xh16, const Exl3Mat* __restrict__ mats,
                                   const int* __restrict__ pinv, float* __restrict__ z,
                                   const uint16_t* __restrict__ x_raw = nullptr, long x_stride = 0,
                                   const int* __restrict__ input_rows = nullptr,
                                   uint16_t* __restrict__ out16 = nullptr,
                                   int* __restrict__ counters = nullptr,
                                   const uint16_t* __restrict__ x_silu_mul = nullptr) {
    static_assert(RDNA == 1 || RDNA == 2, "RDNA level");
    static_assert(!FusedIn || Partials, "the fused prologue exists for the indexed/Partials path");
    static_assert(!FusedOut || Partials, "the fused epilogue exists for the indexed/Partials path");
    static_assert(!FusedOut || FusedIn, "FUSE=2 implies the fused prologue");
    static_assert(!FusedSilu || FusedIn, "the fused SiLU exists inside the fused prologue");
    int e = blockIdx.z;
    if constexpr (Masked) { if (mats[e].trellis == nullptr) return; }
    int c = threadIdx.x & 15, sub = threadIdx.x >> 4;
    int ki = mats[e].ki, nj = mats[e].nj, bits = mats[e].bits, frac = mats[e].frac, cb = mats[e].cb;
    int words = 16 * bits + 8 * frac;
    int ns = gridDim.y * 16;
    int cid = blockIdx.y * 16 + sub;
    int k0 = (ki * cid) / ns, k1 = (ki * (cid + 1)) / ns;
    const uint16_t* trellis = mats[e].trellis;
    const float* xhe = xh + (long)e * (ki * 16);
    const uint16_t* xhe16 = xh16 + (long)e * (ki * 16);
    const int nw = words / 2;   // ring dwords: a frac tile carries 16K+8 uint16 words
    float* slice = nullptr;                  // FusedIn: this PARTITION's Hadamard'd k-slice
    int part_k0 = 0, part_k1 = 0;            // the k-tile range the whole blockIdx.y covers
    if constexpr (FusedIn) {
        extern __shared__ float dyn[];
        __shared__ float bfly[2][HAD];
        slice = dyn;
        const long row = input_rows ? input_rows[e] : e;
        const uint16_t* xe = x_raw + row * x_stride;
        const uint16_t* xu = x_silu_mul + row * x_stride;   // same route's up row
        const uint16_t* suh = mats[e].suh;
        const int half = threadIdx.x >> 7, t = threadIdx.x & (HAD - 1);
        // A block is 16 independent (c, sub) mini-jobs, each with its OWN k range - the thread's
        // [k0, k1) above.  The prologue therefore Hadamards at PARTITION granularity: the union
        // range [part_k0, part_k1) = all k-tiles of this blockIdx.y, shared by every sub.  A
        // 128-point Hadamard consumes the whole 128-element block around each element, so
        // transform every HAD block covering the partition range and keep the partition's own
        // elements; each sub then reads its sub-range out of the slice (16 | 128 keeps every
        // sub's 16-wide range inside one HAD block).  Both 128-thread halves run the SAME trip
        // count (an odd block count would otherwise deadlock on the shared barrier); a dead half
        // still participates in the butterfly with zero input.
        part_k0 = (ki * (blockIdx.y * 16)) / ns;
        part_k1 = (ki * (blockIdx.y * 16 + 16)) / ns;
        const int hb0 = (part_k0 * 16) / HAD, hb1 = ((part_k1 * 16 - 1) / HAD) + 1;
        for (int p = 0; p < (hb1 - hb0 + 1) / 2; ++p) {
            const int hb = hb0 + 2 * p + half;
            const bool live = hb < hb1;
            float v = 0;
            if (live) {
                const int idx = hb * HAD + t;
                if constexpr (FusedSilu) {
                    // silu_batched_kernel's arithmetic verbatim, then the prescale product: the
                    // half rounding of silu(g)*u is what the separate kernels' d_h buffer carried
                    const float gv = dh2f(xe[idx]);
                    const float s = gv / (1.0f + expf(-gv));
                    const uint16_t h = __half_as_ushort(__float2half_rn(s * dh2f(xu[idx])));
                    v = dh2f(h) * dh2f(suh[idx]);
                } else {
                    v = dh2f(xe[idx]) * dh2f(suh[idx]);
                }
            }
            for (int step = 1; step < HAD; step <<= 1) {
                __syncthreads();
                bfly[half][t] = v;
                __syncthreads();
                const float d = bfly[half][t ^ step];
                v = (t & step) ? d - v : v + d;   // prescale's pair rule: b[lo]=b[lo]+b[hi], b[hi]=b[lo]-b[hi]
            }
            if (live) {
                const int k = hb * HAD + t;       // global element index of this transformed value
                if (k >= part_k0 * 16 && k < part_k1 * 16)
                    slice[k - part_k0 * 16] = v * 0.08838834764831845f;
            }
        }
        __syncthreads();
        xhe = slice - part_k0 * 16;          // xhe[i*16 + r] now reads the partition slice
    }
    // The run t0 formula is build_pinv's permutation stated analytically (see the block comment);
    // the parity tests upload that same pinv, so any drift here fails them loudly.
    const int t0_run = 32 * (c & 7) + 4 * (c >> 3);
    RdnaRun run[4][2];                       // [q][funnel]; bits <= 5 uses only [q][0]
    const bool wide = bits > 5;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int B0, Blast;   // ring bits [B0, Blast): the run's four-window span, lifted by one ring
        if (frac == 0) {
            B0 = (t0_run + 8 * q) * bits + bits - 16 + 256 * bits;
            Blast = B0 + 3 * bits;
        } else {   // the alternating steps: window_end is the whole story (identical at frac == 0)
            B0 = window_end(rdna_run_first(t0_run, q), bits, 1) - 16 + nw * 32;
            Blast = window_end(rdna_run_first(t0_run, q) + 3, bits, 1) - 16 + nw * 32;
        }
        if (!wide)
            run[q][0] = rdna_span(nw, B0, Blast);
        else {
            run[q][0] = rdna_span(nw, B0, B0 + bits);
            run[q][1] = rdna_span(nw, B0 + 2 * bits, B0 + 3 * bits);
        }
    }
    // cb != 2 keeps the scalar decoder (the packed-hash/sad/hfma2 tricks are mul1-only): this is
    // gemv_batched_kernel's own inner loop, pinv table and all.
    int tt[16], wo[16];
    if (cb != 2) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) tt[r] = pinv[r * 16 + c];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int b0 = tt[r] * bits + bits - 16 + 256 * bits;
            const int b2 = b0 + 16;
            const int i0 = b0 >> 5, i1 = (b2 - 1) >> 5;
            wo[r] = (i0 % nw) | ((i1 % nw) << 8) | (((i1 + 1) * 32 - b2) << 16);
        }
    }
    float acc[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0;
    if (cb != 2) {
        for (int i = k0; i < k1; ++i) {
            const uint32_t* twp[T];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                int j = FusedOut ? blockIdx.x * T + t : blockIdx.x + t * gridDim.x;
                if constexpr (Band8)   // same band8 tile address as the scalar twin
                    twp[t] = (j < nj) ? (const uint32_t*) (trellis + (((size_t) (j / 8) * ki + i) * 8 + j % 8) * words) : nullptr;
                else
                    twp[t] = (j < nj) ? (const uint32_t*) (trellis + (long)(i * nj + j) * words) : nullptr;
            }
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                float xr = xhe[i * 16 + r];
                const int g = wo[r];
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (!twp[t]) continue;
                    const uint64_t m = ((uint64_t) twp[t][g & 255] << 32) | twp[t][(g >> 8) & 255];
                    const uint16_t win = (uint16_t) (m >> (g >> 16));
                    acc[t] += xr * __half2float(__ushort_as_half(decode_window(cb, win)));
                }
            }
        }
    } else if (RDNA == 1) {
        // bit-identical to gemv_batched_kernel: same r-major (i, r, t) accumulation order, the same
        // fp32 decode expression, integer-exact hash/byte-sum substitutes
        for (int i = k0; i < k1; ++i) {
            const uint32_t* twp[T];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                int j = FusedOut ? blockIdx.x * T + t : blockIdx.x + t * gridDim.x;
                if constexpr (Band8)
                    twp[t] = (j < nj) ? (const uint32_t*) (trellis + (((size_t) (j / 8) * ki + i) * 8 + j % 8) * words) : nullptr;
                else
                    twp[t] = (j < nj) ? (const uint32_t*) (trellis + (long)(i * nj + j) * words) : nullptr;
            }
            uint32_t f[T][4];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                if (!twp[t]) continue;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (!wide)
                        f[t][q] = rdna_funnel(twp[t][run[q][0].whi], twp[t][run[q][0].wlo], run[q][0].sh);
                    else {
                        // pack the two pair funnels as f[q] = funnel2:bits | funnel1:0 is not
                        // possible in one register; store funnel1, recompute funnel2 on demand
                        f[t][q] = rdna_funnel(twp[t][run[q][0].whi], twp[t][run[q][0].wlo], run[q][0].sh);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const float xr = xhe[i * 16 + r];
                const int q = (r >> 1) & 3, j = (r & 1) + ((r >> 3) << 1);
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (!twp[t]) continue;
                    uint32_t win;
                    if (!wide)   // frac: the per-window S() prefix sums replace bits*(3-j)
                        win = f[t][q] >> (frac ? rdna_run_shift(rdna_run_first(t0_run, q), j, bits, frac)
                                                : bits * (3 - j));
                    else if (j < 2)       // funnel 0: j=0 sits `bits` above j=1
                        win = j == 0 ? (f[t][q] >> bits) : f[t][q];
                    else {                // funnel 1: recomputed from the same dwords
                        const uint32_t fb = rdna_funnel(twp[t][run[q][1].whi], twp[t][run[q][1].wlo], run[q][1].sh);
                        win = j == 2 ? (fb >> bits) : fb;
                    }
                    const uint32_t x = rdna_hash16_lo(win);
                    const uint32_t s = rdna_bytesum(x);
                    const float wv = (float) (1024 + (int) (s & 0x3FFu)) * 0.00676727294921875f - 10.3828125f;
                    acc[t] += xr * wv;
                }
            }
        }
    } else {
        // RDNA == 2: q-major runs, fp16 activation pairs (xh16), weight pairs via sad + hfma2,
        // accumulation via v_dot2_f32_f16 - the reference engine's native arithmetic
        for (int i = k0; i < k1; ++i) {
            const uint32_t* twp[T];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                int j = FusedOut ? blockIdx.x * T + t : blockIdx.x + t * gridDim.x;
                if constexpr (Band8)
                    twp[t] = (j < nj) ? (const uint32_t*) (trellis + (((size_t) (j / 8) * ki + i) * 8 + j % 8) * words) : nullptr;
                else
                    twp[t] = (j < nj) ? (const uint32_t*) (trellis + (long)(i * nj + j) * words) : nullptr;
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                __half2 x01, x89;
                if constexpr (FusedIn) {   // round the slice once, exactly as xh16's store would
                    x01 = __floats2half2_rn(xhe[i * 16 + 2 * q], xhe[i * 16 + 2 * q + 1]);
                    x89 = __floats2half2_rn(xhe[i * 16 + 2 * q + 8], xhe[i * 16 + 2 * q + 9]);
                } else {
                    x01 = *((const __half2*) (xhe16 + i * 16 + 2 * q));
                    x89 = *((const __half2*) (xhe16 + i * 16 + 2 * q + 8));
                }
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (!twp[t]) continue;
                    __half2 w01, w89;
                    if (!wide) {
                        const uint32_t f = rdna_funnel(twp[t][run[q][0].whi], twp[t][run[q][0].wlo], run[q][0].sh);
                        if (frac) {   // the alternating steps: each pair member at its S() offset
                            const int p0 = rdna_run_first(t0_run, q);
                            w01 = rdna_mul1_pair(rdna_hash16_lo(f >> rdna_run_shift(p0, 0, bits, frac)),
                                                 rdna_hash16_lo(f >> rdna_run_shift(p0, 1, bits, frac)));
                            w89 = rdna_mul1_pair(rdna_hash16_lo(f >> rdna_run_shift(p0, 2, bits, frac)),
                                                 rdna_hash16_lo(f >> rdna_run_shift(p0, 3, bits, frac)));
                        } else {
                        // j=0 at shift 3*bits, j=1 at 2*bits, j=2 at bits, j=3 at 0
                        w01 = rdna_mul1_pair(rdna_hash16_lo(f >> (3 * bits)), rdna_hash16_lo(f >> (2 * bits)));
                        w89 = rdna_mul1_pair(rdna_hash16_lo(f >> bits), rdna_hash16_lo(f));
                        }
                    } else {
                        const uint32_t fa = rdna_funnel(twp[t][run[q][0].whi], twp[t][run[q][0].wlo], run[q][0].sh);
                        const uint32_t fb = rdna_funnel(twp[t][run[q][1].whi], twp[t][run[q][1].wlo], run[q][1].sh);
                        w01 = rdna_mul1_pair(rdna_hash16_lo(fa >> bits), rdna_hash16_lo(fa));
                        w89 = rdna_mul1_pair(rdna_hash16_lo(fb >> bits), rdna_hash16_lo(fb));
                    }
                    acc[t] = rdna_fdot2(x01, w01, acc[t]);
                    acc[t] = rdna_fdot2(x89, w89, acc[t]);
                }
            }
        }
    }
    __shared__ float red[T][16][16];
    #pragma unroll
    for (int t = 0; t < T; ++t) red[t][sub][c] = acc[t];
    __syncthreads();
    if (sub == 0) {
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            int j = FusedOut ? blockIdx.x * T + t : blockIdx.x + t * gridDim.x;
            if (j >= nj) break;
            float s = 0;
            #pragma unroll
            for (int k2 = 0; k2 < 16; ++k2) s += red[t][k2][c];
            if constexpr (Partials)
                z[((long) e * gridDim.y + blockIdx.y) * (nj * 16) + j * 16 + c] = s;
            else atomicAdd(&z[(long)e * (nj * 16) + j * 16 + c], s);
        }
    }
    if constexpr (FusedOut) {
        // Arrive at this (expert, segment)'s counter; the last of the 2*gy blocks covering the
        // segment finalizes it (partials sum in partition order + Hadamard + svh + fp16 store,
        // postscale_batched_kernel's arithmetic verbatim) and resets the counter for the next call.
        // Fences are outside every predicate, as in the reference's epilogue.
        __syncthreads();
        __threadfence();
        __shared__ int arrival;
        if (threadIdx.x == 0)
            arrival = (int) atomicAdd(&counters[e * (nj / 8) + (blockIdx.x >> 1)], 1u);
        __syncthreads();
        const int target = 2 * (int) gridDim.y;
        if (arrival != target - 1) return;
        __threadfence();
        if (threadIdx.x == 0) counters[e * (nj / 8) + (blockIdx.x >> 1)] = 0;
        // postscale_batched_kernel's arithmetic verbatim, on this block's low 128 threads; the
        // high half stays in the barriers (no early return - __syncthreads must see every thread)
        __shared__ float b2[HAD];
        const int idx = (blockIdx.x >> 1) * HAD + threadIdx.x;
        const int n = nj * 16, parts = (int) gridDim.y;
        float value = 0;
        if (threadIdx.x < HAD) {
            value = z[(long) e * parts * n + idx];
            for (int p = 1; p < parts; ++p) value += z[((long) e * parts + p) * n + idx];
            b2[threadIdx.x] = value;
        }
        __syncthreads();
        for (int step = 1; step < HAD; step <<= 1) {
            if (threadIdx.x < HAD && (threadIdx.x & step) == 0) {
                float a = b2[threadIdx.x], d = b2[threadIdx.x | step];
                b2[threadIdx.x] = a + d; b2[threadIdx.x | step] = a - d;
            }
            __syncthreads();
        }
        if (threadIdx.x < HAD)
            out16[(long)e * n + idx] = __half_as_ushort(__float2half_rn(
                b2[threadIdx.x] * 0.08838834764831845f * dh2f(mats[e].svh[idx])));
    }
}

// ---- the dense multirow GEMV: one matrix, m = 1..8 rows (A9) ----
//
// The dense linears staged as trellis (STRATA_EXL3_DENSE=exl3) had only the m == 1 decode GEMV; the
// verify window (spec/batch/prefill) needs native_data and refuses to start, which is why every dense
// linear is requantized to Q8_0 by default (~2.8x weight traffic).  This is the window's stand-in: the
// reference engine's exl3_gemv_multirow design on this file's kernel geometry -
//
//   * the input rotation is a SEPARATE kernel (one 128-thread block per (row, 128-block): suh + H128
//     into a global fp32 scratch that stays L2-resident; 8 rows x 2560 floats would not fit LDS),
//   * the dot kernel keeps the batched kernel's 256-thread (c, sub) mini-jobs and k-partitions, but
//     holds M accumulator sets, one per row, behind the SAME single B decode - so row r of an m-row
//     call accumulates exactly the m == 1 call's terms in the m == 1 order and is bit-identical to it,
//   * the counter epilogue (arrivals per 128-column segment, last block sums the partitions in order,
//     Hadamards, svh-scales) is the fused epilogue's, run once per row, storing fp32.
//
// Rows past rows_valid recompute the last valid row's data and are never stored (the reference's rule),
// so the tail tile of a large batch costs nothing but the padded lanes.
__global__ void dense_had_in_kernel(const float* __restrict__ x, long x_stride, const uint16_t* __restrict__ suh,
                                    float* __restrict__ xh, int k) {
    __shared__ float b[HAD];
    const int t = threadIdx.x, idx = blockIdx.x * HAD + t, row = blockIdx.y;
    b[t] = x[(long) row * x_stride + idx] * dh2f(suh[idx]);
    __syncthreads();
    for (int step = 1; step < HAD; step <<= 1) {
        if ((t & step) == 0) { float a = b[t], d = b[t | step]; b[t] = a + d; b[t | step] = a - d; }
        __syncthreads();
    }
    xh[(long) row * k + idx] = b[t] * 0.08838834764831845f;
}

template <int T, int M>
__global__ void __launch_bounds__(256, 2) gemv_dense_mr_kernel(const float* __restrict__ xh,
                                   const uint16_t* __restrict__ trellis, const uint16_t* __restrict__ svh,
                                   const int* __restrict__ pinv, int ki, int nj, int bits, int cb,
                                   float* __restrict__ z, float* __restrict__ y, long y_stride,
                                   int rows_valid, int* __restrict__ counters, int n_out = 0, int frac = 0) {
    const int c = threadIdx.x & 15, sub = threadIdx.x >> 4;
    const int ns = gridDim.y * 16;
    const int cid = blockIdx.y * 16 + sub;
    const int k0 = (ki * cid) / ns, k1 = (ki * (cid + 1)) / ns;
    // a half-integer tile (mul1 frac, K = bits + 0.5) carries 16*K + 8 uint16 words
    const int words = 16 * bits + 8 * frac, nw = words / 2, n = nj * 16;
    // row r's base in xh: rows past rows_valid re-read the last valid row (their outputs are dropped)
    const float* xrow[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) xrow[r] = xh + (long) (r < rows_valid ? r : rows_valid - 1) * (ki * 16);
    const int t0_run = 32 * (c & 7) + 4 * (c >> 3);
    RdnaRun run[4][2];
    const bool wide = bits > 5;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int B0 = (t0_run + 8 * q) * bits + bits - 16 + 256 * bits;
        if (!wide)
            run[q][0] = rdna_span(nw, B0, B0 + 3 * bits);
        else {
            run[q][0] = rdna_span(nw, B0, B0 + bits);
            run[q][1] = rdna_span(nw, B0 + 2 * bits, B0 + 3 * bits);
        }
    }
    int tt[16], wo[16];
    if (cb != 2) {   // the scalar decoder, as in the batched kernel (pinv + window tables)
        #pragma unroll
        for (int r = 0; r < 16; ++r) tt[r] = pinv[r * 16 + c];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int b0 = tt[r] * bits + bits - 16 + 256 * bits;
            const int b2 = b0 + 16;
            const int i0 = b0 >> 5, i1 = (b2 - 1) >> 5;
            wo[r] = (i0 % nw) | ((i1 % nw) << 8) | (((i1 + 1) * 32 - b2) << 16);
        }
    }
    // mul1 + frac: the eight windows of a run no longer share one funnel (odd stored positions
    // take the extra bit, MASK 0xAAAA), so every window carries its own two-dword descriptor
    int wf[16];
    if (cb == 2 && frac != 0) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            // weight index r is stored position t0_run + 8q + j (q = (r >> 1) & 3, j = (r & 1) + ((r >> 3) << 1)),
            // the run layout the integer branch's funnel shifts decode
            const int b0 = window_end(t0_run + 8 * ((r >> 1) & 3) + ((r & 1) + ((r >> 3) << 1)), bits, 1) - 16 + nw * 32;
            const int b2 = b0 + 16;
            const int i0 = b0 >> 5, i1 = (b2 - 1) >> 5;
            wf[r] = (i0 % nw) | ((i1 % nw) << 8) | (((i1 + 1) * 32 - b2) << 16);
        }
    }
    float acc[T][M];
    #pragma unroll
    for (int t = 0; t < T; ++t)
        #pragma unroll
        for (int r = 0; r < M; ++r) acc[t][r] = 0;
    for (int i = k0; i < k1; ++i) {
        const uint32_t* twp[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const int j = blockIdx.x * T + t;
            twp[t] = (j < nj) ? (const uint32_t*) (trellis + (long) (i * nj + j) * words) : nullptr;
        }
        if (cb != 2) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int g = wo[r];
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (!twp[t]) continue;
                    const uint64_t m = ((uint64_t) twp[t][g & 255] << 32) | twp[t][(g >> 8) & 255];
                    const uint16_t win = (uint16_t) (m >> (g >> 16));
                    const float wv = __half2float(__ushort_as_half(decode_window(cb, win)));
                    #pragma unroll
                    for (int r2 = 0; r2 < M; ++r2)
                        acc[t][r2] += xrow[r2][i * 16 + r] * wv;
                }
            }
        } else {
            // the batched kernel's RDNA == 1 body, one B decode per run, M rows fed from it: per
            // (t, r2) the (i, r) term order is the m == 1 order, so each row stays bit-identical to it
            if (frac != 0) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const int g = wf[r];
                    #pragma unroll
                    for (int t = 0; t < T; ++t) {
                        if (!twp[t]) continue;
                        const uint64_t m = ((uint64_t) twp[t][g & 255] << 32) | twp[t][(g >> 8) & 255];
                        const uint32_t x = rdna_hash16_lo((uint32_t) ((m >> (g >> 16)) & 0xFFFFu));
                        const uint32_t s = rdna_bytesum(x);
                        const float wv = (float) (1024 + (int) (s & 0x3FFu)) * 0.00676727294921875f - 10.3828125f;
                        #pragma unroll
                        for (int r2 = 0; r2 < M; ++r2)
                            acc[t][r2] += xrow[r2][i * 16 + r] * wv;
                    }
                }
                continue;
            }
            uint32_t f[T][4];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                if (!twp[t]) continue;
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    f[t][q] = rdna_funnel(twp[t][run[q][0].whi], twp[t][run[q][0].wlo], run[q][0].sh);
            }
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int q = (r >> 1) & 3, j = (r & 1) + ((r >> 3) << 1);
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (!twp[t]) continue;
                    uint32_t win;
                    if (!wide)
                        win = f[t][q] >> (bits * (3 - j));
                    else if (j < 2)
                        win = j == 0 ? (f[t][q] >> bits) : f[t][q];
                    else {
                        const uint32_t fb = rdna_funnel(twp[t][run[q][1].whi], twp[t][run[q][1].wlo], run[q][1].sh);
                        win = j == 2 ? (fb >> bits) : fb;
                    }
                    const uint32_t x = rdna_hash16_lo(win);
                    const uint32_t s = rdna_bytesum(x);
                    const float wv = (float) (1024 + (int) (s & 0x3FFu)) * 0.00676727294921875f - 10.3828125f;
                    #pragma unroll
                    for (int r2 = 0; r2 < M; ++r2)
                        acc[t][r2] += xrow[r2][i * 16 + r] * wv;
                }
            }
        }
    }
    // stage the M rows through the batched kernel's 16-sub reduction, one row at a time: per (t, r2)
    // the sub sum order is unchanged
    __shared__ float red[T][16][16];
    #pragma unroll
    for (int r2 = 0; r2 < M; ++r2) {
        #pragma unroll
        for (int t = 0; t < T; ++t) red[t][sub][c] = acc[t][r2];
        __syncthreads();
        if (sub == 0) {
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const int j = blockIdx.x * T + t;
                if (j >= nj) break;
                float s = 0;
                #pragma unroll
                for (int k2 = 0; k2 < 16; ++k2) s += red[t][k2][c];
                z[((long) blockIdx.y * M + r2) * n + j * 16 + c] = s;
            }
        }
        __syncthreads();
    }
    // the fused epilogue's arrival handshake; the last block of the segment finalizes every row
    __threadfence();
    __shared__ int arrival;
    if (threadIdx.x == 0)
        arrival = (int) atomicAdd(&counters[blockIdx.x >> 1], 1u);
    __syncthreads();
    const int target = 2 * (int) gridDim.y;
    if (arrival != target - 1) return;
    __threadfence();
    if (threadIdx.x == 0) counters[blockIdx.x >> 1] = 0;
    __shared__ float b2[HAD];
    const int parts = (int) gridDim.y;
    const int seg0 = (blockIdx.x >> 1) * HAD;
    for (int r2 = 0; r2 < rows_valid; ++r2) {
        float value = 0;
        if (threadIdx.x < HAD) {
            const int idx = seg0 + threadIdx.x;
            value = z[(long) r2 * n + idx];
            for (int p = 1; p < parts; ++p) value += z[((long) p * M + r2) * n + idx];
            b2[threadIdx.x] = value;
        }
        __syncthreads();
        for (int step = 1; step < HAD; step <<= 1) {
            if (threadIdx.x < HAD && (threadIdx.x & step) == 0) {
                float a = b2[threadIdx.x], d = b2[threadIdx.x | step];
                b2[threadIdx.x] = a + d; b2[threadIdx.x | step] = a - d;
            }
            __syncthreads();
        }
        const int out_lim = n_out > 0 ? n_out : n;
        if (threadIdx.x < HAD && seg0 + (int) threadIdx.x < out_lim)
            y[(long) r2 * y_stride + seg0 + threadIdx.x] =
                b2[threadIdx.x] * 0.08838834764831845f * dh2f(svh[seg0 + threadIdx.x]);
        __syncthreads();
    }
}

}  // namespace
#else
namespace {
inline int rdna_level() { return 0; }
}  // namespace
#endif  // STRATA_WMMA_GFX11

__global__ void accum_out_kernel(const uint16_t* __restrict__ d, const float* __restrict__ weights,
                                 int n_experts, int n, uint16_t* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0;
    for (int e = 0; e < n_experts; ++e) s += weights[e] * __half2float(__ushort_as_half(d[(long)e * n + i]));
    out[i] = __half_as_ushort(__float2half_rn(s));
}

// ---- PROTOTYPE grouped small-M arm (diagnostic-only, no engine caller) ----
//
// Constraint this arm is built under: the GROUP is the blockIdx.z unit, so a trellis window is
// extracted and decoded once per (k row, output tile) and applied to every row of the group, and
// the group expert's suh/svh loads once per group - but the per-row FLOAT ARITHMETIC MUST MATCH
// gemv_batched_kernel/prescale_batched_kernel/postscale_batched_kernel EXACTLY (k-chunk
// boundaries, (i, r) FMA order, 16-sub shared reduce order, parts order, Hadamards), so a row's
// output is byte-identical to the indexed arm's on the same route order.  No activation
// quantization, no DP4A, no codebook change.  Measurements live in docs/EXL3-HIP-BENCH.md.
constexpr int SMALL_M_MAX_ROWS = 6;   // widest group the entry accepts; callers chunk larger ones

// One block per (HAD block of k, GROUP), looping the group's rows; row m of group g is route
// first+m so the prescaled activations stay ROUTE-major like the indexed arm's.
__global__ void prescale_grouped_kernel(const uint16_t* __restrict__ x, long x_stride,
                                        const Exl3Mat* __restrict__ gmats,
                                        const int* __restrict__ gfirst, const int* __restrict__ grows,
                                        float* __restrict__ xh, int k, float* __restrict__ zero, long nz,
                                        const int* input_rows) {
    __shared__ float b[HAD];
    int g = blockIdx.y, t = threadIdx.x, idx = blockIdx.x * HAD + t;
    if (zero != nullptr) {   // same ride-along zeroing as the indexed prescale, same element set
        const long stride = (long) gridDim.x * gridDim.y * HAD;
        for (long i = (long) (blockIdx.y * gridDim.x + blockIdx.x) * HAD + t; i < nz; i += stride) zero[i] = 0.0f;
    }
    const int first = gfirst[g], rows = grows[g];
    const float s = dh2f(gmats[g].suh[idx]);   // the group's one expert: the scale loads once
    for (int m = 0; m < rows; ++m) {
        const long input_row = input_rows ? input_rows[first + m] : (first + m);
        b[t] = dh2f(x[input_row * x_stride + idx]) * s;
        __syncthreads();
        for (int step = 1; step < HAD; step <<= 1) {
            if ((t & step) == 0) { float a = b[t], d = b[t | step]; b[t] = a + d; b[t | step] = a - d; }
            __syncthreads();
        }
        xh[(long) (first + m) * k + idx] = b[t] * 0.08838834764831845f;
        // End-of-row barrier: every thread's own-element read above is complete before ANY
        // thread overwrites b for the next row.  Without it the next iteration's write races
        // a slower warp's store operand read; the Hadamard's own barriers only order the
        // butterfly, not this trailing read.
        __syncthreads();
    }
}

// The grouped twin of gemv_batched_kernel: same 16x16 thread geometry, same chunking (cid over
// gridDim.y*16), same window-geometry hoist, same Partials output layout - but the trellis word is
// extracted and decoded once per (i, r, tile) and the weight multiplies every row's activation.
template <int T, int MAX_ROWS, bool Partials = false, bool Band8 = false>
__global__ void __launch_bounds__(256, 6) gemv_grouped_kernel(const float* __restrict__ xh,
                                    const Exl3Mat* __restrict__ gmats,
                                    const int* __restrict__ gfirst, const int* __restrict__ grows,
                                    const int* __restrict__ pinv, float* __restrict__ z) {
    int g = blockIdx.z;
    int c = threadIdx.x & 15, sub = threadIdx.x >> 4;
    int first = gfirst[g], rows = grows[g];
    int ki = gmats[g].ki, nj = gmats[g].nj, bits = gmats[g].bits, frac = gmats[g].frac, cb = gmats[g].cb;
    int words = 16 * bits + 8 * frac;
    int ns = gridDim.y * 16;
    int cid = blockIdx.y * 16 + sub;
    int k0 = (ki * cid) / ns, k1 = (ki * (cid + 1)) / ns;
    const uint16_t* trellis = gmats[g].trellis;
    int tt[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) tt[r] = pinv[r * 16 + c];
    const int nw = (16 * bits + 8 * frac) / 2;
    int wo[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int b0 = window_end(tt[r], bits, frac) - 16 + nw * 32;
        const int b2 = b0 + 16;
        const int i0 = b0 >> 5, i1 = (b2 - 1) >> 5;
        wo[r] = (i0 % nw) | ((i1 % nw) << 8) | (((i1 + 1) * 32 - b2) << 16);
    }
    // one hoisted row base (the indexed arm's xhe); the unrolled m offsets are compile-time strides
    const float* xrow = xh + (long) first * (ki * 16);
    float acc[T][MAX_ROWS];
    #pragma unroll
    for (int t = 0; t < T; ++t)
        #pragma unroll
        for (int m = 0; m < MAX_ROWS; ++m) acc[t][m] = 0;
    for (int i = k0; i < k1; ++i) {
        const uint32_t* twp[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            int j = blockIdx.x + t * gridDim.x;
            if constexpr (Band8)   // band8 tile address; the decode/FMA order is unchanged
                twp[t] = (j < nj) ? (const uint32_t*) (trellis + (((size_t) (j / 8) * ki + i) * 8 + j % 8) * words) : nullptr;
            else
                twp[t] = (j < nj) ? (const uint32_t*) (trellis + (long)(i * nj + j) * words) : nullptr;
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float xr[MAX_ROWS];
            #pragma unroll
            for (int m = 0; m < MAX_ROWS; ++m) {
                if constexpr (MAX_ROWS > 1) { if (m >= rows) break; }   // width 1 has no guard
                xr[m] = xrow[(long) m * (ki * 16) + i * 16 + r];
            }
            const int wgeo = wo[r];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                if (!twp[t]) continue;
                const uint64_t m2 = ((uint64_t) twp[t][wgeo & 255] << 32) | twp[t][(wgeo >> 8) & 255];
                const uint16_t win = (uint16_t) (m2 >> (wgeo >> 16));
                float wv = cb == 2 ? decode_mul1(win) : __half2float(__ushort_as_half(decode_window(cb, win)));
                #pragma unroll
                for (int m = 0; m < MAX_ROWS; ++m) {
                    if constexpr (MAX_ROWS > 1) { if (m >= rows) break; }
                    acc[t][m] += xr[m] * wv;
                }
            }
        }
    }
    // Same two-level reduction as the indexed kernel (subs in k2 order inside the block), one row
    // at a time so the shared tile stays [T][16][16] and occupancy is not taxed by MAX_ROWS.
    __shared__ float red[T][16][16];
    #pragma unroll
    for (int m = 0; m < MAX_ROWS; ++m) {
        if constexpr (MAX_ROWS > 1) { if (m >= rows) break; }
        #pragma unroll
        for (int t = 0; t < T; ++t) red[t][sub][c] = acc[t][m];
        __syncthreads();
        if (sub == 0) {
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                int j = blockIdx.x + t * gridDim.x;
                if (j >= nj) break;
                float s = 0;
                #pragma unroll
                for (int k2 = 0; k2 < 16; ++k2) s += red[t][k2][c];
                if constexpr (Partials)
                    z[((long) (first + m) * gridDim.y + blockIdx.y) * (nj * 16) + j * 16 + c] = s;
                else
                    atomicAdd(&z[(long) (first + m) * (nj * 16) + j * 16 + c], s);
            }
        }
        __syncthreads();
    }
}

// gemv_grouped_kernel's RDNA twin (the A4/A5 follow-up the ledger named): same grid, same
// (c, sub) geometry, same per-row shared reduction and Partials layout, and the same per-row
// (i, r, t) FMA ORDER as BOTH arms - the decoded weight wv depends only on (i, r, t), so the
// group's rows consume ONE run-funnel extraction and ONE hash/byte-sum decode, and each row's
// float accumulation sequence is the indexed RDNA arm's own.  Every row therefore stays
// byte-identical to both arms while the trellis bytes and the decode ALU are paid once per
// GROUP instead of once per route.  mul1 only (the packed tricks are cb == 2): the dispatcher
// keeps the scalar prototype for every other codebook, and bits <= 5 uses the single-funnel
// runs exactly like the indexed kernel.
#if defined(STRATA_WMMA_GFX11)
template <int T, int MAX_ROWS, bool Partials = false, bool Fused = false, bool FusedSilu = false,
          bool Band8 = false>
__global__ void __launch_bounds__(256, 4) gemv_grouped_rdna_kernel(const float* __restrict__ xh,
                                    const Exl3Mat* __restrict__ gmats,
                                    const int* __restrict__ gfirst, const int* __restrict__ grows,
                                    float* __restrict__ z, const uint16_t* x_raw = nullptr,
                                    long x_stride = 0, const int* input_rows = nullptr,
                                    uint16_t* out = nullptr, int* counters = nullptr,
                                    const uint16_t* x_up = nullptr) {
    static_assert(!Fused || (Partials && (T == 2 || T == 4)), "fused segments require two- or four-tile blocks");
    int g = blockIdx.z;
    int c = threadIdx.x & 15, sub = threadIdx.x >> 4;
    const int first = gfirst[g], rows = grows[g];
    const int ki = gmats[g].ki, nj = gmats[g].nj, bits = gmats[g].bits, frac = gmats[g].frac;
    const int words = 16 * bits + 8 * frac;   // a frac tile carries 16K+8 uint16 words
    const int ns = gridDim.y * 16;
    const int cid = blockIdx.y * 16 + sub;
    const int k0 = (ki * cid) / ns, k1 = (ki * (cid + 1)) / ns;
    const uint16_t* trellis = gmats[g].trellis;
    const int nw = words / 2;
    const float* xrow = xh + (long) first * (ki * 16);
    int row_stride = ki * 16;
    if constexpr (Fused) {
        // Same partition/Hadamard coverage and per-row arithmetic as indexed FUSE=3.
        // Only the transformed partition is retained, for every live row in the group.
        extern __shared__ float slices[];
        __shared__ float bfly[2][HAD];
        const int pk0 = ki * (int) blockIdx.y / (int) gridDim.y;
        const int pk1 = ki * ((int) blockIdx.y + 1) / (int) gridDim.y;
        const int hb0 = pk0 * 16 / HAD, hb1 = (pk1 * 16 + HAD - 1) / HAD;
        const int half = threadIdx.x >> 7, t = threadIdx.x & (HAD - 1);
        row_stride = (pk1 - pk0) * 16;
        for (int m = 0; m < rows; ++m) {
            const long row = input_rows ? input_rows[first + m] : first + m;
            for (int p = 0; p < (hb1 - hb0 + 1) / 2; ++p) {
                const int hb = hb0 + 2 * p + half, idx = hb * HAD + t;
                float v = 0;
                if (hb < hb1) {
                    if constexpr (FusedSilu) {
                        const float gv = dh2f(x_raw[row * x_stride + idx]);
                        const float s = gv / (1.0f + expf(-gv));
                        const uint16_t h = __half_as_ushort(__float2half_rn(s * dh2f(x_up[row * x_stride + idx])));
                        v = dh2f(h) * dh2f(gmats[g].suh[idx]);
                    } else v = dh2f(x_raw[row * x_stride + idx]) * dh2f(gmats[g].suh[idx]);
                }
                for (int step = 1; step < HAD; step <<= 1) {
                    __syncthreads();
                    bfly[half][t] = v;
                    __syncthreads();
                    const float d = bfly[half][t ^ step];
                    v = (t & step) ? d - v : v + d;
                }
                if (hb < hb1 && idx >= pk0 * 16 && idx < pk1 * 16)
                    slices[m * row_stride + idx - pk0 * 16] = v * 0.08838834764831845f;
            }
        }
        __syncthreads();
        xrow = slices - pk0 * 16;
    }
    const int t0_run = 32 * (c & 7) + 4 * (c >> 3);
    RdnaRun run[4][2];
    const bool wide = bits > 5;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int B0, Blast;   // the run's four-window span in ring bits (see the indexed twin)
        if (frac == 0) {
            B0 = (t0_run + 8 * q) * bits + bits - 16 + 256 * bits;
            Blast = B0 + 3 * bits;
        } else {
            B0 = window_end(rdna_run_first(t0_run, q), bits, 1) - 16 + nw * 32;
            Blast = window_end(rdna_run_first(t0_run, q) + 3, bits, 1) - 16 + nw * 32;
        }
        if (!wide)
            run[q][0] = rdna_span(nw, B0, Blast);
        else {
            run[q][0] = rdna_span(nw, B0, B0 + bits);
            run[q][1] = rdna_span(nw, B0 + 2 * bits, B0 + 3 * bits);
        }
    }
    float acc[T][MAX_ROWS];
    #pragma unroll
    for (int t = 0; t < T; ++t)
        #pragma unroll
        for (int m = 0; m < MAX_ROWS; ++m) acc[t][m] = 0;
    for (int i = k0; i < k1; ++i) {
        const uint32_t* twp[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            int j = Fused ? blockIdx.x * T + t : blockIdx.x + t * gridDim.x;
            if constexpr (Band8)   // band8 tile address; the run decode and per-row FMA order are unchanged
                twp[t] = (j < nj) ? (const uint32_t*) (trellis + (((size_t) (j / 8) * ki + i) * 8 + j % 8) * words) : nullptr;
            else
                twp[t] = (j < nj) ? (const uint32_t*) (trellis + (long)(i * nj + j) * words) : nullptr;
        }
        uint32_t f[T][4];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            if (!twp[t]) continue;
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                f[t][q] = rdna_funnel(twp[t][run[q][0].whi], twp[t][run[q][0].wlo], run[q][0].sh);
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float xr[MAX_ROWS];
            #pragma unroll
            for (int m = 0; m < MAX_ROWS; ++m) {
                if constexpr (MAX_ROWS > 1) { if (m >= rows) break; }
                xr[m] = xrow[(long) m * row_stride + i * 16 + r];
            }
            const int q = (r >> 1) & 3, j = (r & 1) + ((r >> 3) << 1);
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                if (!twp[t]) continue;
                uint32_t win;
                if (!wide)   // frac: the per-window S() prefix sums replace bits*(3-j)
                    win = f[t][q] >> (frac ? rdna_run_shift(rdna_run_first(t0_run, q), j, bits, frac)
                                            : bits * (3 - j));
                else if (j < 2)
                    win = j == 0 ? (f[t][q] >> bits) : f[t][q];
                else {
                    const uint32_t fb = rdna_funnel(twp[t][run[q][1].whi], twp[t][run[q][1].wlo], run[q][1].sh);
                    win = j == 2 ? (fb >> bits) : fb;
                }
                const uint32_t xw = rdna_hash16_lo(win);
                const uint32_t s = rdna_bytesum(xw);
                const float wv = (float) (1024 + (int) (s & 0x3FFu)) * 0.00676727294921875f - 10.3828125f;
                #pragma unroll
                for (int m = 0; m < MAX_ROWS; ++m) {
                    if constexpr (MAX_ROWS > 1) { if (m >= rows) break; }
                    acc[t][m] += xr[m] * wv;
                }
            }
        }
    }
    __shared__ float red[T][16][16];
    #pragma unroll
    for (int m = 0; m < MAX_ROWS; ++m) {
        if constexpr (MAX_ROWS > 1) { if (m >= rows) break; }
        #pragma unroll
        for (int t = 0; t < T; ++t) red[t][sub][c] = acc[t][m];
        __syncthreads();
        if (sub == 0) {
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                int j = Fused ? blockIdx.x * T + t : blockIdx.x + t * gridDim.x;
                if (j >= nj) break;
                float s = 0;
                #pragma unroll
                for (int k2 = 0; k2 < 16; ++k2) s += red[t][k2][c];
                if constexpr (Partials)
                    z[((long) (first + m) * gridDim.y + blockIdx.y) * (nj * 16) + j * 16 + c] = s;
                else
                    atomicAdd(&z[(long) (first + m) * (nj * 16) + j * 16 + c], s);
            }
        }
        __syncthreads();
    }
    if constexpr (Fused) {
        // All rows' partials precede one group/segment arrival. The final block
        // reduces partitions in the indexed order and publishes every live row.
        constexpr int segment_blocks = (HAD / 16) / T;
        const int segment = blockIdx.x / segment_blocks;
        __threadfence();
        __shared__ int arrival;
        if (threadIdx.x == 0)
            arrival = (int) atomicAdd(&counters[g * (nj / 8) + segment], 1u);
        __syncthreads();
        if (arrival != segment_blocks * (int) gridDim.y - 1) return;
        __threadfence();
        if (threadIdx.x == 0) counters[g * (nj / 8) + segment] = 0;
        __shared__ float b[HAD];
        const int idx = segment * HAD + threadIdx.x;
        const int n = nj * 16, parts = gridDim.y;
        for (int m = 0; m < rows; ++m) {
            if (threadIdx.x < HAD) {
                float v = z[(long) (first + m) * parts * n + idx];
                for (int p = 1; p < parts; ++p) v += z[((long) (first + m) * parts + p) * n + idx];
                b[threadIdx.x] = v;
            }
            __syncthreads();
            for (int step = 1; step < HAD; step <<= 1) {
                if (threadIdx.x < HAD && !(threadIdx.x & step)) {
                    const float a = b[threadIdx.x], d = b[threadIdx.x | step];
                    b[threadIdx.x] = a + d; b[threadIdx.x | step] = a - d;
                }
                __syncthreads();
            }
            if (threadIdx.x < HAD)
                out[(long) (first + m) * n + idx] = __half_as_ushort(__float2half_rn(
                    b[threadIdx.x] * 0.08838834764831845f * dh2f(gmats[g].svh[idx])));
            __syncthreads();
        }
    }
}
#endif  // STRATA_WMMA_GFX11

// The grouped twin of postscale_batched_kernel: parts summed in p order, then the 128-point
// Hadamard, then the group expert's svh - loaded once per group instead of per route.
__global__ void postscale_grouped_kernel(const float* __restrict__ z, const Exl3Mat* __restrict__ gmats,
                                         const int* __restrict__ gfirst, const int* __restrict__ grows,
                                         uint16_t* __restrict__ y, int n, int parts) {
#if defined(STRATA_WMMA_GFX11)
    // Wave32 zero-LDS, zero-barrier grouped postscale: 4 warps process up to 4 rows in parallel.
    const int g = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int base = blockIdx.x * HAD;
    const int first = gfirst[g], rows = grows[g];
    if (rows <= 0 || !gmats[g].svh) return;
    float svh[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) svh[i] = dh2f(gmats[g].svh[base + lane + 32 * i]);
    for (int m = wave; m < rows; m += 4) {
        const long r = first + m;
        float rv[4] = {0.f, 0.f, 0.f, 0.f};
        for (int p = 0; p < parts; ++p) {
            const float* zp = z + (r * parts + p) * n + base;
#pragma unroll
            for (int i = 0; i < 4; ++i) rv[i] += zp[lane + 32 * i];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) rv[i] = rdna_native::had32_diff(rv[i], lane);
        const float a0 = rv[0] + rv[1], a1 = rv[0] - rv[1], a2 = rv[2] + rv[3], a3 = rv[2] - rv[3];
        uint16_t* dst = y + r * n + base;
        dst[lane] = __half_as_ushort(__float2half_rn((a0 + a2) * 0.08838834764831845f * svh[0]));
        dst[lane + 32] = __half_as_ushort(__float2half_rn((a1 + a3) * 0.08838834764831845f * svh[1]));
        dst[lane + 64] = __half_as_ushort(__float2half_rn((a0 - a2) * 0.08838834764831845f * svh[2]));
        dst[lane + 96] = __half_as_ushort(__float2half_rn((a1 - a3) * 0.08838834764831845f * svh[3]));
    }
#else
    __shared__ float b[HAD];
    int g = blockIdx.y, t = threadIdx.x, idx = blockIdx.x * HAD + t;
    const int first = gfirst[g], rows = grows[g];
    if (rows <= 0 || !gmats[g].svh) return;
    const float svh = dh2f(gmats[g].svh[idx]);
    for (int m = 0; m < rows; ++m) {
        float value = z[(long) (first + m) * parts * n + idx];
        for (int p = 1; p < parts; ++p) value += z[((long) (first + m) * parts + p) * n + idx];
        b[t] = value;
        __syncthreads();
        for (int step = 1; step < HAD; step <<= 1) {
            if ((t & step) == 0) { float a = b[t], d = b[t | step]; b[t] = a + d; b[t | step] = a - d; }
            __syncthreads();
        }
        y[(long) (first + m) * n + idx] =
            __half_as_ushort(__float2half_rn(b[t] * 0.08838834764831845f * svh));
        __syncthreads();
    }
#endif
}

#if defined(STRATA_WMMA_GFX11)
// Fused gate+up postscale + exact FP16-rounded SwiGLU + 1x down prescale H128 -> d_xh (FP32).
// Eliminates two global round-trips (d_g, d_u) AND 19/20ths of down_proj's redundant SwiGLU+H128 work.
__global__ __launch_bounds__(128) void postscale_swiglu_had_grouped_kernel(
        const float* __restrict__ z_gu, int total_routes,
        const Exl3Mat* __restrict__ gmats_gate, const Exl3Mat* __restrict__ gmats_up,
        const Exl3Mat* __restrict__ gmats_down,
        const int* __restrict__ gfirst, const int* __restrict__ grows,
        float* __restrict__ d_xh, int ff, int parts) {
    const int g = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int base = blockIdx.x * HAD;
    const int first = gfirst[g], rows = grows[g];
    if (rows <= 0 || !gmats_gate[g].svh) return;
    const float* z_gate = z_gu;
    const float* z_up = z_gu + (size_t) total_routes * parts * ff;
    float svh_g[4], svh_u[4], suh_d[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = base + lane + 32 * i;
        svh_g[i] = dh2f(gmats_gate[g].svh[idx]);
        svh_u[i] = dh2f(gmats_up[g].svh[idx]);
        suh_d[i] = dh2f(gmats_down[g].suh[idx]);
    }
    auto had_sum = [&](const float* z_plane, const float (&svh)[4], long r, float (&out16_f32)[4]) {
        float rv[4] = {0.f, 0.f, 0.f, 0.f};
        for (int p = 0; p < parts; ++p) {
            const float* zp = z_plane + (r * parts + p) * ff + base;
#pragma unroll
            for (int i = 0; i < 4; ++i) rv[i] += zp[lane + 32 * i];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = rv[i];
#pragma unroll
            for (int step = 1; step < 32; step <<= 1) {
                const float d = __shfl_xor_sync(0xffffffffu, v, step);
                v = (lane & step) ? d - v : v + d;
            }
            rv[i] = v;
        }
        const float a0 = rv[0] + rv[1], a1 = rv[0] - rv[1], a2 = rv[2] + rv[3], a3 = rv[2] - rv[3];
        const float raw[4] = {
            (a0 + a2) * 0.08838834764831845f * svh[0],
            (a1 + a3) * 0.08838834764831845f * svh[1],
            (a0 - a2) * 0.08838834764831845f * svh[2],
            (a1 - a3) * 0.08838834764831845f * svh[3],
        };
#pragma unroll
        for (int i = 0; i < 4; ++i)
            out16_f32[i] = dh2f(__half_as_ushort(__float2half_rn(raw[i])));
    };
    for (int m = wave; m < rows; m += 4) {
        const long r = first + m;
        float gv[4], uv[4], dv[4];
        had_sum(z_gate, svh_g, r, gv);
        had_sum(z_up, svh_u, r, uv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = gv[i] / (1.0f + expf(-gv[i]));
            const uint16_t h = __half_as_ushort(__float2half_rn(s * uv[i]));
            float v = dh2f(h) * suh_d[i];
#pragma unroll
            for (int step = 1; step < 32; step <<= 1) {
                const float d = __shfl_xor_sync(0xffffffffu, v, step);
                v = (lane & step) ? d - v : v + d;
            }
            dv[i] = v;
        }
        const float a0 = dv[0] + dv[1], a1 = dv[0] - dv[1], a2 = dv[2] + dv[3], a3 = dv[2] - dv[3];
        float* dst = d_xh + r * ff + base;
        dst[lane] = (a0 + a2) * 0.08838834764831845f;
        dst[lane + 32] = (a1 + a3) * 0.08838834764831845f;
        dst[lane + 64] = (a0 - a2) * 0.08838834764831845f;
        dst[lane + 96] = (a1 - a3) * 0.08838834764831845f;
    }
}
#endif

}  // namespace


// Mutable MoE scratch belongs to an execution context, not to the process. Element capacities
// include the route count so a 3-expert hit partition followed by 10 misses cannot overrun scratch.
namespace {
template <typename T> struct MoeBuffer {
    T* p = nullptr;
    size_t capacity = 0;
    void reserve(size_t count) {
        if (count <= capacity) return;
        if (count > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::overflow_error("exl3 MoE workspace size overflow");
        T* next = nullptr;
        const auto status = cudaMalloc((void**) &next, count * sizeof(T));
        if (status == cudaErrorMemoryAllocation) throw Exl3WorkspaceOom();
        if (status != cudaSuccess)
            throw std::runtime_error("exl3 MoE workspace allocation failed");
        (void) cudaFree(p);
        p = next;
        capacity = count;
    }
    ~MoeBuffer() { if (p) (void) cudaFree(p); }
};
}

struct Exl3MoeWorkspace::Impl {
    int device = -1;
    Exl3TrellisLayout layout = Exl3TrellisLayout::Native;   // device-only tables' declared format
    MoeBuffer<Exl3Mat> gate, up, down;
    MoeBuffer<uint16_t> g, u, h, d;
    MoeBuffer<float> xh, z, weights, partials;
    MoeBuffer<uint16_t> xh16;   // STRATA_EXL3_RDNA=2's fp16 activation twin of xh
    MoeBuffer<int> pinv;
    MoeBuffer<int> fuse_counters;   // STRATA_EXL3_FUSE=2's per-(expert, segment) arrival counters
    MoeBuffer<uint16_t> group_x, group_weight;
    MoeBuffer<float> group_y, group_reconstruct;
    MoeBuffer<uint16_t> wmma_x;   // the gfx11 matrix-core group FFN's gathered h128 slab
    MoeBuffer<Exl3Group> expert_groups;
    // STRATA_EXL3_RECON_BATCH (C2): the batched weight-reconstruction scratch (see
    // reserve_recon_batch).  recon_slab is 2 x experts_cap F16 matrices (gate/up interleaved,
    // one per z of the fused tile kernel; down reuses region 0 after the up GEMM, stream-ordered).
    MoeBuffer<Exl3Group> recon_groups;
    MoeBuffer<uint16_t> recon_slab, recon_xpad, recon_gu, recon_h;
    MoeBuffer<float> recon_y;
    // the PROTOTYPE grouped small-M arm's route-plan buffers (diagnostic-only; see the kernels above)
    MoeBuffer<Exl3Mat> smallm_gate, smallm_up, smallm_down;
    MoeBuffer<int> smallm_first, smallm_rows;
    cublasHandle_t blas = nullptr;
    Impl() { if (cudaGetDevice(&device) != cudaSuccess) throw std::runtime_error("exl3: no CUDA device"); }
    ~Impl() { if (blas) (void) cublasDestroy(blas); }
};

Exl3MoeWorkspace::Exl3MoeWorkspace() : impl_(new Impl) {}
Exl3MoeWorkspace::~Exl3MoeWorkspace() {
    int previous = -1;
    (void) cudaGetDevice(&previous);
    (void) cudaSetDevice(impl_->device);
    delete impl_;
    if (previous != -1) (void) cudaSetDevice(previous);
}
Exl3MoeWorkspace::Impl& Exl3MoeWorkspace::implementation() { return *impl_; }

// Header contract: pure host state for the device-only descriptor entries - no allocation, no
// launch, no sync.  An unknown enum value (not Native/Band8) throws; every defined value is
// accepted because refusing here would strand a backing that legitimately declares it (the
// per-entry eligibility checks still refuse rates the kernels do not carry).
void Exl3MoeWorkspace::set_trellis_layout(Exl3TrellisLayout layout) {
    if (layout != Exl3TrellisLayout::Native && layout != Exl3TrellisLayout::Band8)
        throw std::invalid_argument("exl3: unknown trellis layout " + std::to_string((uint32_t) layout));
    impl_->layout = layout;
}
Exl3TrellisLayout Exl3MoeWorkspace::trellis_layout() const { return impl_->layout; }
void Exl3MoeWorkspace::reserve(int routes, int n_in, int n_ff, int n_out, bool indexed) {
    int device = -1;
    if (routes < 1 || n_in < 1 || n_ff < 1 || n_out < 1 ||
        cudaGetDevice(&device) != cudaSuccess || device != impl_->device)
        throw std::invalid_argument("exl3: workspace geometry/device mismatch");
    auto& w = *impl_;
    const size_t r = (size_t) routes;
    w.gate.reserve(r); w.up.reserve(r); w.down.reserve(r); w.weights.reserve(r);
    w.g.reserve(r * (size_t) n_ff); w.u.reserve(r * (size_t) n_ff); w.h.reserve(r * (size_t) n_ff);
    w.d.reserve(r * (size_t) n_out);
    w.xh.reserve(r * (size_t) std::max(n_in, n_ff));
    // xh16 / fuse_counters are allocated lazily by moe_run_experts_dev's opt-in paths only: the
    // flag-off path must keep the EXACT allocation pattern of the established code (its layout is
    // load-bearing for the concurrent-workspace parity tests).
    w.z.reserve(r * (size_t) std::max(n_ff, n_out));
    if (indexed) {
        const size_t gate_parts = ((size_t) n_in + 255) / 256;
        const size_t down_parts = ((size_t) n_ff + 255) / 256;
        w.partials.reserve(r * std::max(gate_parts * (size_t) n_ff, down_parts * (size_t) n_out));
    }
    if (!w.pinv.p) {
        w.pinv.reserve(256);
        int pinv[256]; build_pinv(pinv);
        if (cudaMemcpy(w.pinv.p, pinv, sizeof pinv, cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("exl3: permutation upload failed");
    }
}

void Exl3MoeWorkspace::reserve_runtime_scratch(int routes, int n_in, int n_ff, int n_out) {
    reserve(routes, n_in, n_ff, n_out, true);
    const int rdna = rdna_level();
    const char* v = std::getenv("STRATA_EXL3_FUSE");
    const int fuse = rdna >= 1 && v ? std::max(0, std::min(3, std::atoi(v))) : 0;
    auto& w = *impl_;
    if (rdna == 2 && fuse == 0)
        w.xh16.reserve((size_t) routes * std::max(n_in, n_ff));
    if (fuse >= 2) {
        const size_t count = (size_t) routes * ((size_t) std::max(n_ff, n_out) / 128 + 1);
        if (count > w.fuse_counters.capacity) {
            w.fuse_counters.reserve(count);
            if (cudaMemset(w.fuse_counters.p, 0, count * sizeof(int)) != cudaSuccess ||
                cudaStreamSynchronize(nullptr) != cudaSuccess)
                throw std::runtime_error("exl3: fused-epilogue setup counter zeroing failed");
        }
    }
}

// The group paths' own scratch (group_x/group_weight/group_reconstruct/group_y, and the matrix-core
// arm's wmma_x when it may run), kept OUT of reserve() so ordinary indexed callers never allocate it.
// A caller that batches many group tiles before syncing calls this once with its largest count: the
// entry points' grow-only reserves would otherwise cudaFree buffers that queued tiles still read.
void Exl3MoeWorkspace::reserve_group_scratch(int routes, int n_in, int n_ff, int n_out, bool wmma_scratch) {
    int device = -1;
    if (routes < 1 || n_in < 1 || n_ff < 1 || n_out < 1 ||
        cudaGetDevice(&device) != cudaSuccess || device != impl_->device)
        throw std::invalid_argument("exl3: workspace geometry/device mismatch");
    auto& w = *impl_;
    const size_t r = (size_t) routes, wide = (size_t) std::max(n_in, n_ff);
    w.group_x.reserve(r * (size_t) n_in);
    w.group_weight.reserve(std::max((size_t) n_in * n_ff, (size_t) n_ff * n_out));
    w.group_reconstruct.reserve(std::max((size_t) n_in * n_ff, (size_t) n_ff * n_out));
    w.group_y.reserve(r * (size_t) std::max(n_ff, n_out));
    if (wmma_scratch) w.wmma_x.reserve(r * wide);
}

void Exl3MoeWorkspace::reserve_expert_batch(int groups, int routes, int n_in, int n_ff, int n_out) {
    if (groups < 1 || groups > 32 || routes < 1 || routes > 4096)
        throw std::invalid_argument("exl3: invalid expert batch reserve geometry");
    reserve(routes, n_in, n_ff, n_out);
    reserve_group_scratch(routes, n_in, n_ff, n_out, true);
    impl_->expert_groups.reserve((size_t) groups);
}

void Exl3MoeWorkspace::reserve_recon_batch(int experts_cap, int rows_cap, int n_in, int n_ff, int n_out) {
    if (experts_cap < 1 || experts_cap > 16 || rows_cap < 16 || rows_cap > 4096 ||
        n_in < 128 || n_ff < 128 || n_out < 128 || (size_t) n_in * n_ff > (size_t) 1 << 30)
        throw std::invalid_argument("exl3: invalid recon batch reserve geometry");
    auto& w = *impl_;
    const size_t one = std::max((size_t) n_in * (size_t) n_ff, (size_t) n_ff * (size_t) n_out);
    w.recon_groups.reserve((size_t) experts_cap);
    w.recon_slab.reserve(2 * (size_t) experts_cap * one);          // gate+up interleaved; down reuses 0
    w.recon_xpad.reserve((size_t) rows_cap * (size_t) n_in);       // padded [B][M][k] F16, B*M <= rows_cap
    w.recon_y.reserve(2 * (size_t) rows_cap * (size_t) n_ff +      // gate/up GEMM outputs [2][B][M][ff]
                      (size_t) rows_cap * (size_t) n_out);         // down GEMM output [B][M][n]
    w.recon_gu.reserve(2 * (size_t) rows_cap * (size_t) n_ff);     // the rounded gate/up F16 planes
    w.recon_h.reserve((size_t) rows_cap * (size_t) n_ff);          // silu(g)*u slab
}

// The PROTOTYPE grouped small-M arm's buffers only, so a diagnostic caller can pre-reserve before
// timed/captured execution like the other arms do. Same grow-only contract as reserve().
void Exl3MoeWorkspace::reserve_small_m(int routes, int groups, int n_in, int n_ff, int n_out) {
    if (groups < 1 || groups > routes || routes < 1 || routes > 65535)
        throw std::invalid_argument("exl3: invalid small-M reserve geometry");
    reserve(routes, n_in, n_ff, n_out, true);
    auto& w = *impl_;
    const size_t gate_parts = ((size_t) n_in + 255) / 256;
    const size_t down_parts = ((size_t) n_ff + 255) / 256;
    w.partials.reserve((size_t) routes * std::max(2 * gate_parts * (size_t) n_ff, down_parts * (size_t) n_out));
    w.smallm_gate.reserve((size_t) groups); w.smallm_up.reserve((size_t) groups);
    w.smallm_down.reserve((size_t) groups);
    w.smallm_first.reserve((size_t) groups); w.smallm_rows.reserve((size_t) groups);
}

size_t Exl3MoeWorkspace::allocated_bytes() const {
    const auto& w=*impl_;
    return (w.gate.capacity+w.up.capacity+w.down.capacity)*sizeof(Exl3Mat) +
        (w.g.capacity+w.u.capacity+w.h.capacity+w.d.capacity+w.group_x.capacity+w.group_weight.capacity+w.wmma_x.capacity+w.xh16.capacity+
         w.recon_slab.capacity+w.recon_xpad.capacity+w.recon_gu.capacity+w.recon_h.capacity)*sizeof(uint16_t) +
        (w.xh.capacity+w.z.capacity+w.weights.capacity+w.partials.capacity+w.group_y.capacity+w.group_reconstruct.capacity+
         w.recon_y.capacity)*sizeof(float) +
        (w.pinv.capacity+w.fuse_counters.capacity)*sizeof(int)+w.expert_groups.capacity*sizeof(Exl3Group)+
         w.recon_groups.capacity*sizeof(Exl3Group) +
        (w.smallm_gate.capacity+w.smallm_up.capacity+w.smallm_down.capacity)*sizeof(Exl3Mat) +
        (w.smallm_first.capacity+w.smallm_rows.capacity)*sizeof(int);
}

// Capacity query for the wave arm's allocation invariant: true when every buffer the group entry
// points touch already holds `routes` rows (base arrays and group scratch, wmma_x when it may run),
// i.e. dispatching this tile cannot grow - and free - anything under queued work.
bool Exl3MoeWorkspace::group_tile_fits(int routes, int n_in, int n_ff, int n_out, bool wmma_scratch) const {
    if (routes < 1) return false;
    const auto& w = *impl_;
    const size_t r = (size_t) routes, wide = (size_t) std::max(n_in, n_ff);
    return w.gate.capacity >= r && w.up.capacity >= r && w.down.capacity >= r && w.weights.capacity >= r &&
           w.g.capacity >= r * (size_t) n_ff && w.u.capacity >= r * (size_t) n_ff &&
           w.h.capacity >= r * (size_t) n_ff && w.d.capacity >= r * (size_t) n_out &&
           w.xh.capacity >= r * wide && w.z.capacity >= r * (size_t) std::max(n_ff, n_out) &&
           w.group_x.capacity >= r * (size_t) n_in && w.group_y.capacity >= r * (size_t) std::max(n_ff, n_out) &&
           w.group_weight.capacity >= (size_t) std::max((size_t) n_in * n_ff, (size_t) n_ff * n_out) &&
           w.group_reconstruct.capacity >= (size_t) std::max((size_t) n_in * n_ff, (size_t) n_ff * n_out) &&
           (!wmma_scratch || w.wmma_x.capacity >= r * wide);
}

namespace {

// Compact the window's routes out of a DEVICE-resident slot table (one descriptor per slot per
// projection).  This is the only step a graph-side hit arm needs beyond the existing kernels: no
// host memory, no pageable upload, capture-friendly.  Slot ids are validated ON THE HOST by the
// entry below before anything launches - an invalid id throws before a kernel can run, so the
// gather itself never needs a fallback path (a wrong expert is never computed).
__global__ void gather_slot_mats_kernel(const Exl3Mat* __restrict__ table, const int* __restrict__ slots,
                                        int table_slots, Exl3Mat* __restrict__ out, int routes) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= routes) return;
    out[i] = table[slots[i]];
}

// Standalone compatibility callers get distinct scratch for each device, stream and host thread.
// The engine uses explicitly owned workspaces, whose lifetime matches its expert stream.
Exl3MoeWorkspace& fallback_moe_workspace(cudaStream_t stream) {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) throw std::runtime_error("exl3: no CUDA device");
    using Key = std::pair<int, uintptr_t>;
    static thread_local std::map<Key, std::unique_ptr<Exl3MoeWorkspace>> workspaces;
    auto& item = workspaces[{device, reinterpret_cast<uintptr_t>(stream)}];
    if (!item) item = std::make_unique<Exl3MoeWorkspace>();
    return *item;
}

// The device-only tail of the FFN: descriptors are ALREADY in device memory (uploaded by the host
// callers, or gathered from a device slot table by the graph-side entry below).  Everything from
// here on is launch-only, so a captured graph can replay it without host interaction.
template <bool Masked = false>
uint16_t* moe_run_experts_dev(Exl3Mat* d_gate, Exl3Mat* d_up, Exl3Mat* d_down, int n_experts,
                              const uint16_t* x, cudaStream_t st, Exl3MoeWorkspace& owner,
                              long x_stride, const int* input_rows, int k, int ff, int n,
                              uint16_t* direct_out = nullptr, int native_rates = 0,
                              bool band8 = false) {
    const bool native = native_rates != 0;
    auto& w = owner.implementation();
    uint16_t* d_g = w.g.p; uint16_t* d_u = w.u.p; uint16_t* d_h = w.h.p;
    uint16_t* d_d = direct_out ? direct_out : w.d.p;
    float* d_xh = w.xh.p; float* d_z = w.z.p; int* d_pinv = w.pinv.p;
    int gy_g = (k / 16 + 15) / 16; if (gy_g < 1) gy_g = 1;
    int gy_d = (ff / 16 + 15) / 16; if (gy_d < 1) gy_d = 1;
    // Indexed windows already expose route-level parallelism. An optional smaller K split
    // amortizes trellis-window setup and reduces atomics; keep the established path by default.
    if (input_rows) {
        static const int cap = [] {
            const char* value = std::getenv("STRATA_EXL3_GEMV_SPLIT");
            return value ? std::max(1, std::min(16, std::atoi(value))) : std::numeric_limits<int>::max();
        }();
        gy_g = std::min(gy_g, cap); gy_d = std::min(gy_d, cap);
    }
    // STRATA_EXL3_RDNA (gfx11 builds only): 1 = run-grouped funnel loads + packed-hash decode,
    // bit-identical to the scalar kernel; 2 = additionally fp16 weight pairs + v_dot2_f32_f16 over
    // fp16 activations (the reference engine's arithmetic).  0/absent = the established kernel.
#if defined(STRATA_WMMA_GFX11)
    const int rdna = rdna_level();
#else
    static constexpr int rdna = 0;
#endif
    // STRATA_EXL3_FUSE (indexed/Partials path, RDNA kernel on): 1 folds the prescale Hadamard
    // into the GEMV prologue (3 launches per projection -> 2, and the dead z-zeroing disappears);
    // 2 additionally folds postscale into the GEMV epilogue (-> 1 launch per projection);
    // 3 additionally folds the silu*up elementwise product into the down projection's prologue
    // (-> 3 launches per expert FFN: gate, up, down).
#if defined(STRATA_WMMA_GFX11)
    const int fuse = input_rows != nullptr && rdna >= 1 ? [] {
        const char* value = std::getenv("STRATA_EXL3_FUSE");
        return value ? std::max(0, std::min(3, std::atoi(value))) : 0;
    }() : 0;
#else
    static constexpr int fuse = 0;
#endif
    const int actual_fuse = native ? 0 : fuse;
    // lazy opt-in scratch (see reserve): xh16 only when RDNA=2 without fusion reads it, the
    // arrival counters only when the fused epilogue (FUSE >= 2) actually runs.  Growth happens on
    // the first (warm, non-captured - the slot-table contract) call only; captured replays find
    // the capacity already there, so no allocation ever happens against a spinning graph.
    uint16_t* d_xh16 = nullptr;
    int* d_counters = nullptr;
    if (rdna == 2 && fuse == 0) {
        w.xh16.reserve((size_t) n_experts * std::max(k, ff));
        d_xh16 = w.xh16.p;
    }
    if (fuse >= 2) {
        const size_t segs = std::max((size_t) ff, (size_t) n) / 128 + 1;
        if ((size_t) n_experts * segs > w.fuse_counters.capacity) {
            w.fuse_counters.reserve((size_t) n_experts * segs);
            // A default-stream memset is not ordered before these nonblocking execution
            // streams. Zero on the owning stream, including when concurrent workspaces grow.
            if (cudaMemsetAsync(w.fuse_counters.p, 0, (size_t) n_experts * segs * sizeof(int), st) != cudaSuccess)
                throw std::runtime_error("exl3: fused-epilogue counter zeroing failed");
        }
        d_counters = w.fuse_counters.p;
    }
    auto project = [&](Exl3Mat* mats, int outputs, int parts, uint16_t* out, int ki16,
                        bool is_down = false) {
#if defined(STRATA_WMMA_GFX11)
        if (native) {
            // ExLlama's occupancy-aware split (one full residency wave), not sixteen tiny
            // partitions regardless of route count. Trellis stays in our resident arena.
            const int items = (outputs / 128) * n_experts;
            const int ps = std::max(1, std::min(parts, std::min(ki16 / 8, (288 + items - 1) / items)));
            const int widest = ((ki16 / 8 + ps - 1) / ps) * 128;
            // The native core's Band8 form is the same register-prefetch decode with the band8
            // tile address (rdna_native::gemv's template); selected on the host at this launch.
            if (native_rates & 1)
                band8_dispatch(band8, [&](auto b8) {
                    constexpr bool B8 = decltype(b8)::value;
                    rdna_native::gemv<false, B8><<<dim3(outputs / 128, ps, n_experts), 256, (size_t) widest * 4, st>>>(
                        d_xh, mats, w.partials.p, ps);
                });
            if (native_rates & 2)
                band8_dispatch(band8, [&](auto b8) {
                    constexpr bool B8 = decltype(b8)::value;
                    rdna_native::gemv<true, B8><<<dim3(outputs / 128, ps, n_experts), 256, (size_t) widest * 4, st>>>(
                        d_xh, mats, w.partials.p, ps);
                });
            postscale_batched_kernel<Masked><<<dim3(outputs / HAD, n_experts), HAD, 0, st>>>(
                w.partials.p, mats, out, outputs, ps);
            return;
        }
#endif
        const dim3 grid((outputs / 16 + GEMV_T - 1) / GEMV_T, parts, n_experts);
        size_t smem = 0;
        if (fuse) {
            // dynamic shared bytes for the fused prologue: the widest PARTITION's slice, in the
            // kernel's own arithmetic (part k-range = [ki16*p/parts, ki16*(p+1)/parts) k-tiles)
            int widest = 0;
            for (int p = 0; p < parts; ++p)
                widest = std::max(widest, ((ki16 * (p + 1)) / parts - (ki16 * p) / parts) * 16);
            smem = (size_t) widest * 4;
        }
        if (input_rows) {
            // Each K partition has its own output. The Hadamard pass sums them in a fixed order,
            // so a route's result does not depend on the other slots or CUDA block scheduling.
#if defined(STRATA_WMMA_GFX11)
            if (fuse >= 2) {
                const uint16_t* xin = x;
                const uint16_t* silu_mul = nullptr;
                const long xin_stride = is_down ? (long) ff : x_stride;   // down reads the FFN slab
                if (fuse == 3 && is_down) { xin = d_g; silu_mul = d_u; }
                else if (is_down) xin = d_h;
                if (rdna == 1) {
                    if (fuse == 3 && is_down)
                        band8_dispatch(band8, [&](auto b8) {
                            constexpr bool B8 = decltype(b8)::value;
                            gemv_batched_rdna_kernel<GEMV_T, true, 1, true, true, true, Masked, B8><<<grid, 256, smem, st>>>(d_xh, d_xh16, mats, d_pinv, w.partials.p, xin, xin_stride, is_down ? nullptr : input_rows, out, d_counters, silu_mul);
                        });
                    else
                        band8_dispatch(band8, [&](auto b8) {
                            constexpr bool B8 = decltype(b8)::value;
                            gemv_batched_rdna_kernel<GEMV_T, true, 1, true, true, false, Masked, B8><<<grid, 256, smem, st>>>(d_xh, d_xh16, mats, d_pinv, w.partials.p, xin, xin_stride, is_down ? nullptr : input_rows, out, d_counters);
                        });
                } else {
                    if (fuse == 3 && is_down)
                        band8_dispatch(band8, [&](auto b8) {
                            constexpr bool B8 = decltype(b8)::value;
                            gemv_batched_rdna_kernel<GEMV_T, true, 2, true, true, true, Masked, B8><<<grid, 256, smem, st>>>(d_xh, d_xh16, mats, d_pinv, w.partials.p, xin, xin_stride, is_down ? nullptr : input_rows, out, d_counters, silu_mul);
                        });
                    else
                        band8_dispatch(band8, [&](auto b8) {
                            constexpr bool B8 = decltype(b8)::value;
                            gemv_batched_rdna_kernel<GEMV_T, true, 2, true, true, false, Masked, B8><<<grid, 256, smem, st>>>(d_xh, d_xh16, mats, d_pinv, w.partials.p, xin, xin_stride, is_down ? nullptr : input_rows, out, d_counters);
                        });
                }
                return;   // the epilogue already wrote `out`
            }
            if (fuse == 1) {
                const uint16_t* xin = is_down ? d_h : x;
                const long xin_stride = is_down ? (long) ff : x_stride;
                if (rdna == 1)
                    band8_dispatch(band8, [&](auto b8) {
                        constexpr bool B8 = decltype(b8)::value;
                        gemv_batched_rdna_kernel<GEMV_T, true, 1, true, false, false, Masked, B8><<<grid, 256, smem, st>>>(d_xh, d_xh16, mats, d_pinv, w.partials.p, xin, xin_stride, is_down ? nullptr : input_rows);
                    });
                else
                    band8_dispatch(band8, [&](auto b8) {
                        constexpr bool B8 = decltype(b8)::value;
                        gemv_batched_rdna_kernel<GEMV_T, true, 2, true, false, false, Masked, B8><<<grid, 256, smem, st>>>(d_xh, d_xh16, mats, d_pinv, w.partials.p, xin, xin_stride, is_down ? nullptr : input_rows);
                    });
            } else if (rdna == 1)
                band8_dispatch(band8, [&](auto b8) {
                    constexpr bool B8 = decltype(b8)::value;
                    gemv_batched_rdna_kernel<GEMV_T, true, 1, false, false, false, Masked, B8><<<grid, 256, 0, st>>>(d_xh, d_xh16, mats, d_pinv, w.partials.p);
                });
            else if (rdna == 2)
                band8_dispatch(band8, [&](auto b8) {
                    constexpr bool B8 = decltype(b8)::value;
                    gemv_batched_rdna_kernel<GEMV_T, true, 2, false, false, false, Masked, B8><<<grid, 256, 0, st>>>(d_xh, d_xh16, mats, d_pinv, w.partials.p);
                });
            else
#endif
            band8_dispatch(band8, [&](auto b8) {
                constexpr bool B8 = decltype(b8)::value;
                gemv_batched_kernel<GEMV_T, true, Masked, B8><<<grid, 256, 0, st>>>(d_xh, mats, d_pinv, w.partials.p);
            });
            postscale_batched_kernel<Masked><<<dim3(outputs / HAD, n_experts), HAD, 0, st>>>(w.partials.p, mats, out, outputs, parts);
        } else {
#if defined(STRATA_WMMA_GFX11)
            if (rdna == 1)
                band8_dispatch(band8, [&](auto b8) {
                    constexpr bool B8 = decltype(b8)::value;
                    gemv_batched_rdna_kernel<GEMV_T, false, 1, false, false, false, false, B8><<<grid, 256, 0, st>>>(d_xh, d_xh16, mats, d_pinv, d_z);
                });
            else if (rdna == 2)
                band8_dispatch(band8, [&](auto b8) {
                    constexpr bool B8 = decltype(b8)::value;
                    gemv_batched_rdna_kernel<GEMV_T, false, 2, false, false, false, false, B8><<<grid, 256, 0, st>>>(d_xh, d_xh16, mats, d_pinv, d_z);
                });
            else
#endif
            band8_dispatch(band8, [&](auto b8) {
                constexpr bool B8 = decltype(b8)::value;
                gemv_batched_kernel<GEMV_T, false, false, B8><<<grid, 256, 0, st>>>(d_xh, mats, d_pinv, d_z);
            });
            postscale_batched_kernel<<<dim3(outputs / HAD, n_experts), HAD, 0, st>>>(d_z, mats, out, outputs);
        }
    };
    auto prescale = [&](const uint16_t* xin, long stride, Exl3Mat* mats, int kk, long nz,
                        const int* rows) {
        if (actual_fuse) return;   // the GEMV prologue Hadamards its own slice
        // the DOWN projection reads the route-major FFN slab: no token gather there (the
        // established code passes no input_rows on that call - keep that byte-for-byte)
        prescale_batched_kernel<Masked><<<dim3(kk / HAD, n_experts), HAD, 0, st>>>(xin, stride, mats, d_xh, kk, d_z, nz, rows, d_xh16);
    };
    prescale(x, x_stride, d_gate, k, (long) n_experts * ff, input_rows);
    project(d_gate, ff, gy_g, d_g, k / 16);
    prescale(x, x_stride, d_up, k, (long) n_experts * ff, input_rows);
    project(d_up, ff, gy_g, d_u, k / 16);
    if (actual_fuse != 3) {
        long tot = (long)n_experts * ff;
        silu_batched_kernel<Masked><<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(d_g, d_u, d_h, tot, d_gate, ff);
    }
    prescale(d_h, ff, d_down, ff, (long) n_experts * n, nullptr);
    project(d_down, n, gy_d, d_d, ff / 16, true);
    return d_d;
}

uint16_t* moe_run_experts(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down, int n_experts,
                          const uint16_t* x, cudaStream_t st, Exl3MoeWorkspace* workspace,
                          long x_stride = 0, const int* input_rows = nullptr,
                          const Exl3MoeDevicePlan* plan = nullptr, uint16_t* direct_out = nullptr) {
    if (!gate || !up || !down || !x || n_experts <= 0 || n_experts > 65535)
        throw std::invalid_argument("exl3: invalid FFN arguments");
    if (plan && (!plan->gate || !plan->up || !plan->down))
        throw std::invalid_argument("exl3: invalid indexed FFN device plan");
    for (int e = 0; e < n_experts; ++e) {
        for (const Exl3Mat* m : {&gate[e], &up[e], &down[e]})
            if (!m->trellis || !m->suh || !m->svh || m->ki <= 0 || m->ki > INT32_MAX / 16 ||
                m->nj <= 0 || m->nj > INT32_MAX / 16 || m->ki % 8 || m->nj % 8 ||
                m->bits < 1 || m->bits > 8 || (m->bits == 8 && m->frac != 0) || m->cb < 0 || m->cb > 2)
                throw std::invalid_argument("exl3: invalid FFN matrix geometry");
        if (gate[e].ki != gate[0].ki || gate[e].nj != gate[0].nj || up[e].ki != gate[0].ki ||
            up[e].nj != gate[0].nj || down[e].ki != gate[0].nj || down[e].nj != down[0].nj)
            throw std::invalid_argument("exl3: mixed FFN dimensions");
    }
    // Physical layout: every projection of every expert must declare the SAME tag (mixed tags
    // throw before anything is uploaded or launched).  A Band8 tag additionally requires the
    // verified band8 rates - cb=mul1 K2/K2.5/K3/K4 - which band8_matrix_valid refuses loudly
    // instead of letting packed bytes reach a native-layout reader.  All-Native calls keep the
    // established dispatch byte-for-byte.
    const Exl3TrellisLayout layout = checked_uniform_layout(gate, up, down, n_experts, "FFN");
    const bool band8 = layout == Exl3TrellisLayout::Band8;
    if (band8)
        for (int e = 0; e < n_experts; ++e)
            for (const Exl3Mat* m : {&gate[e], &up[e], &down[e]})
                if (!band8_matrix_valid(*m))
                    throw std::invalid_argument(
                        "exl3: Band8 FFN weights need cb=mul1 K2/K2.5/K3/K4 at 128-multiple dims");
#if defined(STRATA_WMMA_GFX11)
    // The RDNA decode twins (STRATA_EXL3_RDNA, opt-in) decode RUNS of consecutive windows through
    // one funnel: the run geometry now carries the alternating KA/KA+1-bit steps of a half-integer
    // bitrate (window_end-anchored spans, S()-prefix-sum shifts), so frac tiles up to K 4.5 run
    // the twins. KA >= 5 frac windows can exceed the single funnel's 32 bits (the integer form
    // switches to two pair funnels at bits 6; the frac twin has no such form) - reject those
    // loudly instead of decoding garbage; the established scalar kernel handles every frac.
    if (rdna_level() >= 1)
        for (int e = 0; e < n_experts; ++e)
            for (const Exl3Mat* m : {&gate[e], &up[e], &down[e]})
                if (m->frac != 0 && (m->bits > 4 || m->cb != 2))
                    throw std::invalid_argument(
                        "exl3: STRATA_EXL3_RDNA decodes half-integer bitrates up to K 4.5 (mul1); "
                        "unset it for wider frac tiles");
#endif
    const int k = gate[0].ki * 16;
    const int ff = gate[0].nj * 16;
    const int n = down[0].nj * 16;
    auto& owner = workspace ? *workspace : fallback_moe_workspace(st);
    owner.reserve(n_experts, k, ff, n, input_rows != nullptr);
    auto& w = owner.implementation();
    Exl3Mat* d_gate = plan ? const_cast<Exl3Mat*>(plan->gate) : w.gate.p;
    Exl3Mat* d_up = plan ? const_cast<Exl3Mat*>(plan->up) : w.up.p;
    Exl3Mat* d_down = plan ? const_cast<Exl3Mat*>(plan->down) : w.down.p;
    const size_t msz = (size_t) n_experts * sizeof(Exl3Mat);
    // checked: a failed descriptor upload must surface rather than leave the kernels reading
    // stale descriptors
    if (!plan && (cudaMemcpyAsync(d_gate, gate, msz, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(d_up, up, msz, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(d_down, down, msz, cudaMemcpyHostToDevice, st) != cudaSuccess)) {
        (void) cudaGetLastError();
        throw std::runtime_error("exl3: descriptor upload failed");
    }
    bool native = false;
    int native_rates = 0;
#if defined(STRATA_WMMA_GFX11)
    static const bool native_on = [] {
        const char* e = std::getenv("STRATA_EXL3_RDNA_NATIVE"); return e && e[0] == '1';
    }();
    native = native_on && input_rows != nullptr;
    for (int e = 0; native && e < n_experts; ++e)
        for (const Exl3Mat* m : {&gate[e], &up[e], &down[e]}) {
            native = native && m->bits == 2 && m->cb == 2;
            native_rates |= m->frac ? 2 : 1;
        }
    if (native) {
        static const bool announced = [] {
            std::fprintf(stderr, "exl3: native RDNA3 K2/K2.5 indexed GEMV (register prefetch, dot2, adaptive splits)\n");
            return true;
        }();
        (void) announced;
    }
#endif
    return moe_run_experts_dev(d_gate, d_up, d_down, n_experts, x, st, owner,
                              x_stride, input_rows, k, ff, n, direct_out, native ? native_rates : 0,
                              band8);
}

}  // namespace

void exl3_moe_ffn(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down, const float* weights,
                  int n_experts, const uint16_t* x, uint16_t* out, void* stream, Exl3MoeWorkspace* workspace) {
    if (n_experts <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    const int n = down[0].nj * 16;
    uint16_t* d_d = moe_run_experts(gate, up, down, n_experts, x, st, workspace);
    auto& w = (workspace ? *workspace : fallback_moe_workspace(st)).implementation();
    float* d_weights = w.weights.p;
    (void)cudaMemcpyAsync(d_weights, weights, (size_t)n_experts * 4, cudaMemcpyHostToDevice, st);
    // one kernel, not two: the accumulator's f32 buffer is never read by anything else
    accum_out_kernel<<<(n + 255) / 256, 256, 0, st>>>(d_d, d_weights, n_experts, n, out);
}

void exl3_moe_rows_part(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down, int k, const uint16_t* x,
                        uint16_t* out, void* stream, Exl3MoeWorkspace* workspace) {
    if (k <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    const int n = down[0].nj * 16;
    uint16_t* d_d = moe_run_experts(gate, up, down, k, x, st, workspace);
    (void) cudaMemcpyAsync(out, d_d, (size_t)k * n * 2, cudaMemcpyDeviceToDevice, st);
}

void exl3_moe_rows_slot_table(const Exl3Mat* d_gate_table, const Exl3Mat* d_up_table, const Exl3Mat* d_down_table,
                              int table_slots, const int* d_slot_of_route, int routes, int n_in, int n_ff, int n_out,
                              const uint16_t* x, const int* input_rows, uint16_t* out, void* stream,
                              Exl3MoeWorkspace& workspace) {
    if (!d_gate_table || !d_up_table || !d_down_table || !d_slot_of_route || !x || !input_rows || !out ||
        table_slots <= 0 || routes <= 0 || routes > 65535 ||
        n_in <= 0 || n_in % 128 || n_ff <= 0 || n_ff % 128 || n_out <= 0 || n_out % 128)
        throw std::invalid_argument("exl3: invalid slot-table FFN arguments");
    const auto st = (cudaStream_t) stream;
    // Validate the slot ids on the host BEFORE anything launches: an id outside
    // [0, table_slots) throws here (no kernel runs, nothing computes a wrong expert, no device
    // error state).  Inside stream capture a sync is illegal - the caller validates on a warm,
    // non-captured call first (the contract in the header says so).
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &capturing) != cudaSuccess) capturing = cudaStreamCaptureStatusActive;
    if (capturing == cudaStreamCaptureStatusNone) {
        std::vector<int> ids((size_t) routes);
        if (cudaMemcpyAsync(ids.data(), d_slot_of_route, (size_t) routes * sizeof(int), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess)
            throw std::runtime_error("exl3: slot-table FFN: slot id readback failed");
        for (int r = 0; r < routes; ++r)
            if (ids[(size_t) r] < 0 || ids[(size_t) r] >= table_slots)
                throw std::runtime_error("exl3: slot-table FFN: invalid slot id " + std::to_string(ids[(size_t) r]) +
                                         " at route " + std::to_string(r));
    }
    workspace.reserve(routes, n_in, n_ff, n_out, true);
    auto& w = workspace.implementation();
    const unsigned gb = (unsigned) ((routes + 63) / 64);
    gather_slot_mats_kernel<<<gb, 64, 0, st>>>(d_gate_table, d_slot_of_route, table_slots, w.gate.p, routes);
    gather_slot_mats_kernel<<<gb, 64, 0, st>>>(d_up_table, d_slot_of_route, table_slots, w.up.p, routes);
    gather_slot_mats_kernel<<<gb, 64, 0, st>>>(d_down_table, d_slot_of_route, table_slots, w.down.p, routes);
    // x is the dense window token buffer [tokens, n_in]: the gather stride is the row pitch n_in
    // (the host callers pass the same value as x_stride).  The slot tables are DEVICE-resident,
    // so the physical layout is the workspace's declared mode, not a per-call descriptor read.
    uint16_t* rows = moe_run_experts_dev(w.gate.p, w.up.p, w.down.p, routes, x, st, workspace, (long) n_in,
                                         input_rows, n_in, n_ff, n_out, nullptr, 0,
                                         w.layout == Exl3TrellisLayout::Band8);
    if (cudaMemcpyAsync(out, rows, (size_t) routes * n_out * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess)
        throw std::runtime_error("exl3: slot-table FFN output copy failed");
}

void exl3_moe_rows_indexed(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down, int routes,
                           const uint16_t* x, const int* input_rows, uint16_t* out, void* stream,
                           Exl3MoeWorkspace& workspace) {
    if (routes == 0) return;
    if (routes < 0 || routes > 65535 || !gate || !up || !down || !x || !input_rows || !out)
        throw std::invalid_argument("exl3: invalid indexed FFN arguments");
    const auto st = (cudaStream_t) stream;
    uint16_t* rows = moe_run_experts(gate, up, down, routes, x, st, &workspace,
                                     (long) gate[0].ki * 16, input_rows);
    if (cudaMemcpyAsync(out, rows, (size_t) routes * down[0].nj * 16 * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess)
        throw std::runtime_error("exl3: indexed FFN output copy failed");
}

void exl3_moe_rows_indexed_device_plan(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                            int routes, const uint16_t* x, const int* input_rows, uint16_t* out,
                            const Exl3MoeDevicePlan& plan, void* stream, Exl3MoeWorkspace& workspace) {
    if (routes == 0) return;
    if (!input_rows || !out) throw std::invalid_argument("exl3: invalid indexed device-plan output/rows");
    (void) moe_run_experts(gate, up, down, routes, x, (cudaStream_t)stream, &workspace,
                           gate ? (long)gate[0].ki * 16 : 0, input_rows, &plan, out);
}

const uint16_t* exl3_moe_rows_masked(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                          int routes, int n_in, int n_ff, int n_out, const uint16_t* x,
                          const int* input_rows, void* stream,
                          Exl3MoeWorkspace& workspace, int native_rates) {
#if !defined(STRATA_WMMA_GFX11)
    native_rates = 0;
#endif
    // No reserve, readback or synchronization here: all storage belongs to the graph owner.
    // The descriptors are DEVICE-resident, so the physical layout comes from the workspace's
    // declared mode (set once by the table owner; the set_trellis_layout contract) - it is not
    // read back per call.
    return moe_run_experts_dev<true>(const_cast<Exl3Mat*>(gate), const_cast<Exl3Mat*>(up),
        const_cast<Exl3Mat*>(down), routes, x, (cudaStream_t) stream, workspace,
        n_in, input_rows, n_in, n_ff, n_out, nullptr, native_rates,
        workspace.implementation().layout == Exl3TrellisLayout::Band8);
}

namespace {

// ---- native grouped admission + k-partition planning (HOST-ONLY; one shared source for
// admission in moe_rows_grouped_impl and dispatch in moe_run_experts_grouped_dev so the
// two can never diverge).  Everything here is pure scalar logic over descriptor FIELDS -
// no pointer is dereferenced, nothing launches - so a malformed plan decision costs
// nothing and cannot touch memory.  64-bit arithmetic throughout: outputs/128 * groups
// and ki*16*width*2 stay in range for any descriptor the generic validation admits, and
// the safeguard costs nothing.
// The LDS budget keeps the repo's fused-arm 40 KiB ceiling (the scalar twin's own gate)
// minus the fused prologue's 1 KiB static butterfly; gfx1100 gives a CU 64 KiB of LDS,
// so the budget sits strictly inside the hardware limit without an opt-in attribute.
constexpr int64_t kNativeGroupedLdsBudget = 40 * 1024;
constexpr int64_t kNativeGroupedStaticFused = 1024;

int64_t native_grouped_widest(int64_t ki, int64_t ps) {   // fp16 elements, widest partition
    int64_t widest = 0;
    for (int64_t i = 0; i < ps; ++i)
        widest = std::max(widest, (ki * (i + 1)) / ps - (ki * i) / ps);
    return widest * 16;
}

// STRATA_EXL3_GEMV_SPLIT, read per call (the plan's caps must follow the env the caller
// sees; the ESTABLISHED arm keeps its own process-lifetime static read untouched).
int64_t native_gemv_split_cap() {
    const char* value = std::getenv("STRATA_EXL3_GEMV_SPLIT");
    return value ? std::max<int64_t>(1, std::min<int64_t>(16, std::atoi(value)))
                 : std::numeric_limits<int64_t>::max();
}

// Smallest parts count at or above the indexed-native occupancy heuristic whose widest
// fp16 slice fits the budget; 0 when even parts_cap cannot (the caller must then keep the
// established arm - an infeasible shape is REFUSED, never launched).
int64_t native_grouped_parts(int64_t outputs, int64_t parts_cap, int64_t ki, int64_t width,
                             int64_t groups, int64_t static_smem) {
    if (parts_cap < 1 || ki < 1 || width < 1 || groups < 1 || outputs < 128) return 0;
    const int64_t items = (outputs / 128) * groups;
    int64_t heuristic = std::min<int64_t>({parts_cap, ki / 8, (288 + items - 1) / items});
    const int64_t budget = kNativeGroupedLdsBudget - static_smem;
    for (int64_t ps = std::max<int64_t>(1, heuristic); ps <= parts_cap; ++ps)
        if (native_grouped_widest(ki, ps) * width * 2 <= budget) return ps;
    return 0;
}

// Device tail of the prototype grouped FFN.  Constraint: same launch cadence and the same
// ROUTE-major scratch layout as moe_run_experts_dev's indexed arm (prescale -> gemv -> postscale
// -> silu -> down), so the two arms are drop-in comparable on one route order.  d_g* are
// per-GROUP descriptors resident on the device; d_gfirst/d_grows are the per-group route table.
// `max_rows` is the window's LARGEST group (host-validated) and picks the GEMV instantiation,
// so only windows that really hold m-row groups pay the wider accumulators.
// ps_g/ps_u/ps_d are the ALREADY-VALIDATED partition counts from exl3_native_grouped_plan
// (0 together with the matching rate = this projection keeps the established kernels).
template <bool Band8 = false>
uint16_t* moe_run_experts_grouped_dev(const Exl3Mat* d_gate, const Exl3Mat* d_up, const Exl3Mat* d_down,
                                      const int* d_gfirst, const int* d_grows, int groups, int routes,
                                      int max_rows, const uint16_t* x, cudaStream_t st, Exl3MoeWorkspace& owner,
                                      long x_stride, const int* input_rows, int k, int ff, int n, int cb,
                                      bool fused, uint16_t* direct_out = nullptr,
                                      int rate_g = 0, int rate_u = 0, int rate_d = 0,
                                      int ps_g = 0, int ps_u = 0, int ps_d = 0) {
    auto& w = owner.implementation();
    uint16_t* d_g = w.g.p; uint16_t* d_u = w.u.p; uint16_t* d_h = w.h.p;
    uint16_t* d_d = direct_out ? direct_out : w.d.p;
    float* d_xh = w.xh.p; float* d_z = w.z.p; int* d_pinv = w.pinv.p;
    int gy_g = (k / 16 + 15) / 16; if (gy_g < 1) gy_g = 1;
    int gy_d = (ff / 16 + 15) / 16; if (gy_d < 1) gy_d = 1;
    // Same optional K split as the indexed arm (STRATA_EXL3_GEMV_SPLIT): the default is uncapped,
    // and the two arms must be configured identically for a like-for-like comparison.
    static const int cap = [] {
        const char* value = std::getenv("STRATA_EXL3_GEMV_SPLIT");
        return value ? std::max(1, std::min(16, std::atoi(value))) : std::numeric_limits<int>::max();
    }();
    gy_g = std::min(gy_g, cap); gy_d = std::min(gy_d, cap);
#if defined(STRATA_WMMA_GFX11)
    // STRATA_EXL3_NATIVE_GROUPED=1 (default off; moe_rows_grouped_impl admits only K2/K2.5
    // mul1 groups of <= 4 rows plus the integer K3/K4 mul1 tiles under the gfx11 native
    // stack): the grouped GEMV runs
    // rdna_native::gemv_grouped - the indexed native kernel's packed mul1 decode + fdot2 +
    // register-prefetch core on the GROUP descriptors, so the trellis words load and the
    // weight pairs decode once per group and each live row consumes them with native dot2
    // arithmetic.  NOT byte-identical to the scalar/RDNA grouped twin (different FMA order
    // by design); parity against the CPU oracle is measured in exl3_moe_multi_parity.  The
    // fp16 activation slices (2 bytes/elem) keep the 40 KB LDS ceiling at the real geometry
    // with parts = 1; parts otherwise follows the indexed native occupancy split and stays
    // within gy so the Partials buffer keeps the indexed reserve bound.  Mixed-rate windows
    // launch the <false> and <true> frac instantiations together; each returns before any
    // shared state for the groups that are not its rate.
    if (rate_g | rate_u | rate_d) {
        static const bool announced = [] {
            std::fprintf(stderr, "exl3: native RDNA3 grouped GEMV (packed mul1 decode + fdot2, one decode per group)\n");
            return true;
        }();
        (void) announced;
        const int width = max_rows <= 2 ? max_rows : 4;
        // ps_* arrived validated from exl3_native_grouped_plan: a nonzero rate always has a
        // nonzero ps that fits the LDS budget (admission refused otherwise), so the launches
        // below are feasible by construction - the smem value recomputed here is the same
        // native_grouped_widest the plan validated.
        if (fused) {
            static const bool dual_gu_on = [] {
                const char* e = std::getenv("STRATA_EXL3_DUAL_GU");
                return !(e && e[0] == '0');
            }();
            const size_t gu_part_need = 2 * (size_t) routes * (size_t) ps_g * (size_t) ff;
            if (dual_gu_on && ps_g == ps_u && w.partials.capacity >= gu_part_need &&
                w.xh.capacity >= (size_t) routes * (size_t) ff) {
                // 4-launch dual (gate|up) chain:
                //   1. gemv_grouped<DualGU=true> over 2*groups (2x CU occupancy on narrow ff=640)
                //   2. postscale_swiglu_had_grouped_kernel (gate+up H128 + SwiGLU + 1x down H128 -> d_xh)
                //   3. gemv_grouped<Fused=false> on down reading pre-Hadamarded d_xh
                //   4. postscale_grouped_kernel -> d_d
                const int rate_gu = rate_g | rate_u;
                const size_t smem_gu = (size_t) native_grouped_widest(k / 16, ps_g) * width * 2;
                const dim3 grid_gu(ff / 128, ps_g, 2 * groups);
                auto launch_gu = [&](auto r_tag, auto f_tag, auto kb_tag) {
                    constexpr int R = decltype(r_tag)::value;
                    constexpr bool F = decltype(f_tag)::value;
                    constexpr int KB = decltype(kb_tag)::value;
                    rdna_native::gemv_grouped<F, R, true, false, KB, Band8, true><<<grid_gu, 256, smem_gu, st>>>(
                        nullptr, d_gate, d_gfirst, d_grows, w.partials.p, x, x_stride, input_rows,
                        nullptr, d_up, routes);
                };
                auto by_rate_gu = [&](auto r_tag) {
                    if (rate_gu & 1) launch_gu(r_tag, std::false_type{}, std::integral_constant<int, 2>{});
                    if (rate_gu & 2) launch_gu(r_tag, std::true_type{}, std::integral_constant<int, 2>{});
                    if (rate_gu & 4) launch_gu(r_tag, std::false_type{}, std::integral_constant<int, 3>{});
                    if (rate_gu & 8) launch_gu(r_tag, std::false_type{}, std::integral_constant<int, 4>{});
                    if (rate_gu & 16) launch_gu(r_tag, std::false_type{}, std::integral_constant<int, 5>{});
                    if (rate_gu & 32) launch_gu(r_tag, std::true_type{}, std::integral_constant<int, 3>{});
                    if (rate_gu & 64) launch_gu(r_tag, std::true_type{}, std::integral_constant<int, 4>{});
                };
                if (width == 1) by_rate_gu(std::integral_constant<int, 1>{});
                else if (width == 2) by_rate_gu(std::integral_constant<int, 2>{});
                else by_rate_gu(std::integral_constant<int, 4>{});

                postscale_swiglu_had_grouped_kernel<<<dim3(ff / HAD, groups), HAD, 0, st>>>(
                    w.partials.p, routes, d_gate, d_up, d_down, d_gfirst, d_grows, d_xh, ff, ps_g);

                const size_t smem_d = (size_t) native_grouped_widest(ff / 16, ps_d) * width * 2;
                const dim3 grid_d(n / 128, ps_d, groups);
                auto launch_d = [&](auto r_tag, auto f_tag, auto kb_tag) {
                    constexpr int R = decltype(r_tag)::value;
                    constexpr bool F = decltype(f_tag)::value;
                    constexpr int KB = decltype(kb_tag)::value;
                    rdna_native::gemv_grouped<F, R, false, false, KB, Band8><<<grid_d, 256, smem_d, st>>>(
                        d_xh, d_down, d_gfirst, d_grows, w.partials.p);
                };
                auto by_rate_d = [&](auto r_tag) {
                    if (rate_d & 1) launch_d(r_tag, std::false_type{}, std::integral_constant<int, 2>{});
                    if (rate_d & 2) launch_d(r_tag, std::true_type{}, std::integral_constant<int, 2>{});
                    if (rate_d & 4) launch_d(r_tag, std::false_type{}, std::integral_constant<int, 3>{});
                    if (rate_d & 8) launch_d(r_tag, std::false_type{}, std::integral_constant<int, 4>{});
                    if (rate_d & 16) launch_d(r_tag, std::false_type{}, std::integral_constant<int, 5>{});
                    if (rate_d & 32) launch_d(r_tag, std::true_type{}, std::integral_constant<int, 3>{});
                    if (rate_d & 64) launch_d(r_tag, std::true_type{}, std::integral_constant<int, 4>{});
                };
                if (width == 1) by_rate_d(std::integral_constant<int, 1>{});
                else if (width == 2) by_rate_d(std::integral_constant<int, 2>{});
                else by_rate_d(std::integral_constant<int, 4>{});

                postscale_grouped_kernel<<<dim3(n / HAD, groups), HAD, 0, st>>>(
                    w.partials.p, d_down, d_gfirst, d_grows, d_d, n, ps_d);
                return d_d;
            }

            auto project = [&](const Exl3Mat* mats, int outputs, int ps, int rate, int ki,
                               const uint16_t* xin, long xin_stride, const int* xrows,
                               uint16_t* out16, const uint16_t* silu_mul) {
                const size_t smem = (size_t) native_grouped_widest(ki, ps) * width * 2;
                const dim3 grid(outputs / 128, ps, groups);
                auto launch = [&](auto r_tag, auto f_tag, auto s_tag, auto kb_tag) {
                    constexpr int R = decltype(r_tag)::value;
                    constexpr bool F = decltype(f_tag)::value;
                    constexpr bool S = decltype(s_tag)::value;
                    constexpr int KB = decltype(kb_tag)::value;
                    rdna_native::gemv_grouped<F, R, true, S, KB, Band8><<<grid, 256, smem, st>>>(
                        nullptr, mats, d_gfirst, d_grows, w.partials.p, xin, xin_stride, xrows, silu_mul);
                };
                auto by_silu = [&](auto r_tag, auto f_tag, auto kb_tag) {
                    if (silu_mul) launch(r_tag, f_tag, std::true_type{}, kb_tag);
                    else launch(r_tag, f_tag, std::false_type{}, kb_tag);
                };
                auto by_rate = [&](auto r_tag) {
                    if (rate & 1) by_silu(r_tag, std::false_type{}, std::integral_constant<int, 2>{});
                    if (rate & 2) by_silu(r_tag, std::true_type{}, std::integral_constant<int, 2>{});
                    if (rate & 4) by_silu(r_tag, std::false_type{}, std::integral_constant<int, 3>{});
                    if (rate & 8) by_silu(r_tag, std::false_type{}, std::integral_constant<int, 4>{});
                    if (rate & 16) by_silu(r_tag, std::false_type{}, std::integral_constant<int, 5>{});
                    if (rate & 32) by_silu(r_tag, std::true_type{}, std::integral_constant<int, 3>{});
                    if (rate & 64) by_silu(r_tag, std::true_type{}, std::integral_constant<int, 4>{});
                };
                if (width == 1) by_rate(std::integral_constant<int, 1>{});
                else if (width == 2) by_rate(std::integral_constant<int, 2>{});
                else by_rate(std::integral_constant<int, 4>{});
                postscale_grouped_kernel<<<dim3(outputs / HAD, groups), HAD, 0, st>>>(
                    w.partials.p, mats, d_gfirst, d_grows, out16, outputs, ps);
            };
            project(d_gate, ff, ps_g, rate_g, k / 16, x, x_stride, input_rows, d_g, nullptr);
            project(d_up, ff, ps_u, rate_u, k / 16, x, x_stride, input_rows, d_u, nullptr);
            project(d_down, n, ps_d, rate_d, ff / 16, d_g, ff, nullptr, d_d, d_u);
            return d_d;
        }
        auto project = [&](const Exl3Mat* mats, int outputs, int ps, int rate, int ki,
                           uint16_t* out16) {
            const size_t smem = (size_t) native_grouped_widest(ki, ps) * width * 2;
            const dim3 grid(outputs / 128, ps, groups);
            auto launch = [&](auto r_tag, auto f_tag, auto kb_tag) {
                constexpr int R = decltype(r_tag)::value;
                constexpr bool F = decltype(f_tag)::value;
                constexpr int KB = decltype(kb_tag)::value;
                rdna_native::gemv_grouped<F, R, false, false, KB, Band8><<<grid, 256, smem, st>>>(
                    d_xh, mats, d_gfirst, d_grows, w.partials.p);
            };
            if (rate & 1) {
                if (width == 1) launch(std::integral_constant<int, 1>{}, std::false_type{}, std::integral_constant<int, 2>{});
                else if (width == 2) launch(std::integral_constant<int, 2>{}, std::false_type{}, std::integral_constant<int, 2>{});
                else launch(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 2>{});
            }
            if (rate & 2) {
                if (width == 1) launch(std::integral_constant<int, 1>{}, std::true_type{}, std::integral_constant<int, 2>{});
                else if (width == 2) launch(std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 2>{});
                else launch(std::integral_constant<int, 4>{}, std::true_type{}, std::integral_constant<int, 2>{});
            }
            if (rate & 4) {
                if (width == 1) launch(std::integral_constant<int, 1>{}, std::false_type{}, std::integral_constant<int, 3>{});
                else if (width == 2) launch(std::integral_constant<int, 2>{}, std::false_type{}, std::integral_constant<int, 3>{});
                else launch(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 3>{});
            }
            if (rate & 8) {
                if (width == 1) launch(std::integral_constant<int, 1>{}, std::false_type{}, std::integral_constant<int, 4>{});
                else if (width == 2) launch(std::integral_constant<int, 2>{}, std::false_type{}, std::integral_constant<int, 4>{});
                else launch(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 4>{});
            }
            if (rate & 16) {
                if (width == 1) launch(std::integral_constant<int, 1>{}, std::false_type{}, std::integral_constant<int, 5>{});
                else if (width == 2) launch(std::integral_constant<int, 2>{}, std::false_type{}, std::integral_constant<int, 5>{});
                else launch(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 5>{});
            }
            if (rate & 32) {
                if (width == 1) launch(std::integral_constant<int, 1>{}, std::true_type{}, std::integral_constant<int, 3>{});
                else if (width == 2) launch(std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 3>{});
                else launch(std::integral_constant<int, 4>{}, std::true_type{}, std::integral_constant<int, 3>{});
            }
            if (rate & 64) {
                if (width == 1) launch(std::integral_constant<int, 1>{}, std::true_type{}, std::integral_constant<int, 4>{});
                else if (width == 2) launch(std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 4>{});
                else launch(std::integral_constant<int, 4>{}, std::true_type{}, std::integral_constant<int, 4>{});
            }
            postscale_grouped_kernel<<<dim3(outputs / HAD, groups), HAD, 0, st>>>(
                w.partials.p, mats, d_gfirst, d_grows, out16, outputs, ps);
        };
        prescale_grouped_kernel<<<dim3(k / HAD, groups), HAD, 0, st>>>(
            x, x_stride, d_gate, d_gfirst, d_grows, d_xh, k, d_z, (long) routes * ff, input_rows);
        project(d_gate, ff, ps_g, rate_g, k / 16, d_g);
        prescale_grouped_kernel<<<dim3(k / HAD, groups), HAD, 0, st>>>(
            x, x_stride, d_up, d_gfirst, d_grows, d_xh, k, d_z, (long) routes * ff, input_rows);
        project(d_up, ff, ps_u, rate_u, k / 16, d_u);
        { long tot = (long) routes * ff;
          silu_batched_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(d_g, d_u, d_h, tot); }
        prescale_grouped_kernel<<<dim3(ff / HAD, groups), HAD, 0, st>>>(
            d_h, ff, d_down, d_gfirst, d_grows, d_xh, ff, d_z, (long) routes * n, nullptr);
        project(d_down, n, ps_d, rate_d, ff / 16, d_d);
        return d_d;
    }
#endif
    // The scalar/RDMA grouped twins carry the same Band8 tile-address template (selected here,
    // on the host), so a Band8 window keeps these arms - with or without the native flags - and
    // stays byte-identical to the native-layout arm of the SAME kernel.
    if (fused) {
        // Tile width changes CTA ownership, not a row's FMA/reduction order.
        // The smaller opt-in trades extra prologues/arrivals for fewer registers.
        static const int tiles = [] {
            const char* v = std::getenv("STRATA_EXL3_MULTIROW_TILES");
            return v && std::atoi(v) == 2 ? 2 : GEMV_T;
        }();
        auto project_fused = [&](const Exl3Mat* mats, int outputs, int parts, int ki, bool down) {
            int widest = 0;
            for (int p = 0; p < parts; ++p)
                widest = std::max(widest, (ki * (p + 1) / parts - ki * p / parts) * 16);
            const int width = max_rows <= 2 ? max_rows : 4;
            const size_t smem = (size_t) widest * width * sizeof(float);
#if defined(STRATA_WMMA_GFX11)
            const dim3 grid((outputs / 16 + tiles - 1) / tiles, parts, groups);
            auto launch = [&](auto tag, auto tile_tag) {
                constexpr int R = decltype(tag)::value;
                constexpr int T = decltype(tile_tag)::value;
                band8_dispatch(Band8, [&](auto b8) {
                    constexpr bool B8 = decltype(b8)::value;
                    if (down)
                        gemv_grouped_rdna_kernel<T, R, true, true, true, B8><<<grid, 256, smem, st>>>(
                            d_xh, mats, d_gfirst, d_grows, w.partials.p, d_g, ff, nullptr,
                            d_d, w.fuse_counters.p, d_u);
                    else
                        gemv_grouped_rdna_kernel<T, R, true, true, false, B8><<<grid, 256, smem, st>>>(
                            d_xh, mats, d_gfirst, d_grows, w.partials.p, x, x_stride, input_rows,
                            mats == d_gate ? d_g : d_u, w.fuse_counters.p);
                });
            };
            auto by_width = [&](auto tile_tag) {
                if (width == 1) launch(std::integral_constant<int, 1>{}, tile_tag);
                else if (width == 2) launch(std::integral_constant<int, 2>{}, tile_tag);
                else launch(std::integral_constant<int, 4>{}, tile_tag);
            };
            if (tiles == 2) by_width(std::integral_constant<int, 2>{});
            else by_width(std::integral_constant<int, 4>{});
#else
            (void) mats; (void) outputs; (void) parts; (void) ki; (void) down; (void) smem; (void) tiles;
#endif
        };
        project_fused(d_gate, ff, gy_g, k / 16, false);
        project_fused(d_up, ff, gy_g, k / 16, false);
        project_fused(d_down, n, gy_d, ff / 16, true);
        return d_d;
    }
    // STRATA_EXL3_RDNA >= 1 with the mul1 codebook runs the RDNA twin (run funnels + packed
    // hash decode paid once per GROUP); anything else keeps the scalar prototype.  The cb
    // check reads the HOST descriptors the caller validated (the device copies are not
    // host-readable here).
    const bool rdna = rdna_level() >= 1 && cb == 2;
    auto project = [&](const Exl3Mat* gmats, int outputs, int parts, uint16_t* out) {
        const dim3 grid((outputs / 16 + GEMV_T - 1) / GEMV_T, parts, groups);
#if defined(STRATA_WMMA_GFX11)
        if (rdna) {
            switch (max_rows) {
                case 1: band8_dispatch(Band8, [&](auto b8) { constexpr bool B8 = decltype(b8)::value;
                            gemv_grouped_rdna_kernel<GEMV_T, 1, true, false, false, B8><<<grid, 256, 0, st>>>(
                            d_xh, gmats, d_gfirst, d_grows, w.partials.p); }); break;
                case 2: band8_dispatch(Band8, [&](auto b8) { constexpr bool B8 = decltype(b8)::value;
                            gemv_grouped_rdna_kernel<GEMV_T, 2, true, false, false, B8><<<grid, 256, 0, st>>>(
                            d_xh, gmats, d_gfirst, d_grows, w.partials.p); }); break;
                case 3: band8_dispatch(Band8, [&](auto b8) { constexpr bool B8 = decltype(b8)::value;
                            gemv_grouped_rdna_kernel<GEMV_T, 3, true, false, false, B8><<<grid, 256, 0, st>>>(
                            d_xh, gmats, d_gfirst, d_grows, w.partials.p); }); break;
                case 4: band8_dispatch(Band8, [&](auto b8) { constexpr bool B8 = decltype(b8)::value;
                            gemv_grouped_rdna_kernel<GEMV_T, 4, true, false, false, B8><<<grid, 256, 0, st>>>(
                            d_xh, gmats, d_gfirst, d_grows, w.partials.p); }); break;
                case 5: band8_dispatch(Band8, [&](auto b8) { constexpr bool B8 = decltype(b8)::value;
                            gemv_grouped_rdna_kernel<GEMV_T, 5, true, false, false, B8><<<grid, 256, 0, st>>>(
                            d_xh, gmats, d_gfirst, d_grows, w.partials.p); }); break;
                default: band8_dispatch(Band8, [&](auto b8) { constexpr bool B8 = decltype(b8)::value;
                            gemv_grouped_rdna_kernel<GEMV_T, SMALL_M_MAX_ROWS, true, false, false, B8><<<grid, 256, 0, st>>>(
                            d_xh, gmats, d_gfirst, d_grows, w.partials.p); }); break;
            }
        } else
#endif
        {
            switch (max_rows) {
                case 1: band8_dispatch(Band8, [&](auto b8) { constexpr bool B8 = decltype(b8)::value;
                            gemv_grouped_kernel<GEMV_T, 1, true, B8><<<grid, 256, 0, st>>>(
                            d_xh, gmats, d_gfirst, d_grows, d_pinv, w.partials.p); }); break;
                case 2: band8_dispatch(Band8, [&](auto b8) { constexpr bool B8 = decltype(b8)::value;
                            gemv_grouped_kernel<GEMV_T, 2, true, B8><<<grid, 256, 0, st>>>(
                            d_xh, gmats, d_gfirst, d_grows, d_pinv, w.partials.p); }); break;
                case 3: band8_dispatch(Band8, [&](auto b8) { constexpr bool B8 = decltype(b8)::value;
                            gemv_grouped_kernel<GEMV_T, 3, true, B8><<<grid, 256, 0, st>>>(
                            d_xh, gmats, d_gfirst, d_grows, d_pinv, w.partials.p); }); break;
                case 4: band8_dispatch(Band8, [&](auto b8) { constexpr bool B8 = decltype(b8)::value;
                            gemv_grouped_kernel<GEMV_T, 4, true, B8><<<grid, 256, 0, st>>>(
                            d_xh, gmats, d_gfirst, d_grows, d_pinv, w.partials.p); }); break;
                case 5: band8_dispatch(Band8, [&](auto b8) { constexpr bool B8 = decltype(b8)::value;
                            gemv_grouped_kernel<GEMV_T, 5, true, B8><<<grid, 256, 0, st>>>(
                            d_xh, gmats, d_gfirst, d_grows, d_pinv, w.partials.p); }); break;
                default: band8_dispatch(Band8, [&](auto b8) { constexpr bool B8 = decltype(b8)::value;
                            gemv_grouped_kernel<GEMV_T, SMALL_M_MAX_ROWS, true, B8><<<grid, 256, 0, st>>>(
                            d_xh, gmats, d_gfirst, d_grows, d_pinv, w.partials.p); }); break;
            }
        }
        postscale_grouped_kernel<<<dim3(outputs / HAD, groups), HAD, 0, st>>>(
            w.partials.p, gmats, d_gfirst, d_grows, out, outputs, parts);
    };
    prescale_grouped_kernel<<<dim3(k / HAD, groups), HAD, 0, st>>>(
        x, x_stride, d_gate, d_gfirst, d_grows, d_xh, k, d_z, (long) routes * ff, input_rows);
    project(d_gate, ff, gy_g, d_g);
    prescale_grouped_kernel<<<dim3(k / HAD, groups), HAD, 0, st>>>(
        x, x_stride, d_up, d_gfirst, d_grows, d_xh, k, d_z, (long) routes * ff, input_rows);
    project(d_up, ff, gy_g, d_u);
    { long tot = (long) routes * ff;
      silu_batched_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(d_g, d_u, d_h, tot); }
    prescale_grouped_kernel<<<dim3(ff / HAD, groups), HAD, 0, st>>>(
        d_h, ff, d_down, d_gfirst, d_grows, d_xh, ff, d_z, (long) routes * n, nullptr);
    project(d_down, n, gy_d, d_d);
    return d_d;
}

}  // namespace

// Grouped small-M window FFN (unfused diagnostic or opt-in fused peer variant).
// gate/up/down are HOST descriptors, ONE PER GROUP (a group is ONE expert);
// group_first/group_rows are HOST tables of the groups as CONTIGUOUS SLICES of the route order
// (group_first[0]==0, monotone, sum(group_rows)==routes, 1<=group_rows<=SMALL_M_MAX_ROWS; the
// engine's Exl3RoutePlan emits exactly this).  input_rows is the DEVICE per-route token table;
// x is DEVICE [tokens, gate[0].ki*16]; out is DEVICE [routes, down[0].nj*16] fp16 in the SAME
// route-major layout as exl3_moe_rows_indexed, so the arms are substitutable downstream.
// The route table and matrix geometry are validated ON THE HOST before anything launches; a
// malformed plan throws and no kernel runs.  Pre-reserve with reserve_small_m before timed or
// captured execution.
bool exl3_fused_multirow_supported() {
    const char* f = std::getenv("STRATA_EXL3_FUSE");
    return rdna_level() == 1 && f && std::atoi(f) == 3;
}

bool exl3_native_grouped_plan(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                              int groups, int max_rows, bool armed, bool fused,
                              int rates[3], int parts[3]) {
    int local_rates[3] = {0, 0, 0}, local_parts[3] = {0, 0, 0};
    // The output contract (exl3.hpp): false leaves rates/parts ALL ZERO - never the
    // partial accumulation from groups or projections that were fine before the refusal
    // point (a valid group 0 followed by an invalid group 1, or an LDS refusal after the
    // rates were computed).  Only a true plan commits its values.
    auto commit = [&](bool value) {
        for (int b = 0; b < 3; ++b) {
            rates[b] = value ? local_rates[b] : 0;
            parts[b] = value ? local_parts[b] : 0;
        }
        return value;
    };
    if (!armed || groups < 1 || max_rows < 1 || max_rows > 4 || !gate || !up || !down)
        return commit(false);
    // Admission is pure descriptor-scalar logic: the native core decodes exactly the mul1
    // tiles K2/K2.5 (the original arm) plus the integer K3/K4 tiles (2026-11-05, the
    // Qwen3.8-Flash-Next 3bpw/4bpw expert rates; run-funnel geometry proven against
    // read_window on the host) - anything else (wider integer K, the K>=3 half-integer
    // tiles like K3.5/K4.5, other codebooks, and any frac outside {0,1}, negative or
    // widened, which the generic geometry validation does NOT reject) keeps the
    // established arms.  No pointer is dereferenced here, so an inadmissible descriptor
    // costs nothing and touches nothing.
    const char* k5_env = std::getenv("STRATA_EXL3_NATIVE_GROUPED_K5");
    const int max_kbits = (k5_env && k5_env[0] == '1') ? 5 : 4;
    for (int g = 0; g < groups; ++g) {
        const Exl3Mat* trio[3] = {&gate[g], &up[g], &down[g]};
        for (int b = 0; b < 3; ++b) {
            const Exl3Mat& m = *trio[b];
            if (m.cb != 2 || (m.frac != 0 && m.frac != 1) ||
                (m.frac ? (m.bits < 2 || m.bits > 4) : (m.bits < 2 || m.bits > max_kbits)))
                return commit(false);
            // rate bits: 1=K2, 2=K2.5, 4=K3, 8=K4, 16=K5, 32=K3.5, 64=K4.5
            local_rates[b] |= m.frac
                ? (m.bits == 2 ? 2 : (m.bits == 3 ? 32 : 64))
                : (m.bits == 2 ? 1 : m.bits == 3 ? 4 : m.bits == 4 ? 8 : 16);
        }
    }
    // Shared-memory feasibility, per projection, BEFORE anything launches: the fp16
    // activation slices (width x widest partition x 2 bytes, plus the fused prologue's
    // 1 KiB static butterfly) must fit the 40 KiB budget at some parts count within the
    // GEMV-split-capped gy.  An infeasible shape (e.g. a wide k with STRATA_EXL3_GEMV_SPLIT=1
    // and 4-row groups) is REFUSED here - the established arm runs instead (or, for the
    // fused form, rejects exactly as it did before this gate existed); an ill-fitting
    // native launch is never enqueued.
    const int64_t k = (int64_t) gate[0].ki * 16, ff = (int64_t) gate[0].nj * 16,
                  n = (int64_t) down[0].nj * 16;
    const int64_t width = max_rows <= 2 ? max_rows : 4;
    const int64_t cap = native_gemv_split_cap();
    const int64_t static_smem = fused ? kNativeGroupedStaticFused : 0;
    const int64_t gy_g = std::max<int64_t>(1, std::min((k / 16 + 15) / 16, cap));
    const int64_t gy_d = std::max<int64_t>(1, std::min((ff / 16 + 15) / 16, cap));
    local_parts[0] = (int) native_grouped_parts(ff, gy_g, k / 16, width, groups, static_smem);
    local_parts[1] = local_parts[0];           // gate and up share the geometry
    local_parts[2] = (int) native_grouped_parts(n, gy_d, ff / 16, width, groups, static_smem);
    if (!local_parts[0] || !local_parts[2]) return commit(false);
    return commit(true);
}

bool exl3_experimental_band8_indexed_dot(const Exl3Mat* packed, const Exl3Mat* device_packed,
    int routes, const float* xh, size_t xh_elements, float* partials, size_t partial_elements,
    int parts, void* stream) {
#if !defined(STRATA_WMMA_GFX11)
    (void)packed; (void)device_packed; (void)routes; (void)xh; (void)xh_elements;
    (void)partials; (void)partial_elements; (void)parts; (void)stream;
    return false;
#else
    int dev = -1; hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess ||
        !gfx_arch_is_rdna34_wmma(prop.gcnArchName) || !packed || !device_packed || !xh || !partials ||
        routes < 1 || routes > 65535 || parts < 1 || parts > 16) return false;
    int rates = 0;
    for (int r = 0; r < routes; ++r) {
        if (!band8_matrix_valid(packed[r]) || packed[r].bits != 2 ||
            packed[r].ki != packed[0].ki || packed[r].nj != packed[0].nj) return false;
        rates |= packed[r].frac ? 2 : 1;
    }
    const size_t k = (size_t) packed[0].ki * 16, n = (size_t) packed[0].nj * 16;
    const size_t smem = ((k / 128 + parts - 1) / parts) * 128 * sizeof(float);
    if (xh_elements < (size_t) routes * k || partial_elements < (size_t) routes * parts * n ||
        parts > (int) (k / 128) || smem > kNativeGroupedLdsBudget) return false;
    const dim3 grid(n / 128, parts, routes); const auto st = (cudaStream_t) stream;
    if (rates & 1) rdna_native::gemv<false, true><<<grid, 256, smem, st>>>(xh, device_packed, partials, parts);
    if (rates & 2) rdna_native::gemv<true, true><<<grid, 256, smem, st>>>(xh, device_packed, partials, parts);
    return true;
#endif
}

bool exl3_experimental_band8_rows(Exl3Band8Matrices packed,
    const int* first, const int* rows, int groups, int routes,
    const uint16_t* x, const int* input_rows, uint16_t* out, void* stream,
    Exl3MoeWorkspace& workspace, bool fused, int forced_parts) {
#if !defined(STRATA_WMMA_GFX11)
    (void)packed; (void)first; (void)rows; (void)groups; (void)routes; (void)x;
    (void)input_rows; (void)out; (void)stream; (void)workspace; (void)fused; (void)forced_parts;
    return false;
#else
    int current = -1;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&current) != hipSuccess || hipGetDeviceProperties(&prop, current) != hipSuccess ||
        !gfx_arch_is_rdna34_wmma(prop.gcnArchName)) return false;
    if (groups < 1 || groups > routes || routes > 65535 || !x || !input_rows ||
        !out || !first || !rows || !packed.gate || !packed.up || !packed.down ||
        forced_parts < 0 || forced_parts > 16) return false;
    const auto *gate = packed.gate, *up = packed.up, *down = packed.down;
    int prefix = 0, widest = 1;
    for (int g = 0; g < groups; ++g) {
        if (first[g] != prefix || rows[g] < 1 || rows[g] > 4 || rows[g] > routes - prefix) return false;
        prefix += rows[g]; widest = std::max(widest, rows[g]);
        for (const Exl3Mat* m : {&gate[g], &up[g], &down[g]})
            if (!band8_matrix_valid(*m)) return false;
        if (gate[g].ki != gate[0].ki || gate[g].nj != gate[0].nj ||
            up[g].ki != gate[0].ki || up[g].nj != gate[0].nj ||
            down[g].ki != gate[0].nj || down[g].nj != down[0].nj) return false;
    }
    if (prefix != routes) return false;
    int rates[3], parts[3];
    if (!exl3_native_grouped_plan(gate, up, down, groups, widest, true, fused, rates, parts)) return false;
    const int k = gate[0].ki * 16, ff = gate[0].nj * 16, n = down[0].nj * 16;
    const int width = widest <= 2 ? widest : 4;
    if (forced_parts) {
        const int ki[3] = {gate[0].ki, up[0].ki, down[0].ki};
        for (int b = 0; b < 3; ++b) {
            if (forced_parts > ki[b] ||
                native_grouped_widest(ki[b], forced_parts) * width * 2 +
                    (fused ? kNativeGroupedStaticFused : 0) > kNativeGroupedLdsBudget) return false;
            parts[b] = forced_parts;
        }
    }
    auto& w = workspace.implementation();
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device != w.device) return false;
    const size_t r = routes;
    if (w.g.capacity < r * ff || w.u.capacity < r * ff || w.h.capacity < r * ff ||
        w.d.capacity < r * n || w.xh.capacity < r * std::max(k, ff) ||
        w.z.capacity < r * std::max(ff, n) ||
        w.partials.capacity < r * std::max((size_t) parts[0] * ff, (size_t) parts[2] * n) ||
        w.smallm_gate.capacity < (size_t) groups || w.smallm_up.capacity < (size_t) groups ||
        w.smallm_down.capacity < (size_t) groups || w.smallm_first.capacity < (size_t) groups ||
        w.smallm_rows.capacity < (size_t) groups) return false;
    const auto st = (cudaStream_t) stream;
    auto upload = [&](void* dst, const void* src, size_t bytes) {
        if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st) != cudaSuccess)
            throw std::runtime_error("exl3 BAND8 descriptor upload failed");
    };
    upload(w.smallm_gate.p, gate, groups * sizeof(Exl3Mat));
    upload(w.smallm_up.p, up, groups * sizeof(Exl3Mat));
    upload(w.smallm_down.p, down, groups * sizeof(Exl3Mat));
    upload(w.smallm_first.p, first, groups * sizeof(int));
    upload(w.smallm_rows.p, rows, groups * sizeof(int));
    return moe_run_experts_grouped_dev<true>(w.smallm_gate.p, w.smallm_up.p, w.smallm_down.p,
        w.smallm_first.p, w.smallm_rows.p, groups, routes, widest, x, st, workspace,
        k, input_rows, k, ff, n, 2, fused, out, rates[0], rates[1], rates[2], parts[0], parts[1], parts[2]) != nullptr;
#endif
}

static uint16_t* moe_rows_grouped_impl(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                           const int* group_first, const int* group_rows, int groups,
                           int routes, const uint16_t* x, const int* input_rows, uint16_t* out,
                            void* stream, Exl3MoeWorkspace& workspace, bool fused,
                            const Exl3MoeDevicePlan* plan, bool direct_output = false) {
    if (routes == 0) return nullptr;
    if (routes < 0 || routes > 65535 || groups < 1 || groups > routes ||
        !gate || !up || !down || !group_first || !group_rows || !x || !input_rows || (!out && !plan))
        throw std::invalid_argument("exl3: invalid grouped FFN arguments");
    if (plan && (!plan->gate || !plan->up || !plan->down || !plan->first || !plan->rows))
        throw std::invalid_argument("exl3: invalid grouped FFN device plan");
    int max_rows = 1;   // the window's widest group: picks the tightest GEMV instantiation
    // The route table is validated ON THE HOST before anything launches, so a malformed plan can
    // never reach a kernel (a wrong expert or row is never computed).  Rows above the compiled
    // group width are rejected: the caller chunks such groups or stays on the indexed entry.
    {
        int prefix = 0, widest = 1;
        for (int g = 0; g < groups; ++g) {
            if (group_first[g] != prefix || group_rows[g] < 1 || group_rows[g] > SMALL_M_MAX_ROWS)
                throw std::invalid_argument("exl3: grouped FFN route table is not a valid "
                                            "contiguous 1.." + std::to_string(SMALL_M_MAX_ROWS) +
                                            "-row slice of the route order");
            prefix += group_rows[g];
            widest = std::max(widest, group_rows[g]);
        }
        if (prefix != routes)
            throw std::invalid_argument("exl3: grouped FFN route table does not cover the routes");
        max_rows = widest;
    }
    for (int g = 0; g < groups; ++g) {
        for (const Exl3Mat* m : {&gate[g], &up[g], &down[g]})
            if (!m->trellis || !m->suh || !m->svh || m->ki <= 0 || m->ki > INT32_MAX / 16 ||
                m->nj <= 0 || m->nj > INT32_MAX / 16 || m->ki % 8 || m->nj % 8 ||
                m->bits < 1 || m->bits > 8 || (m->bits == 8 && m->frac != 0) || m->cb < 0 || m->cb > 2)
                throw std::invalid_argument("exl3: invalid grouped FFN matrix geometry");
        if (gate[g].ki != gate[0].ki || gate[g].nj != gate[0].nj || up[g].ki != gate[0].ki ||
            up[g].nj != gate[0].nj || down[g].ki != gate[0].nj || down[g].nj != down[0].nj)
            throw std::invalid_argument("exl3: mixed grouped FFN dimensions");
    }
    // Physical layout: one tag per window (mixed tags throw before anything launches); a Band8
    // tag requires the verified band8 rates (cb=mul1 K2/K2.5/K3/K4) - refused loudly here, the
    // same gate the indexed entry uses.  All-Native windows keep the established dispatch.
    const Exl3TrellisLayout layout = checked_uniform_layout(gate, up, down, groups, "grouped FFN");
    if (layout == Exl3TrellisLayout::Band8)
        for (int g = 0; g < groups; ++g)
            for (const Exl3Mat* m : {&gate[g], &up[g], &down[g]})
                if (!band8_matrix_valid(*m))
                    throw std::invalid_argument(
                        "exl3: Band8 grouped FFN weights need cb=mul1 K2/K2.5/K3/K4 at 128-multiple dims");
#if defined(STRATA_WMMA_GFX11)
    // The grouped RDNA twin (moe_run_experts_grouped_dev picks it at RDNA >= 1, mul1) shares the
    // indexed twin's run funnels, half-integer geometry included: same K 4.5 ceiling as
    // moe_run_experts.
    if (rdna_level() >= 1)
        for (int g = 0; g < groups; ++g)
            for (const Exl3Mat* m : {&gate[g], &up[g], &down[g]})
                if (m->frac != 0 && (m->bits > 4 || m->cb != 2))
                    throw std::invalid_argument(
                        "exl3: STRATA_EXL3_RDNA decodes half-integer bitrates up to K 4.5 (mul1); "
                        "unset it for wider frac tiles");
#endif
    // STRATA_EXL3_NATIVE_GROUPED=1 (default off): admit this window's groups into the native
    // grouped GEMV (rdna_native::gemv_grouped - the indexed native kernel's packed mul1
    // decode + fdot2 core on the group descriptors).  The whole decision - gfx11 build, the
    // native stack on (STRATA_EXL3_RDNA_NATIVE=1), per-projection rates over the HOST
    // descriptor scalars (exactly mul1 K2/K2.5 and integer K3/K4: cb==2, frac in {0,1} with
    // frac==1 only at bits==2, bits in 2..4 with frac==0), group widths
    // <= 4, and the shared-memory feasibility of a parts plan - lives in
    // exl3_native_grouped_plan, the ONE source the dispatch below consumes; an infeasible or
    // inadmissible window keeps the established arms VERBATIM (their own validation,
    // including their existing rejections, is untouched).  The envs are read per call - not
    // cached like rdna_level() - so parity/bench harnesses can A/B the arms in one process;
    // an enqueued launch keeps the flag value it was dispatched with (graph replay included).
    int rate_g = 0, rate_u = 0, rate_d = 0, ps_g = 0, ps_u = 0, ps_d = 0;
#if defined(STRATA_WMMA_GFX11)
    {
        const char* nat = std::getenv("STRATA_EXL3_RDNA_NATIVE");
        const char* grp = std::getenv("STRATA_EXL3_NATIVE_GROUPED");
        const bool armed = grp && grp[0] != '\0' && grp[0] != '0' && nat && nat[0] == '1';
        int rates[3] = {0, 0, 0}, parts[3] = {0, 0, 0};
        if (exl3_native_grouped_plan(gate, up, down, groups, max_rows, armed, fused, rates, parts)) {
            rate_g = rates[0]; rate_u = rates[1]; rate_d = rates[2];
            ps_g = parts[0]; ps_u = parts[1]; ps_d = parts[2];
        }
    }
#endif
    const int k = gate[0].ki * 16, ff = gate[0].nj * 16, n = down[0].nj * 16;
    if (fused) {
        const char* f = std::getenv("STRATA_EXL3_FUSE");
        // The LDS bound prices the scalar/RDNA fused twin's FLOAT slices (4 bytes/elem).  The
        // native grouped kernel stores FP16 pair slices (2 bytes/elem) and enforces its own
        // 40 KB bound per launch, so under the armed native flag that check is not the
        // binding constraint - the other fused contract conditions still hold for it.
        if (rdna_level() != 1 || !f || std::atoi(f) != 3 || max_rows > 4 ||
            (!(rate_g | rate_u | rate_d) &&
             (size_t) std::max(k, ff) * (max_rows <= 2 ? max_rows : 4) * sizeof(float) > 40 * 1024))
            throw std::invalid_argument("exl3: fused grouped FFN requires gfx11 RDNA=1/FUSE=3, <=4 rows and bounded LDS");
        if (!(rate_g | rate_u | rate_d))
            for (int g = 0; g < groups; ++g)
                if (gate[g].cb != 2 || up[g].cb != 2 || down[g].cb != 2)
                    throw std::invalid_argument("exl3: fused grouped FFN requires mul1 codebooks");
        workspace.reserve_runtime_scratch(routes, k, ff, n);
    }
    workspace.reserve_small_m(routes, groups, k, ff, n);
    auto& w = workspace.implementation();
    const cudaStream_t st = (cudaStream_t) stream;
    const size_t msz = (size_t) groups * sizeof(Exl3Mat);
    // checked: a failed plan/descriptor upload must surface, not leave kernels reading stale data
    if (!plan && (cudaMemcpyAsync(w.smallm_gate.p, gate, msz, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(w.smallm_up.p, up, msz, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(w.smallm_down.p, down, msz, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(w.smallm_first.p, group_first, (size_t) groups * sizeof(int),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(w.smallm_rows.p, group_rows, (size_t) groups * sizeof(int),
                        cudaMemcpyHostToDevice, st) != cudaSuccess)) {
        (void) cudaGetLastError();
        throw std::runtime_error("exl3: grouped FFN plan upload failed");
    }
    // The device tail's Band8 template is selected HERE (host side): a Band8 window runs the
    // same launch cadence with the band8 tile address - the native-grouped plan, the fused twin
    // and the scalar/RDNA twins all carry the format; no native flag is forced either way.
    uint16_t* rows = layout == Exl3TrellisLayout::Band8
        ? moe_run_experts_grouped_dev<true>(plan ? plan->gate : w.smallm_gate.p,
                                            plan ? plan->up : w.smallm_up.p,
                                            plan ? plan->down : w.smallm_down.p,
                                            plan ? plan->first : w.smallm_first.p,
                                            plan ? plan->rows : w.smallm_rows.p, groups, routes,
                                            max_rows, x, st, workspace, (long) k, input_rows, k, ff, n,
                                            gate[0].cb, fused, direct_output ? out : nullptr,
                                            rate_g, rate_u, rate_d, ps_g, ps_u, ps_d)
        : moe_run_experts_grouped_dev<>(plan ? plan->gate : w.smallm_gate.p,
                                        plan ? plan->up : w.smallm_up.p,
                                        plan ? plan->down : w.smallm_down.p,
                                        plan ? plan->first : w.smallm_first.p,
                                        plan ? plan->rows : w.smallm_rows.p, groups, routes,
                                        max_rows, x, st, workspace, (long) k, input_rows, k, ff, n,
                                        gate[0].cb, fused, direct_output ? out : nullptr,
                                        rate_g, rate_u, rate_d, ps_g, ps_u, ps_d);
    if (out && !direct_output && cudaMemcpyAsync(out, rows, (size_t) routes * n * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess)
        throw std::runtime_error("exl3: grouped FFN output copy failed");
    return rows;
}

void exl3_moe_rows_grouped(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                           const int* group_first, const int* group_rows, int groups,
                           int routes, const uint16_t* x, const int* input_rows, uint16_t* out,
                           void* stream, Exl3MoeWorkspace& workspace, bool fused) {
    (void) moe_rows_grouped_impl(gate, up, down, group_first, group_rows, groups, routes,
                               x, input_rows, out, stream, workspace, fused, nullptr);
}

const uint16_t* exl3_moe_rows_grouped_device_plan(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                           const int* group_first, const int* group_rows, int groups,
                           int routes, const uint16_t* x, const int* input_rows,
                           const Exl3MoeDevicePlan& plan, void* stream,
                           Exl3MoeWorkspace& workspace, bool fused, uint16_t* direct_out) {
    return moe_rows_grouped_impl(gate, up, down, group_first, group_rows, groups, routes,
                                x, input_rows, direct_out, stream, workspace, fused, &plan, direct_out != nullptr);
}

namespace {
// Band8: the standalone group-GEMM weight decode reads the packed tile address; the window read,
// tensor_core_perm scatter and the Hadamard/scale chain (group_had_rows/group_had_cols_pack) are
// layout-blind, so the materialized weight stays bit-equal to the native-layout reconstruction.
template <bool Band8 = false>
__global__ void decode_group_weight(Exl3Mat m, float* out) {
    const int i = blockIdx.y, j = blockIdx.x, t = threadIdx.x;
    const uint16_t* tw;
    if constexpr (Band8)
        tw = m.trellis + (((size_t) (j / 8) * m.ki + (size_t) i) * 8 + (size_t) (j % 8)) * (16 * m.bits + 8 * m.frac);
    else
        tw = m.trellis + (size_t) (i * m.nj + j) * (16 * m.bits + 8 * m.frac);
    const int group = t >> 3, slot = t & 7;
    const int r0 = (group % 4) * 2, c0 = group / 4;
    const int r = r0 + ((slot & 3) >= 2 ? 8 : 0) + (slot & 1);
    const int c = c0 + (slot >= 4 ? 8 : 0);
    out[(size_t) (i * 16 + r) * (m.nj * 16) + j * 16 + c] =
        dh2f(decode_window(m.cb, (uint16_t) read_window(tw, t, m.bits, m.frac)));
}
// Transform 32 columns together: contiguous loads/stores instead of a one-thread block's
// 128 strided values. No allocation or global synchronisation between expert groups.
__global__ void group_had_rows(float* w, int n) {
    __shared__ float tile[HAD][32];
    const int col = blockIdx.x * 32 + threadIdx.x, rb = blockIdx.y * HAD;
    for (int r = threadIdx.y; r < HAD; r += blockDim.y) tile[r][threadIdx.x] = w[(size_t) (rb + r) * n + col];
    __syncthreads();
    for (int step = 1; step < HAD; step <<= 1) {
        for (int r = threadIdx.y; r < HAD; r += blockDim.y)
            if (!(r & step)) {
                const float a = tile[r][threadIdx.x], b = tile[r | step][threadIdx.x];
                tile[r][threadIdx.x] = a + b; tile[r | step][threadIdx.x] = a - b;
            }
        __syncthreads();
    }
    for (int r = threadIdx.y; r < HAD; r += blockDim.y)
        w[(size_t) (rb + r) * n + col] = tile[r][threadIdx.x] * 0.08838834764831845f;
}
__global__ void group_had_cols_pack(const float* w, int n, const uint16_t* suh, const uint16_t* svh, uint16_t* out) {
    __shared__ float tile[HAD];
    const int r = blockIdx.x, col = blockIdx.y * HAD + threadIdx.x, t = threadIdx.x;
    tile[t] = w[(size_t) r * n + col];
    __syncthreads();
    for (int step = 1; step < HAD; step <<= 1) {
        if (!(t & step)) {
            const float a = tile[t], b = tile[t | step];
            tile[t] = a + b; tile[t | step] = a - b;
        }
        __syncthreads();
    }
    out[(size_t) r * n + col] = __half_as_ushort(__float2half_rn(
        ((tile[t] * 0.08838834764831845f) * dh2f(suh[r])) * dh2f(svh[col])));
}
__global__ void gather_group_rows(const uint16_t* x, const int* input_rows, uint16_t* out, int rows, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t) rows * n) out[i] = x[(int64_t) input_rows[i / n] * n + i % n];
}
__global__ void round_group_output(const float* in, float* out, int64_t count) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __half2float(__float2half_rn(in[i]));
}
// STRATA_EXL3_GEMM_FP16_OUT's down tails: the GEMM already wrote F16 halves, so the epilogue only
// WIDENS (round_group_output / recon_round_scatter_kernel's scatter half minus the rounding).
__global__ void widen_group_output(const uint16_t* in, float* out, int64_t count) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = dh2f(in[i]);
}
__global__ void recon_widen_scatter_kernel(const uint16_t* __restrict__ y, float* __restrict__ out,
                                           const int* __restrict__ destinations,
                                           const Exl3Group* __restrict__ groups,
                                           int m_rows, int n, int count) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t per = (int64_t) m_rows * n;
    if (i >= (int64_t) count * per) return;
    const Exl3Group& g = groups[(int) (i / per)];
    const int rem = (int) (i % per);
    const int m = rem / n;
    if (m >= g.rows) return;
    out[(int64_t) destinations[g.first + m] * n + (rem % n)] = dh2f(y[i]);
}
}

// ---- STRATA_EXL3_GEMM_FP16_OUT (opt-in, default off): the reconstructed-expert GEMM epilogue ----
//
// Scope: ONLY exl3_moe_group_gemm and exl3_moe_recon_batch - the two reconstructed-expert paths,
// whose EVERY float GEMM output already crosses an F16 boundary before its next consumer (gate/up
// are rounded into the g/u (recon_gu) halves before SiLU; down is rounded to half before the
// widen/scatter tail).  Directing cublas at a CUDA_R_16F C (accumulation stays CUBLAS_COMPUTE_32F)
// keeps that exact rounding boundary but moves it inside the BLAS epilogue and deletes the
// separate f32->f16 kernels.  Dense GEMMs, lm_head and every other F32 consumer are untouched.
//
// Numerics: the F16 boundary is the SAME one the F32-C path rounds through, so overflow to inf and
// subnormal/zero behavior carry no new mathematical semantics; the only arithmetic delta is the
// BLAS library's kernel selection/reduction order for an F16-C GEMM.  Bit identity with the F32-C
// path is therefore NOT guaranteed (the gfx1100 outdtype probe measured 96-98% round-match);
// exl3_gemm_fp16_out_parity holds both epilogues to the CPU oracle's existing tolerance.
//
// The flag follows exl3_wmma_stg_pad's safe pattern: getter and setter funnel through the same
// apply-env-once helper, so whichever is called first applies STRATA_EXL3_GEMM_FP16_OUT exactly
// once and the setter is authoritative in BOTH directions from then on.  No global setter trap.
namespace {
std::atomic<bool> g_gemm_fp16_out{ false };
// The entry-eligibility counters' collection gate (header contract): default OFF; enabled by
// STRATA_EXL3_GEMM_FP16_OUT_TRACE=1 through the same apply-env-once, or explicitly by
// exl3_gemm_fp16_out_counters_set_enabled (the serve bench hook and the parity test).
std::atomic<bool> g_fp16_out_trace{ false };
std::once_flag g_gemm_fp16_out_env_once;
void exl3_gemm_fp16_out_apply_env_once()
{
    std::call_once(g_gemm_fp16_out_env_once, [] {
        const char* v = std::getenv("STRATA_EXL3_GEMM_FP16_OUT");
        if (v && *v && *v != '0') g_gemm_fp16_out.store(true);
        const char* t = std::getenv("STRATA_EXL3_GEMM_FP16_OUT_TRACE");
        if (t && *t && *t != '0') g_fp16_out_trace.store(true);
    });
}
// The entry-eligibility counters (header contract): lifetime DISPATCHED-call totals for the
// two paths the flag can touch. A default-off relaxed-load BRANCH guards each increment (one
// predictable branch per entry when off - not zero cost, but no atomics and no work). Refused
// recon batches dispatch nothing and count nothing.
std::atomic<long long> g_fp16_out_gg_calls{ 0 }, g_fp16_out_gg_rows{ 0 };
std::atomic<long long> g_fp16_out_rb_calls{ 0 }, g_fp16_out_rb_experts{ 0 }, g_fp16_out_rb_rows{ 0 };
std::atomic<long long> g_fp16_out_epilogue{ 0 };
}

bool exl3_gemm_fp16_out_enabled()
{
    exl3_gemm_fp16_out_apply_env_once();
    return g_gemm_fp16_out.load();
}

void exl3_gemm_fp16_out_set(bool on)
{
    exl3_gemm_fp16_out_apply_env_once();
    g_gemm_fp16_out.store(on);
}

void exl3_gemm_fp16_out_counters_set_enabled(bool on)
{
    exl3_gemm_fp16_out_apply_env_once();
    g_fp16_out_trace.store(on);
}

Exl3Fp16OutCounters exl3_gemm_fp16_out_counters()
{
    Exl3Fp16OutCounters c;
    c.group_gemm_calls = g_fp16_out_gg_calls.load(std::memory_order_relaxed);
    c.group_gemm_rows = g_fp16_out_gg_rows.load(std::memory_order_relaxed);
    c.recon_calls = g_fp16_out_rb_calls.load(std::memory_order_relaxed);
    c.recon_experts = g_fp16_out_rb_experts.load(std::memory_order_relaxed);
    c.recon_rows = g_fp16_out_rb_rows.load(std::memory_order_relaxed);
    c.fp16_epilogue_calls = g_fp16_out_epilogue.load(std::memory_order_relaxed);
    return c;
}

void exl3_moe_group_gemm(const Exl3Mat& gate, const Exl3Mat& up, const Exl3Mat& down, int rows,
                         const uint16_t* x, const int* input_rows, float* out, void* stream,
                         Exl3MoeWorkspace& workspace) {
    for (const Exl3Mat* matrix : {&gate, &up, &down})
        if (!matrix->trellis || !matrix->suh || !matrix->svh || matrix->bits < 1 || matrix->bits > 8 ||
            (matrix->bits == 8 && matrix->frac != 0) || matrix->cb < 0 || matrix->cb > 2 ||
            matrix->ki <= 0 || matrix->ki > INT32_MAX / 16 ||
            matrix->nj <= 0 || matrix->nj > INT32_MAX / 16 || matrix->ki % 8 || matrix->nj % 8)
            throw std::invalid_argument("exl3: invalid grouped GEMM matrix");
    // Layout: one tag for the trio (mixed throws); Band8 additionally requires the verified
    // band8 rates.  The decode kernel's Band8 form changes ONLY the tile address, so the
    // reconstructed F16 weight - and therefore the BLAS epilogue - is bit-equal to the native
    // reconstruction of the same weights, under either F32-C or the FP16-OUT flag.
    const Exl3TrellisLayout layout = checked_uniform_layout(&gate, &up, &down, 1, "grouped GEMM");
    const bool band8 = layout == Exl3TrellisLayout::Band8;
    if (band8)
        for (const Exl3Mat* matrix : {&gate, &up, &down})
            if (!band8_matrix_valid(*matrix))
                throw std::invalid_argument(
                    "exl3: Band8 grouped GEMM weights need cb=mul1 K2/K2.5/K3/K4 at 128-multiple dims");
    if (rows <= 0 || rows > 65535 || !x || !input_rows || !out || gate.ki != up.ki || gate.nj != up.nj ||
        down.ki != gate.nj || gate.ki <= 0 || gate.nj <= 0 || down.nj <= 0)
        throw std::invalid_argument("exl3: invalid grouped GEMM geometry");
    const int k = gate.ki * 16, ff = gate.nj * 16, n = down.nj * 16;
    workspace.reserve(rows, k, ff, n);
    auto& w = workspace.implementation();
    w.group_x.reserve((size_t) rows * k);
    w.group_weight.reserve(std::max((size_t) k * ff, (size_t) ff * n));
    w.group_reconstruct.reserve(std::max((size_t) k * ff, (size_t) ff * n));
    w.group_y.reserve((size_t) rows * std::max(ff, n));
    const auto st = (cudaStream_t) stream;
    if (!w.blas && cublasCreate(&w.blas) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("exl3: cannot create grouped GEMM handle");
    if (cublasSetStream(w.blas, st) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("exl3: cannot set grouped GEMM stream");
    gather_group_rows<<<(unsigned) (((int64_t) rows * k + 255) / 256), 256, 0, st>>>(x, input_rows, w.group_x.p, rows, k);
    // STRATA_EXL3_GEMM_FP16_OUT (default off): C in F16 halves, accumulation still F32.  gate/up
    // write the SAME g/u half buffers the F32-C path fills through f32_to_f16_out_kernel (same
    // ldc/element order), so SiLU and everything after it are unchanged; the two round kernels are
    // simply not launched.  `c16` is ignored when the flag is off.
    const bool fp16_out = exl3_gemm_fp16_out_enabled();
    if (g_fp16_out_trace.load(std::memory_order_relaxed)) {
        g_fp16_out_gg_calls.fetch_add(1, std::memory_order_relaxed);
        g_fp16_out_gg_rows.fetch_add(rows, std::memory_order_relaxed);
        if (fp16_out) g_fp16_out_epilogue.fetch_add(1, std::memory_order_relaxed);
    }
    auto project = [&](const Exl3Mat& m, const uint16_t* input, uint16_t* c16) {
        const int in = m.ki * 16, outputs = m.nj * 16;
        band8_dispatch(band8, [&](auto b8) {
            constexpr bool B8 = decltype(b8)::value;
            decode_group_weight<B8><<<dim3(m.nj, m.ki), 256, 0, st>>>(m, w.group_reconstruct.p);
        });
        group_had_rows<<<dim3(outputs / 32, in / HAD), dim3(32, 4), 0, st>>>(w.group_reconstruct.p, outputs);
        group_had_cols_pack<<<dim3(in, outputs / HAD), HAD, 0, st>>>(
            w.group_reconstruct.p, outputs, m.suh, m.svh, w.group_weight.p);
        const float alpha = 1.0f, beta = 0.0f;
        // Row-major W[in,out] is column-major W[out,in]; X[rows,in] is X[in,rows].
        if (cublasGemmEx(w.blas, CUBLAS_OP_N, CUBLAS_OP_N, outputs, rows, in, &alpha,
                         w.group_weight.p, CUDA_R_16F, outputs, input, CUDA_R_16F, in, &beta,
                         fp16_out ? (void*) c16 : (void*) w.group_y.p,
                         fp16_out ? CUDA_R_16F : CUDA_R_32F, outputs, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("exl3: grouped tensor-core GEMM failed");
    };
    project(gate, w.group_x.p, w.g.p);
    const int64_t hidden = (int64_t) rows * ff;
    if (!fp16_out)
        f32_to_f16_out_kernel<<<(unsigned) ((hidden + 255) / 256), 256, 0, st>>>(w.group_y.p, w.g.p, (int) hidden);
    project(up, w.group_x.p, w.u.p);
    if (!fp16_out)
        f32_to_f16_out_kernel<<<(unsigned) ((hidden + 255) / 256), 256, 0, st>>>(w.group_y.p, w.u.p, (int) hidden);
    silu_batched_kernel<<<(unsigned) ((hidden + 255) / 256), 256, 0, st>>>(w.g.p, w.u.p, w.h.p, hidden);
    // down C when on: group_y reinterpreted as halves - a DEDICATED region of this call's own GEMM-C
    // scratch, already reserved above at rows*max(ff,n) FLOATS (>= rows*n halves for every
    // geometry, so no new reserve and allocated_bytes() is unchanged).  Lifetime/aliasing: in this
    // mode gate/up bypass group_y entirely, the down GEMM is its sole writer and the widen tail its
    // sole reader, both queued in order on `st`; the B operand is w.h, a distinct buffer, so no
    // live input is aliased and nothing under queued work is overwritten.  (g/u are equally dead
    // once SiLU is queued, but their rows*ff capacity is only safe for n <= ff - group_y is
    // geometry-proof and needs no condition.)
    project(down, w.h.p, (uint16_t*) w.group_y.p);
    if (fp16_out)
        widen_group_output<<<(unsigned) (((int64_t) rows * n + 255) / 256), 256, 0, st>>>(
            (const uint16_t*) w.group_y.p, out, (int64_t) rows * n);
    else
        round_group_output<<<(unsigned) (((int64_t) rows * n + 255) / 256), 256, 0, st>>>(
            w.group_y.p, out, (int64_t) rows * n);
}

// ---- STRATA_EXL3_RECON_BATCH: the batched weight reconstruction (audit item C2) ----
//
// MiMo v2's routed experts are fractional/low-K (K2 and K2.5), so every fast group kernel
// (WMMA fragments, the RDNA run funnels, expert_batch) rejects them and BOTH prefill arms ride
// exl3_moe_group_gemm: ~17 launches and ~432 MiB of reconstruct traffic per expert group.  This
// path batches 2..cap consecutive groups of one shape: a fused kernel reconstructs each expert's
// F16 weights straight into a slab (ONE launch per projection set, ~22 MiB of traffic per expert
// instead of ~432), and one strided-batched GEMM per projection replaces the per-expert calls.
namespace {

// The batched twin of the chain decode_group_weight -> group_had_rows -> group_had_cols_pack,
// fused into ONE kernel.  A block owns a 128x128 weight tile (the Hadamard is 128-point on BOTH
// axes, so an HAD x HAD tile is the smallest self-contained unit) in 64 KiB of shared f32: the
// 64 trellis tiles decode straight into shared through the same read_window/decode_window and the
// same tensor_core_perm scatter (any bits/frac/cb - the window math reads them from the
// descriptor), then the row butterfly, then the column butterfly and the suh/svh pack write F16
// into the slab.  Per element the float operations and their ORDER are exactly the group chain's
// (row butterfly steps 1..64 with a=lo,b=hi read-then-write-both, *inv after the row pass, then
// ((v*inv)*suh[r])*svh[c] rounded once), so the slab is bit-equal to the weight
// exl3_moe_group_gemm materializes.  blockIdx.z walks the slab: without `down`, z = 2*expert+proj
// (gate/up interleaved - the strided GEMMs need the uniform 2*stride hop); with `down`, z =
// expert into slab region 0, enqueued after the up GEMM so the gate/up weights are dead
// (stream-ordered reuse, no extra VRAM for the down matrices).
// Band8=true (EXPERIMENTAL, stage-2 band8 prefill): the same kernel reading a CPU-repacked
// band8 trellis - the tile address below is the ONLY change; the window reads, both
// butterflies, the scale pack and the slab write are unchanged, so the slab stays bit-equal
// to the native-layout reconstruction of the same weights.
template <bool Band8 = false>
__global__ void recon_tile_kernel(const Exl3Group* __restrict__ groups, uint16_t* __restrict__ slab,
                                  long stride, int width, int count, int down) {
    __shared__ float tile[HAD][HAD];
    const int z = blockIdx.z;
    const int e = down ? z : (z >> 1);
    const Exl3Mat& m = down ? groups[e].down : (z & 1) ? groups[e].up : groups[e].gate;
    const int words = 16 * m.bits + 8 * m.frac;   // Exl3Mat::words(), host-only in the header
    const int t = threadIdx.x;
    // decode: 64 trellis tiles (8x8 tiles of 16x16) into the shared super-tile, 2 sub-tiles
    // per iteration across the 512 threads (256 stored positions per sub-tile, as decode_group_weight)
    for (int base = 0; base < 64; base += 2) {
        const int sub = base + (t >> 8);
        const int pos = t & 255;
        const int i = (int) blockIdx.y * 8 + (sub >> 3), j = (int) blockIdx.x * 8 + (sub & 7);
        const uint16_t* tw;
        if constexpr (Band8)   // band8 tile address: ((j/8)*ki + i)*8 + j%8, in words per tile
            tw = m.trellis + (((size_t) (j / 8) * m.ki + (size_t) i) * 8 + (size_t) (j % 8)) * words;
        else
            tw = m.trellis + (size_t) (i * m.nj + j) * words;
        const int g = pos >> 3, s = pos & 7;
        const int r0 = (g % 4) * 2, c0 = g >> 2;
        const int r = r0 + ((s & 3) >= 2 ? 8 : 0) + (s & 1);
        const int c = c0 + (s >= 4 ? 8 : 0);
        tile[(sub >> 3) * 16 + r][(sub & 7) * 16 + c] =
            dh2f(decode_window(m.cb, (uint16_t) read_window(tw, pos, m.bits, m.frac)));
    }
    __syncthreads();
    // the input-axis Hadamard: one column at a time, group_had_rows' arithmetic verbatim
    for (int step = 1; step < HAD; step <<= 1) {
        for (int idx = t; idx < HAD * HAD; idx += 512) {
            const int r = idx >> 7, c = idx & (HAD - 1);
            if (!(r & step)) {
                const float a = tile[r][c], b = tile[r | step][c];
                tile[r][c] = a + b; tile[r | step][c] = a - b;
            }
        }
        __syncthreads();
    }
    for (int idx = t; idx < HAD * HAD; idx += 512)
        tile[idx >> 7][idx & (HAD - 1)] *= 0.08838834764831845f;
    __syncthreads();
    // the output-axis Hadamard + the suh/svh pack: group_had_cols_pack's arithmetic verbatim
    for (int step = 1; step < HAD; step <<= 1) {
        for (int idx = t; idx < HAD * HAD; idx += 512) {
            const int r = idx >> 7, c = idx & (HAD - 1);
            if (!(c & step)) {
                const float a = tile[r][c], b = tile[r][c | step];
                tile[r][c] = a + b; tile[r][c | step] = a - b;
            }
        }
        __syncthreads();
    }
    uint16_t* dst = slab + (size_t) z * stride;
    const int r0 = (int) blockIdx.y * HAD, c0 = (int) blockIdx.x * HAD;
    for (int idx = t; idx < HAD * HAD; idx += 512) {
        const int r = idx >> 7, c = idx & (HAD - 1);
        dst[(size_t) (r0 + r) * width + c0 + c] = __half_as_ushort(__float2half_rn(
            ((tile[r][c] * 0.08838834764831845f) * dh2f(m.suh[r0 + r])) * dh2f(m.svh[c0 + c])));
    }
}

// The batch's activations: xpad[e][m][k], each group's rows gathered from its tokens and the
// rows past the group's end zeroed (the padded GEMM rows read zeros; their outputs are never
// scattered).  The uniform [M][k] hop is what cublasGemmStridedBatchedEx needs.
__global__ void recon_gather_pad_kernel(const uint16_t* __restrict__ x, const int* __restrict__ input_rows,
                                        uint16_t* __restrict__ xpad, const Exl3Group* __restrict__ groups,
                                        int m_rows, int k, int count) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t per = (int64_t) m_rows * k;
    if (i >= (int64_t) count * per) return;
    const Exl3Group& g = groups[(int) (i / per)];
    const int rem = (int) (i % per);
    const int m = rem / k;
    xpad[i] = m < g.rows ? x[(int64_t) input_rows[g.first + m] * k + (rem % k)] : (uint16_t) 0;
}

// The down projection's tail: the F32 batched-GEMM output rounded through F16 (round_group_
// output's arithmetic) and scattered to each route's destination row; padded rows never land.
__global__ void recon_round_scatter_kernel(const float* __restrict__ y, float* __restrict__ out,
                                           const int* __restrict__ destinations,
                                           const Exl3Group* __restrict__ groups,
                                           int m_rows, int n, int count) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t per = (int64_t) m_rows * n;
    if (i >= (int64_t) count * per) return;
    const Exl3Group& g = groups[(int) (i / per)];
    const int rem = (int) (i % per);
    const int m = rem / n;
    if (m >= g.rows) return;
    out[(int64_t) destinations[g.first + m] * n + (rem % n)] =
        __half2float(__float2half_rn(y[i]));
}

}  // namespace

namespace {

// The shared body of exl3_moe_recon_batch and its EXPERIMENTAL band8 twin (stage-2 prefill).
// Band8=true differs ONLY in recon_tile_kernel's tile addressing (CPU-repacked band8 views) and
// in the pre-launch eligibility (band8_matrix_valid per matrix - which includes the Band8 TAG
// check: cb=mul1 K2/K2.5/K3/K4, ki/nj %8, 4-byte alignment - on top of the native shape
// relations).  The Hadamard/scale float sequence, the F32-accumulation GEMMs and the workspace
// contract are the established ones.  Strict=true is the EXPERIMENTAL entry: the FP16-GEMM-out
// epilogue stays pinned at its OFF (F32-C) baseline and the eligibility counters stay out; the
// NORMAL entry (Strict=false - the route a tagged .layout reaches through exl3_moe_recon_batch)
// honors STRATA_EXL3_GEMM_FP16_OUT exactly like the native path: the F16 rounding boundary is
// the same one both layouts cross, so Native vs Band8 under the same flag (and same BLAS
// library/output dtype/weights) stays bitwise identical.
template <bool Band8, bool Strict>
bool recon_batch_impl(const Exl3Group* groups, int count, const uint16_t* x,
                      const int* input_rows, const int* destinations, float* out, void* stream,
                      Exl3MoeWorkspace& workspace) {
    if (!groups || count < 2 || count > 16 || !x || !input_rows || !destinations || !out) return false;
    int prefix = 0, m_rows = 0;
    for (int i = 0; i < count; ++i) {
        const Exl3Group& g = groups[i];
        if (g.first != prefix || g.rows < 1 || g.rows > 4096) return false;
        // one shape per batch (the strided GEMM's strides/lds are shared); bits/frac/cb may
        // differ per expert - the tile kernel reads them from the descriptor (a MiMo layer
        // mixes K2 and K2.5 experts, and a batch must not break at the boundary)
        for (int p = 0; p < 3; ++p) {
            const Exl3Mat& m = p == 0 ? g.gate : p == 1 ? g.up : g.down;
            const Exl3Mat& ref = p == 0 ? groups[0].gate : p == 1 ? groups[0].up : groups[0].down;
            if constexpr (Band8) {
                if (!band8_matrix_valid(m) || m.ki != ref.ki || m.nj != ref.nj) return false;
            } else {
                if (!m.trellis || !m.suh || !m.svh || m.ki != ref.ki || m.nj != ref.nj ||
                    m.bits < 1 || m.bits > 8 || (m.bits == 8 && m.frac != 0) || m.cb < 0 || m.cb > 2 ||
                    m.ki <= 0 || m.ki > INT32_MAX / 16 || m.nj <= 0 || m.nj > INT32_MAX / 16 ||
                    m.ki % 8 || m.nj % 8) return false;
            }
        }
        if (g.up.ki != g.gate.ki || g.up.nj != g.gate.nj || g.down.ki != g.gate.nj ||
            g.down.nj != g.gate.ki) return false;
        prefix += g.rows;
        m_rows = std::max(m_rows, g.rows);
    }
    if ((int64_t) count * m_rows > 4096) return false;
    const int k = groups[0].gate.ki * 16, ff = groups[0].gate.nj * 16, n = groups[0].down.nj * 16;
    auto& w = workspace.implementation();
    const size_t one = std::max((size_t) k * ff, (size_t) ff * n);
    const size_t padded = (size_t) count * (size_t) m_rows;
    if (w.recon_groups.capacity < (size_t) count || w.recon_slab.capacity < 2 * (size_t) count * one ||
        w.recon_xpad.capacity < padded * (size_t) k || w.recon_gu.capacity < 2 * padded * (size_t) ff ||
        w.recon_y.capacity < 2 * padded * (size_t) ff + padded * (size_t) n ||
        w.recon_h.capacity < padded * (size_t) ff)
        throw std::runtime_error("exl3: recon batch workspace would grow under queued work");
    const auto st = (cudaStream_t) stream;
    if (!w.blas && cublasCreate(&w.blas) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("exl3: cannot create recon batch GEMM handle");
    if (cublasSetStream(w.blas, st) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("exl3: cannot set recon batch GEMM stream");
    if (cudaMemcpyAsync(w.recon_groups.p, groups, (size_t) count * sizeof(Exl3Group),
                        cudaMemcpyHostToDevice, st) != cudaSuccess)
        throw std::runtime_error("exl3: recon batch descriptor upload failed");
    const auto blocks = [](int64_t elements) -> unsigned {
        return (unsigned) ((elements + 255) / 256);
    };
    const bool dbg = std::getenv("STRATA_RECON_DEBUG") != nullptr;
    auto step = [&](const char* what) {   // STRATA_RECON_DEBUG: per-launch error trace
        if (!dbg) return;
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess)
            std::fprintf(stderr, "exl3: recon batch %s: %s\n", what, cudaGetErrorString(e));
    };
    recon_gather_pad_kernel<<<blocks((int64_t) padded * k), 256, 0, st>>>(
        x, input_rows, w.recon_xpad.p, w.recon_groups.p, m_rows, k, count);
    step("gather");
    auto reconstruct = [&](int down) {
        const Exl3Mat& m = down ? groups[0].down : groups[0].gate;
        recon_tile_kernel<Band8><<<dim3((unsigned) (m.nj / 8), (unsigned) (m.ki / 8),
                                       down ? (unsigned) count : (unsigned) (2 * count)), 512, 0, st>>>(
            w.recon_groups.p, w.recon_slab.p, (long) (k * ff), down ? n : ff, count, down);
        step(down ? "recon-down" : "recon-gateup");
    };
    const float alpha = 1.0f, beta = 0.0f;
    // STRATA_EXL3_GEMM_FP16_OUT (opt-in, default off): C in F16 halves, accumulation still F32.  The
    // c pointer/c_type pair selects the epilogue; when off the arguments are exactly the
    // established F32-C call.  The experimental entry (Strict) pins the OFF baseline (F32 C); the
    // normal route - including a Band8-tagged batch - honors the flag like the native path.
    const bool fp16_out = Strict ? false : exl3_gemm_fp16_out_enabled();
    auto gemm = [&](int m_dim, int k_dim, const uint16_t* a, long lda, long stride_a,
                    const uint16_t* b, long ldb, long stride_b, void* c, long ldc, long stride_c,
                    decltype(CUDA_R_32F) c_type) {   // cudaDataType/hipDataType per backend
        // Row-major W[in,out] is column-major W[out,in]; the padded X[m,k] is X[k,m] - the same
        // orientation contract as exl3_moe_group_gemm's per-group call, F32 accumulation.
        if (cublasGemmStridedBatchedEx(w.blas, CUBLAS_OP_N, CUBLAS_OP_N, m_dim, m_rows, k_dim, &alpha,
                                       a, CUDA_R_16F, lda, stride_a, b, CUDA_R_16F, ldb, stride_b,
                                       &beta, c, c_type, ldc, stride_c, count,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("exl3: recon batch GEMM failed");
        step("gemm");
    };
    const long plane = (long) m_rows * ff;
    reconstruct(0);   // gate (even slab z) + up (odd slab z) in ONE launch
    // gate: A walks the even slab halves; C is plane 0 of the [2][B][M][ff] F32/F16 pairs - the
    // recon_gu plane the F32-C path fills through f32_to_f16_out_kernel (same layout, ld/stride
    // identical in halves), so SiLU and everything after it are unchanged.
    gemm(ff, k, w.recon_slab.p, ff, (long) (2 * one),
         w.recon_xpad.p, k, (long) m_rows * k,
         fp16_out ? (void*) w.recon_gu.p : (void*) w.recon_y.p, ff, plane,
         fp16_out ? CUDA_R_16F : CUDA_R_32F);
    // up: A offset by one matrix (odd halves); C is plane 1
    gemm(ff, k, w.recon_slab.p + one, ff, (long) (2 * one),
         w.recon_xpad.p, k, (long) m_rows * k,
         fp16_out ? (void*) (w.recon_gu.p + (size_t) count * plane) : (void*) (w.recon_y.p + (size_t) count * plane),
         ff, plane, fp16_out ? CUDA_R_16F : CUDA_R_32F);
    const int64_t gu_elements = (int64_t) 2 * padded * ff;
    if (!fp16_out)
        f32_to_f16_out_kernel<<<blocks(gu_elements), 256, 0, st>>>(
            w.recon_y.p, w.recon_gu.p, (int) gu_elements);
    step("round");
    silu_batched_kernel<<<blocks((int64_t) padded * ff), 256, 0, st>>>(
        w.recon_gu.p, w.recon_gu.p + (size_t) count * plane, w.recon_h.p, (int64_t) padded * ff);
    step("silu");
    // down: the gate/up weights are dead once the up GEMM is queued - region 0 is free
    reconstruct(1);
    // C when on: recon_y's own down region at the SAME float offset the F32-C path uses, written
    // as halves - a DEDICATED reserved region (the entry's capacity check already guarantees
    // 2*padded*ff + padded*n FLOATS, and the down span needs only padded*n halves = half those
    // bytes at that offset, so no reserve, byte accounting or capacity check changes).  Lifetime:
    // the gate/up planes of recon_y are UNUSED in this mode (their C is recon_gu), the down GEMM
    // is the region's sole writer and the widen/scatter tail its sole reader, both queued in
    // order on `st`; the B operand is recon_h, a distinct buffer - no live input is aliased and
    // nothing under queued work is overwritten.
    void* down_c = fp16_out ? (void*) (uint16_t*) (w.recon_y.p + (size_t) 2 * count * plane)
                            : (void*) (w.recon_y.p + (size_t) 2 * count * plane);
    gemm(n, ff, w.recon_slab.p, n, (long) one,
         w.recon_h.p, ff, plane, down_c, n, (long) m_rows * n,
         fp16_out ? CUDA_R_16F : CUDA_R_32F);
    if (fp16_out)
        recon_widen_scatter_kernel<<<blocks((int64_t) padded * n), 256, 0, st>>>(
            (const uint16_t*) (w.recon_y.p + (size_t) 2 * count * plane), out, destinations,
            w.recon_groups.p, m_rows, n, count);
    else
        recon_round_scatter_kernel<<<blocks((int64_t) padded * n), 256, 0, st>>>(
            w.recon_y.p + (size_t) 2 * count * plane, out, destinations, w.recon_groups.p,
            m_rows, n, count);
    step("scatter");
    // the batch dispatched (the eligibility counters' contract: refused batches above
    // returned false without enqueueing anything and count nothing; the experimental band8
    // arm is diagnostic-only and stays out of the established paths' accounting - a
    // Band8-tagged batch through the NORMAL entry counts like any dispatched call)
    if (!Strict && g_fp16_out_trace.load(std::memory_order_relaxed)) {
        g_fp16_out_rb_calls.fetch_add(1, std::memory_order_relaxed);
        g_fp16_out_rb_experts.fetch_add(count, std::memory_order_relaxed);
        g_fp16_out_rb_rows.fetch_add(prefix, std::memory_order_relaxed);
        if (fp16_out) g_fp16_out_epilogue.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

}  // namespace

bool exl3_moe_recon_batch(const Exl3Group* groups, int count, const uint16_t* x,
                          const int* input_rows, const int* destinations, float* out, void* stream,
                          Exl3MoeWorkspace& workspace) {
    // Layout routing: every group's trio must carry the same tag.  All-Native keeps the
    // established path byte-for-byte; all-Band8 (a packed backing's tagged views) runs the
    // same flow with recon_tile_kernel's Band8 addressing and HONORS STRATA_EXL3_GEMM_FP16_OUT
    // exactly like the native arm (see recon_batch_impl).  Mixed tags are refused before any
    // upload/kernel - false means nothing was enqueued.
    if (groups && count >= 1) {
        const Exl3TrellisLayout tag = groups[0].gate.layout;
        bool mixed = false;
        for (int i = 0; i < count && !mixed; ++i)
            for (int p = 0; p < 3; ++p) {
                const Exl3Mat& m = p == 0 ? groups[i].gate : p == 1 ? groups[i].up : groups[i].down;
                if (m.layout != tag) mixed = true;
            }
        if (mixed) return false;
        if (tag == Exl3TrellisLayout::Band8)
            return recon_batch_impl<true, false>(groups, count, x, input_rows, destinations, out,
                                                 stream, workspace);
    }
    return recon_batch_impl<false, false>(groups, count, x, input_rows, destinations, out, stream, workspace);
}

// EXPERIMENTAL, stage-2 band8 prefill: exl3_moe_recon_batch over CPU-repacked band8 trellis
// views.  The ENTRY NAME is the layout contract - every group's trellis below is band8-packed
// (tile (kt,nt) at ((nt/8)*ki+kt)*8+nt%8 words()) AND carries Exl3Mat.layout == Band8 (the tag
// is what says the bytes are packed; an untagged view is refused), and these views must never
// reach a native API.  Contract as exl3_moe_recon_batch (2..16 contiguous groups of one shape,
// trusted DEVICE input_rows/destinations values, pre-reserved reserve_recon_batch workspace,
// false means nothing was enqueued), plus band8_matrix_valid per matrix (cb=mul1 K2/K2.5/K3/K4,
// ki/nj %8) and the FP16-GEMM-out epilogue pinned to its OFF (F32-C) baseline (the normal
// entry's Band8 route honors the flag; this diagnostic arm does not).
bool exl3_experimental_band8_recon_batch(const Exl3Group* groups, int count, const uint16_t* x,
                                         const int* input_rows, const int* destinations, float* out,
                                         void* stream, Exl3MoeWorkspace& workspace) {
    return recon_batch_impl<true, true>(groups, count, x, input_rows, destinations, out, stream, workspace);
}

// ---- the gfx11 (RDNA3) matrix-core group FFN ----
//
// The technique is nasone32's llama.cpp EXL3 fork (`exl3_wmma_mul1_routed_v4`, MIT; itself carrying
// turboderp's ExLlamaV3 decode, MIT): the trellis windows are decoded straight into the B operand of
// v_wmma_f32_16x16x16_f16 - the packed tile's tensor-core interleave is exactly the fragment layout -
// so no FP16 weight is ever materialized.  Strata calls this per (expert group, tile) like
// exl3_moe_group_gemm, so the fork's CSR route table is unnecessary: this expert's routes are the
// contiguous slab the gather writes.  A tiles are staged in LDS once per k-chunk and reused by all
// 16 column warps.
//
// STRATA_EXL3_WMMA_STG_PAD: pads sh_a's innermost extent 8 -> 12 dwords of __half2 (stg_slots = 12:
// 32 -> 48 bytes, 16-byte aligned, so the A-fragment loads are 128-bit LDS reads).  The kernel's own default is off
// (stride 8 as shipped); apply_exl3_fast_defaults (exl3_flags.hpp) sets STRATA_EXL3_WMMA_STG_PAD=1
// on RDNA3 / RDNA3.5 / RDNA4 EXL3 sessions, so it is on there.  Idea source:
// vcruz305/exllamav3-amd commit 65ba782, exllamav3/exllamav3_ext/hip/hip_mma.cuh, MIT (measured
// +10% decode THERE on gfx1151 with a 9-dword pad; NOT measured there on gfx1100).  Static bank
// ANALYSIS, not hardware-counter proof: RDNA LDS has 32 banks x 1 dword, so the innermost extent
// is the per-lane bank stride; 8 divides 32 and the A-fragment loads (m = rt*16+lo, 16 distinct
// rows x hi) are PREDICTED conflicted (8-way as separate dword reads; fewer as merged 64/128-bit
// reads - the actual degree depends on the compiler's vector width and was not profiled).  The
// idea source pads to 9 (coprime with 32) for scalar reads; this build pads to 12 so the 8-lane
// operand load is one ds_read_b128 (see the kernel).  Layout-only change: same values, same
// instruction order (the pad halfs are never read),
// byte-identical outputs - proven per shape by exl3_moe_multi_parity's pad A/B section; the
// SPEED claim is only what the window bench and the protocol runs measure on this card.

// The pad-selection flag, on EVERY backend (no GPU dependency; only the dispatch sites below are
// gated to the WMMA build, where selecting the padded instantiation has an effect).  Both the
// getter and the setter funnel through the same apply-env-once helper, so whichever is called
// first applies STRATA_EXL3_WMMA_STG_PAD exactly once and the setter is authoritative in BOTH
// directions from then on - including set(true)/set(false) BEFORE the first getter call, which
// cannot be overridden by a later env apply.
namespace {
std::atomic<bool> g_wmma_stg_pad{ false };
std::once_flag g_wmma_stg_pad_env_once;
void exl3_wmma_stg_pad_apply_env_once()
{
    std::call_once(g_wmma_stg_pad_env_once, [] {
        const char* v = std::getenv("STRATA_EXL3_WMMA_STG_PAD");
        if (v && *v && *v != '0') g_wmma_stg_pad.store(true);
    });
}
}  // namespace

bool exl3_wmma_stg_pad_enabled()
{
    exl3_wmma_stg_pad_apply_env_once();
    return g_wmma_stg_pad.load();
}

void exl3_wmma_stg_pad_set(bool on)
{
    exl3_wmma_stg_pad_apply_env_once();
    g_wmma_stg_pad.store(on);
}

namespace {
std::atomic<bool>& pf_small_wmma_silu() {
    static std::atomic<bool> on{[] {
        const char* v = std::getenv("STRATA_EXL3_PF_SMALL_WMMA_SILU");
        return v && v[0] == '1' && v[1] == '\0';
    }()};
    return on;
}
}  // namespace

void exl3_pf_small_wmma_silu_set(bool on) {
    pf_small_wmma_silu().store(on, std::memory_order_relaxed);
}

#if defined(STRATA_WMMA_GFX11)
namespace {

__device__ __forceinline__ void wmma_wave_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

__device__ __forceinline__ void wmma_block_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Full-rate RDNA3/4 mul1 pair decode from already-hashed 32-bit products (v_sad_u8 + v_sad_hi_u8 + hfma2).
__device__ __forceinline__ uint32_t exl3_wmma_mul1_h2_hashed(uint32_t ha, uint32_t hb) {
    const uint32_t s = rdna_native::raw_pair_h(ha, hb);
    const __half2 h = __hfma2(__builtin_bit_cast(__half2, s),
                              __half2half2(__ushort_as_half((uint16_t) 0x1eee)),
                              __half2half2(__ushort_as_half((uint16_t) 0xc931)));
    return __builtin_bit_cast(uint32_t, h);
}

__device__ __forceinline__ uint32_t exl3_wmma_mul1_h2(uint32_t x0, uint32_t x1) {
    return exl3_wmma_mul1_h2_hashed(rdna_native::hash16(x0), rdna_native::hash16(x1));
}

template <int bits>
struct WmmaLanePlan {
    static constexpr bool kTwoInt = (bits == 2 || bits == 3 || bits == 4);
    uint32_t off[4];   // dword offsets inside tile
    uint32_t sh[2];    // funnel shifts
    int frac_flag;
};

template <int bits>
__device__ __forceinline__ WmmaLanePlan<bits> make_wmma_lane_plan(int lane, int frac) {
    WmmaLanePlan<bits> p{};
    p.frac_flag = frac;
    const int offset = lane * 8;
    if (frac != 0) {
        constexpr int nw = (16 * bits + 8) / 2;
        const int b2_0 = window_end(offset + 3, bits, 1) + nw * 32;
        const int b0_0 = window_end(offset, bits, 1) - 16 + nw * 32;
        const int b2_1 = window_end(offset + 7, bits, 1) + nw * 32;
        const int b0_1 = window_end(offset + 4, bits, 1) - 16 + nw * 32;
        const int i0_0 = b0_0 / 32, i2_0 = (b2_0 - 1) / 32;
        const int i0_1 = b0_1 / 32, i2_1 = (b2_1 - 1) / 32;
        p.off[0] = rdna_native::opaque_u32(static_cast<uint32_t>(i0_0 % nw));
        p.off[1] = rdna_native::opaque_u32(static_cast<uint32_t>(i2_0 % nw));
        p.off[2] = rdna_native::opaque_u32(static_cast<uint32_t>(i0_1 % nw));
        p.off[3] = rdna_native::opaque_u32(static_cast<uint32_t>(i2_1 % nw));
        p.sh[0] = static_cast<uint32_t>((i2_0 + 1) * 32 - b2_0);
        p.sh[1] = static_cast<uint32_t>((i2_1 + 1) * 32 - b2_1);
    } else if constexpr (bits == 2) {
        const uint32_t i = static_cast<uint32_t>(lane >> 1);
        p.off[0] = rdna_native::opaque_u32((i + 15u) & 15u);
        p.off[1] = rdna_native::opaque_u32(i);
        p.sh[0] = static_cast<uint32_t>(((~(lane << 3)) & 8) << 1);
    } else if constexpr (bits == 3) {
        const int b1 = (offset + 257) * 3;
        const int b0 = b1 - 16, b2 = b1 + 21;
        p.off[0] = rdna_native::opaque_u32(static_cast<uint32_t>((b0 / 32) % 24));
        p.off[1] = rdna_native::opaque_u32(static_cast<uint32_t>(((b2 - 1) / 32) % 24));
        p.sh[0] = static_cast<uint32_t>((((b2 - 1) / 32) + 1) * 32 - b2);
    } else if constexpr (bits == 4) {
        p.off[0] = rdna_native::opaque_u32(static_cast<uint32_t>((lane + 31) & 31));
        p.off[1] = rdna_native::opaque_u32(static_cast<uint32_t>(lane));
    } else {
        constexpr int words = 8 * bits;
        const int b0_0 = (offset + 257) * bits - 16;
        const int b2_0 = b0_0 + 3 * bits + 16;
        const int b0_1 = (offset + 4 + 257) * bits - 16;
        const int b2_1 = b0_1 + 3 * bits + 16;
        const int i0_0 = b0_0 / 32, i2_0 = (b2_0 - 1) / 32;
        const int i0_1 = b0_1 / 32, i2_1 = (b2_1 - 1) / 32;
        p.off[0] = rdna_native::opaque_u32(static_cast<uint32_t>(i0_0 % words));
        p.off[1] = rdna_native::opaque_u32(static_cast<uint32_t>(i2_0 % words));
        p.off[2] = rdna_native::opaque_u32(static_cast<uint32_t>(i0_1 % words));
        p.off[3] = rdna_native::opaque_u32(static_cast<uint32_t>(i2_1 % words));
        p.sh[0] = static_cast<uint32_t>((i2_0 + 1) * 32 - b2_0);
        p.sh[1] = static_cast<uint32_t>((i2_1 + 1) * 32 - b2_1);
    }
    return p;
}

template <int bits>
__device__ __forceinline__ void exl3_wmma_decode_raw(
        const uint32_t* raw, const WmmaLanePlan<bits>& lp,
        uint32_t& d00, uint32_t& d01, uint32_t& d10, uint32_t& d11) {
    if (lp.frac_flag != 0) {
        // Half-integer K + 0.5: two 4-window runs, alternating step widths (bits, bits+1)
        const uint32_t r0 = __builtin_amdgcn_alignbit(raw[0], raw[1], lp.sh[0]);
        const uint32_t r1 = __builtin_amdgcn_alignbit(raw[2], raw[3], lp.sh[1]);
        d00 = exl3_wmma_mul1_h2(r0 >> (3 * bits + 2), r0 >> (2 * bits + 1));
        d01 = exl3_wmma_mul1_h2(r0 >> (bits + 1),     r0);
        d10 = exl3_wmma_mul1_h2(r1 >> (3 * bits + 2), r1 >> (2 * bits + 1));
        d11 = exl3_wmma_mul1_h2(r1 >> (bits + 1),     r1);
        return;
    }
    if constexpr (bits == 2) {
        const uint32_t w = __builtin_amdgcn_alignbit(raw[0], raw[1], lp.sh[0]);
        d00 = exl3_wmma_mul1_h2(w >> 14, w >> 12);
        d01 = exl3_wmma_mul1_h2(w >> 10, w >> 8);
        d10 = exl3_wmma_mul1_h2(w >> 6,  w >> 4);
        d11 = exl3_wmma_mul1_h2(w >> 2,  w);
    } else if constexpr (bits == 3) {
        const uint32_t w7 = __builtin_amdgcn_alignbit(raw[0], raw[1], lp.sh[0]);
        const uint32_t w3 = (lp.sh[0] >= 20u) ? (raw[0] >> (lp.sh[0] - 20u))
                                              : __builtin_amdgcn_alignbit(raw[0], raw[1], lp.sh[0] + 12u);
        d00 = exl3_wmma_mul1_h2(w3 >> 9, w3 >> 6);
        d01 = exl3_wmma_mul1_h2(w3 >> 3, w3);
        d10 = exl3_wmma_mul1_h2(w7 >> 9, w7 >> 6);
        d11 = exl3_wmma_mul1_h2(w7 >> 3, w7);
    } else if constexpr (bits == 4) {
        const uint32_t s = __builtin_amdgcn_alignbit(raw[0], raw[1], 20u);
        d00 = exl3_wmma_mul1_h2_hashed(rdna_native::hash16(s >> 8),       rdna_native::hash16(s >> 4));
        d01 = exl3_wmma_mul1_h2_hashed(rdna_native::hash16(s),            rdna_native::hash16_hi(raw[1]));
        d10 = exl3_wmma_mul1_h2_hashed(rdna_native::hash16(raw[1] >> 12), rdna_native::hash16(raw[1] >> 8));
        d11 = exl3_wmma_mul1_h2_hashed(rdna_native::hash16(raw[1] >> 4),  rdna_native::hash16(raw[1]));
    } else {
        // K5, K6: 4-window runs (span 3*bits + 16 <= 34 bits; handle shift >= 32 safely via 64-bit)
        auto run4 = [&](uint32_t a, uint32_t b, uint32_t sh, uint32_t& p0, uint32_t& p1) {
            const uint64_t ab = (uint64_t(a) << 32) | b;
            const uint32_t w3 = static_cast<uint32_t>(ab >> sh);
            const uint32_t w2 = static_cast<uint32_t>(ab >> (sh + bits));
            const uint32_t w1 = static_cast<uint32_t>(ab >> (sh + 2 * bits));
            const uint32_t w0 = static_cast<uint32_t>(ab >> (sh + 3 * bits));
            p0 = exl3_wmma_mul1_h2(w0, w1);
            p1 = exl3_wmma_mul1_h2(w2, w3);
        };
        run4(raw[0], raw[1], lp.sh[0], d00, d01);
        run4(raw[2], raw[3], lp.sh[1], d10, d11);
    }
}

// The routed projection on the matrix cores: y[r, n] = sum_k A[r, k] * What[k, n], A = the gathered
// h128(suh . x) slab in f16, B decoded from the trellis per (k-tile, 16-column subtile).  One block
// per (16*row_tiles row tile, 256-column band); 512 threads = 16 column warps.  The k loop pairs two
// k-tiles per step (the fork's K=32 form): both B fragments decode up front, then two chained mma per
// row tile.  Admissible shapes (ki % 8) make rows_total a multiple of 8, so kct is always even; the
// odd-tail step below is a guard, not a live path.
// Band8=true (EXPERIMENTAL, stage-2 band8 prefill): the SAME kernel reading a CPU-repacked band8
// trellis - tile (kt,nt) lives at ((nt/8)*ki+kt)*8+nt%8 tiles instead of row-major (kt*nj+nt) - so
// only the two tile addresses below change; the within-tile decode, the Hadamard/F16 rounding, the
// WMMA accumulation and the reduction are this template's unchanged instructions.  A 16-wave block
// then spans TWO band8 groups (8 contiguous subtiles each, one per 128 columns), never one 256-wide
// run; valid only when nj % 8 (the host's band8_matrix_valid gate).  Band8=false is byte-identical
// to the shipped kernel: both pointer expressions keep the original spelling.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
struct Exl3SrdHandle {
    const void* base;
    unsigned span_bytes;
};
__device__ __forceinline__ unsigned exl3_srd_u32(unsigned v) {
    return static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
}
__device__ __forceinline__ const void* exl3_srd_ptr(const void* p) {
    const unsigned long long a = reinterpret_cast<unsigned long long>(p);
    const unsigned lo = exl3_srd_u32(static_cast<unsigned>(a));
    const unsigned hi = exl3_srd_u32(static_cast<unsigned>(a >> 32));
    return reinterpret_cast<const void*>((static_cast<unsigned long long>(hi) << 32) | lo);
}
__device__ __forceinline__ Exl3SrdHandle exl3_make_srd(const void* row0, int valid_rows, int ld_elems, int k_elems) {
    const unsigned span = valid_rows > 0
        ? static_cast<unsigned>(((size_t)(valid_rows - 1) * (size_t) ld_elems + (size_t) k_elems) * 2u)
        : 0u;
    return Exl3SrdHandle{exl3_srd_ptr(row0), exl3_srd_u32(span)};
}
__device__ __forceinline__ uint4 exl3_srd_load_b128(Exl3SrdHandle h, int byte_offset) {
    const auto raw = __builtin_amdgcn_raw_buffer_load_b128(
        __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(h.base), 0, h.span_bytes, 0x31004000),
        byte_offset, 0, 0);
    uint4 out;
    __builtin_memcpy(&out, &raw, 16);
    return out;
}
#endif

template <int STEP>
__device__ __forceinline__ float exl3_xor_f32(float v) {
#if defined(STRATA_WMMA_GFX11) && (defined(__GFX11__) || defined(__GFX12__))
    return rdna_native::xor_f32<STEP>(v);
#else
    return __shfl_xor_sync(0xffffffffu, v, STEP);
#endif
}

__device__ __forceinline__ float exl3_had32_diff(float v, int lane) {
    float d;
    d = exl3_xor_f32<1>(v);  v = (lane & 1)  ? d - v : v + d;
    d = exl3_xor_f32<2>(v);  v = (lane & 2)  ? d - v : v + d;
    d = exl3_xor_f32<4>(v);  v = (lane & 4)  ? d - v : v + d;
    d = exl3_xor_f32<8>(v);  v = (lane & 8)  ? d - v : v + d;
    d = exl3_xor_f32<16>(v); v = (lane & 16) ? d - v : v + d;
    return v;
}

__device__ __forceinline__ void exl3_had32_in4(float& h0, float& h1, float& h2, float& h3, int lane) {
    auto step = [&](auto s_tag) {
        constexpr int M = decltype(s_tag)::value;
        const float p0 = exl3_xor_f32<M>(h0), p1 = exl3_xor_f32<M>(h1);
        const float p2 = exl3_xor_f32<M>(h2), p3 = exl3_xor_f32<M>(h3);
        const bool neg = (lane & M) != 0;
        h0 = (neg ? -h0 : h0) + p0;
        h1 = (neg ? -h1 : h1) + p1;
        h2 = (neg ? -h2 : h2) + p2;
        h3 = (neg ? -h3 : h3) + p3;
    };
    step(std::integral_constant<int, 1>{});
    step(std::integral_constant<int, 2>{});
    step(std::integral_constant<int, 4>{});
    step(std::integral_constant<int, 8>{});
    step(std::integral_constant<int, 16>{});
}

template <int bits, int row_tiles, bool batched = false, int stg_slots = 8, bool Band8 = false,
          bool gate_up_pair = false>
__global__ void __launch_bounds__(512) routed_wmma_kernel(const uint16_t* __restrict__ input16,
                                                          const uint16_t* __restrict__ trellis,
                                                          float* __restrict__ output,
                                                          int rows, int in_features, int out_features,
                                                          const Exl3Group* __restrict__ groups = nullptr, int projection = 0,
                                                          int frac = 0,
                                                          const uint16_t* __restrict__ input16_up = nullptr,
                                                          float* __restrict__ output_up = nullptr,
                                                          const uint16_t* __restrict__ trellis_up = nullptr) {
    if constexpr (gate_up_pair) {
        const int proj = (int) (blockIdx.z & 1u);
        if constexpr (batched) {
            const Exl3Group* __restrict__ gp = groups + (blockIdx.z >> 1);
            const int g_first = gp->first;
            rows = gp->rows;
            input16 = (proj == 0 ? input16 : input16_up) + (size_t) g_first * in_features;
            output = (proj == 0 ? output : output_up) + (size_t) g_first * out_features;
            trellis = proj == 0 ? gp->gate.trellis : gp->up.trellis;
        } else if (proj != 0) {
            input16 = input16_up;
            output = output_up;
            trellis = trellis_up;
        }
    } else if constexpr (batched) {
        const Exl3Group* __restrict__ gp = groups + blockIdx.z;
        const int g_first = gp->first;
        rows = gp->rows;
        input16 += (size_t) g_first * in_features;
        output += (size_t) g_first * out_features;
        trellis = projection == 0 ? gp->gate.trellis : (projection == 1 ? gp->up.trellis : gp->down.trellis);
    }
    constexpr int warps = 16;
    constexpr int n_group_cols = warps * 16;   // 256 columns per pass
    // k_chunk=8 keeps sh_a + sh_bt <= 32 KiB even at row_tiles=4, stg_slots=12 so two 512-thread
    // blocks co-reside per WGP, while LDS-only barriers keep B register-ring loads in flight.
    constexpr int k_chunk = 8;
    constexpr int kDB = (row_tiles >= 4) ? 2 : 4;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lo = lane & 15, hi = lane >> 4;
    const int n0 = lane >> 2, g4 = lane & 3, wswz = n0 & 4, rswz = lo & 4;
    const int rows_total = in_features / 16;
    const int n_groups = (out_features + n_group_cols - 1) / n_group_cols;
    // stg_slots is 8 (shipped) or 12 (STRATA_EXL3_WMMA_STG_PAD: 16-byte aligned + 8-half pad so 8-lane
    // ds_read_b128 operand loads hit all 32 LDS banks conflict-free).
    alignas(16) __shared__ __half2 sh_a[k_chunk][16 * row_tiles][stg_slots];
    // Wave-private transposed swizzled B staging (8 KiB total): eliminates 16 __shfl_sync/K-tile
    // and delivers conflict-free ds_load_b128 WMMA B fragments (2 loads on gfx11, 1 on gfx12).
    alignas(16) __shared__ uint32_t sh_bt[warps][16][8];
    using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
    using v8f32 = float __attribute__((ext_vector_type(8)));
    const WmmaLanePlan<bits> lp = make_wmma_lane_plan<bits>(lane, frac);
    const int tile_words = 8 * bits + 4 * frac;
    {   // blockIdx.y is the 256-column band (grid dim `bands`); each band grid-strides the row tiles.
        const int subtile = (int) blockIdx.y * warps + wave;
        const bool active = subtile * 16 < out_features;
        (void) n_groups;
        const uint32_t* tr_u32 = reinterpret_cast<const uint32_t*>(trellis);
        const uint32_t* tr_base = rdna_native::uni_ptr(
            Band8 ? (tr_u32 + ((size_t)(subtile / 8) * (size_t) rows_total * 8 + (size_t)(subtile % 8)) * (size_t) tile_words)
                  : (tr_u32 + (size_t) subtile * (size_t) tile_words));
        const size_t kt_stride = static_cast<size_t>(__builtin_amdgcn_readfirstlane(
            Band8 ? (8 * tile_words) : ((out_features / 16) * tile_words)));
        const bool two_word = (frac == 0) && WmmaLanePlan<bits>::kTwoInt;
        auto load_b = [&](int kt, uint32_t (&dst)[4]) {
            dst[0] = dst[1] = dst[2] = dst[3] = 0u;
            if (!active || kt >= rows_total) return;
            const uint32_t* tw = tr_base + static_cast<size_t>(kt) * kt_stride;
            dst[0] = tw[lp.off[0]];
            dst[1] = tw[lp.off[1]];
            if (!two_word) {
                dst[2] = tw[lp.off[2]];
                dst[3] = tw[lp.off[3]];
            }
        };
        for (int base_m = blockIdx.x * 16 * row_tiles; base_m < rows; base_m += gridDim.x * 16 * row_tiles) {
            const int match_count = min(16 * row_tiles, rows - base_m);
            v8f32 acc[row_tiles];
            #pragma unroll
            for (int rt = 0; rt < row_tiles; ++rt) acc[rt] = {};
            uint32_t rb[kDB][4];
            #pragma unroll
            for (int p = 0; p < kDB; ++p) load_b(p, rb[p]);
            for (int kc = 0; kc < rows_total; kc += k_chunk) {
                const int kct = min(k_chunk, rows_total - kc);
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
                if constexpr (stg_slots % 4 == 0) {
                    const Exl3SrdHandle srd_in = exl3_make_srd(
                        input16 + (size_t) base_m * in_features + kc * 16, match_count, in_features, kct * 16);
                    const int stride_bytes = in_features * 2;
                    for (int i = threadIdx.x; i < kct * 16 * row_tiles * 2; i += 512) {
                        const int p4 = i & 1;
                        const int m = (i >> 1) % (16 * row_tiles);
                        const int k = i / (16 * row_tiles * 2);
                        const uint4 v = exl3_srd_load_b128(srd_in, m * stride_bytes + k * 32 + p4 * 16);
                        *reinterpret_cast<uint4*>(&sh_a[k][m][p4 * 4]) = v;
                    }
                } else
#endif
                {
                    for (int i = threadIdx.x; i < kct * 16 * row_tiles * 8; i += 512) {
                        const int p = i & 7, m = (i >> 3) % (16 * row_tiles), k = i / (16 * row_tiles * 8);
                        const int m_idx = m < match_count ? base_m + m : -1;
                        const __half2 zero2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
                        sh_a[k][m][p] = m_idx < 0 ? zero2 :
                            *reinterpret_cast<const __half2*>(input16 + (size_t) m_idx * in_features + (kc + k) * 16 + p * 2);
                    }
                }
                wmma_block_lds_sync();
                for (int k = 0; k < kct; ++k) {
                    const int kt = kc + k;
                    const int slot = kt & (kDB - 1);
                    uint32_t raw_cur[4] = {rb[slot][0], rb[slot][1], rb[slot][2], rb[slot][3]};
                    load_b(kt + kDB, rb[slot]);
                    __builtin_amdgcn_sched_barrier(0);
                    uint32_t d00 = 0, d01 = 0, d10 = 0, d11 = 0;
                    if (active) exl3_wmma_decode_raw<bits>(raw_cur, lp, d00, d01, d10, d11);
                    sh_bt[wave][n0][g4 ^ wswz] = d00;
                    sh_bt[wave][n0][(g4 + 4) ^ wswz] = d01;
                    sh_bt[wave][n0 + 8][g4 ^ wswz] = d10;
                    sh_bt[wave][n0 + 8][(g4 + 4) ^ wswz] = d11;
                    wmma_wave_lds_sync();
#if defined(__gfx1200__) || defined(__gfx1201__)
                    using v8f16 = _Float16 __attribute__((ext_vector_type(8)));
                    const uint4 b4 = *reinterpret_cast<const uint4*>(&sh_bt[wave][lo][(4 * hi) ^ rswz]);
                    const v8f16 b8 = __builtin_bit_cast(v8f16, b4);
                    #pragma unroll
                    for (int rt = 0; rt < row_tiles; ++rt) {
                        const int m = rt * 16 + lo;
                        const uint4 a4 = *reinterpret_cast<const uint4*>(&sh_a[k][m][4 * hi]);
                        acc[rt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                            __builtin_bit_cast(v8f16, a4), b8, acc[rt]);
                    }
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
                    const uint4 b0 = *reinterpret_cast<const uint4*>(&sh_bt[wave][lo][0 ^ rswz]);
                    const uint4 b1 = *reinterpret_cast<const uint4*>(&sh_bt[wave][lo][4 ^ rswz]);
                    const uint32_t bw[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
                    const v16f16 b = __builtin_bit_cast(v16f16, bw);
                    #pragma unroll
                    for (int rt = 0; rt < row_tiles; ++rt) {
                        const int m = rt * 16 + lo;
                        v16f16 a;
                        if constexpr (stg_slots % 4 == 0) {
                            const uint4 a0 = *reinterpret_cast<const uint4*>(&sh_a[k][m][0]);
                            const uint4 a1 = *reinterpret_cast<const uint4*>(&sh_a[k][m][4]);
                            const uint32_t aw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                            a = __builtin_bit_cast(v16f16, aw);
                        } else {
                            uint32_t* ap = reinterpret_cast<uint32_t*>(&a);
                            #pragma unroll
                            for (int pair = 0; pair < 8; ++pair)
                                ap[pair] = __builtin_bit_cast(uint32_t, sh_a[k][m][pair]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        __builtin_amdgcn_s_setprio(1);
                        acc[rt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[rt]);
                        __builtin_amdgcn_s_setprio(0);
                        __builtin_amdgcn_sched_barrier(0);
                    }
#else
                    (void) lo; (void) hi; (void) rswz;
                    __builtin_trap();   // the runtime gate never launches this on another arch
#endif
                }
                wmma_block_lds_sync();
            }
            #pragma unroll
            for (int rt = 0; rt < row_tiles; ++rt) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rel = rt * 16 + strata::kernels::rdna_wmma_row(e, hi);
                    if (active && rel < match_count)
                        output[(size_t)(base_m + rel) * out_features + subtile * 16 + lo] = acc[rt][e];
                }
            }
        }
    }
}

// Native INT8 WMMA EXL3 mul1 kernel (adapted from ExLlamaV3 v1.7.4 moe_pipe_i8):
// Decodes mul1 weights directly to signed int8 via (sad_u8 - 509) >> 2, quantizes each 128-K
// activation chunk per-row on the fly in LDS (zero extra VRAM, const input16 untouched), and
// runs v_wmma_i32_16x16x16_iu8 (2x WMMA peak on RDNA4 gfx12, 1/2 LDS & operand VGPRs on gfx11).
static constexpr float kExl3Mul1I8Scale = 4.0f * (1774.0f / 262144.0f);

__device__ __forceinline__ uint16_t exl3_wmma_mul1_i8_hashed(uint32_t ha, uint32_t hb) {
    const int s0 = static_cast<int>(__builtin_amdgcn_sad_u8(ha, 0u, 0xFFFFFE03u)) >> 2;
    const int s1 = static_cast<int>(__builtin_amdgcn_sad_u8(hb, 0u, 0xFFFFFE03u)) >> 2;
    return static_cast<uint16_t>(__builtin_amdgcn_perm(static_cast<uint32_t>(s1), static_cast<uint32_t>(s0), 0x0c0c0400u));
}

__device__ __forceinline__ uint16_t exl3_wmma_mul1_i8(uint32_t x0, uint32_t x1) {
    return exl3_wmma_mul1_i8_hashed(rdna_native::hash16(x0), rdna_native::hash16(x1));
}

template <int bits>
__device__ __forceinline__ void exl3_wmma_decode_raw_i8(
        const uint32_t* raw, const WmmaLanePlan<bits>& lp,
        uint16_t& p00, uint16_t& p01, uint16_t& p10, uint16_t& p11) {
    if (lp.frac_flag != 0) {
        const uint32_t r0 = __builtin_amdgcn_alignbit(raw[0], raw[1], lp.sh[0]);
        const uint32_t r1 = __builtin_amdgcn_alignbit(raw[2], raw[3], lp.sh[1]);
        p00 = exl3_wmma_mul1_i8(r0 >> (3 * bits + 2), r0 >> (2 * bits + 1));
        p01 = exl3_wmma_mul1_i8(r0 >> (bits + 1),     r0);
        p10 = exl3_wmma_mul1_i8(r1 >> (3 * bits + 2), r1 >> (2 * bits + 1));
        p11 = exl3_wmma_mul1_i8(r1 >> (bits + 1),     r1);
        return;
    }
    if constexpr (bits == 2) {
        const uint32_t w = __builtin_amdgcn_alignbit(raw[0], raw[1], lp.sh[0]);
        p00 = exl3_wmma_mul1_i8(w >> 14, w >> 12);
        p01 = exl3_wmma_mul1_i8(w >> 10, w >> 8);
        p10 = exl3_wmma_mul1_i8(w >> 6,  w >> 4);
        p11 = exl3_wmma_mul1_i8(w >> 2,  w);
    } else if constexpr (bits == 3) {
        const uint32_t w7 = __builtin_amdgcn_alignbit(raw[0], raw[1], lp.sh[0]);
        const uint32_t w3 = (lp.sh[0] >= 20u) ? (raw[0] >> (lp.sh[0] - 20u))
                                              : __builtin_amdgcn_alignbit(raw[0], raw[1], lp.sh[0] + 12u);
        p00 = exl3_wmma_mul1_i8(w3 >> 9, w3 >> 6);
        p01 = exl3_wmma_mul1_i8(w3 >> 3, w3);
        p10 = exl3_wmma_mul1_i8(w7 >> 9, w7 >> 6);
        p11 = exl3_wmma_mul1_i8(w7 >> 3, w7);
    } else if constexpr (bits == 4) {
        const uint32_t s = __builtin_amdgcn_alignbit(raw[0], raw[1], 20u);
        p00 = exl3_wmma_mul1_i8_hashed(rdna_native::hash16(s >> 8),       rdna_native::hash16(s >> 4));
        p01 = exl3_wmma_mul1_i8_hashed(rdna_native::hash16(s),            rdna_native::hash16_hi(raw[1]));
        p10 = exl3_wmma_mul1_i8_hashed(rdna_native::hash16(raw[1] >> 12), rdna_native::hash16(raw[1] >> 8));
        p11 = exl3_wmma_mul1_i8_hashed(rdna_native::hash16(raw[1] >> 4),  rdna_native::hash16(raw[1]));
    } else {
        auto run4 = [&](uint32_t a, uint32_t b, uint32_t sh, uint16_t& q0, uint16_t& q1) {
            const uint64_t ab = (uint64_t(a) << 32) | b;
            q0 = exl3_wmma_mul1_i8(static_cast<uint32_t>(ab >> (sh + 3 * bits)),
                                   static_cast<uint32_t>(ab >> (sh + 2 * bits)));
            q1 = exl3_wmma_mul1_i8(static_cast<uint32_t>(ab >> (sh + bits)),
                                   static_cast<uint32_t>(ab >> sh));
        };
        run4(raw[0], raw[1], lp.sh[0], p00, p01);
        run4(raw[2], raw[3], lp.sh[1], p10, p11);
    }
}

template <int bits, int row_tiles, bool batched = false, bool Band8 = false, bool gate_up_pair = false>
__global__ void __launch_bounds__(512) routed_wmma_i8_kernel(const uint16_t* __restrict__ input16,
                                                             const uint16_t* __restrict__ trellis,
                                                             float* __restrict__ output,
                                                             int rows, int in_features, int out_features,
                                                             const Exl3Group* __restrict__ groups = nullptr, int projection = 0,
                                                             int frac = 0,
                                                             const uint16_t* __restrict__ input16_up = nullptr,
                                                             float* __restrict__ output_up = nullptr,
                                                             const uint16_t* __restrict__ trellis_up = nullptr) {
    if constexpr (gate_up_pair) {
        const int proj = (int) (blockIdx.z & 1u);
        if constexpr (batched) {
            const Exl3Group* __restrict__ gp = groups + (blockIdx.z >> 1);
            const int g_first = gp->first;
            rows = gp->rows;
            input16 = (proj == 0 ? input16 : input16_up) + (size_t) g_first * in_features;
            output = (proj == 0 ? output : output_up) + (size_t) g_first * out_features;
            trellis = proj == 0 ? gp->gate.trellis : gp->up.trellis;
        } else if (proj != 0) {
            input16 = input16_up;
            output = output_up;
            trellis = trellis_up;
        }
    } else if constexpr (batched) {
        const Exl3Group* __restrict__ gp = groups + blockIdx.z;
        const int g_first = gp->first;
        rows = gp->rows;
        input16 += (size_t) g_first * in_features;
        output += (size_t) g_first * out_features;
        trellis = projection == 0 ? gp->gate.trellis : (projection == 1 ? gp->up.trellis : gp->down.trellis);
    }
    constexpr int warps = 16;
    constexpr int k_chunk = 8;
    constexpr int kDB = (row_tiles >= 4) ? 2 : 4;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lo = lane & 15, hi = lane >> 4;
    const int n0 = lane >> 2, g4 = lane & 3;
    const int rows_total = in_features / 16;
    // 16 bytes/row = 4 banks/row -> zero bank conflicts, <= 12 KiB total LDS across all row_tiles.
    alignas(16) __shared__ uint32_t sh_a_i8[k_chunk][16 * row_tiles][4];
    alignas(16) __shared__ float sh_ascale[16 * row_tiles];
    alignas(16) __shared__ uint16_t sh_bt_i8[warps][16][8];
    using v8f32 = float __attribute__((ext_vector_type(8)));
    using v8i32 = int32_t __attribute__((ext_vector_type(8)));
    const WmmaLanePlan<bits> lp = make_wmma_lane_plan<bits>(lane, frac);
    const int tile_words = 8 * bits + 4 * frac;
    const int subtile = (int) blockIdx.y * warps + wave;
    const bool active = subtile * 16 < out_features;
    const uint32_t* tr_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const uint32_t* tr_base = rdna_native::uni_ptr(
        Band8 ? (tr_u32 + ((size_t)(subtile / 8) * (size_t) rows_total * 8 + (size_t)(subtile % 8)) * (size_t) tile_words)
              : (tr_u32 + (size_t) subtile * (size_t) tile_words));
    const size_t kt_stride = static_cast<size_t>(__builtin_amdgcn_readfirstlane(
        Band8 ? (8 * tile_words) : ((out_features / 16) * tile_words)));
    const bool two_word = (frac == 0) && WmmaLanePlan<bits>::kTwoInt;
    auto load_b = [&](int kt, uint32_t (&dst)[4]) {
        dst[0] = dst[1] = dst[2] = dst[3] = 0u;
        if (!active || kt >= rows_total) return;
        const uint32_t* tw = tr_base + static_cast<size_t>(kt) * kt_stride;
        dst[0] = tw[lp.off[0]];
        dst[1] = tw[lp.off[1]];
        if (!two_word) {
            dst[2] = tw[lp.off[2]];
            dst[3] = tw[lp.off[3]];
        }
    };
    auto quant_pack4 = [](float v0, float v1, float v2, float v3, float inv) -> uint32_t {
        auto q = [&](float v) -> uint32_t {
            int iv = __float2int_rn(v * inv);
            iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
            return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv)));
        };
        return q(v0) | (q(v1) << 8) | (q(v2) << 16) | (q(v3) << 24);
    };
    for (int base_m = blockIdx.x * 16 * row_tiles; base_m < rows; base_m += gridDim.x * 16 * row_tiles) {
        const int match_count = min(16 * row_tiles, rows - base_m);
        v8f32 acc[row_tiles];
        #pragma unroll
        for (int rt = 0; rt < row_tiles; ++rt) acc[rt] = {};
        uint32_t rb[kDB][4];
        #pragma unroll
        for (int p = 0; p < kDB; ++p) load_b(p, rb[p]);
        for (int kc = 0; kc < rows_total; kc += k_chunk) {
            const int kct = min(k_chunk, rows_total - kc);
            const int k_elems = kct * 16;
            // Quantize this 128-K chunk per row directly into sh_a_i8 + sh_ascale (1 warp per row).
            #pragma unroll
            for (int rt = 0; rt < row_tiles; ++rt) {
                const int m = rt * 16 + wave;
                float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
                const int elem = lane * 4;
                if (m < match_count && elem < k_elems) {
                    const uint2 raw4 = *reinterpret_cast<const uint2*>(
                        input16 + (size_t)(base_m + m) * in_features + kc * 16 + elem);
                    const __half2 h01 = __builtin_bit_cast(__half2, raw4.x);
                    const __half2 h23 = __builtin_bit_cast(__half2, raw4.y);
                    v0 = __low2float(h01);  v1 = __high2float(h01);
                    v2 = __low2float(h23);  v3 = __high2float(h23);
                }
                float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                am = fmaxf(am, rdna_native::xor_f32<1>(am));
                am = fmaxf(am, rdna_native::xor_f32<2>(am));
                am = fmaxf(am, rdna_native::xor_f32<4>(am));
                am = fmaxf(am, rdna_native::xor_f32<8>(am));
                am = fmaxf(am, rdna_native::xor_f32<16>(am));
                const float inv = am > 0.f ? (127.0f / am) : 0.f;
                if (lane == 0) sh_ascale[m] = (am * (1.0f / 127.0f)) * kExl3Mul1I8Scale;
                sh_a_i8[lane >> 2][m][lane & 3] = quant_pack4(v0, v1, v2, v3, inv);
            }
            wmma_block_lds_sync();
            v8i32 ci[row_tiles];
            #pragma unroll
            for (int rt = 0; rt < row_tiles; ++rt) ci[rt] = {};
            for (int k = 0; k < kct; ++k) {
                const int kt = kc + k;
                const int slot = kt & (kDB - 1);
                uint32_t raw_cur[4] = {rb[slot][0], rb[slot][1], rb[slot][2], rb[slot][3]};
                load_b(kt + kDB, rb[slot]);
                __builtin_amdgcn_sched_barrier(0);
                uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
                if (active) exl3_wmma_decode_raw_i8<bits>(raw_cur, lp, p00, p01, p10, p11);
                sh_bt_i8[wave][n0][g4] = p00;
                sh_bt_i8[wave][n0][g4 + 4] = p01;
                sh_bt_i8[wave][n0 + 8][g4] = p10;
                sh_bt_i8[wave][n0 + 8][g4 + 4] = p11;
                wmma_wave_lds_sync();
#if defined(__gfx1200__) || defined(__gfx1201__)
                using v2i32 = int32_t __attribute__((ext_vector_type(2)));
                const uint2 b2 = *reinterpret_cast<const uint2*>(&sh_bt_i8[wave][lo][4 * hi]);
                const v2i32 b8 = __builtin_bit_cast(v2i32, b2);
                #pragma unroll
                for (int rt = 0; rt < row_tiles; ++rt) {
                    const int m = rt * 16 + lo;
                    const uint2 a2 = *reinterpret_cast<const uint2*>(&sh_a_i8[k][m][2 * hi]);
                    ci[rt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, __builtin_bit_cast(v2i32, a2), true, b8, ci[rt], false);
                }
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
                using v4i32 = int32_t __attribute__((ext_vector_type(4)));
                const uint4 b4 = *reinterpret_cast<const uint4*>(&sh_bt_i8[wave][lo][0]);
                const v4i32 b16 = __builtin_bit_cast(v4i32, b4);
                #pragma unroll
                for (int rt = 0; rt < row_tiles; ++rt) {
                    const int m = rt * 16 + lo;
                    const uint4 a4 = *reinterpret_cast<const uint4*>(&sh_a_i8[k][m][0]);
                    __builtin_amdgcn_sched_barrier(0);
                    __builtin_amdgcn_s_setprio(1);
                    ci[rt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, __builtin_bit_cast(v4i32, a4), true, b16, ci[rt], false);
                    __builtin_amdgcn_s_setprio(0);
                    __builtin_amdgcn_sched_barrier(0);
                }
#else
                (void) lo; (void) hi;
                __builtin_trap();
#endif
            }
            #pragma unroll
            for (int rt = 0; rt < row_tiles; ++rt) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rel = rt * 16 + strata::kernels::rdna_wmma_row(e, hi);
                    acc[rt][e] += static_cast<float>(ci[rt][e]) * sh_ascale[rel];
                }
            }
            wmma_block_lds_sync();
        }
        #pragma unroll
        for (int rt = 0; rt < row_tiles; ++rt) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rel = rt * 16 + strata::kernels::rdna_wmma_row(e, hi);
                if (active && rel < match_count)
                    output[(size_t)(base_m + rel) * out_features + subtile * 16 + lo] = acc[rt][e];
            }
        }
    }
}

static bool exl3_wmma_i8_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_EXL3_WMMA_I8");
        if (e && *e) return std::atoi(e) != 0;
        // Default ON on RDNA4 (gfx12: 2x INT8 WMMA peak), opt-in on RDNA3 (gfx11: 1x FP16 rate).
        int dev = 0;
        cudaDeviceProp p{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            return std::strncmp(p.gcnArchName, "gfx12", 5) == 0;
        }
        (void) cudaGetLastError();
        return false;
    }();
    return on;
}

// Gather the group's input rows, fold this projection's suh and the input-side Hadamard, emit f16
// (the fork's exl3_routed_input_h128, shuffle form).  `input_rows` indexes the TOKEN rows of `x`
// (gate/up); the down projection's input is already route-major (the silu's slab), so it passes
// null and each route reads its own row.
template <bool batched = false>
__global__ void gather_h128_f16_kernel(const uint16_t* __restrict__ x, const int* __restrict__ input_rows,
                                       const uint16_t* __restrict__ suh, uint16_t* __restrict__ out, int in_features,
                                       const Exl3Group* __restrict__ groups = nullptr, int projection = 0) {
    int route = blockIdx.y;
    if constexpr (batched) {
        const Exl3Group* __restrict__ gp = groups + blockIdx.z;
        if (route >= gp->rows) return;
        route += gp->first;
        suh = projection == 0 ? gp->gate.suh : (projection == 1 ? gp->up.suh : gp->down.suh);
    }
    const int lane = threadIdx.x;
    const uint16_t* src = x + (size_t) (input_rows ? input_rows[route] : route) * in_features;
    uint16_t* dst = out + (size_t) route * in_features;
    const int base = blockIdx.x * 128 + lane * 4;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = dh2f(src[base + i]) * dh2f(suh[base + i]);
    float h0 = v[0] + v[1], h1 = v[0] - v[1], h2 = v[2] + v[3], h3 = v[2] - v[3];
    float s0 = h0 + h2, d0 = h1 + h3, s1 = h0 - h2, d1 = h1 - h3;
    h0 = s0; h1 = d0; h2 = s1; h3 = d1;
    exl3_had32_in4(h0, h1, h2, h3, lane);
    dst[base + 0] = __half_as_ushort(__float2half_rn(h0 * 0.08838834764831845f));
    dst[base + 1] = __half_as_ushort(__float2half_rn(h1 * 0.08838834764831845f));
    dst[base + 2] = __half_as_ushort(__float2half_rn(h2 * 0.08838834764831845f));
    dst[base + 3] = __half_as_ushort(__float2half_rn(h3 * 0.08838834764831845f));
}

// Fused gate + up input gather/suh/Hadamard: reads x[input_rows[route]] ONCE into registers and
// emits bit-identical FP16 activations for gate (`out_gate`) and up (`out_up`).
template <bool batched = false>
__global__ void __launch_bounds__(32) gather_h128_gate_up_f16_kernel(
        const uint16_t* __restrict__ x, const int* __restrict__ input_rows,
        const uint16_t* __restrict__ suh_gate, const uint16_t* __restrict__ suh_up,
        uint16_t* __restrict__ out_gate, uint16_t* __restrict__ out_up, int in_features,
        const Exl3Group* __restrict__ groups = nullptr) {
    int route = blockIdx.y;
    if constexpr (batched) {
        const Exl3Group* __restrict__ gp = groups + blockIdx.z;
        if (route >= gp->rows) return;
        route += gp->first;
        suh_gate = gp->gate.suh;
        suh_up = gp->up.suh;
    }
    const int lane = threadIdx.x;
    const uint16_t* src = x + (size_t) (input_rows ? input_rows[route] : route) * in_features;
    const int base = blockIdx.x * 128 + lane * 4;
    float x_in[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) x_in[i] = dh2f(src[base + i]);

    auto emit = [&](const uint16_t* __restrict__ suh, uint16_t* __restrict__ out_base) {
        float v0 = x_in[0] * dh2f(suh[base + 0]), v1 = x_in[1] * dh2f(suh[base + 1]);
        float v2 = x_in[2] * dh2f(suh[base + 2]), v3 = x_in[3] * dh2f(suh[base + 3]);
        float h0 = v0 + v1, h1 = v0 - v1, h2 = v2 + v3, h3 = v2 - v3;
        float s0 = h0 + h2, d0 = h1 + h3, s1 = h0 - h2, d1 = h1 - h3;
        h0 = s0; h1 = d0; h2 = s1; h3 = d1;
        exl3_had32_in4(h0, h1, h2, h3, lane);
        uint16_t* dst = out_base + (size_t) route * in_features + base;
        dst[0] = __half_as_ushort(__float2half_rn(h0 * 0.08838834764831845f));
        dst[1] = __half_as_ushort(__float2half_rn(h1 * 0.08838834764831845f));
        dst[2] = __half_as_ushort(__float2half_rn(h2 * 0.08838834764831845f));
        dst[3] = __half_as_ushort(__float2half_rn(h3 * 0.08838834764831845f));
    };
    emit(suh_gate, out_gate);
    emit(suh_up, out_up);
}

// Fused gate+up output Hadamard + svh + FP16 SiLU + down input suh + 128-wide Hadamard:
// eliminates both intermediate global-memory writes/reads (`w.g` and `w.h`) and two kernel launches
// while preserving bit-for-bit identical FP16 rounding at every stage.
template <bool batched = false>
__global__ void __launch_bounds__(32) postscale_silu_down_in_f16_kernel(
        const float* __restrict__ z_gate, const float* __restrict__ z_up,
        const uint16_t* __restrict__ svh_gate, const uint16_t* __restrict__ svh_up,
        const uint16_t* __restrict__ suh_down,
        uint16_t* __restrict__ out_down_in, int ff,
        const Exl3Group* __restrict__ groups = nullptr) {
    int r = blockIdx.y;
    if constexpr (batched) {
        const Exl3Group* __restrict__ gp = groups + blockIdx.z;
        if (r >= gp->rows) return;
        r += gp->first;
        svh_gate = gp->gate.svh;
        svh_up = gp->up.svh;
        suh_down = gp->down.suh;
    }
    const int lane = threadIdx.x, base = blockIdx.x * HAD;
    auto out_had = [&](const float* __restrict__ z, float (&h)[4]) {
        float rv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            rv[i] = exl3_had32_diff(z[(size_t) r * ff + base + lane + 32 * i], lane);
        const float a0 = rv[0] + rv[1], a1 = rv[0] - rv[1], a2 = rv[2] + rv[3], a3 = rv[2] - rv[3];
        h[0] = a0 + a2; h[1] = a1 + a3; h[2] = a0 - a2; h[3] = a1 - a3;
    };
    float hg[4], hu[4];
    out_had(z_gate, hg);
    out_had(z_up, hu);

    __shared__ uint16_t sh_h[128];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int off = lane + 32 * i;
        const int idx = base + off;
        const uint16_t g16 = __half_as_ushort(__float2half_rn(hg[i] * 0.08838834764831845f * dh2f(svh_gate[idx])));
        const uint16_t u16 = __half_as_ushort(__float2half_rn(hu[i] * 0.08838834764831845f * dh2f(svh_up[idx])));
        const float gv = dh2f(g16);
        const float s = gv / (1.0f + expf(-gv));
        sh_h[off] = __half_as_ushort(__float2half_rn(s * dh2f(u16)));
    }
    __syncthreads();

    const int qbase = base + lane * 4;
    float v0 = dh2f(sh_h[lane * 4 + 0]) * dh2f(suh_down[qbase + 0]);
    float v1 = dh2f(sh_h[lane * 4 + 1]) * dh2f(suh_down[qbase + 1]);
    float v2 = dh2f(sh_h[lane * 4 + 2]) * dh2f(suh_down[qbase + 2]);
    float v3 = dh2f(sh_h[lane * 4 + 3]) * dh2f(suh_down[qbase + 3]);
    float h0 = v0 + v1, h1 = v0 - v1, h2 = v2 + v3, h3 = v2 - v3;
    float s0 = h0 + h2, d0 = h1 + h3, s1 = h0 - h2, d1 = h1 - h3;
    h0 = s0; h1 = d0; h2 = s1; h3 = d1;
    exl3_had32_in4(h0, h1, h2, h3, lane);
    uint16_t* dst = out_down_in + (size_t) r * ff + qbase;
    dst[0] = __half_as_ushort(__float2half_rn(h0 * 0.08838834764831845f));
    dst[1] = __half_as_ushort(__float2half_rn(h1 * 0.08838834764831845f));
    dst[2] = __half_as_ushort(__float2half_rn(h2 * 0.08838834764831845f));
    dst[3] = __half_as_ushort(__float2half_rn(h3 * 0.08838834764831845f));
}

// The output-side Hadamard + svh for the group's rows: the f16 form the silu consumes, and the f32
// form the down projection writes (the same math as postscale_batched_kernel, without the per-expert
// mat descriptor: this path is one expert).
template <bool batched = false, bool fuse_silu = false>
__global__ void __launch_bounds__(32) postscale_rows_f16_kernel(
        const float* __restrict__ z, const uint16_t* __restrict__ svh,
        uint16_t* __restrict__ y, int n,
        const Exl3Group* __restrict__ groups = nullptr, int projection = 0,
        const uint16_t* __restrict__ gate = nullptr) {
    int r = blockIdx.y;
    if constexpr (batched) {
        const Exl3Group* __restrict__ gp = groups + blockIdx.z;
        if (r >= gp->rows) return;
        r += gp->first;
        svh = projection == 0 ? gp->gate.svh : gp->up.svh;
    }
    const int lane = threadIdx.x, base = blockIdx.x * HAD;
    float rv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        rv[i] = exl3_had32_diff(z[(size_t) r * n + base + lane + 32 * i], lane);
    const float a0 = rv[0] + rv[1], a1 = rv[0] - rv[1], a2 = rv[2] + rv[3], a3 = rv[2] - rv[3];
    const float h[4] = {a0 + a2, a1 + a3, a0 - a2, a1 - a3};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = base + lane + 32 * i;
        const size_t at = (size_t) r * n + idx;
        const uint16_t sc = __half_as_ushort(__float2half_rn(h[i] * 0.08838834764831845f * dh2f(svh[idx])));
        if constexpr (fuse_silu) {
            const float gv = dh2f(gate[at]);
            const float s = gv / (1.0f + expf(-gv));
            y[at] = __half_as_ushort(__float2half_rn(s * dh2f(sc)));
        } else {
            y[at] = sc;
        }
    }
}

template <bool batched = false, bool accumulate = false>
__global__ void __launch_bounds__(32) postscale_rows_f32_kernel(
        const float* __restrict__ z, const uint16_t* __restrict__ svh,
        float* __restrict__ y, int n,
        const Exl3Group* __restrict__ groups = nullptr, const int* destinations = nullptr,
        const float* weights = nullptr, int top_k = 0) {
    static_assert(!(batched && accumulate));
    int r = blockIdx.y;
    if constexpr (batched) {
        const Exl3Group* __restrict__ gp = groups + blockIdx.z;
        if (r >= gp->rows) return;
        r += gp->first;
        svh = gp->down.svh;
    }
    const int lane = threadIdx.x, base = blockIdx.x * HAD;
    float rv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        rv[i] = exl3_had32_diff(z[(size_t) r * n + base + lane + 32 * i], lane);
    const float a0 = rv[0] + rv[1], a1 = rv[0] - rv[1], a2 = rv[2] + rv[3], a3 = rv[2] - rv[3];
    const float h[4] = {a0 + a2, a1 + a3, a0 - a2, a1 - a3};
    if constexpr (accumulate) {
        const int pair = destinations[r];
        float* row_dst = y + (size_t) (pair / top_k) * n;
        const float wgt = weights[pair];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = base + lane + 32 * i;
            const float value = h[i] * 0.08838834764831845f * dh2f(svh[idx]);
            row_dst[idx] = fmaf(wgt, value, row_dst[idx]);
        }
    } else {
        const int dst = batched ? destinations[r] : r;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = base + lane + 32 * i;
            y[(size_t) dst * n + idx] = h[i] * 0.08838834764831845f * dh2f(svh[idx]);
        }
    }
}

// The answer is per device (a mixed-gfx machine must not run gfx11 fragments elsewhere) and must not
// freeze a failed query: cache successful queries keyed by the current device id, retry failures.
bool exl3_wmma_device() {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static std::mutex mu;
    static std::unordered_map<int, bool> cache;
    {
        std::lock_guard<std::mutex> lock(mu);
        const auto hit = cache.find(dev);
        if (hit != cache.end()) return hit->second;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
    const bool ok = strata::kernels::gfx_arch_is_rdna34_wmma(prop.gcnArchName);
    std::lock_guard<std::mutex> lock(mu);
    cache.emplace(dev, ok);
    return ok;
}

}  // namespace

namespace {

// The shared body of exl3_moe_group_wmma and its EXPERIMENTAL band8 twin (stage-2 prefill).
// Band8=true runs the SAME launch sequence with routed_wmma_kernel's Band8 tile addressing -
// the within-tile decode, Hadamard, F16 rounding, WMMA accumulation, reduction and padding are
// the template's unchanged instructions - over trellis views in the CPU-repacked band8 order
// (layout contract at exl3_experimental_band8_rows).  Everything specific to the band8 arm sits
// BEFORE anything enqueues: band8_matrix_valid eligibility (cb=mul1 K2/K2.5/K3/K4, ki/nj %8,
// 4-byte tile alignment), the experiment's rows 16..512 (the native entry keeps 1..65535), a
// workspace-device match and NO growth - the caller must have pre-reserved
// reserve()/reserve_group_scratch(rows, k, ff, n, true), and a short workspace returns false
// with nothing enqueued, so capture stays allocation-free.  Packed bytes are never handed to a
// native reader: there is no fallback.  input_rows values are trusted exactly as the native
// entry trusts them (the callers' contract).
template <bool Band8 = false, bool Strict = false, bool Accumulate = false>
bool moe_group_wmma_impl(const Exl3Mat& gate, const Exl3Mat& up, const Exl3Mat& down, int rows,
                         const uint16_t* x, const int* input_rows, float* out, void* stream,
                         Exl3MoeWorkspace& workspace, const float* weights = nullptr,
                         const int32_t* pair = nullptr, int top_k = 0) {
    if (!exl3_wmma_device()) return false;
    if constexpr (Band8) {
        for (const Exl3Mat* matrix : {&gate, &up, &down})
            if (!band8_matrix_valid(*matrix))
                return false;   // the band8 rates: cb2 K2/K2.5/K3/K4, Band8 tag, 128-multiple dims, no fallback
        if constexpr (Strict) { if (rows < 16 || rows > 512) return false; }   // the EXPERIMENT's range only
    } else {
        for (const Exl3Mat* matrix : {&gate, &up, &down})
            if (!matrix->trellis || !matrix->suh || !matrix->svh || matrix->bits < 2 || matrix->bits > 6 ||
                matrix->frac < 0 || matrix->frac > 1 ||   // K = 2..6.5: the fragment decode's uniform and
                                                          // alternating-step forms (frac is mul1-only, like cb)
                matrix->cb != 2 || matrix->ki <= 0 || matrix->ki > INT32_MAX / 16 ||
                matrix->nj <= 0 || matrix->nj > INT32_MAX / 16 || matrix->ki % 8 || matrix->nj % 8)
                return false;   // the mcg/3inst codebooks, K outside 2..6.5 and non-128-multiple dims stay on the
                                // reconstruct path (the caller takes exl3_moe_group_gemm, which decodes any frac)
    }
    if (rows <= 0 || rows > 65535 || !x || !input_rows || !out || gate.ki != up.ki || gate.nj != up.nj ||
        down.ki != gate.nj || gate.ki <= 0 || gate.nj <= 0 || down.nj <= 0)
        return false;
    const int k = gate.ki * 16, ff = gate.nj * 16, n = down.nj * 16;
    const auto st = (cudaStream_t) stream;
    if constexpr ((Band8 && Strict) || Accumulate) {
        auto& wt = workspace.implementation();
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess || device != wt.device ||
            !workspace.group_tile_fits(rows, k, ff, n, true))
            return false;   // the EXPERIMENT's pre-reserved-only contract; never grow under queued work
    } else {
        workspace.reserve(rows, k, ff, n);
    }
    auto& w = workspace.implementation();
    if constexpr (!(Band8 && Strict) && !Accumulate) {
        w.wmma_x.reserve((size_t) rows * std::max(k, ff));
        w.group_x.reserve((size_t) rows * k);
        w.group_y.reserve((size_t) rows * std::max(ff, n));
    }
    uint16_t* slab = w.wmma_x.p;
    float* y = w.group_y.p;
    const int row_tiles = rows >= 56 ? 4 : (rows >= 24 ? 2 : 1);
    const int m_blocks = std::min((rows + 16 * row_tiles - 1) / (16 * row_tiles), 32);
    const bool fuse_up = (rows >= 16) ||
                         (!Strict && k == 2560 && ff == 640 && n == 2560 &&
                          pf_small_wmma_silu().load(std::memory_order_relaxed));
    const bool stg_pad = exl3_wmma_stg_pad_enabled();
    const bool use_i8 = exl3_wmma_i8_enabled();
    auto launch_wmma_single = [&](const Exl3Mat& m, int in, int outputs) {
        const int bands = (outputs + 255) / 256;
        const int bits = m.bits, frac = m.frac;
        auto launch = [&](auto bits_tag) {
            constexpr int B = decltype(bits_tag)::value;
            if (use_i8) {
                if (row_tiles == 1)
                    routed_wmma_i8_kernel<B, 1, false, Band8><<<dim3(m_blocks, bands), 512, 0, st>>>(
                        slab, m.trellis, y, rows, in, outputs, nullptr, 0, frac);
                else if (row_tiles == 2)
                    routed_wmma_i8_kernel<B, 2, false, Band8><<<dim3(m_blocks, bands), 512, 0, st>>>(
                        slab, m.trellis, y, rows, in, outputs, nullptr, 0, frac);
                else
                    routed_wmma_i8_kernel<B, 4, false, Band8><<<dim3(m_blocks, bands), 512, 0, st>>>(
                        slab, m.trellis, y, rows, in, outputs, nullptr, 0, frac);
                return;
            }
            auto slots = [&](auto slots_tag) {
                constexpr int S = decltype(slots_tag)::value;
                if (row_tiles == 1)
                    routed_wmma_kernel<B, 1, false, S, Band8><<<dim3(m_blocks, bands), 512, 0, st>>>(
                        slab, m.trellis, y, rows, in, outputs, nullptr, 0, frac);
                else if (row_tiles == 2)
                    routed_wmma_kernel<B, 2, false, S, Band8><<<dim3(m_blocks, bands), 512, 0, st>>>(
                        slab, m.trellis, y, rows, in, outputs, nullptr, 0, frac);
                else
                    routed_wmma_kernel<B, 4, false, S, Band8><<<dim3(m_blocks, bands), 512, 0, st>>>(
                        slab, m.trellis, y, rows, in, outputs, nullptr, 0, frac);
            };
            if (stg_pad) slots(std::integral_constant<int, 12>{});
            else slots(std::integral_constant<int, 8>{});
        };
        switch (bits) {
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            case 5: launch(std::integral_constant<int, 5>{}); break;
            default: launch(std::integral_constant<int, 6>{}); break;
        }
    };
    if (fuse_up && gate.bits == up.bits && gate.frac == up.frac) {
        gather_h128_gate_up_f16_kernel<false><<<dim3(k / 128, rows), 32, 0, st>>>(
            x, input_rows, gate.suh, up.suh, slab, w.group_x.p, k);
        const int bands_gu = (ff + 255) / 256;
        auto launch_pair = [&](auto bits_tag) {
            constexpr int B = decltype(bits_tag)::value;
            if (use_i8) {
                if (row_tiles == 1)
                    routed_wmma_i8_kernel<B, 1, false, Band8, true><<<dim3(m_blocks, bands_gu, 2), 512, 0, st>>>(
                        slab, gate.trellis, y, rows, k, ff, nullptr, 0, gate.frac,
                        w.group_x.p, w.z.p, up.trellis);
                else if (row_tiles == 2)
                    routed_wmma_i8_kernel<B, 2, false, Band8, true><<<dim3(m_blocks, bands_gu, 2), 512, 0, st>>>(
                        slab, gate.trellis, y, rows, k, ff, nullptr, 0, gate.frac,
                        w.group_x.p, w.z.p, up.trellis);
                else
                    routed_wmma_i8_kernel<B, 4, false, Band8, true><<<dim3(m_blocks, bands_gu, 2), 512, 0, st>>>(
                        slab, gate.trellis, y, rows, k, ff, nullptr, 0, gate.frac,
                        w.group_x.p, w.z.p, up.trellis);
                return;
            }
            auto slots = [&](auto slots_tag) {
                constexpr int S = decltype(slots_tag)::value;
                if (row_tiles == 1)
                    routed_wmma_kernel<B, 1, false, S, Band8, true><<<dim3(m_blocks, bands_gu, 2), 512, 0, st>>>(
                        slab, gate.trellis, y, rows, k, ff, nullptr, 0, gate.frac,
                        w.group_x.p, w.z.p, up.trellis);
                else if (row_tiles == 2)
                    routed_wmma_kernel<B, 2, false, S, Band8, true><<<dim3(m_blocks, bands_gu, 2), 512, 0, st>>>(
                        slab, gate.trellis, y, rows, k, ff, nullptr, 0, gate.frac,
                        w.group_x.p, w.z.p, up.trellis);
                else
                    routed_wmma_kernel<B, 4, false, S, Band8, true><<<dim3(m_blocks, bands_gu, 2), 512, 0, st>>>(
                        slab, gate.trellis, y, rows, k, ff, nullptr, 0, gate.frac,
                        w.group_x.p, w.z.p, up.trellis);
            };
            if (stg_pad) slots(std::integral_constant<int, 12>{});
            else slots(std::integral_constant<int, 8>{});
        };
        switch (gate.bits) {
            case 2: launch_pair(std::integral_constant<int, 2>{}); break;
            case 3: launch_pair(std::integral_constant<int, 3>{}); break;
            case 4: launch_pair(std::integral_constant<int, 4>{}); break;
            case 5: launch_pair(std::integral_constant<int, 5>{}); break;
            default: launch_pair(std::integral_constant<int, 6>{}); break;
        }
        postscale_silu_down_in_f16_kernel<false><<<dim3(ff / HAD, rows), 32, 0, st>>>(
            y, w.z.p, gate.svh, up.svh, down.suh, slab, ff);
        launch_wmma_single(down, ff, n);
        if constexpr (Accumulate)
            postscale_rows_f32_kernel<false, true><<<dim3(n / HAD, rows), 32, 0, st>>>(
                y, down.svh, out, n, nullptr, pair, weights, top_k);
        else
            postscale_rows_f32_kernel<<<dim3(n / HAD, rows), 32, 0, st>>>(y, down.svh, out, n);
        return true;
    }
    auto project = [&](const Exl3Mat& m, const uint16_t* input, const int* rows_of,
                       uint16_t* f16_out, float* f32_out, const uint16_t* silu_gate = nullptr) {
        const int in = m.ki * 16, outputs = m.nj * 16;
        gather_h128_f16_kernel<<<dim3(in / 128, rows), 32, 0, st>>>(input, rows_of, m.suh, slab, in);
        launch_wmma_single(m, in, outputs);
        if (silu_gate)
            postscale_rows_f16_kernel<false, true><<<dim3(outputs / HAD, rows), 32, 0, st>>>(
                y, m.svh, f16_out, outputs, nullptr, 0, silu_gate);
        else if (f16_out)
            postscale_rows_f16_kernel<<<dim3(outputs / HAD, rows), 32, 0, st>>>(y, m.svh, f16_out, outputs);
        else if constexpr (Accumulate)
            postscale_rows_f32_kernel<false, true><<<dim3(outputs / HAD, rows), 32, 0, st>>>(
                y, m.svh, f32_out, outputs, nullptr, pair, weights, top_k);
        else
            postscale_rows_f32_kernel<<<dim3(outputs / HAD, rows), 32, 0, st>>>(y, m.svh, f32_out, outputs);
    };
    project(gate, x, input_rows, w.g.p, nullptr);
    if (fuse_up) {
        project(up, x, input_rows, w.h.p, nullptr, w.g.p);
    } else {
        project(up, x, input_rows, w.u.p, nullptr);
        const long hidden = (long) rows * ff;
        silu_batched_kernel<<<(unsigned) ((hidden + 255) / 256), 256, 0, st>>>(w.g.p, w.u.p, w.h.p, hidden);
    }
    project(down, w.h.p, nullptr, nullptr, out);   // the silu slab is route-major: no row table
    return true;
}

}  // namespace

bool exl3_moe_group_wmma(const Exl3Mat& gate, const Exl3Mat& up, const Exl3Mat& down, int rows,
                         const uint16_t* x, const int* input_rows, float* out, void* stream,
                         Exl3MoeWorkspace& workspace) {
    // Layout routing: the trio's tags must agree (mixed returns false - nothing enqueued).
    // All-Native keeps the established eligibility and dispatch byte-for-byte; a Band8 tag
    // runs the SAME launch sequence with routed_wmma_kernel's Band8 tile addressing, at this
    // entry's own contract (rows 1..65535, workspace may grow - the 16..512 clamp and the
    // pre-reserved-only policy belong to the experimental entry below).
    if (gate.layout != up.layout || up.layout != down.layout) return false;
    if (gate.layout == Exl3TrellisLayout::Band8)
        return moe_group_wmma_impl<true, false>(gate, up, down, rows, x, input_rows, out, stream, workspace);
    return moe_group_wmma_impl<false, false>(gate, up, down, rows, x, input_rows, out, stream, workspace);
}

bool exl3_moe_group_wmma_accumulate(const Exl3Mat& gate, const Exl3Mat& up, const Exl3Mat& down,
                                   int rows, const uint16_t* x, const int* input_rows, float* sum,
                                   const float* weights, const int32_t* pair, int top_k,
                                   void* stream, Exl3MoeWorkspace& workspace) {
    const bool geom_ok = (gate.ki == 160 && gate.nj == 40 && down.nj == 160) ||
                         (gate.ki == 128 && gate.nj == 32 && down.nj == 128);
    if (!weights || !pair || top_k <= 0 || !geom_ok)
        return false;
    for (const auto* m : {&gate, &up, &down})
        if (m->layout != Exl3TrellisLayout::Native || m->cb != 2 ||
            (m->bits < 3 || m->bits > 5) || (m->frac < 0 || m->frac > 1)) return false;
    return moe_group_wmma_impl<false, false, true>(gate, up, down, rows, x, input_rows, sum, stream,
                                                 workspace, weights, pair, top_k);
}

// EXPERIMENTAL, stage-2 band8 prefill: the gfx11 WMMA group FFN on CPU-repacked band8 trellis
// views.  The ENTRY NAME is the layout contract - every trellis below is band8-packed (tile
// (kt,nt) at ((nt/8)*ki+kt)*8+nt%8 words()) AND carries Exl3Mat.layout == Band8 (untagged
// views are refused); within-tile words and scales are unchanged, and these views must never
// reach a native API.  Contract as exl3_moe_group_wmma (same geometry relation; input_rows is
// the DEVICE row table with TRUSTED, unchecked values; out is DEVICE float [rows,
// down.nj*16]) with three restrictions: rows 16..512 (the experiment's range; the normal
// entry keeps 1..65535), band8_matrix_valid rates (cb=mul1 K2/K2.5/K3/K4, ki/nj %8) and
// a pre-reserved workspace - reserve() + reserve_group_scratch(rows, k, ff, n, true) - BEFORE
// enqueue/capture.  False means nothing was enqueued (a short workspace, an ineligible
// descriptor); there is never a native fallback.
bool exl3_experimental_band8_group_wmma(const Exl3Mat& gate, const Exl3Mat& up, const Exl3Mat& down,
                                        int rows, const uint16_t* x, const int* input_rows,
                                        float* out, void* stream, Exl3MoeWorkspace& workspace) {
    return moe_group_wmma_impl<true, true>(gate, up, down, rows, x, input_rows, out, stream, workspace);
}

bool exl3_moe_expert_batch(const Exl3Group* groups, int count, const uint16_t* x,
                           const int* input_rows, const int* destinations, float* out, void* stream,
                           Exl3MoeWorkspace& workspace, bool small_peer,
                           const Exl3Group* device_groups) {
    if (!groups || count < 2 || count > 32 || !x || !input_rows || !destinations || !out ||
        !exl3_wmma_device()) return false;
    // Layout routing: one tag over every group's whole trio (mixed tags return false before
    // anything is uploaded or launched).  A Band8 tag requires the verified band8 rates
    // (cb=mul1 K2/K2.5/K3/K4) - narrower than this entry's native K2..K6.5 range - and runs
    // routed_wmma_kernel's Band8 fragment reader, everything else unchanged.
    const Exl3TrellisLayout layout = groups[0].gate.layout;
    const bool band8 = layout == Exl3TrellisLayout::Band8;
    if (small_peer && layout != Exl3TrellisLayout::Native) return false;
    int rows = 0, max_rows = 0;
    for (int i = 0; i < count; ++i) {
        const auto& g = groups[i];
        if (g.first != rows || (small_peer ? g.rows < 1 || g.rows >= 16 : g.rows < 16) ||
            g.rows > 4096 - rows ||
            (g.rows >= 24) != (groups[0].rows >= 24)) return false;
        for (int p = 0; p < 3; ++p) {
            const Exl3Mat& m = p == 0 ? g.gate : p == 1 ? g.up : g.down;
            const Exl3Mat& ref = p == 0 ? groups[0].gate : p == 1 ? groups[0].up : groups[0].down;
            if (m.layout != layout || (band8 && !band8_matrix_valid(m))) return false;
            if (small_peer && ((m.bits < 3 || m.bits > 5) || m.frac != 0)) return false;
            // one (bits, frac) per batch: the trellis stride is a kernel argument - a K2/K2.5 mix
            // splits into two launches upstream (the builders stop a run at the boundary)
            if (!m.trellis || !m.suh || !m.svh || m.cb != 2 || m.bits < 2 || m.bits > 6 ||
                m.frac < 0 || m.frac > 1 || m.bits != ref.bits || m.frac != ref.frac ||
                m.ki != ref.ki || m.nj != ref.nj ||
                m.ki <= 0 || m.ki > INT32_MAX / 16 || m.nj <= 0 || m.nj > INT32_MAX / 16 ||
                m.ki % 8 || m.nj % 8) return false;
        }
        if (g.up.ki != g.gate.ki || g.up.nj != g.gate.nj || g.down.ki != g.gate.nj) return false;
        rows += g.rows;
        max_rows = std::max(max_rows, g.rows);
    }
    auto& w = workspace.implementation();
    const int k = groups[0].gate.ki * 16, ff = groups[0].gate.nj * 16, n = groups[0].down.nj * 16;
    if (small_peer && !((k == 2560 && ff == 640 && n == 2560) || (k == 2048 && ff == 512 && n == 2048)))
        return false;
    if ((!device_groups && w.expert_groups.capacity < (size_t) count) ||
        !workspace.group_tile_fits(rows, k, ff, n, true)) {
        if (small_peer) return false;
        throw std::runtime_error("exl3: expert batch workspace would grow under queued work");
    }
    const auto st = (cudaStream_t) stream;
    const Exl3Group* d_groups = device_groups;
    if (!d_groups) {
        if (cudaMemcpyAsync(w.expert_groups.p, groups, count * sizeof(Exl3Group), cudaMemcpyHostToDevice, st) != cudaSuccess)
            throw std::runtime_error("exl3: expert batch descriptor upload failed");
        d_groups = w.expert_groups.p;
    }
    int min_rows = groups[0].rows;
    for (int i = 1; i < count; ++i) min_rows = std::min(min_rows, groups[i].rows);
    const int rt = min_rows >= 56 ? 4 : (groups[0].rows >= 24 ? 2 : 1);
    const int mb = std::min((max_rows + 16 * rt - 1) / (16 * rt), 32);
    const bool fuse_up = !small_peer || pf_small_wmma_silu().load(std::memory_order_relaxed);
    const bool stg_pad = exl3_wmma_stg_pad_enabled();
    const bool use_i8 = exl3_wmma_i8_enabled();
    auto launch_wmma_single = [&](int p, int in, int outputs) {
        const Exl3Mat& m = p == 0 ? groups[0].gate : p == 1 ? groups[0].up : groups[0].down;
        const dim3 grid(mb, (outputs + 255) / 256, count);
        auto launch = [&]<int bits>() {
            band8_dispatch(band8, [&](auto b8) {
                constexpr bool B8 = decltype(b8)::value;
                if (use_i8) {
                    if (rt == 1)
                        routed_wmma_i8_kernel<bits, 1, true, B8><<<grid, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, in, outputs, d_groups, p, m.frac);
                    else if (rt == 2)
                        routed_wmma_i8_kernel<bits, 2, true, B8><<<grid, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, in, outputs, d_groups, p, m.frac);
                    else
                        routed_wmma_i8_kernel<bits, 4, true, B8><<<grid, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, in, outputs, d_groups, p, m.frac);
                    return;
                }
                if (rt == 1) {
                    if (stg_pad)
                        routed_wmma_kernel<bits, 1, true, 12, B8><<<grid, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, in, outputs, d_groups, p, m.frac);
                    else
                        routed_wmma_kernel<bits, 1, true, 8, B8><<<grid, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, in, outputs, d_groups, p, m.frac);
                } else if (rt == 2) {
                    if (stg_pad)
                        routed_wmma_kernel<bits, 2, true, 12, B8><<<grid, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, in, outputs, d_groups, p, m.frac);
                    else
                        routed_wmma_kernel<bits, 2, true, 8, B8><<<grid, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, in, outputs, d_groups, p, m.frac);
                } else {
                    if (stg_pad)
                        routed_wmma_kernel<bits, 4, true, 12, B8><<<grid, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, in, outputs, d_groups, p, m.frac);
                    else
                        routed_wmma_kernel<bits, 4, true, 8, B8><<<grid, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, in, outputs, d_groups, p, m.frac);
                }
            });
        };
        switch (m.bits) {
            case 2: launch.template operator()<2>(); break;
            case 3: launch.template operator()<3>(); break;
            case 4: launch.template operator()<4>(); break;
            case 5: launch.template operator()<5>(); break;
            case 6: launch.template operator()<6>(); break;
        }
    };
    if (fuse_up && groups[0].gate.bits == groups[0].up.bits && groups[0].gate.frac == groups[0].up.frac) {
        gather_h128_gate_up_f16_kernel<true><<<dim3(k / 128, max_rows, count), 32, 0, st>>>(
            x, input_rows, nullptr, nullptr, w.wmma_x.p, w.group_x.p, k, d_groups);
        const dim3 grid_gu(mb, (ff + 255) / 256, 2 * count);
        const int frac_gu = groups[0].gate.frac;
        auto launch_pair = [&]<int bits>() {
            band8_dispatch(band8, [&](auto b8) {
                constexpr bool B8 = decltype(b8)::value;
                if (use_i8) {
                    if (rt == 1)
                        routed_wmma_i8_kernel<bits, 1, true, B8, true><<<grid_gu, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, k, ff, d_groups, 0, frac_gu,
                            w.group_x.p, w.z.p, nullptr);
                    else if (rt == 2)
                        routed_wmma_i8_kernel<bits, 2, true, B8, true><<<grid_gu, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, k, ff, d_groups, 0, frac_gu,
                            w.group_x.p, w.z.p, nullptr);
                    else
                        routed_wmma_i8_kernel<bits, 4, true, B8, true><<<grid_gu, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, k, ff, d_groups, 0, frac_gu,
                            w.group_x.p, w.z.p, nullptr);
                    return;
                }
                if (rt == 1) {
                    if (stg_pad)
                        routed_wmma_kernel<bits, 1, true, 12, B8, true><<<grid_gu, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, k, ff, d_groups, 0, frac_gu,
                            w.group_x.p, w.z.p, nullptr);
                    else
                        routed_wmma_kernel<bits, 1, true, 8, B8, true><<<grid_gu, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, k, ff, d_groups, 0, frac_gu,
                            w.group_x.p, w.z.p, nullptr);
                } else if (rt == 2) {
                    if (stg_pad)
                        routed_wmma_kernel<bits, 2, true, 12, B8, true><<<grid_gu, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, k, ff, d_groups, 0, frac_gu,
                            w.group_x.p, w.z.p, nullptr);
                    else
                        routed_wmma_kernel<bits, 2, true, 8, B8, true><<<grid_gu, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, k, ff, d_groups, 0, frac_gu,
                            w.group_x.p, w.z.p, nullptr);
                } else {
                    if (stg_pad)
                        routed_wmma_kernel<bits, 4, true, 12, B8, true><<<grid_gu, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, k, ff, d_groups, 0, frac_gu,
                            w.group_x.p, w.z.p, nullptr);
                    else
                        routed_wmma_kernel<bits, 4, true, 8, B8, true><<<grid_gu, 512, 0, st>>>(
                            w.wmma_x.p, nullptr, w.group_y.p, 0, k, ff, d_groups, 0, frac_gu,
                            w.group_x.p, w.z.p, nullptr);
                }
            });
        };
        switch (groups[0].gate.bits) {
            case 2: launch_pair.template operator()<2>(); break;
            case 3: launch_pair.template operator()<3>(); break;
            case 4: launch_pair.template operator()<4>(); break;
            case 5: launch_pair.template operator()<5>(); break;
            case 6: launch_pair.template operator()<6>(); break;
        }
        postscale_silu_down_in_f16_kernel<true><<<dim3(ff / HAD, max_rows, count), 32, 0, st>>>(
            w.group_y.p, w.z.p, nullptr, nullptr, nullptr, w.wmma_x.p, ff, d_groups);
        launch_wmma_single(2, ff, n);
        postscale_rows_f32_kernel<true><<<dim3(n / HAD, max_rows, count), 32, 0, st>>>(
            w.group_y.p, nullptr, out, n, d_groups, destinations);
        return true;
    }
    auto project = [&](int p, const uint16_t* input, const int* ids, uint16_t* h, float* f,
                       const uint16_t* silu_gate = nullptr) {
        const Exl3Mat& m = p == 0 ? groups[0].gate : p == 1 ? groups[0].up : groups[0].down;
        const int in = m.ki * 16, outputs = m.nj * 16;
        gather_h128_f16_kernel<true><<<dim3(in / 128, max_rows, count), 32, 0, st>>>(
            input, ids, nullptr, w.wmma_x.p, in, d_groups, p);
        launch_wmma_single(p, in, outputs);
        if (silu_gate)
            postscale_rows_f16_kernel<true, true><<<dim3(outputs / HAD, max_rows, count), 32, 0, st>>>(
                w.group_y.p, nullptr, h, outputs, d_groups, p, silu_gate);
        else if (h)
            postscale_rows_f16_kernel<true><<<dim3(outputs / HAD, max_rows, count), 32, 0, st>>>(
                w.group_y.p, nullptr, h, outputs, d_groups, p);
        else
            postscale_rows_f32_kernel<true><<<dim3(outputs / HAD, max_rows, count), 32, 0, st>>>(
                w.group_y.p, nullptr, f, outputs, d_groups, destinations);
    };
    project(0, x, input_rows, w.g.p, nullptr);
    if (fuse_up) {
        project(1, x, input_rows, w.h.p, nullptr, w.g.p);
    } else {
        project(1, x, input_rows, w.u.p, nullptr);
        const long hidden = (long) rows * ff;
        silu_batched_kernel<<<(unsigned) ((hidden + 255) / 256), 256, 0, st>>>(w.g.p, w.u.p, w.h.p, hidden);
    }
    project(2, w.h.p, nullptr, nullptr, out);
    return true;
}

#else   // !STRATA_WMMA_GFX11

bool exl3_moe_group_wmma_accumulate(const Exl3Mat&, const Exl3Mat&, const Exl3Mat&, int,
                                   const uint16_t*, const int*, float*, const float*, const int32_t*,
                                   int, void*, Exl3MoeWorkspace&) { return false; }

bool exl3_moe_expert_batch(const Exl3Group*, int, const uint16_t*, const int*, const int*, float*,
                           void*, Exl3MoeWorkspace&, bool, const Exl3Group*) { return false; }

bool exl3_moe_group_wmma(const Exl3Mat&, const Exl3Mat&, const Exl3Mat&, int,
                         const uint16_t*, const int*, float*, void*, Exl3MoeWorkspace&) {
    return false;
}

bool exl3_experimental_band8_group_wmma(const Exl3Mat&, const Exl3Mat&, const Exl3Mat&, int,
                                        const uint16_t*, const int*, float*, void*,
                                        Exl3MoeWorkspace&) {
    return false;
}

// exl3_wmma_stg_pad_enabled/_set: the unconditional definitions above the #if serve every
// backend; on a build without the WMMA kernels the flag merely has no dispatch to influence.

#endif

// STRATA_EXL3_PEER_PREFILL's return transport - see the exl3.hpp declaration.  The arithmetic is
// peer_scatter_add's (src/prefill/kernels.cu, the eddoursul/Strata sums transport): one fmaf per
// element into the token's sum row; the peer launches it once per expert group in expert order,
// so the accumulation order is fixed and the sums repeatable.
namespace {
__global__ void pf_scatter_add_kernel(float* __restrict__ sum, const float* __restrict__ rows,
                                      const float* __restrict__ weights, const int32_t* __restrict__ pair,
                                      int64_t n, int k, int64_t n_embd) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n_embd) return;
    const int64_t r = i / n_embd, d = i % n_embd;
    const int32_t p = pair[r];
    float* o = sum + (int64_t) (p / k) * n_embd + d;
    *o = fmaf(weights[p], rows[i], *o);
}
}

void exl3_pf_scatter_add(float* sum, const float* rows, const float* weights, const int32_t* pair,
                         int64_t n, int k, int64_t n_embd, void* stream) {
    if (n <= 0) return;
    if (!sum || !rows || !weights || !pair || !stream || k <= 0 || n_embd <= 0 ||
        n > INT32_MAX / 4 || n_embd > INT32_MAX / 4)
        throw std::invalid_argument("exl3: peer prefill scatter-add needs rows, weights, pairs, k, width");
    pf_scatter_add_kernel<<<(unsigned) ((n * n_embd + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        sum, rows, weights, pair, n, k, n_embd);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("exl3: peer prefill scatter-add: ") +
                                                   cudaGetErrorString(e));
}



void exl3_moe_rows(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down, const int* ids,
                   int k, const uint16_t* x, uint16_t* out, void* stream, Exl3MoeWorkspace* workspace) {
    (void) ids;   // the caller orders gate/up/down to match ids, so row i is expert ids[i]
    exl3_moe_rows_part(gate, up, down, k, x, out, stream, workspace);
}

// Scatter two f16 row blocks into the token's k rows (the order `moe_combine` expects): `dst[row]` takes
// block `b`'s next row, `n` values each.  One block per row: k is 10 at the real geometry.
__global__ void rows_scatter_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
                                    const int* __restrict__ a_row, int na, const int* __restrict__ b_row, int nb,
                                    int n, uint16_t* __restrict__ out) {
    const int i = blockIdx.x;
    const bool second = i >= na;
    const int r = second ? i - na : i;
    const int row = second ? b_row[r] : a_row[r];
    const uint16_t* src = (second ? b : a) + (size_t) r * n;
    uint16_t* dst = out + (size_t) row * n;
    for (int j = threadIdx.x; j < n; j += blockDim.x) dst[j] = src[j];
}

void exl3_rows_scatter(const uint16_t* a, const int* a_row, int na, const uint16_t* b, const int* b_row, int nb,
                       int n, uint16_t* out, void* stream) {
    if (na + nb <= 0) return;
    rows_scatter_kernel<<<na + nb, 256, 0, (cudaStream_t) stream>>>(a, b, a_row, na, b_row, nb, n, out);
}

__global__ void embed_gather_kernel(const uint16_t* __restrict__ row, long n, int bf16, float* __restrict__ out) {
    long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint16_t h = row[i];
    if (bf16) { uint32_t f = (uint32_t) h << 16; float o; __builtin_memcpy(&o, &f, 4); out[i] = o; }
    else out[i] = __half2float(*(const __half*) &h);
}

__global__ void embed_gather_rows_kernel(const uint16_t* table, int64_t n, int64_t vocab, bool bf16,
                                        const int32_t* tokens, int rows, float* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) rows * n) return;
    const int32_t token = tokens[i / n];
    float value = 0;
    if (token >= 0 && token < vocab) {
        const uint16_t h = table[(int64_t) token * n + i % n];
        value = bf16 ? __uint_as_float((uint32_t) h << 16) : dh2f(h);
    }
    out[i] = value;
}

void exl3_embed_gather_rows(const uint16_t* table, int64_t n_embd, int64_t n_vocab, bool bf16,
                            const int32_t* tokens, int rows, float* out, void* stream) {
    if (!table || !tokens || !out || n_embd <= 0 || n_vocab <= 0 || rows <= 0)
        throw std::invalid_argument("exl3: invalid embedding gather");
    embed_gather_rows_kernel<<<(unsigned) (((int64_t) rows * n_embd + 255) / 256), 256, 0,
                               (cudaStream_t) stream>>>(table, n_embd, n_vocab, bf16, tokens, rows, out);
}


// silu(g) * u in place for one row of n elements per blockIdx.y, row stride `stride` (the paired dense GEMV's
// fused-swiglu fallback: its ya/yb rows may be strided)
__global__ void silu_mul_rows_f32_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h,
                                          int n, long stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    {
        const int r = blockIdx.y;   // one row per blockIdx.y: in place, a row must be visited once
        const size_t at = (size_t) r * stride + i;
        const float gv = g[at];
        h[at] = (gv / (1.0f + expf(-gv))) * u[at];
    }
}

__global__ void silu_mul_f32_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, long n) {
    long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    h[i] = (gv / (1.0f + expf(-gv))) * u[i];
}

__global__ void shared_scalar_gate_kernel(float* __restrict__ out, const float* __restrict__ x,
                                          const uint16_t* __restrict__ w_ginp, int n_embd) {
    // one block: sigmoid(w_ginp . x) over n_embd, applied to every out element
    __shared__ float red[256];
    const int t = threadIdx.x;
    float s = 0;
    for (int i = t; i < n_embd; i += blockDim.x) {
        const uint16_t h = w_ginp[i];
        uint32_t f = (uint32_t) h << 16; float w; __builtin_memcpy(&w, &f, 4);
        s += w * x[i];
    }
    red[t] = s; __syncthreads();
    for (int step = blockDim.x >> 1; step > 0; step >>= 1) { if (t < step) red[t] += red[t + step]; __syncthreads(); }
    if (t == 0) red[0] = 1.0f / (1.0f + expf(-red[0]));
    __syncthreads();
    const float gate = red[0];
    for (int i = t; i < n_embd; i += blockDim.x) out[i] *= gate;
}

static float* g_sh_g = nullptr; static float* g_sh_u = nullptr; static float* g_sh_h = nullptr;
static int g_sh_ff = 0;

void exl3_shared_reserve(int n_ff) {
    if (n_ff <= g_sh_ff) return;
    (void) cudaFree(g_sh_g); (void) cudaFree(g_sh_u); (void) cudaFree(g_sh_h);
    g_sh_g = g_sh_u = g_sh_h = nullptr;
    if (cudaMalloc((void**) &g_sh_g, (size_t) n_ff * 4) || cudaMalloc((void**) &g_sh_u, (size_t) n_ff * 4) ||
        cudaMalloc((void**) &g_sh_h, (size_t) n_ff * 4)) std::abort();
    g_sh_ff = n_ff;
}

void exl3_shared_expert(const float* x, const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                        const uint16_t* w_ginp, float* out, int n_embd, int n_ff, void* stream) {
    // The shared expert rides the DENSE m==1 GEMV (raw trellis pointers, native layout only;
    // dense EXL3 projections stay Native per the cache contract).  A Band8 tag has no reader
    // here - refuse before anything launches rather than decode the packed bytes as native.
    for (const Exl3Mat* m : {gate, up, down})
        if (m->layout == Exl3TrellisLayout::Band8)
            throw std::invalid_argument("exl3: the shared expert's dense GEMV has no Band8 reader");
    cudaStream_t st = (cudaStream_t) stream;
    exl3_shared_reserve(n_ff);
    float* const d_g = g_sh_g; float* const d_u = g_sh_u; float* const d_h = g_sh_h;
    exl3_gemv_f32(x, gate->suh, gate->svh, gate->trellis, gate->ki, gate->nj, gate->bits, gate->cb, d_g, stream, gate->frac);
    exl3_gemv_f32(x, up->suh, up->svh, up->trellis, up->ki, up->nj, up->bits, up->cb, d_u, stream, up->frac);
    silu_mul_f32_kernel<<<(unsigned)((n_ff + 255) / 256), 256, 0, st>>>(d_g, d_u, d_h, n_ff);
    exl3_gemv_f32(d_h, down->suh, down->svh, down->trellis, down->ki, down->nj, down->bits, down->cb, out, stream, down->frac);
    shared_scalar_gate_kernel<<<1, 256, 0, st>>>(out, x, w_ginp, n_embd);
}

void exl3_embed_gather(const uint16_t* row, int64_t n, bool bf16, float* out, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    embed_gather_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(row, n, bf16 ? 1 : 0, out);
}

// A9's window shared expert: the decode path's fp32 swiglu and the native multi path's sigmoid gate
// scale, exposed so the trellis arm produces the same values the native arm would.
__global__ void sigmoid_scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-g[t]));
        out[(size_t) t * n + i] *= gt;
    }
}

void exl3_silu_mul_f32(const float* g, const float* u, float* h, long n, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    silu_mul_f32_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(g, u, h, n);
}

void exl3_sigmoid_scale_rows(float* out, const float* g, int n, int rows, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    sigmoid_scale_rows_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) rows), 256, 0, st>>>(out, g, n);
}


void exl3_gemv_f32(const float* x, const uint16_t* suh, const uint16_t* svh, const uint16_t* trellis,
                   int ki, int nj, int bits, int cb, float* y, void* stream, int frac) {
#if defined(STRATA_WMMA_GFX11)
    // STRATA_EXL3_DENSE_RDNA=1: the dense m == 1 GEMV takes the multirow kernel's row tile of 1
    // (2 launches, the RDNA decode core, fp32 end to end) instead of the f32->f16->f32 old pipeline
    if (exl3_dense_rdna_enabled()) {
        exl3_dense_gemv_multi(0, x, (long) ki * 16, trellis, suh, svh, ki, nj, bits, cb, 1, y,
                              (long) nj * 16, stream, frac);
        return;
    }
#endif
    cudaStream_t st = (cudaStream_t) stream;
    const int k = ki * 16, n = nj * 16;
    exl3_gemv_reserve(k, n);
    f32_to_f16_out_kernel<<<(k + 255) / 256, 256, 0, st>>>(x, g_ws.x16, k);
    exl3_gemv(g_ws.x16, suh, svh, trellis, ki, nj, bits, cb, g_ws.y16, stream, frac);
    f16_to_f32_kernel<<<(n + 255) / 256, 256, 0, st>>>(g_ws.y16, y, n);
}

// ---- the dense multirow GEMV's host side: workspace, split heuristic, row-tile dispatch ----
namespace {
// One workspace per stream that runs the kernel concurrently: slot 0 is the main/decode stream (the
// window's projections and the head), slot 1 the verifier's forked shared-expert stream, slot 2 the
// DFlash2 drafter's own stream (its round overlaps the verifier's async commit, which uses 0 and 1).
// Four slots, not two, so a new consumer never has to grow the array again; the mask below follows.
constexpr int kDenseMrSlots = 4;
struct DenseMrWs { float* xh = nullptr; float* z = nullptr; int* cnt = nullptr; long cxh = 0, cz = 0, ccnt = 0; };
DenseMrWs g_dense_mr[kDenseMrSlots];

#if defined(STRATA_WMMA_GFX11)
constexpr int kDenseMaxTilesPerPart = 32; // 512 input elems = 4 H128 blocks per partition
constexpr float kDenseH128Unit = 0.08838834764831845f;
constexpr float kDenseMul1Inv = 0.00676727294921875f;
constexpr float kDenseMul1Bias = -10.3828125f;

struct RdnaDenseLin {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int ki = 0, nj = 0, n_out = 0, parts = 1, tiles_per_part = 8;
};

inline void plan_rdna_dense(int ki, int nj, bool dual, int& tiles_per_part, int& parts) {
    const int gx = ((nj + 7) / 8) * (dual ? 2 : 1);
    const int occ = std::max(1, (192 + gx - 1) / gx);
    const int wanted = std::max((ki + 63) / 64, occ);
    tiles_per_part = std::max(8, std::min(kDenseMaxTilesPerPart, (((ki + wanted - 1) / wanted) + 7) / 8 * 8));
    parts = (ki + tiles_per_part - 1) / tiles_per_part;
}

__device__ __forceinline__ float dense_warp_max(float v) {
    for (int s = 16; s > 0; s >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, s));
    return v;
}
__device__ __forceinline__ float dense_warp_sum(float v) {
    for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
    return v;
}
__device__ __forceinline__ uint32_t dense_mul1_pair(uint32_t first, uint32_t second) {
    const uint32_t s = __builtin_amdgcn_sad_u8(first, 0u, 0x64006400u);
    return __builtin_amdgcn_sad_hi_u8(second, 0u, s);
}

// Wave32 in-register H128 input transform (zero LDS, zero barriers): used for wide-output projections
// (PRE=false, e.g. lm_head) and for converting FP32 activations into FP16 WMMA slabs (TO_F16=true).
template <bool TO_F16>
__global__ __launch_bounds__(128) void dense_had_in_wave32_kernel(
        const float* __restrict__ x, long x_stride, const uint16_t* __restrict__ suh,
        void* __restrict__ out, int k, int total_hb) {
    const int hb = (int) blockIdx.x * 4 + ((int) threadIdx.x >> 5);
    if (hb >= total_hb) return;
    const int lane = (int) threadIdx.x & 31, row = (int) blockIdx.y;
    const float* xrow = x + (long) row * x_stride + hb * 128;
    const uint16_t* srow = suh + hb * 128;
    float r[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = xrow[lane + 32 * i] * dh2f(srow[lane + 32 * i]);
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const float d = __shfl_xor_sync(0xffffffffu, v, s);
            v = (lane & s) ? d - v : v + d;
        }
        r[i] = v;
    }
    const float a0 = r[0] + r[1], a1 = r[0] - r[1], a2 = r[2] + r[3], a3 = r[2] - r[3];
    const float y0 = (a0 + a2) * kDenseH128Unit, y1 = (a1 + a3) * kDenseH128Unit;
    const float y2 = (a0 - a2) * kDenseH128Unit, y3 = (a1 - a3) * kDenseH128Unit;
    if constexpr (TO_F16) {
        uint16_t* dst = static_cast<uint16_t*>(out) + (long) row * k + hb * 128;
        dst[lane] = __half_as_ushort(__float2half_rn(y0));
        dst[lane + 32] = __half_as_ushort(__float2half_rn(y1));
        dst[lane + 64] = __half_as_ushort(__float2half_rn(y2));
        dst[lane + 96] = __half_as_ushort(__float2half_rn(y3));
    } else {
        float* dst = static_cast<float*>(out) + (long) row * k + hb * 128;
        dst[lane] = y0; dst[lane + 32] = y1; dst[lane + 64] = y2; dst[lane + 96] = y3;
    }
}

// Single-funnel RDNA3 fdot2 dense/paired GEMV for integer K = 2..5 (3*KB + 16 <= 31 <= 32 bits)
// and the half-integer K2.5..K4.5 (FRAC: MASK 0xAAAA, odd stored positions take the extra bit,
// P = 16*KB + 8 words per tile, a run of four windows spans 3*KB + 2 bits): in-register wave32
// H128 prologue (VALU DPP/permlanex16 butterflies: rdna_native::had32_diff - the same step 1..16
// xor butterfly as the old __shfl_xor loop, zero LDS, zero barriers) + dynamic [-32, 32] per-slice
// FP16 scaling + 4-tile prefetch.  Dual (grid.z = 2): blockIdx.z picks projection a or b, both
// reading the same input rows.  The FRAC window geometry is rdna_native::gemv_grouped's (the MoE
// grouped twin): dense_mul1_pair emits the raw [0x6400 + bytesum] pair, which the frac arm then
// takes through the codebook's fp16 hfma2 scale/bias (as gemv_grouped does), so its fdot2s hold
// sum(w * h(v/scale)) for the FINAL weights: no x-sum correction, only the epilogue's slice scale.
// NTW = 1 (16 cols/wave) or NTW = 2 (32 cols/wave, sharing A LDS reads across 2 adjacent N-tiles
// for wide dense projections like lm_head / gate / up / down, adapted from ExLlamaV3 exl3_gemv_tiles_rdna.cuh).
template <int KB, bool FRAC, int MAX_ROWS, bool PRE, int NTW = 1>
__global__ __launch_bounds__(256) void rdna_dense_gemv_kernel(
        const float* __restrict__ xa, long xa_stride, RdnaDenseLin a,
        const float* __restrict__ xb, long xb_stride, RdnaDenseLin b,
        float* __restrict__ za, float* __restrict__ zb, int rows) {
    static_assert(KB >= 2 && KB <= 5, "single-funnel RDNA3 dense kernel supports K = 2..5");
    static_assert(!FRAC || KB <= 4, "the half-integer arm covers K2.5, K3.5, K4.5");
    static_assert(NTW == 1 || NTW == 2, "NTW must be 1 or 2");
    constexpr int kWords = 8 * KB + (FRAC ? 4 : 0);
    __shared__ uint32_t slices[MAX_ROWS][kDenseMaxTilesPerPart * 8];
    __shared__ float sh_scale[MAX_ROWS], sh_inv[MAX_ROWS], sh_xsum[MAX_ROWS];
    const int tid = (int) threadIdx.x, lane = tid & 31, r = tid >> 5, sel = (int) blockIdx.z;
    const RdnaDenseLin L = sel ? b : a;
    if ((int) blockIdx.x * 8 * NTW >= L.nj) return;
    // the frac codebook's fp16 scale/bias (the integer arm defers them to the fmaf epilogue)
    const __half2 f_inv = __half2half2(__ushort_as_half((uint16_t) 0x1eee));
    const __half2 f_bias = __half2half2(__ushort_as_half((uint16_t) 0xc931));
    auto mul1_f = [&](uint32_t p0, uint32_t p1) {
        union { uint32_t u; __half2 h; } v;
        v.u = dense_mul1_pair(p0, p1);
        v.h = __hfma2(v.h, f_inv, f_bias);
        return v.u;
    };
    const float* x = sel ? xb : xa;
    const long xs = sel ? xb_stride : xa_stride;
    float* zout = sel ? zb : za;
    const int part = (int) blockIdx.y, kt0 = part * L.tiles_per_part;
    const int kt1 = min(kt0 + L.tiles_per_part, L.ki);
    const int rounds = ((kt1 - kt0) * 16) >> 7;

    float raw[4][4];
    float amax = 0.f;
    if (r < rows) {
        const float* xrow = x + (long) r * xs + kt0 * 16;
        const uint16_t* suh = L.suh + kt0 * 16;
#pragma unroll
        for (int rd = 0; rd < 4; ++rd) {
            if (rd >= rounds) break;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int pos = rd * 128 + lane + 32 * i;
                float v = xrow[pos];
                if constexpr (PRE) {
                    v *= dh2f(suh[pos]);
                    v = rdna_native::had32_diff(v, lane);
                }
                raw[rd][i] = v;
            }
            if constexpr (PRE) {
                const float a0 = raw[rd][0] + raw[rd][1], a1 = raw[rd][0] - raw[rd][1];
                const float a2 = raw[rd][2] + raw[rd][3], a3 = raw[rd][2] - raw[rd][3];
                raw[rd][0] = (a0 + a2) * kDenseH128Unit;
                raw[rd][1] = (a1 + a3) * kDenseH128Unit;
                raw[rd][2] = (a0 - a2) * kDenseH128Unit;
                raw[rd][3] = (a1 - a3) * kDenseH128Unit;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(raw[rd][i]));
        }
    }
    amax = dense_warp_max(amax);
    if (lane == 0 && r < rows) {
        sh_scale[r] = amax > 0.f ? amax * (1.f / 32.f) : 1.f;
        sh_inv[r] = amax > 0.f ? 32.f / amax : 0.f;
    }
    __syncthreads();

    float xsum = 0.f;
    if (r < rows) {
        const float inv = sh_inv[r];
#pragma unroll
        for (int rd = 0; rd < 4; ++rd) {
            if (rd >= rounds) break;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float v = raw[rd][i] * inv;
                const float nx = __shfl_down_sync(0xffffffffu, v, 1);
                if ((lane & 1) == 0) {
                    const uint16_t h0 = __half_as_ushort(__float2half_rn(v));
                    const uint16_t h1 = __half_as_ushort(__float2half_rn(nx));
                    slices[r][rd * 64 + (lane >> 1) + 16 * i] = (uint32_t) h0 | ((uint32_t) h1 << 16);
                    if constexpr (!FRAC) xsum += dh2f(h0) + dh2f(h1);   // the frac weights carry no 1024 offset
                }
            }
        }
        if constexpr (!FRAC) {
            xsum = dense_warp_sum(xsum);
            if (lane == 0) sh_xsum[r] = xsum;
        }
    }
    __syncthreads();

    const int wave = tid >> 5, nt0 = ((int) blockIdx.x * 8 + wave) * NTW;
    const bool active0 = nt0 < L.nj;
    const bool active1 = (NTW == 2) && (nt0 + 1 < L.nj);
    constexpr bool kTwoWord = !FRAC && (KB == 2 || KB == 3 || KB == 4);
    const uint32_t* tr_raw = reinterpret_cast<const uint32_t*>(L.trellis);
    const uint32_t* tr_base = rdna_native::uni_ptr(tr_raw + (size_t) nt0 * kWords);
    const size_t kt_stride = static_cast<size_t>(__builtin_amdgcn_readfirstlane(L.nj * kWords));
    uint32_t off0 = 0, off1 = 0, off2 = 0, off3 = 0;
    uint32_t sh0 = 0, sh1 = 0;
    if constexpr (!FRAC && KB == 2) {
        const uint32_t i = static_cast<uint32_t>(lane >> 1);
        off0 = rdna_native::opaque_u32((i + 15u) & 15u);
        off1 = rdna_native::opaque_u32(i);
        sh0 = static_cast<uint32_t>(((~(lane << 3)) & 8) << 1);
    } else if constexpr (!FRAC && KB == 3) {
        const int b1 = (8 * lane + 257) * 3;
        const int b0 = b1 - 16, b2 = b1 + 21;
        off0 = rdna_native::opaque_u32(static_cast<uint32_t>((b0 / 32) % 24));
        off1 = rdna_native::opaque_u32(static_cast<uint32_t>(((b2 - 1) / 32) % 24));
        sh0 = static_cast<uint32_t>((((b2 - 1) / 32) + 1) * 32 - b2);
    } else if constexpr (!FRAC && KB == 4) {
        off0 = rdna_native::opaque_u32(static_cast<uint32_t>((lane + 31) & 31));
        off1 = rdna_native::opaque_u32(static_cast<uint32_t>(lane));
    } else if constexpr (!FRAC) {
        const int bf0 = KB * (8 * lane + 1) - 16 + kWords * 32, bf1 = bf0 + 4 * KB;
        off0 = rdna_native::opaque_u32(static_cast<uint32_t>((bf0 >> 5) % kWords));
        off1 = rdna_native::opaque_u32(static_cast<uint32_t>(((bf0 + 3 * KB + 15) >> 5) % kWords));
        off2 = rdna_native::opaque_u32(static_cast<uint32_t>((bf1 >> 5) % kWords));
        off3 = rdna_native::opaque_u32(static_cast<uint32_t>(((bf1 + 3 * KB + 15) >> 5) % kWords));
        sh0 = static_cast<uint32_t>(32 * ((bf0 + 3 * KB + 15) >> 5) + 16 - (bf0 + 3 * KB));
        sh1 = static_cast<uint32_t>(32 * ((bf1 + 3 * KB + 15) >> 5) + 16 - (bf1 + 3 * KB));
    } else {
        const int fe0 = lane * kWords + (4 * KB + 2) + 32 * kWords, fe1 = fe0 + 4 * KB + 2;
        off0 = rdna_native::opaque_u32(static_cast<uint32_t>(((fe0 - 3 * KB - 18) >> 5) % kWords));
        off1 = rdna_native::opaque_u32(static_cast<uint32_t>(((fe0 - 1) >> 5) % kWords));
        off2 = rdna_native::opaque_u32(static_cast<uint32_t>(((fe1 - 3 * KB - 18) >> 5) % kWords));
        off3 = rdna_native::opaque_u32(static_cast<uint32_t>(((fe1 - 1) >> 5) % kWords));
        sh0 = static_cast<uint32_t>((((fe0 - 1) >> 5) + 1) * 32 - fe0);
        sh1 = static_cast<uint32_t>((((fe1 - 1) >> 5) + 1) * 32 - fe1);
    }
    constexpr int kPfDepth = (NTW == 2 && !kTwoWord) ? 2 : 4;
    uint32_t pf[kPfDepth][NTW][kTwoWord ? 2 : 4]{};
    auto load = [&](int kt, int at) {
        #pragma unroll
        for (int t = 0; t < NTW; ++t) {
            pf[at][t][0] = pf[at][t][1] = 0u;
            if constexpr (!kTwoWord) pf[at][t][2] = pf[at][t][3] = 0u;
        }
        if (kt >= kt1) return;
        const uint32_t* tw0 = tr_base + static_cast<size_t>(kt) * kt_stride;
        if (active0) {
            pf[at][0][0] = tw0[off0];
            pf[at][0][1] = tw0[off1];
            if constexpr (!kTwoWord) { pf[at][0][2] = tw0[off2]; pf[at][0][3] = tw0[off3]; }
        }
        if constexpr (NTW == 2) {
            if (active1) {
                const uint32_t* tw1 = tw0 + kWords;
                pf[at][1][0] = tw1[off0];
                pf[at][1][1] = tw1[off1];
                if constexpr (!kTwoWord) { pf[at][1][2] = tw1[off2]; pf[at][1][3] = tw1[off3]; }
            }
        }
    };
#pragma unroll
    for (int p = 0; p < kPfDepth; ++p) load(kt0 + p, p);

    float acc0[NTW][MAX_ROWS], acc1[NTW][MAX_ROWS];
#pragma unroll
    for (int t = 0; t < NTW; ++t)
#pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) acc0[t][mm] = acc1[t][mm] = 0.f;

    for (int kt = kt0; kt < kt1; ++kt) {
        const int at = (kt - kt0) & (kPfDepth - 1);
        uint32_t cur_a[NTW], cur_b[NTW], cur_c[NTW], cur_d[NTW];
        #pragma unroll
        for (int t = 0; t < NTW; ++t) {
            cur_a[t] = pf[at][t][0]; cur_b[t] = pf[at][t][1];
            cur_c[t] = 0u; cur_d[t] = 0u;
            if constexpr (!kTwoWord) { cur_c[t] = pf[at][t][2]; cur_d[t] = pf[at][t][3]; }
        }
        load(kt + kPfDepth, at);
        __builtin_amdgcn_sched_barrier(0);
        uint32_t w01[NTW], w89[NTW], w01b[NTW], w89b[NTW];
        #pragma unroll
        for (int t = 0; t < NTW; ++t) {
            const uint32_t a = cur_a[t], b = cur_b[t], c = cur_c[t], d = cur_d[t];
            if constexpr (!FRAC && KB == 2) {
                const uint32_t bits = __builtin_amdgcn_alignbit(a, b, sh0);
                w01[t]  = dense_mul1_pair(rdna_native::hash16(bits >> 14), rdna_native::hash16(bits >> 12));
                w89[t]  = dense_mul1_pair(rdna_native::hash16(bits >> 10), rdna_native::hash16(bits >> 8));
                w01b[t] = dense_mul1_pair(rdna_native::hash16(bits >> 6),  rdna_native::hash16(bits >> 4));
                w89b[t] = dense_mul1_pair(rdna_native::hash16(bits >> 2),  rdna_native::hash16(bits));
            } else if constexpr (!FRAC && KB == 3) {
                const uint32_t w7 = __builtin_amdgcn_alignbit(a, b, sh0);
                const uint32_t w3 = (sh0 >= 20u) ? (a >> (sh0 - 20u)) : __builtin_amdgcn_alignbit(a, b, sh0 + 12u);
                w01[t]  = dense_mul1_pair(rdna_native::hash16(w3 >> 9), rdna_native::hash16(w3 >> 6));
                w89[t]  = dense_mul1_pair(rdna_native::hash16(w3 >> 3), rdna_native::hash16(w3));
                w01b[t] = dense_mul1_pair(rdna_native::hash16(w7 >> 9), rdna_native::hash16(w7 >> 6));
                w89b[t] = dense_mul1_pair(rdna_native::hash16(w7 >> 3), rdna_native::hash16(w7));
            } else if constexpr (!FRAC && KB == 4) {
                const uint32_t s = __builtin_amdgcn_alignbit(a, b, 20u);
                w01[t]  = dense_mul1_pair(rdna_native::hash16(s >> 8),  rdna_native::hash16(s >> 4));
                w89[t]  = dense_mul1_pair(rdna_native::hash16(s),       rdna_native::hash16_hi(b));
                w01b[t] = dense_mul1_pair(rdna_native::hash16(b >> 12), rdna_native::hash16(b >> 8));
                w89b[t] = dense_mul1_pair(rdna_native::hash16(b >> 4),  rdna_native::hash16(b));
            } else if constexpr (FRAC) {
                const uint32_t run0 = __builtin_amdgcn_alignbit(a, b, sh0);
                const uint32_t run1 = __builtin_amdgcn_alignbit(c, d, sh1);
                w01[t]  = mul1_f(rdna_native::hash16(run0 >> (3 * KB + 2)), rdna_native::hash16(run0 >> (2 * KB + 1)));
                w89[t]  = mul1_f(rdna_native::hash16(run0 >> (KB + 1)), rdna_native::hash16(run0));
                w01b[t] = mul1_f(rdna_native::hash16(run1 >> (3 * KB + 2)), rdna_native::hash16(run1 >> (2 * KB + 1)));
                w89b[t] = mul1_f(rdna_native::hash16(run1 >> (KB + 1)), rdna_native::hash16(run1));
            } else {
                const uint32_t run0 = __builtin_amdgcn_alignbit(a, b, sh0);
                const uint32_t run1 = __builtin_amdgcn_alignbit(c, d, sh1);
                w01[t]  = dense_mul1_pair(rdna_native::hash16(run0 >> (3 * KB)), rdna_native::hash16(run0 >> (2 * KB)));
                w89[t]  = dense_mul1_pair(rdna_native::hash16(run0 >> KB), rdna_native::hash16(run0));
                w01b[t] = dense_mul1_pair(rdna_native::hash16(run1 >> (3 * KB)), rdna_native::hash16(run1 >> (2 * KB)));
                w89b[t] = dense_mul1_pair(rdna_native::hash16(run1 >> KB), rdna_native::hash16(run1));
            }
        }
        const int p0 = (kt - kt0) * 8 + (lane & 3), p1 = p0 + 4;
#pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            const uint32_t x01 = slices[mm][p0], x89 = slices[mm][p1];
#pragma unroll
            for (int t = 0; t < NTW; ++t) {
                acc0[t][mm] = rdna_native::dot2(w01[t], x01, acc0[t][mm]);
                acc0[t][mm] = rdna_native::dot2(w89[t], x89, acc0[t][mm]);
                acc1[t][mm] = rdna_native::dot2(w01b[t], x01, acc1[t][mm]);
                acc1[t][mm] = rdna_native::dot2(w89b[t], x89, acc1[t][mm]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NTW; ++t) {
#pragma unroll
        for (int delta = 1; delta <= 2; delta <<= 1) {
#pragma unroll
            for (int mm = 0; mm < MAX_ROWS; ++mm) {
                if (mm >= rows) break;
                acc0[t][mm] += __shfl_xor_sync(0xffffffffu, acc0[t][mm], delta);
                acc1[t][mm] += __shfl_xor_sync(0xffffffffu, acc1[t][mm], delta);
            }
        }
    }
    if ((lane & 3) == 0) {
        const int n = L.nj * 16;
#pragma unroll
        for (int t = 0; t < NTW; ++t) {
            if (t == 0 ? !active0 : !active1) continue;
            const int col = (nt0 + t) * 16 + (lane >> 2);
#pragma unroll
            for (int mm = 0; mm < MAX_ROWS; ++mm) {
                if (mm >= rows) break;
                float v0, v1;
                if constexpr (FRAC) {
                    const float sc = sh_scale[mm];
                    v0 = acc0[t][mm] * sc; v1 = acc1[t][mm] * sc;
                } else {
                    const float common = sh_xsum[mm] * kDenseMul1Bias, sc = sh_scale[mm];
                    v0 = fmaf(acc0[t][mm], kDenseMul1Inv, common) * sc;
                    v1 = fmaf(acc1[t][mm], kDenseMul1Inv, common) * sc;
                }
                zout[((size_t) mm * L.parts + part) * n + col] = v0;
                zout[((size_t) mm * L.parts + part) * n + col + 8] = v1;
            }
        }
    }
}

// Zero-LDS, zero-barrier Wave32 output Hadamard + svh postscale (4 waves = 4 H128 blocks per CTA).
template <bool FUSED_SWIGLU>
__global__ __launch_bounds__(128) void rdna_dense_postscale_kernel(
        const float* __restrict__ za, const float* __restrict__ zb,
        RdnaDenseLin a, RdnaDenseLin b,
        float* __restrict__ ya, long ya_stride, float* __restrict__ yb, long yb_stride) {
    const int tid = (int) threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int hb = (int) blockIdx.x * 4 + w, row = (int) blockIdx.y, sel = (int) blockIdx.z;
    const RdnaDenseLin L = FUSED_SWIGLU ? a : (sel ? b : a);
    const int n = L.nj * 16;
    if (hb * 128 >= n) return;
    const int base = hb * 128;

    auto had_row = [&](const float* z, const RdnaDenseLin& M, float (&out)[4]) {
        float r[4] = {0.f, 0.f, 0.f, 0.f};
        for (int p = 0; p < M.parts; ++p) {
            const float* zp = z + ((size_t) row * M.parts + p) * n + base;
#pragma unroll
            for (int i = 0; i < 4; ++i) r[i] += zp[lane + 32 * i];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = r[i];
#pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                const float d = __shfl_xor_sync(0xffffffffu, v, s);
                v = (lane & s) ? d - v : v + d;
            }
            r[i] = v;
        }
        const float a0 = r[0] + r[1], a1 = r[0] - r[1], a2 = r[2] + r[3], a3 = r[2] - r[3];
        out[0] = (a0 + a2) * kDenseH128Unit * dh2f(M.svh[base + lane]);
        out[1] = (a1 + a3) * kDenseH128Unit * dh2f(M.svh[base + lane + 32]);
        out[2] = (a0 - a2) * kDenseH128Unit * dh2f(M.svh[base + lane + 64]);
        out[3] = (a1 - a3) * kDenseH128Unit * dh2f(M.svh[base + lane + 96]);
    };

    float va[4];
    if constexpr (FUSED_SWIGLU) {
        float vb[4];
        had_row(za, a, va);
        had_row(zb, b, vb);
        float* dst = ya + (long) row * ya_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = base + lane + 32 * i;
            if (idx < a.n_out) dst[idx] = (va[i] / (1.0f + __expf(-va[i]))) * vb[i];
        }
    } else {
        const float* z = sel ? zb : za;
        float* dst = (sel ? yb : ya) + (long) row * (sel ? yb_stride : ya_stride);
        had_row(z, L, va);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = base + lane + 32 * i;
            if (idx < L.n_out) dst[idx] = va[i];
        }
    }
}

template <bool PRE, bool FRAC = false>
inline void launch_rdna_dense_step(const float* xa, long xa_stride, const RdnaDenseLin& A,
                                   const float* xb, long xb_stride, const RdnaDenseLin& B,
                                   float* za, float* zb, int bits, int rows, bool dual, cudaStream_t st) {
    static const bool allow_t2 = [] {
        const char* e = std::getenv("STRATA_EXL3_DENSE_T2");
        return !e || !*e || std::atoi(e) != 0;
    }();
    const int max_nj = dual ? std::max(A.nj, B.nj) : A.nj;
    const bool use_t2 = allow_t2 && max_nj >= 128 && (max_nj & 1) == 0 && (!dual || A.nj == B.nj);
    const dim3 grid((unsigned) ((max_nj + (use_t2 ? 15 : 7)) / (use_t2 ? 16 : 8)), (unsigned) A.parts, dual ? 2u : 1u);
    auto go = [&](auto kb_tag, auto mr_tag) {
        if (use_t2)
            rdna_dense_gemv_kernel<decltype(kb_tag)::value, FRAC, decltype(mr_tag)::value, PRE, 2>
                <<<grid, 256, 0, st>>>(xa, xa_stride, A, xb, xb_stride, B, za, zb, rows);
        else
            rdna_dense_gemv_kernel<decltype(kb_tag)::value, FRAC, decltype(mr_tag)::value, PRE, 1>
                <<<grid, 256, 0, st>>>(xa, xa_stride, A, xb, xb_stride, B, za, zb, rows);
    };
    auto by_rows = [&](auto kb_tag) {
        if (rows <= 1) go(kb_tag, std::integral_constant<int, 1>{});
        else if (rows == 2) go(kb_tag, std::integral_constant<int, 2>{});
        else if (rows <= 4) go(kb_tag, std::integral_constant<int, 4>{});
        else go(kb_tag, std::integral_constant<int, 8>{});
    };
    switch (bits) {
        case 2: by_rows(std::integral_constant<int, 2>{}); break;
        case 3: by_rows(std::integral_constant<int, 3>{}); break;
        case 4: by_rows(std::integral_constant<int, 4>{}); break;
        case 5: if constexpr (!FRAC) by_rows(std::integral_constant<int, 5>{}); break;
        default: if constexpr (!FRAC) by_rows(std::integral_constant<int, 5>{}); break;
    }
}
#endif
}  // namespace

bool exl3_dense_mr_available() {
#if defined(STRATA_WMMA_GFX11)
    return true;
#else
    return false;
#endif
}

bool exl3_dense_rdna_enabled() {
    static const bool on = [] {
#if defined(STRATA_WMMA_GFX11)
        const char* e = std::getenv("STRATA_EXL3_DENSE_RDNA");
        return e != nullptr && std::atoi(e) > 0;
#else
        return false;
#endif
    }();
    return on;
}

// STRATA_EXL3_DENSE_MR_RDNA: the procedural sad_u8 + fdot2 multi-row dense kernel (and its fused
// grid.z = 2 pair form) for mul1 K2..K5 / K2.5..K4.5.  ON by default on a runtime RDNA3/RDNA4
// device; "=0" is the A/B switch that sends every dense multi-row call down the generic
// gemv_dense_mr_kernel path.  STRATA_EXL3_DENSE_LEGACY=1 (the older name) forces the same.
bool exl3_dense_mr_rdna_enabled() {
#if !defined(STRATA_WMMA_GFX11)
    return false;
#else
    // read per call (one getenv, ~0.1 us against three kernel launches) so a test or a live
    // process can flip the arm; the device answer is exl3_wmma_device's own per-device cache
    const char* e = std::getenv("STRATA_EXL3_DENSE_LEGACY");
    if (e && e[0] == '1') return false;
    e = std::getenv("STRATA_EXL3_DENSE_MR_RDNA");
    if (e && e[0] == '0') return false;
    return exl3_wmma_device();
#endif
}

// a shape the procedural kernel covers: mul1, K2..K5 or the half-integer K2.5..K4.5, and ki a
// multiple of 8 (one or more whole 128-input rounds per partition; see rdna_dense_gemv_kernel).
inline bool dense_mr_rdna_shape(int ki, int bits, int cb, int frac) {
    return cb == 2 && bits >= 2 && (frac ? bits <= 4 : bits <= 5) && (ki & 7) == 0;
}

void exl3_dense_mr_reserve_pair_shape(int slot, int ki, int nj, int max_rows) {
#if defined(STRATA_WMMA_GFX11)
    DenseMrWs& w = g_dense_mr[slot % kDenseMrSlots];
    const int k = ki * 16, n = nj * 16;
    int parts_leg = 1;
    while (parts_leg < 16 && ((nj + GEMV_T - 1) / GEMV_T) * parts_leg < 256 && ki >= (parts_leg + 1) * 16) ++parts_leg;
    int per_s = 8, parts_s = 1, per_d = 8, parts_d = 1;
    plan_rdna_dense(ki, nj, false, per_s, parts_s);
    plan_rdna_dense(ki, nj, true, per_d, parts_d);
    const long xh_need = std::max<long>(8L * k, (long) ((std::max(8, max_rows) * (long) k + 1) / 2));
    if (xh_need > w.cxh) {
        (void) cudaFree(w.xh); w.xh = nullptr;
        if (cudaMalloc(&w.xh, (size_t) xh_need * 4) != cudaSuccess) std::abort();
        w.cxh = xh_need;
    }
    const long z_single = (long) std::max(parts_leg, parts_s) * 8 * n;
    const long z_dual = (long) parts_d * 8 * n * 2;
    const long z_wmma = (long) std::max(8, max_rows) * n;
    const long z_need = std::max({z_single, z_dual, z_wmma});
    if (z_need > w.cz) {
        (void) cudaFree(w.z); w.z = nullptr;
        if (cudaMalloc(&w.z, (size_t) z_need * 4) != cudaSuccess) std::abort();
        w.cz = z_need;
    }
    if (n / HAD > w.ccnt) {
        (void) cudaFree(w.cnt); w.cnt = nullptr;
        if (cudaMalloc(&w.cnt, (size_t) (n / HAD) * 4) != cudaSuccess) std::abort();
        if (cudaMemset(w.cnt, 0, (size_t) (n / HAD) * 4) != cudaSuccess) std::abort();
        w.ccnt = n / HAD;
    }
#else
    (void) slot; (void) ki; (void) nj; (void) max_rows;
#endif
}

void exl3_dense_mr_reserve_shape(int slot, int ki, int nj) {
    exl3_dense_mr_reserve_pair_shape(slot, ki, nj, 8);
}

void exl3_dense_gemv_multi(int slot, const float* x, long x_stride, const uint16_t* trellis,
                           const uint16_t* suh, const uint16_t* svh, int ki, int nj, int bits, int cb,
                           int rows, float* y, long y_stride, void* stream, int frac, int n_out) {
#if defined(STRATA_WMMA_GFX11)
    const int k = ki * 16, n = nj * 16;
    const int out_lim = (n_out > 0 && n_out <= n) ? n_out : n;
    if (ki <= 0 || nj <= 0 || rows < 1 || k % HAD || n % HAD) {
        std::fprintf(stderr, "exl3_dense_gemv_multi: dims must be multiples of %d (ki=%d nj=%d rows=%d)\n",
                     HAD, ki, nj, rows);
        std::abort();
    }
    cudaStream_t st = (cudaStream_t) stream;
    DenseMrWs& w = g_dense_mr[slot % kDenseMrSlots];
    const bool rdna_fast = exl3_dense_mr_rdna_enabled();

    // Fast WMMA matrix-core path for large batches (rows >= 16, e.g. DFlash2 prompt context updates)
    if (rdna_fast && cb == 2 && frac == 0 && bits >= 2 && bits <= 6 && rows >= 16) {
        const int max_tile = std::min(rows, 64);
        if (((long) max_tile * k + 1) / 2 > w.cxh || (long) max_tile * n > w.cz)
            exl3_dense_mr_reserve_pair_shape(slot, ki, nj, max_tile);
        uint16_t* slab = reinterpret_cast<uint16_t*>(w.xh);
        for (int r0 = 0; r0 < rows; r0 += 64) {
            const int rv = std::min(64, rows - r0);
            const int total_hb = k / 128;
            dense_had_in_wave32_kernel<true><<<dim3((unsigned) ((total_hb + 3) / 4), (unsigned) rv), 128, 0, st>>>(
                x + (long) r0 * x_stride, x_stride, suh, slab, k, total_hb);
            const int rt = rv >= 24 ? 2 : 1;
            const int m_blocks = std::min((rv + 16 * rt - 1) / (16 * rt), 32);
            const int bands = (n + 255) / 256;
            auto launch_wmma = [&]<int B>() {
                if (rt == 1)
                    routed_wmma_kernel<B, 1, false, 9, false><<<dim3((unsigned) m_blocks, (unsigned) bands), 512, 0, st>>>(
                        slab, trellis, w.z, rv, k, n, nullptr, 0, 0);
                else
                    routed_wmma_kernel<B, 2, false, 9, false><<<dim3((unsigned) m_blocks, (unsigned) bands), 512, 0, st>>>(
                        slab, trellis, w.z, rv, k, n, nullptr, 0, 0);
            };
            switch (bits) {
                case 2: launch_wmma.template operator()<2>(); break;
                case 3: launch_wmma.template operator()<3>(); break;
                case 4: launch_wmma.template operator()<4>(); break;
                case 5: launch_wmma.template operator()<5>(); break;
                default: launch_wmma.template operator()<6>(); break;
            }
            RdnaDenseLin L{trellis, suh, svh, ki, nj, out_lim, 1, ki};
            const unsigned post_bx = (unsigned) (((n / 128) + 3) / 4);
            rdna_dense_postscale_kernel<false><<<dim3(post_bx, (unsigned) rv, 1u), 128, 0, st>>>(
                w.z, nullptr, L, L, y + (long) r0 * y_stride, y_stride, nullptr, 0);
        }
        return;
    }

    // Native single-funnel RDNA3 fdot2 + wave32 H128 + [-32, 32] slice-scaled path for K = 2..5
    // mul1 and the half-integer K2.5..K4.5 (one row tile of <= 8 per launch, 8 rows in one launch)
    if (rdna_fast && dense_mr_rdna_shape(ki, bits, cb, frac)) {
        RdnaDenseLin L{trellis, suh, svh, ki, nj, out_lim, 1, 8};
        plan_rdna_dense(ki, nj, false, L.tiles_per_part, L.parts);
        const bool pre_had = nj >= 512; // e.g. wide vocabulary head: transform input once
        if ((pre_had && 8L * k > w.cxh) || (long) L.parts * 8 * n > w.cz)
            exl3_dense_mr_reserve_shape(slot, ki, nj);
        const unsigned post_bx = (unsigned) (((n / 128) + 3) / 4);
        for (int r0 = 0; r0 < rows; r0 += 8) {
            const int rv = std::min(8, rows - r0);
            const float* xin = x + (long) r0 * x_stride;
            float* yv = y + (long) r0 * y_stride;
            if (pre_had) {
                const int total_hb = k / 128;
                dense_had_in_wave32_kernel<false><<<dim3((unsigned) ((total_hb + 3) / 4), (unsigned) rv), 128, 0, st>>>(
                    xin, x_stride, suh, w.xh, k, total_hb);
                if (frac) launch_rdna_dense_step<false, true>(w.xh, k, L, w.xh, k, L, w.z, nullptr, bits, rv, false, st);
                else launch_rdna_dense_step<false, false>(w.xh, k, L, w.xh, k, L, w.z, nullptr, bits, rv, false, st);
            } else {
                if (frac) launch_rdna_dense_step<true, true>(xin, x_stride, L, xin, x_stride, L, w.z, nullptr, bits, rv, false, st);
                else launch_rdna_dense_step<true, false>(xin, x_stride, L, xin, x_stride, L, w.z, nullptr, bits, rv, false, st);
            }
            rdna_dense_postscale_kernel<false><<<dim3(post_bx, (unsigned) rv, 1u), 128, 0, st>>>(
                w.z, nullptr, L, L, yv, y_stride, nullptr, 0);
        }
        return;
    }

    exl3_gemv_reserve(k, n);   // the pinv table (and the old path's scratch), allocated outside capture
    int parts = 1;
    while (parts < 16 && ((nj + GEMV_T - 1) / GEMV_T) * parts < 256 && ki >= (parts + 1) * 16) ++parts;
    if (8L * k > w.cxh || (long) parts * 8 * n > w.cz || n / HAD > w.ccnt)
        exl3_dense_mr_reserve_shape(slot, ki, nj);   // an unreserved shape: grow now (never inside a capture)
    const dim3 grid((nj + GEMV_T - 1) / GEMV_T, parts);
    for (int r0 = 0; r0 < rows; ) {
        const int tile = rows - r0 <= 1 ? 1 : (rows - r0 <= 2 ? 2 : (rows - r0 <= 4 ? 4 : 8));
        const int rv = std::min(tile, rows - r0);
        dense_had_in_kernel<<<dim3(k / HAD, rv), HAD, 0, st>>>(x + (long) r0 * x_stride, x_stride, suh, w.xh, k);
        float* yv = y + (long) r0 * y_stride;
        switch (tile) {
            case 1: gemv_dense_mr_kernel<GEMV_T, 1><<<grid, 256, 0, st>>>(w.xh, trellis, svh, g_ws.pinv, ki, nj, bits, cb, w.z, yv, y_stride, rv, w.cnt, out_lim, frac); break;
            case 2: gemv_dense_mr_kernel<GEMV_T, 2><<<grid, 256, 0, st>>>(w.xh, trellis, svh, g_ws.pinv, ki, nj, bits, cb, w.z, yv, y_stride, rv, w.cnt, out_lim, frac); break;
            case 4: gemv_dense_mr_kernel<GEMV_T, 4><<<grid, 256, 0, st>>>(w.xh, trellis, svh, g_ws.pinv, ki, nj, bits, cb, w.z, yv, y_stride, rv, w.cnt, out_lim, frac); break;
            default: gemv_dense_mr_kernel<GEMV_T, 8><<<grid, 256, 0, st>>>(w.xh, trellis, svh, g_ws.pinv, ki, nj, bits, cb, w.z, yv, y_stride, rv, w.cnt, out_lim, frac); break;
        }
        r0 += rv;
    }
#else
    (void) slot; (void) x; (void) x_stride; (void) trellis; (void) suh; (void) svh; (void) ki; (void) nj;
    (void) bits; (void) cb; (void) rows; (void) y; (void) y_stride; (void) stream; (void) frac; (void) n_out;
    std::fprintf(stderr, "exl3_dense_gemv_multi: this build has no gfx11 kernels\n");
    std::abort();
#endif
}

void exl3_dense_gemv_pair_multi(int slot, const float* x, long x_stride,
                                const uint16_t* tr_a, const uint16_t* suh_a, const uint16_t* svh_a,
                                const uint16_t* tr_b, const uint16_t* suh_b, const uint16_t* svh_b,
                                int ki, int nj, int bits, int cb, int rows,
                                float* ya, long ya_stride, float* yb, long yb_stride,
                                void* stream, bool fuse_swiglu, int frac) {
#if defined(STRATA_WMMA_GFX11)
    const int n = nj * 16;
    const bool rdna_fast = exl3_dense_mr_rdna_enabled();
    if (rdna_fast && dense_mr_rdna_shape(ki, bits, cb, frac) && rows >= 1 && n % HAD == 0) {
        RdnaDenseLin A{tr_a, suh_a, svh_a, ki, nj, n, 1, 8};
        RdnaDenseLin B{tr_b, suh_b, svh_b, ki, nj, n, 1, 8};
        plan_rdna_dense(ki, nj, true, A.tiles_per_part, A.parts);
        B.tiles_per_part = A.tiles_per_part;
        B.parts = A.parts;
        DenseMrWs& w = g_dense_mr[slot % kDenseMrSlots];
        const long z_one = (long) A.parts * 8 * n;
        if (z_one * 2 > w.cz) exl3_dense_mr_reserve_pair_shape(slot, ki, nj, 8);
        float* za = w.z;
        float* zb = w.z + z_one;
        cudaStream_t st = (cudaStream_t) stream;
        const unsigned post_bx = (unsigned) (((n / 128) + 3) / 4);
        // one fused launch per row tile of <= 8 (DFlash2's block step is rows = 8: a single one);
        // the gemv holds 8 rows' slices, so a wider batch tiles instead of falling back to 2 launches
        for (int r0 = 0; r0 < rows; r0 += 8) {
            const int rv = std::min(8, rows - r0);
            const float* xin = x + (long) r0 * x_stride;
            float* yav = ya + (long) r0 * ya_stride;
            float* ybv = yb + (long) r0 * yb_stride;
            if (frac) launch_rdna_dense_step<true, true>(xin, x_stride, A, xin, x_stride, B, za, zb, bits, rv, true, st);
            else launch_rdna_dense_step<true, false>(xin, x_stride, A, xin, x_stride, B, za, zb, bits, rv, true, st);
            if (fuse_swiglu) {
                rdna_dense_postscale_kernel<true><<<dim3(post_bx, (unsigned) rv, 1u), 128, 0, st>>>(
                    za, zb, A, B, yav, ya_stride, nullptr, 0);
            } else {
                rdna_dense_postscale_kernel<false><<<dim3(post_bx, (unsigned) rv, 2u), 128, 0, st>>>(
                    za, zb, A, B, yav, ya_stride, ybv, yb_stride);
            }
        }
        return;
    }
    // fallback (codebook != mul1, K6, a non-RDNA3/4 device or STRATA_EXL3_DENSE_MR_RDNA=0): two
    // single-projection calls, both valid for every bitrate
    exl3_dense_gemv_multi(slot, x, x_stride, tr_a, suh_a, svh_a, ki, nj, bits, cb, rows, ya, ya_stride, stream, frac);
    exl3_dense_gemv_multi(slot, x, x_stride, tr_b, suh_b, svh_b, ki, nj, bits, cb, rows, yb, yb_stride, stream, frac);
    if (fuse_swiglu) {
        // ya's rows may be strided: the contiguous form would read row r at r * n
        if (ya_stride == n) {
            exl3_silu_mul_f32(ya, yb, ya, (long) rows * n, stream);
        } else {
            silu_mul_rows_f32_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
                ya, yb, ya, n, ya_stride);
        }
    }
#else
    (void) slot; (void) x; (void) x_stride; (void) tr_a; (void) suh_a; (void) svh_a;
    (void) tr_b; (void) suh_b; (void) svh_b; (void) ki; (void) nj; (void) bits; (void) cb;
    (void) rows; (void) ya; (void) ya_stride; (void) yb; (void) yb_stride; (void) stream;
    (void) fuse_swiglu; (void) frac;
    std::fprintf(stderr, "exl3_dense_gemv_pair_multi: this build has no gfx11 kernels\n");
    std::abort();
#endif
}

namespace {

#if defined(STRATA_WMMA_GFX11)
__global__ __launch_bounds__(256) void exl3_ar_plan_x16_kernel(
        const Exl3Mat* __restrict__ d_layer_table,
        const float* __restrict__ xm,
        const int32_t* __restrict__ ids,
        int n_tok, int k, int n_embd, int max_width, int table_stride,
        uint16_t* __restrict__ d_x16,
        Exl3Mat* __restrict__ d_gate,
        Exl3Mat* __restrict__ d_up,
        Exl3Mat* __restrict__ d_down,
        int* __restrict__ d_gfirst,
        int* __restrict__ d_grows,
        int* __restrict__ d_in_rows,
        int* __restrict__ d_dest) {
    const int tid = threadIdx.x;
    if (table_stride < 1) return;
    const int n4 = (n_tok * n_embd) >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(xm);
    uint2* dst2 = reinterpret_cast<uint2*>(d_x16);
    for (int i = tid; i < n4; i += 256) {
        const float4 f = src4[i];
        const __half2 h0 = __floats2half2_rn(f.x, f.y);
        const __half2 h1 = __floats2half2_rn(f.z, f.w);
        dst2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                             *reinterpret_cast<const uint32_t*>(&h1));
    }

    // 8 rows x 32 routes: the launch refuses more (exl3_ar_launch_grouped), the block's 256 threads cover each route once
    constexpr int kArMaxRoutes = 256;
    __shared__ int s_ids[kArMaxRoutes], s_geid[kArMaxRoutes], s_gfirst[kArMaxRoutes], s_grows[kArMaxRoutes],
        s_in_rows[kArMaxRoutes], s_dest[kArMaxRoutes];
    __shared__ uint8_t s_done[kArMaxRoutes];
    __shared__ int s_ngroups;

    const int routes = n_tok * k;
    if (tid < routes) {
        s_ids[tid] = ids[tid];
        s_done[tid] = 0;
    }
    __syncthreads();

    if (tid == 0) {
        int ng = 0, out_r = 0;
        for (int i = 0; i < routes; ++i) {
            if (s_done[i]) continue;
            const int eid = s_ids[i];
            int cur_first = out_r, cur_cnt = 0;
            for (int j = i; j < routes; ++j) {
                if (!s_done[j] && s_ids[j] == eid) {
                    s_done[j] = 1;
                    if (cur_cnt == max_width) {
                        s_geid[ng] = eid;
                        s_gfirst[ng] = cur_first;
                        s_grows[ng] = cur_cnt;
                        ++ng;
                        cur_first = out_r;
                        cur_cnt = 0;
                    }
                    s_in_rows[out_r] = j / k;
                    s_dest[out_r] = j;
                    ++out_r;
                    ++cur_cnt;
                }
            }
            s_geid[ng] = eid;
            s_gfirst[ng] = cur_first;
            s_grows[ng] = cur_cnt;
            ++ng;
        }
        s_ngroups = ng;
    }
    __syncthreads();

    const int ng = s_ngroups;
    if (tid < routes) {
        d_in_rows[tid] = s_in_rows[tid];
        d_dest[tid] = s_dest[tid];
        d_gfirst[tid] = tid < ng ? s_gfirst[tid] : 0;
        d_grows[tid] = tid < ng ? s_grows[tid] : 0;
    }

    static_assert(sizeof(Exl3Mat) == 3 * sizeof(uint4), "Exl3Mat must be 48 bytes (3 x uint4)");
    const int total_u4 = routes * 9;
    const int per_proj = routes * 3;
    for (int q = tid; q < total_u4; q += 256) {
        const int p = q / per_proj;
        const int rem = q - p * per_proj;
        const int g = rem / 3;
        const int u = rem - g * 3;
        Exl3Mat* dst_m = (p == 0 ? d_gate : (p == 1 ? d_up : d_down)) + g;
        if (g < ng) {
            const int eid = s_geid[g];
            // the table's stride is the layer's real expert count: an id past it is an absent
            // expert (null trellis, the grouped kernel skips the group), never a silent alias
            if ((unsigned) eid >= (unsigned) table_stride) {
                reinterpret_cast<uint4*>(dst_m)[u] = make_uint4(0, 0, 0, 0);
                continue;
            }
            const Exl3Mat* src_m = d_layer_table + (size_t) p * table_stride + eid;
            reinterpret_cast<uint4*>(dst_m)[u] = reinterpret_cast<const uint4*>(src_m)[u];
        } else {
            reinterpret_cast<uint4*>(dst_m)[u] = make_uint4(0, 0, 0, 0);
        }
    }
}

__global__ __launch_bounds__(128) void postscale_grouped_scatter_f32_kernel(
        const float* __restrict__ z, const Exl3Mat* __restrict__ gmats,
        const int* __restrict__ gfirst, const int* __restrict__ grows,
        const int* __restrict__ dest_rows, float* __restrict__ parts_out,
        int n, int parts) {
    const int g = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int base = blockIdx.x * HAD;
    const int first = gfirst[g], rows = grows[g];
    if (rows <= 0 || !gmats[g].svh) return;
    float svh[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) svh[i] = dh2f(gmats[g].svh[base + lane + 32 * i]);
    for (int m = wave; m < rows; m += 4) {
        const long r = first + m;
        float rv[4] = {0.f, 0.f, 0.f, 0.f};
        for (int p = 0; p < parts; ++p) {
            const float* zp = z + (r * parts + p) * n + base;
#pragma unroll
            for (int i = 0; i < 4; ++i) rv[i] += zp[lane + 32 * i];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) rv[i] = rdna_native::had32_diff(rv[i], lane);
        const float a0 = rv[0] + rv[1], a1 = rv[0] - rv[1], a2 = rv[2] + rv[3], a3 = rv[2] - rv[3];
        float* dst = parts_out + (size_t) dest_rows[r] * (size_t) n + base;
        dst[lane] = __half2float(__float2half_rn((a0 + a2) * 0.08838834764831845f * svh[0]));
        dst[lane + 32] = __half2float(__float2half_rn((a1 + a3) * 0.08838834764831845f * svh[1]));
        dst[lane + 64] = __half2float(__float2half_rn((a0 - a2) * 0.08838834764831845f * svh[2]));
        dst[lane + 96] = __half2float(__float2half_rn((a1 - a3) * 0.08838834764831845f * svh[3]));
    }
}
#endif

}  // namespace

bool exl3_ar_device_supported() {
#if !defined(STRATA_WMMA_GFX11)
    return false;
#else
    int dev = -1;
    hipDeviceProp_t prop{};
    return hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess &&
           gfx_arch_is_rdna34_wmma(prop.gcnArchName);
#endif
}

void exl3_ar_reserve_workspace(Exl3MoeWorkspace& workspace, int max_routes, int n_in, int max_ff, int n_out) {
    workspace.reserve_runtime_scratch(max_routes, n_in, max_ff, n_out);
    auto& w = workspace.implementation();
    const size_t max_ps = 16;
    w.partials.reserve(2 * (size_t) max_routes * max_ps * (size_t) std::max(max_ff, n_out));
    w.xh.reserve((size_t) max_routes * (size_t) std::max(n_in, max_ff));
}

void exl3_ar_launch_grouped(const Exl3Mat* d_layer_table, int layer_bits, int layer_frac, bool band8,
                            int n_experts, const float* xm, const int32_t* ids, int n_tok, int k,
                            int n_embd, int n_ff, uint16_t* d_x16,
                            Exl3Mat* d_gate, Exl3Mat* d_up, Exl3Mat* d_down,
                            int* d_gfirst, int* d_grows, int* d_in_rows, int* d_dest,
                            float* parts_out, void* stream, Exl3MoeWorkspace& workspace) {
#if !defined(STRATA_WMMA_GFX11)
    (void) d_layer_table; (void) layer_bits; (void) layer_frac; (void) band8; (void) n_experts;
    (void) xm; (void) ids;
    (void) n_tok; (void) k; (void) n_embd; (void) n_ff; (void) d_x16;
    (void) d_gate; (void) d_up; (void) d_down; (void) d_gfirst; (void) d_grows;
    (void) d_in_rows; (void) d_dest; (void) parts_out; (void) stream; (void) workspace;
    std::abort();
#else
    cudaStream_t st = (cudaStream_t) stream;
    const int routes = n_tok * k;
    const int width = n_tok <= 2 ? n_tok : 4;
    if (n_experts < 1 || routes > 256) {
        std::fprintf(stderr, "exl3_ar_launch_grouped: n_experts=%d routes=%d\n", n_experts, routes);
        std::abort();
    }
    exl3_ar_plan_x16_kernel<<<1, 256, 0, st>>>(
        d_layer_table, xm, ids, n_tok, k, n_embd, width, n_experts,
        d_x16, d_gate, d_up, d_down, d_gfirst, d_grows, d_in_rows, d_dest);

    const int64_t cap = native_gemv_split_cap();
    const int64_t gy_g = std::max<int64_t>(1, std::min<int64_t>((n_embd / 16 + 15) / 16, cap));
    const int64_t gy_d = std::max<int64_t>(1, std::min<int64_t>((n_ff / 16 + 15) / 16, cap));
    const int est_groups = std::max(k, (routes * 2 + 2) / 3);
    const int ps_g = std::max(1, (int) native_grouped_parts(n_ff, gy_g, n_embd / 16, width, est_groups, 0));
    const int ps_d = std::max(1, (int) native_grouped_parts(n_embd, gy_d, n_ff / 16, width, est_groups, 0));

    auto& w = workspace.implementation();
    const size_t smem_gu = (size_t) native_grouped_widest(n_embd / 16, ps_g) * width * 2;
    const dim3 grid_gu(n_ff / 128, ps_g, 2 * routes);
    const size_t smem_d = (size_t) native_grouped_widest(n_ff / 16, ps_d) * width * 2;
    const dim3 grid_d(n_embd / 128, ps_d, routes);

    auto dispatch = [&]<bool F, int R, int KB, bool B8>() {
        rdna_native::gemv_grouped<F, R, true, false, KB, B8, true><<<grid_gu, 256, smem_gu, st>>>(
            nullptr, d_gate, d_gfirst, d_grows, w.partials.p, d_x16, n_embd, d_in_rows,
            nullptr, d_up, routes);
        postscale_swiglu_had_grouped_kernel<<<dim3(n_ff / HAD, routes), HAD, 0, st>>>(
            w.partials.p, routes, d_gate, d_up, d_down, d_gfirst, d_grows, w.xh.p, n_ff, ps_g);
        rdna_native::gemv_grouped<F, R, false, false, KB, B8, false><<<grid_d, 256, smem_d, st>>>(
            w.xh.p, d_down, d_gfirst, d_grows, w.partials.p);
        postscale_grouped_scatter_f32_kernel<<<dim3(n_embd / HAD, routes), HAD, 0, st>>>(
            w.partials.p, d_down, d_gfirst, d_grows, d_dest, parts_out, n_embd, ps_d);
    };

    auto by_kb = [&]<int R, bool B8>() {
        if (layer_frac != 0) {
            if (layer_bits == 2) dispatch.template operator()<true, R, 2, B8>();
            else if (layer_bits == 3) dispatch.template operator()<true, R, 3, B8>();
            else if (!B8 && layer_bits == 4) dispatch.template operator()<true, R, 4, false>();
            else std::abort();
        } else {
            if (layer_bits == 2) dispatch.template operator()<false, R, 2, B8>();
            else if (layer_bits == 3) dispatch.template operator()<false, R, 3, B8>();
            else if (layer_bits == 4) dispatch.template operator()<false, R, 4, B8>();
            else if (layer_bits == 5) dispatch.template operator()<false, R, 5, B8>();
            else std::abort();
        }
    };

    if (band8) {
        if (width == 1) by_kb.template operator()<1, true>();
        else if (width == 2) by_kb.template operator()<2, true>();
        else by_kb.template operator()<4, true>();
    } else {
        if (width == 1) by_kb.template operator()<1, false>();
        else if (width == 2) by_kb.template operator()<2, false>();
        else by_kb.template operator()<4, false>();
    }
#endif
}

}  // namespace strata::kernels
