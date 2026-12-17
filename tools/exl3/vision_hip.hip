#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {

constexpr float kScale = 0.08838834764831845f;

template <int CB>
__device__ __forceinline__ unsigned short decode(unsigned int x) {
    if constexpr (CB == 2) {
        x *= 0x83DCD12Du;
        const unsigned int s = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24)
                               + 0x6400u;
        return __half_as_ushort(__hfma(__ushort_as_half((unsigned short) s),
                                      __ushort_as_half(0x1EEEu), __ushort_as_half(0xC931u)));
    } else if constexpr (CB == 1) {
        x *= 0xCBAC1FEDu;
    } else {
        x = x * 89226354u + 64248484u;
    }
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return __half_as_ushort(__hadd(__ushort_as_half((unsigned short) x),
                                   __ushort_as_half((unsigned short) (x >> 16))));
}

__device__ __forceinline__ int window_end(int v, int bits, int frac) {
    if (!frac) return (v + 1) * bits;
    const int m = v & 15;
    return (v >> 4) * (16 * bits + 8) + bits * (m + 1) + ((m + 1) >> 1);
}

__device__ __forceinline__ int tile_perm_inv(int r, int c) {
    const int t = ((r & 7) >> 1) + ((c & 7) << 2);
    const int k = (r & 1) + ((r >> 2) & 2) + ((c >> 3) << 2);
    return t * 8 + k;
}

template <int CB>
__global__ __launch_bounds__(256) void vh_unpack(const unsigned int* __restrict__ tr, __half* __restrict__ out,
                                                 int tiles_out, int first_tile, int count_tiles, long long total,
                                                 int words32, int bits, int frac) {
    __shared__ unsigned int words[16 * 72];
    __shared__ unsigned int meta[256];
    const int tid = threadIdx.x;
    const int total_bits = words32 * 32;
    if (tid < 256) {
        const int b0 = window_end(tid, bits, frac) - 16 + total_bits;
        const int i0 = (b0 >> 5) % words32, i1 = ((b0 + 15) >> 5) % words32;
        const int right = 31 - ((b0 + 15) & 31);
        meta[tid] = (unsigned) i0 | ((unsigned) i1 << 8) | ((unsigned) right << 16);
    }
    __syncthreads();
    const int tile_in_group = tid >> 4, r = tid & 15;
    const int ld = count_tiles * 16;
    for (long long g = (long long) blockIdx.x * 16; g < total; g += (long long) gridDim.x * 16) {
        for (int i = tid; i < 16 * words32; i += 256) {
            const long long tt = g + i / words32;
            const int ti = (int) (tt / count_tiles), tj = (int) (tt % count_tiles);
            words[i] = tr[((long long) ti * tiles_out + first_tile + tj) * words32 + i % words32];
        }
        __syncthreads();
        const long long tt = g + tile_in_group;
        if (tt < total) {
            const int ti = (int) (tt / count_tiles), tj = (int) (tt % count_tiles);
            const unsigned int* w = words + tile_in_group * words32;
            __half* o = out + ((long long) ti * 16 + r) * ld + tj * 16;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const unsigned m = meta[tile_perm_inv(r, c)];
                const unsigned a = w[m & 0xFF], b = w[(m >> 8) & 0xFF];
                const int right = (int) (m >> 16);
                const unsigned win = ((b >> right) | (a << ((32 - right) & 31))) & 0xFFFFu;
                o[c] = __ushort_as_half(decode<CB>(win));
            }
        }
    }
}

__device__ __forceinline__ void had128(float* s) {
    const int tid = threadIdx.x;
    for (int d = 1; d < 128; d <<= 1) {
        __syncthreads();
        const int p = tid ^ d;
        if (tid < p) {
            const float a = s[tid], b = s[p];
            s[tid] = a + b;
            s[p] = a - b;
        }
    }
    __syncthreads();
}

int transform_grid(long long rows, int blocks) {
    return (int) ((rows * blocks) < 16384 ? (rows * blocks) : 16384);
}

template <typename T, typename O>
__global__ __launch_bounds__(128) void vh_had_in(const T* __restrict__ x, const __half* __restrict__ suh,
                                                 O* __restrict__ act, int inputs, int stored_in, long long rows) {
    __shared__ float s[128];
    const int tid = threadIdx.x;
    const int nblk = (stored_in + 127) >> 7;
    for (long long w = blockIdx.x; w < rows * nblk; w += gridDim.x) {
        const long long r = w / nblk;
        const int c = (int) (w % nblk) * 128 + tid;
        s[tid] = c < inputs ? (float) x[r * inputs + c] * __half2float(suh[c]) : 0.0f;
        had128(s);
        if (c < stored_in) act[r * stored_in + c] = (O) (s[tid] * kScale);
    }
}

template <typename S, typename O>
__global__ __launch_bounds__(128) void vh_had_out(const S* __restrict__ strip, const __half* __restrict__ svh,
                                                  const __half* __restrict__ bias, O* __restrict__ out,
                                                  int count, int first, int out_features, int ld, long long rows) {
    __shared__ float s[128];
    const int tid = threadIdx.x;
    const int nblk = (count + 127) >> 7;
    for (long long w = blockIdx.x; w < rows * nblk; w += gridDim.x) {
        const long long r = w / nblk;
        const int c = (int) (w % nblk) * 128 + tid;
        s[tid] = c < count ? (float) strip[r * ld + c] : 0.0f;
        had128(s);
        if (c < count) {
            const int oc = first + c;
            if (oc < out_features) {
                float v = s[tid] * kScale * __half2float(svh[oc]);
                if (bias) v += __half2float(bias[oc]);
                out[r * out_features + oc] = (O) v;
            }
        }
    }
}

template <int CB>
__global__ void vh_codebook(unsigned short* lut) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    lut[i] = decode<CB>((unsigned) i);
}

template <typename T, typename O>
void had_in_launch(const void* x, const void* suh, void* act, int inputs, int stored_in, long long rows,
                   void* stream) {
    const int blocks = (stored_in + 127) >> 7;
    vh_had_in<T, O><<<transform_grid(rows, blocks), 128, 0, (hipStream_t) stream>>>(
        (const T*) x, (const __half*) suh, (O*) act, inputs, stored_in, rows);
}

template <typename S, typename O>
void had_out_launch(const void* strip, const void* svh, const void* bias, void* out, int count, int first,
                    int out_features, int ld, long long rows, void* stream) {
    const int blocks = (count + 127) >> 7;
    vh_had_out<S, O><<<transform_grid(rows, blocks), 128, 0, (hipStream_t) stream>>>(
        (const S*) strip, (const __half*) svh, (const __half*) bias, (O*) out, count, first, out_features, ld,
        rows);
}

template <int CB>
void unpack_launch(const unsigned int* tr, __half* out, int tiles_out, int first_tile, int count_tiles,
                   long long total, int words32, int bits, int frac, hipStream_t st) {
    const long long groups = (total + 15) / 16;
    const unsigned int grid = (unsigned) (groups > 4096 ? 4096 : groups);
    vh_unpack<CB><<<grid, 256, 0, st>>>(tr, out, tiles_out, first_tile, count_tiles, total, words32, bits, frac);
}

}

extern "C" int vh_unpack(const void* trellis, void* out, int tiles_in, int tiles_out, int first_tile, int count_tiles,
                         int words32, int bits, int frac, int cb, void* stream) {
    const long long total = (long long) tiles_in * count_tiles;
    if (total <= 0) return 0;
    const unsigned int* tr = (const unsigned int*) trellis;
    __half* o = (__half*) out;
    hipStream_t st = (hipStream_t) stream;
    switch (cb) {
        case 2: unpack_launch<2>(tr, o, tiles_out, first_tile, count_tiles, total, words32, bits, frac, st); break;
        case 1: unpack_launch<1>(tr, o, tiles_out, first_tile, count_tiles, total, words32, bits, frac, st); break;
        default: unpack_launch<0>(tr, o, tiles_out, first_tile, count_tiles, total, words32, bits, frac, st); break;
    }
    return (int) hipGetLastError();
}

extern "C" int vh_had_in(const void* x, const void* suh, void* act, int inputs, int stored_in, int rows, int f32,
                         void* stream) {
    if (f32) had_in_launch<float, float>(x, suh, act, inputs, stored_in, rows, stream);
    else had_in_launch<__half, __half>(x, suh, act, inputs, stored_in, rows, stream);
    return (int) hipGetLastError();
}

extern "C" int vh_had_out(const void* strip, const void* svh, const void* bias, void* out, int count, int first,
                         int out_features, int ld, int rows, int f32, void* stream) {
    if (f32) had_out_launch<float, float>(strip, svh, bias, out, count, first, out_features, ld, rows, stream);
    else had_out_launch<__half, __half>(strip, svh, bias, out, count, first, out_features, ld, rows, stream);
    return (int) hipGetLastError();
}

extern "C" int vh_codebook(void* lut, int cb, void* stream) {
    hipStream_t st = (hipStream_t) stream;
    unsigned short* p = (unsigned short*) lut;
    switch (cb) {
        case 2: vh_codebook<2><<<256, 256, 0, st>>>(p); break;
        case 1: vh_codebook<1><<<256, 256, 0, st>>>(p); break;
        default: vh_codebook<0><<<256, 256, 0, st>>>(p); break;
    }
    return (int) hipGetLastError();
}
