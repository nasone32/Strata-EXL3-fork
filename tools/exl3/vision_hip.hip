// Packed EXL3 vision kernels for ROCm: procedural tile unpack and fused Hadamard transforms.
//
// Compiled once at runtime by vision_hip.py (-x hip -shared -fPIC -O3 --offload-arch=<arch>) and called through
// ctypes; it needs no PyTorch headers.  The math is the reference in src/kernels/cpu/exl3.cpp (decode_window,
// window_end, window16, build_perm) and tools/exl3/{codebook,reconstruct}.py:
//
//   x @ W  =  ((x * suh) @ H128) @ W_hat @ H128 * svh          W_hat = decoded tiles, tile permutation undone
//
// vh_unpack decodes a strip of W_hat straight from the int16 trellis with register math: no 64K lookup table is
// touched.  vh_had_in / vh_had_out are the two Hadamard transforms (128-point butterflies in LDS), the first one
// scaling by suh, the last one by svh and adding the bias.  The GEMM between them is torch.matmul.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {

constexpr float kScale = 0.08838834764831845f;     // 1 / sqrt(128): H128 = Sylvester matrix * kScale

// codebook.cuh / exl3.cpp decode_window, for one 16-bit window.  Template parameter: 0 = 3inst, 1 = mcg, 2 = mul1.
template <int CB>
__device__ __forceinline__ unsigned short decode(unsigned int x) {
    if constexpr (CB == 2) {
        x *= 0x83DCD12Du;
        const unsigned int s = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24)
                               + 0x6400u;                // 0x6400..0x67FC = 1024..2047, exact in fp16
        return __half_as_ushort(__hfma(__ushort_as_half((unsigned short) s),      // one fp16 rounding
                                      __ushort_as_half(0x1EEEu), __ushort_as_half(0xC931u)));
    } else if constexpr (CB == 1) {
        x *= 0xCBAC1FEDu;
    } else {
        x = x * 89226354u + 64248484u;
    }
    // lop3(x, 0x8FFF8FFF, 0x3B603B60, 0x6A): truth-table bits 1, 3, 5, 6 = c ^ (a & b)
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return __half_as_ushort(__hadd(__ushort_as_half((unsigned short) x),
                                   __ushort_as_half((unsigned short) (x >> 16))));
}

// window_end (exl3.cpp): the ring bit at which the window of stored position v ends.  `frac`: half-integer rate,
// odd positions in each group of 16 take one extra bit.
__device__ __forceinline__ int window_end(int v, int bits, int frac) {
    if (!frac) return (v + 1) * bits;
    const int m = v & 15;
    return (v >> 4) * (16 * bits + 8) + bits * (m + 1) + ((m + 1) >> 1);
}

// build_perm (exl3.cpp), inverted: the stored index v of tile entry (row r, col c): rm[r*16+c] == tc[v]
__device__ __forceinline__ int tile_perm_inv(int r, int c) {
    const int t = ((r & 7) >> 1) + ((c & 7) << 2);      // c0 = t / 4, r0 = (t % 4) * 2
    const int k = (r & 1) + ((r >> 2) & 2) + ((c >> 3) << 2);
    return t * 8 + k;
}

// Decode `total` tiles (tiles_in * count_tiles) of the trellis `tr` (tiles_in, tiles_out, words32) uint32,
// row-major: tile (ti, first_tile + tj) to out[ti*16 + r][tj*16 + c], a (stored_in, count_tiles * 16) strip of
// W_hat.  One workgroup of 256 threads = 16 tiles, one thread per tile row.
template <int CB>
__global__ __launch_bounds__(256) void vh_unpack(const unsigned int* __restrict__ tr, __half* __restrict__ out,
                                                 int tiles_out, int first_tile, int count_tiles, long long total,
                                                 int words32, int bits, int frac) {
    __shared__ unsigned int words[16 * 72];              // largest tile: 8.5 bits = 68 uint32
    __shared__ unsigned int meta[256];                   // per stored position: i0 | i1 << 8 | right << 16
    const int tid = threadIdx.x;
    const int total_bits = words32 * 32;
    if (tid < 256) {
        const int b0 = window_end(tid, bits, frac) - 16 + total_bits;   // + ring keeps b0 >= 0
        const int i0 = (b0 >> 5) % words32, i1 = ((b0 + 15) >> 5) % words32;
        // the reference funnel shift (16..32, = (i1r + 1) * 32 - window end), here modulo 32
        const int right = 31 - ((b0 + 15) & 31);
        meta[tid] = (unsigned) i0 | ((unsigned) i1 << 8) | ((unsigned) right << 16);
    }
    __syncthreads();
    const int tile_in_group = tid >> 4, r = tid & 15;       // one thread per tile row
    const int ld = count_tiles * 16;                      // leading dimension of the strip
    for (long long g = (long long) blockIdx.x * 16; g < total; g += (long long) gridDim.x * 16) {
        // cooperative load of this group's 16 tiles (whole uint32 words, coalesced)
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
                // window16 (exl3.cpp): the 16 bits ending at window_end = the 64-bit a:b funnel-shifted by
                // `right`.  A window that ends on a word boundary has right = 0 here (32 in the reference) and
                // a == b, so shifting a by 0 is harmless; & 31 keeps the shift count in range.
                const unsigned win = ((b >> right) | (a << ((32 - right) & 31))) & 0xFFFFu;
                o[c] = __ushort_as_half(decode<CB>(win));
            }
        }
    }
}

// 128-point Hadamard butterfly in LDS (natural Sylvester order, scaled by kScale afterwards).
// (Measured on an RX 7900 XTX: one row per 128-thread workgroup, 33/27 us for the 1024-row input/output
// transforms of a 1152-wide layer; 2 or 4 rows per workgroup were slower, 39-70 us.)
__device__ __forceinline__ void had128(float* s) {
    const int tid = threadIdx.x;
    for (int d = 1; d < 128; d <<= 1) {
        __syncthreads();
        const int p = tid ^ d;
        if (tid < p) {                                  // each pair once
            const float a = s[tid], b = s[p];
            s[tid] = a + b;
            s[p] = a - b;
        }
    }
    __syncthreads();
}

// grid for the two transform kernels: every (row, block) pair, at most 16384 workgroups
int transform_grid(long long rows, int blocks) {
    return (int) ((rows * blocks) < 16384 ? (rows * blocks) : 16384);
}

// act[r, c] = kScale * sum_j x[r, j] * suh[j] * (-1)^popcount(c & j) over the 128-block of c.  Inputs beyond
// `inputs` (and columns beyond stored_in) are zero / dropped, as the PyTorch path pads to whole blocks.
// x is (rows, inputs) dtype T, act (rows, stored_in) dtype O; T == O is float16 or float32.
// One workgroup of 128 threads per (row, 128-block).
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

// out[r, first + c] = ((kScale * sum_j strip[r, j] * (-1)^popcount(c & j)) * svh[first + c] + bias[first + c])
// in dtype O for c < count and first + c < out_features.  `strip` is dtype S, row-major with leading dimension
// ld.  One workgroup of 128 threads per (row, 128-block).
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

// The whole codebook as fp16 bits (65536 entries), for the load-time self-test against the numpy reference.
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
    const unsigned int grid = (unsigned) (groups > 4096 ? 4096 : groups);   // 16 tiles per workgroup
    vh_unpack<CB><<<grid, 256, 0, st>>>(tr, out, tiles_out, first_tile, count_tiles, total, words32, bits, frac);
}

}  // namespace

// ---- C entry points (ctypes): device pointers first, then ints, the stream last.  Each returns
// hipGetLastError() of its launch: 0 = ok.

// trellis (tiles_in, tiles_out, words32 * 2) int16 row-major -> what (stored_in, count_tiles * 16) fp16, the
// tile columns first_tile .. + count_tiles.  words = 16 * bits + 8 * frac (int16 words per tile).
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

// x (rows, inputs) dtype T -> act (rows, stored_in) dtype O, T == O: float16 or float32
extern "C" int vh_had_in(const void* x, const void* suh, void* act, int inputs, int stored_in, int rows, int f32,
                         void* stream) {
    if (f32) had_in_launch<float, float>(x, suh, act, inputs, stored_in, rows, stream);
    else had_in_launch<__half, __half>(x, suh, act, inputs, stored_in, rows, stream);
    return (int) hipGetLastError();
}

// strip (rows, ld) dtype S -> out (rows, out_features) dtype O, columns first .. + count; see vh_had_out
extern "C" int vh_had_out(const void* strip, const void* svh, const void* bias, void* out, int count, int first,
                         int out_features, int ld, int rows, int f32, void* stream) {
    if (f32) had_out_launch<float, float>(strip, svh, bias, out, count, first, out_features, ld, rows, stream);
    else had_out_launch<__half, __half>(strip, svh, bias, out, count, first, out_features, ld, rows, stream);
    return (int) hipGetLastError();
}

// lut[0..65535] = fp16 bits of codebook cb; the load-time self-test compares it with tools/exl3/codebook.py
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
