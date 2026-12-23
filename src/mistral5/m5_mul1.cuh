#pragma once
#include <cuda_runtime.h>

namespace strata::m5_mul1 {

template<int Bits> struct Window {
    static constexpr int words = 8 * Bits;
    int a, b, c, shift;
    __device__ explicit Window(int lane) {
        int pos = ((lane*8+1)*Bits + 256*Bits - 16) % (256*Bits);
        a = pos >> 5;
        b = a+1 == words ? 0 : a+1;
        c = b+1 == words ? 0 : b+1;
        shift = pos & 31;
    }
};

using pair = _Float16 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ pair decode_pair(unsigned s, int bits) {
    const unsigned h0 = (s >> 16) * 0x83DCD12Du;
    const unsigned h1 = ((s >> (16-bits)) & 65535u) * 0x83DCD12Du;
    const unsigned lo = __builtin_amdgcn_sad_u8(h0, 0u, 0x64006400u);
    const unsigned both = __builtin_amdgcn_sad_hi_u8(h1, 0u, lo);
    return __builtin_elementwise_fma(__builtin_bit_cast(pair,both),
        pair{0.00676727294921875f,0.00676727294921875f},pair{-10.3828125f,-10.3828125f});
}

template<int Bits> __device__ __forceinline__ void unpack(
        unsigned a, unsigned b, unsigned c, int shift, pair (&q)[4]) {
    unsigned hi = shift ? __builtin_amdgcn_alignbit(a,b,32-shift) : a;
    unsigned mid = shift ? __builtin_amdgcn_alignbit(b,c,32-shift) : b;
    unsigned low = c << shift;
#pragma unroll
    for (int j=0; j<4; ++j) {
        const int offset = 2*j*Bits;
        unsigned v = offset == 0 ? hi : offset == 32 ? mid :
                     offset < 32 ? __builtin_amdgcn_alignbit(hi,mid,32-offset)
                                 : __builtin_amdgcn_alignbit(mid,low,64-offset);
        q[j] = decode_pair(v,Bits);
    }
}

template<int Words> __device__ __forceinline__ void store_tile(
        _Float16 (*dst)[24], int lane, unsigned a, unsigned b, unsigned c, int shift) {
    pair q[4];
    unpack<Words/16>(a,b,c,shift,q);
#pragma unroll
    for (int j=0;j<4;++j)
        *reinterpret_cast<pair*>(&dst[(lane>>2)+(j>>1)*8][(lane&3)*2+(j&1)*8])=q[j];
}

template<int Bits, int Rows, int Parts, class Mat, bool Expert = false>
__global__ __launch_bounds__(Parts*32) void project(
        const uint32_t* tr, const Mat* mats, const int* ids,
        const float* __restrict__ x, float* __restrict__ out, int ki, int nj) {
    const int row = blockIdx.y, nt = blockIdx.x;
    if constexpr (Expert) {
        const int e = ids[row];
        if (e < 0) return;
        tr = mats[e].trellis;
    }
    const int lane = threadIdx.x & 31, part = threadIdx.x >> 5;
    const int col = lane >> 2, k0 = (lane & 3)*2;
    Window<Bits> win(lane);
    float acc[Rows][2] = {};
    constexpr int stride = Bits*8;
    const int end = ki*(part+1)/Parts;
#pragma unroll 4
    for (int k=ki*part/Parts; k<end; ++k) {
        auto p = tr + (size_t(k)*nj + nt)*stride;
        pair q[4];
        unpack<Bits>(p[win.a],p[win.b],p[win.c],win.shift,q);
#pragma unroll
        for (int r=0; r<Rows; ++r) {
            const float* v = x + ((row+r)*ki+k)*16 + k0;
            const auto u = *reinterpret_cast<const float2*>(v);
            const auto w = *reinterpret_cast<const float2*>(v+8);
#pragma unroll
            for (int j=0;j<2;++j) {
                acc[r][j] = fmaf(u.x,float(q[2*j][0]),acc[r][j]);
                acc[r][j] = fmaf(u.y,float(q[2*j][1]),acc[r][j]);
                acc[r][j] = fmaf(w.x,float(q[2*j+1][0]),acc[r][j]);
                acc[r][j] = fmaf(w.y,float(q[2*j+1][1]),acc[r][j]);
            }
        }
    }
    __shared__ float tmp[Rows][Parts][16];
#pragma unroll
    for (int r=0; r<Rows; ++r) {
#pragma unroll
        for (int j=0; j<2; ++j) {
            float v=acc[r][j];
            v+=__shfl_xor_sync(0xffffffffu,v,1);
            v+=__shfl_xor_sync(0xffffffffu,v,2);
            if ((lane&3)==0) {
                if constexpr (Parts==1) out[((row+r)*nj+nt)*16+col+8*j]=v;
                else tmp[r][part][col+8*j]=v;
            }
        }
    }
    if constexpr (Parts>1) {
        __syncthreads();
        if (threadIdx.x<Rows*16) {
            const int r=threadIdx.x/16, n=threadIdx.x%16;
            float sum=0;
#pragma unroll
            for(int i=0;i<Parts;++i) sum+=tmp[r][i][n];
            out[((row+r)*nj+nt)*16+n]=sum;
        }
    }
}
}
