#pragma once

template<int Words, int Tiles>
__device__ __forceinline__ void m5_wave_projection(const uint32_t* tr, const uint16_t* x,
        float* out, int ki, int nj, int row, int count) {
    if (ki <= 0) return;
    const int lane = threadIdx.x & 31, col = lane & 15, hi = lane >> 4;
    const int nt = blockIdx.x * 4 + (threadIdx.x >> 5);
    int i0, i1, i2, base;
    m5_prep_lane8<Words>(lane, i0, i1, i2, base);
    m5_f8 acc[Tiles] = {};
    constexpr int nw = Words / 2;
    const size_t step = (size_t)nj * nw;
    const uint32_t* p = tr + (size_t)nt * nw;
    uint32_t w0 = __builtin_nontemporal_load(p + i0);
    uint32_t w1 = __builtin_nontemporal_load(p + i1);
    uint32_t w2 = __builtin_nontemporal_load(p + i2);
#pragma unroll 2
    for (int k = 0; k < ki; ++k) {
        uint32_t nw0 = 0, nw1 = 0, nw2 = 0;
        if (k + 1 < ki) {
            const uint32_t* np = p + step;
            nw0 = __builtin_nontemporal_load(np + i0);
            nw1 = __builtin_nontemporal_load(np + i1);
            nw2 = __builtin_nontemporal_load(np + i2);
            p = np;
        }
        _Float16 decoded[8];
        m5_decode_lane8_f16<Words>(w0, w1, w2, base, decoded);
        uint32_t half[4], full[8];
        __builtin_memcpy(half, decoded, sizeof(half));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, half[i], 16);
            full[i] = hi ? other : half[i];
            full[i+4] = hi ? half[i] : other;
        }
        const auto weights = __builtin_bit_cast(m5_h16, full);
#pragma unroll
        for (int j = 0; j < Tiles; ++j) {
            const int r = row + min(j * 16 + col, count - 1);
            const auto* src = reinterpret_cast<const _Float16*>(x) + ((size_t)r * ki + k) * 16;
            acc[j] = m5_wmma_f16(m5_frag_h16(src), weights, acc[j]);
        }
        w0 = nw0; w1 = nw1; w2 = nw2;
    }
#pragma unroll
    for (int j = 0; j < Tiles; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = j * 16 + strata::kernels::rdna_wmma_row(e, hi);
            if (r < count) out[((size_t)(row + r) * nj + nt) * 16 + col] = acc[j][e];
        }
    }
}

template<int Words>
__global__ void __launch_bounds__(128) k_m5_wave_grouped(
        const M5ExpertMatDev* mats, const int* experts, const int* starts, const int* lengths,
        const int* groups, const uint16_t* x, float* out, int nj) {
    const int g = blockIdx.y;
    if (g >= *groups) return;
    const auto& m = mats[experts[g]];
    for (int i = 0; i < lengths[g]; i += 32) {
        const int n = min(32, lengths[g] - i);
        if (n <= 16) m5_wave_projection<Words, 1>(m.trellis, x, out, m.ki, nj, starts[g]+i, n);
        else m5_wave_projection<Words, 2>(m.trellis, x, out, m.ki, nj, starts[g]+i, n);
    }
}

__global__ void __launch_bounds__(128) k_m5_gdp_conv_tiles(
        float* hist, const float* x, const float* w, float* out, int rows, int channels,
        int normalize, float scale) {
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 512 + (threadIdx.x >> 5) * 128 + 4 * lane;
    const int first = blockIdx.y * 8;
    if (c >= channels) return;
    const float4 a4 = first ? *reinterpret_cast<const float4*>(&x[(size_t)(first - 3) * channels + c]) : make_float4(0, 0, 0, 0);
    const float4 b4 = first ? *reinterpret_cast<const float4*>(&x[(size_t)(first - 2) * channels + c]) : make_float4(0, 0, 0, 0);
    const float4 d4 = first ? *reinterpret_cast<const float4*>(&x[(size_t)(first - 1) * channels + c]) : make_float4(0, 0, 0, 0);
    float a[4] = {a4.x, a4.y, a4.z, a4.w};
    float b[4] = {b4.x, b4.y, b4.z, b4.w};
    float d[4] = {d4.x, d4.y, d4.z, d4.w};
    float4 weights[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (!first) {
            const int h = (c + i) * 3;
            a[i] = hist[h]; b[i] = hist[h + 1]; d[i] = hist[h + 2];
        }
        weights[i] = reinterpret_cast<const float4*>(w)[c + i];
    }
    for (int t = first; t < min(first + 8, rows); ++t) {
        const float4 vx = *reinterpret_cast<const float4*>(&x[(size_t)t * channels + c]);
        const float v[4] = {vx.x, vx.y, vx.z, vx.w};
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = weights[i];
            const float z = m5_bf16_round(a[i]*f.x + b[i]*f.y + d[i]*f.z + v[i]*f.w);
            y[i] = m5_bf16_round(z * (1.f / (1.f + __expf(-z))));
            a[i] = b[i]; b[i] = d[i]; d[i] = v[i];
        }
        float inv = 1.f;
        if (normalize) {
            float ss = y[0]*y[0] + y[1]*y[1] + y[2]*y[2] + y[3]*y[3];
#pragma unroll
            for (int s = 16; s; s >>= 1) ss += m5_shfl_xor_f32(ss, s);
            inv = rsqrtf(ss + 1e-6f) * scale;
        }
        *reinterpret_cast<float4*>(&out[(size_t)t * channels + c]) =
            make_float4(y[0]*inv, y[1]*inv, y[2]*inv, y[3]*inv);
    }
    if (!first && rows >= 3) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int h = 0; h < 3; ++h) hist[(c + i) * 3 + h] = x[(size_t)(rows - 3 + h) * channels + c + i];
    }
}

__global__ void __launch_bounds__(128) k_m5_gdp_gram(const float* k, float* gram, int rows, int heads) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y*2*heads + blockIdx.x;
    float4 a[6];
#pragma unroll
    for (int j=0;j<6;++j) {
        const int row = r+(j/3)*heads;
        a[j] = row < rows*heads ? reinterpret_cast<const float4*>(k)[(row*3+j%3)*32+lane] : float4{};
    }
#pragma unroll
    for (int j=1;j<6;++j) {
#pragma unroll
        for (int l=0;l<j;++l) {
            const int pos = j*(j-1)/2+l;
            if ((threadIdx.x>>5) != pos%4) continue;
            const auto x=a[j], y=a[l];
            float d=x.x*y.x+x.y*y.y+x.z*y.z+x.w*y.w;
#pragma unroll
            for (int m=16;m;m>>=1) d+=m5_shfl_xor_f32(d,m);
            if (!lane) gram[(blockIdx.y*heads+blockIdx.x)*16+pos]=d;
        }
    }
}

__global__ void __launch_bounds__(128) k_m5_gdp_wy(const float* q, const float* k,
        const float* v, const float* log_decay, const float* beta, float* state,
        float* out, int rows, int heads, const float* grams) {
    const int lane = threadIdx.x & 31, h = blockIdx.x;
    const int vi = (blockIdx.y*4 + (threadIdx.x >> 5))*2;
    auto dot = [](float4 x, float4 y) {
        float d = x.x*y.x + x.y*y.y + x.z*y.z + x.w*y.w;
#pragma unroll
        for (int m=16; m; m>>=1) d += m5_shfl_xor_f32(d,m);
        return d;
    };
    auto* ptr = reinterpret_cast<float4*>(state) + (h*64+vi)*32 + lane;
    float4 s[2] = {ptr[0],ptr[32]};
    for (int t=0; t<rows; t+=2) {
        const int r = t*heads+h;
        const bool pair = t+1 < rows;
        const float d0 = __expf(log_decay[r]), d1 = pair ? __expf(log_decay[r+heads]) : 1.f;
        float4 a[6];
        float delta[6][2];
#pragma unroll
        for (int j=0;j<6;++j) {
            const int ix = (r+(j/3)*heads)*3+j%3;
            const bool valid = j<3 || pair;
            a[j] = valid ? reinterpret_cast<const float4*>(k)[ix*32+lane] : float4{};
            float proj[2] = {dot(s[0],a[j])*d0, dot(s[1],a[j])*d0};
#pragma unroll
            for (int l=0;l<j;++l) {
                const float gram = grams[((t/2)*heads+h)*16+j*(j-1)/2+l];
#pragma unroll
                for (int i=0;i<2;++i) {
                    proj[i] = fmaf(gram,delta[l][i],proj[i]);
                    if (j>=3 && l==2) proj[i] *= d1;
                }
            }
#pragma unroll
            for (int i=0;i<2;++i)
                delta[j][i] = valid ? beta[ix]*(v[ix*64+vi+i]-proj[i]) : 0.f;
        }
#pragma unroll
        for (int b=0;b<2;++b) {
            if (b && !pair) break;
            const float decay = b ? d1 : d0;
            const int row = r+b*heads;
            const float4 query = reinterpret_cast<const float4*>(q)[row*32+lane];
#pragma unroll
            for (int i=0;i<2;++i) {
                auto& z = s[i];
                z.x*=decay; z.y*=decay; z.z*=decay; z.w*=decay;
#pragma unroll
                for (int j=3*b;j<3*b+3;++j) {
                    z.x=fmaf(delta[j][i],a[j].x,z.x); z.y=fmaf(delta[j][i],a[j].y,z.y);
                    z.z=fmaf(delta[j][i],a[j].z,z.z); z.w=fmaf(delta[j][i],a[j].w,z.w);
                }
                const float y = dot(z,query);
                if (!lane) out[row*64+vi+i] = m5_bf16_round(y);
            }
        }
    }
    ptr[0] = s[0]; ptr[32] = s[1];
}

template<int Values>
__global__ void __launch_bounds__(128) k_m5_gdp_wave(const float* q, const float* k,
        const float* v, const float* log_decay, const float* beta, float* state,
        float* out, int rows, int heads) {
    const int lane = threadIdx.x & 31;
    const int head = blockIdx.x;
    const int vi = (blockIdx.y * 4 + (threadIdx.x >> 5)) * Values;
    float4 s[Values];
#pragma unroll
    for (int i = 0; i < Values; ++i)
        s[i] = reinterpret_cast<const float4*>(state)[(head*64+vi+i)*32+lane];
    for (int t = 0; t < rows; ++t) {
        const int r = t * heads + head;
        const float decay = __expf(log_decay[r]);
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            s[i].x *= decay; s[i].y *= decay; s[i].z *= decay; s[i].w *= decay;
        }
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 a = reinterpret_cast<const float4*>(k)[(r*3+u)*32+lane];
            const float bu = beta[r*3+u];
#pragma unroll
            for (int i = 0; i < Values; ++i) {
                float dot = s[i].x*a.x + s[i].y*a.y + s[i].z*a.z + s[i].w*a.w;
#pragma unroll
                for (int m = 16; m; m >>= 1) dot += m5_shfl_xor_f32(dot, m);
                const float delta = bu * (v[(r*3+u)*64+vi+i] - dot);
                s[i].x = fmaf(delta,a.x,s[i].x); s[i].y = fmaf(delta,a.y,s[i].y);
                s[i].z = fmaf(delta,a.z,s[i].z); s[i].w = fmaf(delta,a.w,s[i].w);
            }
        }
        const float4 qv = reinterpret_cast<const float4*>(q)[r*32+lane];
        float o[Values];
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            float dot = s[i].x*qv.x + s[i].y*qv.y + s[i].z*qv.z + s[i].w*qv.w;
#pragma unroll
            for (int m = 16; m; m >>= 1) dot += m5_shfl_xor_f32(dot, m);
            o[i] = m5_bf16_round(dot);
        }
        if (!lane) {
            if constexpr (Values == 4)
                *reinterpret_cast<float4*>(&out[r*64+vi]) = make_float4(o[0], o[1], o[2], o[3]);
            else
                for (int i = 0; i < Values; ++i) out[r*64+vi+i] = o[i];
        }
    }
#pragma unroll
    for (int i = 0; i < Values; ++i)
        reinterpret_cast<float4*>(state)[(head*64+vi+i)*32+lane] = s[i];
}
