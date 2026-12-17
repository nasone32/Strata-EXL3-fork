constant int GDN_NTOK [[function_constant(2)]];

struct GdnArgs {
    uint h_k;
    uint h_v;
    uint channels;
    uint commit;
    float eps;
    uint plane;
};

template <int IB>
[[max_total_threads_per_threadgroup(IB * 128)]]
kernel void gdn_step_t(device float* state [[buffer(0)]], device float* hist [[buffer(1)]],
                     device const float* qkv [[buffer(2)]], device const float* alpha [[buffer(3)]],
                     device const float* beta [[buffer(4)]], device const float* z [[buffer(5)]],
                     device const float* conv_w [[buffer(6)]], device const float* dt [[buffer(7)]],
                     device const float* ssm_a [[buffer(8)]], device const float* gamma [[buffer(9)]],
                     device float* y [[buffer(10)]], constant GdnArgs& a [[buffer(11)]],
                     device float* hist_out [[buffer(12)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int S = 128;
    threadgroup float qs[S], ks[S], vs[S];
    constexpr int RPT = S / IB;
    threadgroup float red[IB][S];
    threadgroup float part[32];
    threadgroup float gb[2];
    threadgroup float ys[S];
    const int h = int(tg.x), hk = h % int(a.h_k), hv = int(a.h_v);
    const int cb = sg & 3, ib = sg >> 2;
    const int j = 32 * cb + lane, i0 = RPT * ib;
    const float scale = 1.0f / sqrt(float(S));

    int ch = -1;
    if (tid < 128) ch = hk * S + tid;
    else if (tid < 256) ch = int(a.h_k) * S + hk * S + (tid - 128);
    else if (tid < 384) ch = 2 * int(a.h_k) * S + h * S + (tid - 256);
    float hst[3] = {0.0f, 0.0f, 0.0f}, cw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (ch >= 0) {
        for (int k = 0; k < 3; ++k) hst[k] = hist[ch * 3 + k];
        for (int k = 0; k < 4; ++k) cw[k] = conv_w[ch * 4 + k];
    }
    float st[RPT];
    for (int r = 0; r < RPT; ++r) st[r] = state[((i0 + r) * hv + h) * S + j];

    const int commit_at = a.commit == 1u ? GDN_NTOK : (a.commit >> 8) ? int(a.commit & 0xFFu) : 0;
    for (int t = 0; t < GDN_NTOK; ++t) {
        float cv = 0.0f;
        if (ch >= 0) {
            const float in = qkv[t * int(a.channels) + ch];
            const float vals[4] = {hst[0], hst[1], hst[2], in};
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s = fma(vals[k], cw[k], s);
            s = s + 0.0f;
            cv = s / (1.0f + exp(-s));
            hst[0] = hst[1];
            hst[1] = hst[2];
            hst[2] = in;
        }
        const float ssq = simd_sum(cv * cv);
        if (lane == 0) part[sg] = ssq;
        if (tid == 0) {
            const float v = alpha[t * hv + h] + dt[h];
            const float e = exp(v), u = 1.0f + e;
            const float sp = v > 20.0f ? v : (u == 1.0f ? e : log(u) * e / (u - 1.0f));
            gb[0] = exp(sp * ssm_a[h]);
            gb[1] = 1.0f / (1.0f + exp(-beta[t * hv + h]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            const int base = tid < 128 ? 0 : 4;
            const float tot = (part[base] + part[base + 1]) + (part[base + 2] + part[base + 3]);
            const float rs = rsqrt(tot / float(S) + a.eps / float(S));
            const float nv = (rs * cv) * scale;
            if (tid < 128) qs[tid] = nv;
            else ks[tid - 128] = nv;
        } else if (tid < 384) {
            vs[tid - 256] = cv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g = gb[0], be = gb[1];
        float kv = 0.0f;
        for (int r = 0; r < RPT; ++r) kv = fma(st[r], ks[i0 + r], kv);
        red[ib][j] = kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kv = 0.0f;
        for (int k = 0; k < IB; ++k) kv += red[k][j];
        const float delta = (vs[j] - g * kv) * be;
        float o = 0.0f;
        for (int r = 0; r < RPT; ++r) {
            st[r] = fma(g, st[r], ks[i0 + r] * delta);
            o = fma(st[r], qs[i0 + r], o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        red[ib][j] = o;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o = 0.0f;
        for (int k = 0; k < IB; ++k) o += red[k][j];
        o = o * scale;
        const float osq = ib == 0 ? simd_sum(o * o) : 0.0f;
        if (ib == 0 && lane == 0) part[cb] = osq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ib == 0) {
            const float tot = (part[0] + part[1]) + (part[2] + part[3]);
            const float rs = rsqrt(tot / float(S) + a.eps);
            const float zz = z[t * hv * S + h * S + j];
            const float yv = ((rs * o) * gamma[j]) * (1.0f / (1.0f + exp(-zz)));
            y[t * hv * S + h * S + j] = yv;
            if (a.plane) {
                const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f,
                                      0.00006103515625f};
                const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
                device float* raw = y + t * hv * S + h * S + j;
                const int jj = j & 15;
                raw[a.plane] = yv * q2s[jj & 7];
                raw[2 * a.plane] = yv * p4s[jj & 3];
                raw[3 * a.plane] = (jj & 1) ? yv * 0.00390625f : yv;
                ys[j] = yv;
            }
        }
        if (t + 1 == commit_at) {
            for (int r = 0; r < RPT; ++r) state[((i0 + r) * hv + h) * S + j] = st[r];
            if (ch >= 0 && (tid >= 256 || h < int(a.h_k)))
                for (int k = 0; k < 3; ++k) hist_out[ch * 3 + k] = hst[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (a.plane && ib == 0 && (j & 15) == 0) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int k = 0; k < 16; k += 2) { s0 += ys[j + k]; s1 += ys[j + k + 1]; }
            y[4 * a.plane + t * (hv * S / 16) + (h * S + j) / 16] = s0 + s1;
        }
    }
}

template [[host_name("gdn_step")]] kernel decltype(gdn_step_t<4>) gdn_step_t<4>;
template [[host_name("gdn_step8")]] kernel decltype(gdn_step_t<8>) gdn_step_t<8>;
