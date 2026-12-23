std::vector<uint16_t> turbo_projection(const std::string& base) {
    const bool down = base.ends_with("down_proj");
    const int K = down ? 3072 : 768, N = down ? 768 : 3072;
    const auto& tr = ck.req(base + ".trellis");
    const int bits = cfg.turbo412 ? 8 : 7;
    const int stride = bits * 8;
    uint32_t marker = 0;
    if (ck.req(base+".mul1").nbytes() != 4 ||
        tr.shape != std::vector<int64_t>{K/16,N/16,bits*16} || tr.dtype != "I16" ||
        ck.req(base+".suh").nbytes() != size_t(K*2) || ck.req(base+".svh").nbytes() != size_t(N*2))
        throw std::runtime_error("invalid latent projection " + base);
    ck.pread_tensor(base+".mul1",0,4,&marker);
    if (marker != 0x83DCD12Du) throw std::runtime_error("invalid latent codebook " + base);
    std::vector<uint32_t> data(tr.nbytes()/4);
    std::vector<uint16_t> su(K), sv(N), out(K*N);
    ck.pread_tensor(base+".trellis",0,tr.nbytes(),data.data());
    ck.pread_tensor(base+".suh",0,K*2,su.data());
    ck.pread_tensor(base+".svh",0,N*2,sv.data());
    static const auto lut = [] {
        std::vector<float> v(65536);
        for (unsigned s=0; s<65536; ++s) {
            unsigned x = s * 0x83DCD12Du;
            int b = (x&255) + ((x>>8)&255) + ((x>>16)&255) + (x>>24);
            v[s] = float((_Float16)((1024+b)*0.00676727294921875f - 10.3828125f));
        }
        return v;
    }();
    float block[128][128];
    for (int n=0; n<N; n+=128) for (int k=0; k<K; k+=128) {
        for (int j=0; j<128; ++j) for (int i=0; i<128; ++i) {
            auto tile = data.data() + (((k+i)/16)*(N/16)+(n+j)/16)*stride;
            int t = (j&7)*32 + ((i&7)>>1)*8 + ((j>>3)&1)*4 + ((i>>3)&1)*2 + (i&1);
            int p = ((t+1)*bits + 256*bits - 16) % (256*bits);
            uint64_t pair = (uint64_t(tile[p/32])<<32) | tile[(p/32+1)%stride];
            block[j][i] = lut[(pair >> (48-p%32)) & 65535];
        }
        for (int h=1; h<128; h*=2) {
            for (int j=0; j<128; ++j) for (int i=0; i<128; ++i) if (!(i&h)) {
                float a=block[j][i], b=block[j][i+h];
                block[j][i]=a+b; block[j][i+h]=a-b;
            }
            for (int j=0; j<128; ++j) if (!(j&h)) for (int i=0; i<128; ++i) {
                float a=block[j][i], b=block[j+h][i];
                block[j][i]=a+b; block[j+h][i]=a-b;
            }
        }
        for (int j=0; j<128; ++j) for (int i=0; i<128; ++i)
            out[(n+j)*K+k+i] = turbo_bf16(block[j][i] * (1.f/128) *
                                         host_f16_to_f32(su[k+i]) * host_f16_to_f32(sv[n+j]));
    }
    return out;
}

static uint16_t turbo_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits,&value,4);
    return uint16_t((bits + 0x7fff + ((bits>>16)&1)) >> 16);
}
