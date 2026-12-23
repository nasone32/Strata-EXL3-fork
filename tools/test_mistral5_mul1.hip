#define STRATA_M5_TURBO 1
#include "../src/mistral5/m5_mul1.cuh"
#include "../src/mistral5/m5_fast_prefill.cuh"
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

void check(hipError_t err) {
    if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}
template<class T> T* upload(const std::vector<T>& data) {
    T* p;
    check(hipMalloc(&p,data.size()*sizeof(T)));
    check(hipMemcpy(p,data.data(),data.size()*sizeof(T),hipMemcpyHostToDevice));
    return p;
}

template<int Bits,int Parts,bool Expert=false> void test() {
    constexpr int K=128,N=128,rows=K;
    using Mat=strata::m5_pf::M5ExpertMatDev;
    std::mt19937 rng(123+Bits);
    std::vector<uint32_t> tr(K*N*Bits/32);
    for (auto& v:tr) v=rng();
    auto* weights=upload(tr);
    auto* mats=upload(std::vector<Mat>{{weights,nullptr,nullptr,K/16,N/16,Bits*16}});
    auto* ids=upload(std::vector<int>(rows,0));
    std::vector<float> x(rows*K),out(rows*N);
    for(int r=0;r<rows;++r) x[r*K+r]=1;
    auto* input=upload(x);
    auto* half=upload(std::vector<_Float16>(x.begin(),x.end()));
    auto* y=upload(out);
    auto verify=[&](const char* path, float tolerance=0.f) {
        check(hipGetLastError());
        check(hipMemcpy(out.data(),y,out.size()*sizeof(float),hipMemcpyDeviceToHost));
        for(int i=0;i<K;++i) for(int j=0;j<N;++j) {
            const auto* tile=tr.data()+((i/16)*(N/16)+j/16)*8*Bits;
            int t=(j%8)*32+(i%8/2)*8+(j%16/8)*4+(i%16/8)*2+i%2;
            unsigned state=0;
            for(int bit=16;bit>0;--bit) {
                int p=((t+1)*Bits+256*Bits-bit)%(256*Bits);
                state=2*state+((tile[p/32]>>(31-p%32))&1);
            }
            unsigned h=state*0x83DCD12Du;
            int b=(h&255)+((h>>8)&255)+((h>>16)&255)+(h>>24);
            float ref=float((_Float16)((1024+b)*887.0/131072.0-10.3828125));
            if(!(std::abs(out[i*N+j]-ref)<=tolerance)) {
                std::fprintf(stderr,"%s K%d [%d,%d] got %a expected %a\n",path,Bits,i,j,out[i*N+j],ref);
                throw std::runtime_error("projection mismatch");
            }
        }
        check(hipMemset(y,0,out.size()*sizeof(float)));
    };
    if constexpr (Expert)
        strata::m5_mul1::project<Bits,1,Parts,Mat,true><<<dim3(N/16,rows),Parts*32>>>(nullptr,mats,ids,input,y,K/16,N/16);
    else {
        for(int i=0;i<126;i+=3)
            strata::m5_mul1::project<Bits,3,Parts><<<N/16,Parts*32>>>(weights,mats,ids,input+i*K,y+i*N,K/16,N/16);
        strata::m5_mul1::project<Bits,2,Parts><<<N/16,Parts*32>>>(weights,mats,ids,input+126*K,y+126*N,K/16,N/16);
    }
    verify("wave");
    if constexpr (Expert || Bits>=5) {
        strata::m5_pf::k_m5_exl3_wmma_direct<Bits*16,64><<<dim3(N/64,rows/64),128>>>(
            weights,(uint16_t*)half,y,rows,K,N,N/16);
        verify("wmma",1e-6f);
    }
    if constexpr (Expert) {
        auto* plan=upload(std::vector<int>{0,0,0,13,13,115,2});
        strata::m5_pf::k_m5_exl3_grouped_wmma_direct<Bits*16,32><<<dim3(N/64,2),128>>>(
            mats,plan,plan+2,plan+4,plan+6,(uint16_t*)half,y,K,N,N/16);
        verify("grouped",1e-6f);
        check(hipFree(plan));
    }
    check(hipFree(weights)); check(hipFree(mats)); check(hipFree(ids));
    check(hipFree(input)); check(hipFree(half)); check(hipFree(y));
    std::printf("K%d parts=%d passed\n",Bits,Parts);
}
int main() {
    test<3,1,true>(); test<3,8,true>(); test<4,1>(); test<5,4>(); test<7,4>(); test<7,8>();
    test<4,1,true>(); test<4,8,true>(); test<5,1>(); test<6,4>(); test<8,4>(); test<8,8>();
}
