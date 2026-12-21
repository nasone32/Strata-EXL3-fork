#include "../src/mistral5/m5_cpu.cpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <random>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
using namespace m5cpu;

static void check(Matrix m, Gemv fn) {
    std::vector<float> x(m.ki*16);
    for (int i=0;i<(int)x.size();++i) x[i]=(i%13)-6;
    for (int n=0;n<m.nj;++n) {
        float actual[16], expected[16]{};
        fn(m,x.data(),actual,n);
        for (int k=0;k<m.ki;++k) {
            auto p=m.data+(k*m.nj+n)*m.words/2;
            for (int t=0;t<256;++t) {
                uint32_t state=0;
                int end=(t+1)*m.words/16;
                for (int bit=end-16;bit<end;++bit) {
                    int b=(bit+m.words*16)%(m.words*16);
                    state=2*state+((p[b/32]>>(31-b%32))&1);
                }
                uint32_t u=state*0xdcd12du;
                int q=(int(u&255)+int((u>>8)&255)+int((u>>16)&255)+int(u>>24)-509)>>2;
                expected[t/8%16]+=x[k*16+8*(t/128)+t%8]*q;
            }
        }
        if (std::memcmp(expected,actual,sizeof(actual))) std::abort();
    }
}
int main(int argc,char** argv) {
    auto pool=create(argc>1?std::atoi(argv[1]):12,2);
    if (!pool) return 77;
    std::mt19937 rng(123);
    std::vector<uint32_t> data(256*48*28);
    for (auto& u:data) u=rng();
    bool wide=!std::strcmp(pool->isa(),"AVX-512BW");
    check({data.data(),nullptr,nullptr,5,7,48},wide?dot16<48>:dot8<48>);
    check({data.data(),nullptr,nullptr,5,7,56},wide?dot16<56>:dot8<56>);
    std::array<uint16_t,4096> scale;
    scale.fill(0x3000);
    float x[768],y[2][768],ref[768];
    for (auto& v:x) v=float(int(rng()%257)-128)/128;
    Job jobs[2];
    for (int i=0;i<2;++i)
        jobs[i]={{data.data(),scale.data(),scale.data(),48,256,48},
                 {data.data(),scale.data(),scale.data(),256,48,56},x,y[i],16};
    pool->start(jobs,1);
    pool->wait();
    std::memcpy(ref,y[0],sizeof(ref));
    if (!std::isfinite(ref[0]) || !ref[0]) return 1;
    using clock=std::chrono::steady_clock;
    for (int n:{1,2}) {
        std::vector<double> times;
        for (int j=0;j<100;++j) {
            std::memset(y,0,sizeof(y));
            auto start=clock::now();
            pool->start(jobs,n);
            pool->wait();
            times.push_back(std::chrono::duration<double,std::micro>(clock::now()-start).count());
            for (int i=0;i<n;++i) if (std::memcmp(ref,y[i],sizeof(ref))) return 1;
        }
        std::sort(times.begin(),times.end());
        std::printf("%s jobs=%d median=%.1f us first=%g\n",pool->isa(),n,times[50],ref[0]);
    }
}
#else
int main() { return 77; }
#endif
