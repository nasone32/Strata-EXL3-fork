#include "m5_cpu.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
namespace m5cpu {
namespace {

template<int W> struct Windows {
    int prev[32], cur[32], next[32], off[32];
    constexpr Windows() : prev{}, cur{}, next{}, off{} {
        for (int i=0;i<32;++i) {
            cur[i]=i*W/64;
            prev[i]=(cur[i]+W/2-1)%(W/2);
            next[i]=(cur[i]+1)%(W/2);
            off[i]=(i*W/2)%32;
        }
    }
};

using Gemv = void(*)(Matrix, const float*, float*, int);
#define AVX2 __attribute__((target("avx2,fma,f16c")))
#define AVX512 __attribute__((target("avx512f,avx512bw,avx2,fma,f16c")))

template<int W> AVX2 void dot8(Matrix m, const float* x, float* dst, int nt) {
    static constexpr Windows<W> idx;
    for (int j=0;j<16;j+=8) {
        auto sum=_mm256_setzero_ps();
        for (int k=0;k<m.ki;++k) {
            const int* p=(const int*)m.data+(k*m.nj+nt)*(W/2);
            for (int h=0;h<2;++h) {
                int i=j+h*16;
                auto a=_mm256_i32gather_epi32(p,_mm256_loadu_si256((const __m256i*)(idx.prev+i)),4);
                auto b=_mm256_i32gather_epi32(p,_mm256_loadu_si256((const __m256i*)(idx.cur+i)),4);
                auto c=_mm256_i32gather_epi32(p,_mm256_loadu_si256((const __m256i*)(idx.next+i)),4);
                auto s=_mm256_loadu_si256((const __m256i*)(idx.off+i));
                auto r=_mm256_sub_epi32(_mm256_set1_epi32(32),s);
                auto hi=_mm256_or_si256(_mm256_sllv_epi32(a,s),_mm256_srlv_epi32(b,r));
                auto lo=_mm256_or_si256(_mm256_sllv_epi32(b,s),_mm256_srlv_epi32(c,r));
                for (int t=0;t<8;++t) {
                    int e=(t+1)*W/16;
                    auto state=_mm256_or_si256(_mm256_slli_epi32(hi,e),_mm256_srli_epi32(lo,32-e));
                    auto u=_mm256_mullo_epi32(_mm256_and_si256(state,_mm256_set1_epi32(65535)),_mm256_set1_epi32(0xdcd12d));
                    auto bytes=_mm256_madd_epi16(_mm256_maddubs_epi16(u,_mm256_set1_epi8(1)),_mm256_set1_epi16(1));
                    auto q=_mm256_srai_epi32(_mm256_sub_epi32(bytes,_mm256_set1_epi32(509)),2);
                    sum=_mm256_fmadd_ps(_mm256_set1_ps(x[k*16+h*8+t]),_mm256_cvtepi32_ps(q),sum);
                }
            }
        }
        _mm256_storeu_ps(dst+j,sum);
    }
}

template<int W> AVX512 void dot16(Matrix m, const float* x, float* dst, int nt) {
    static constexpr Windows<W> idx;
    auto sum=_mm512_setzero_ps();
    for (int k=0;k<m.ki;++k) {
        const auto* p=m.data+(k*m.nj+nt)*(W/2);
        auto left=_mm512_loadu_si512(p);
        auto right=_mm512_maskz_loadu_epi32((1u<<(W/2-16))-1,p+16);
        for (int i=0;i<32;i+=16) {
            auto a=_mm512_permutex2var_epi32(left,_mm512_loadu_si512(idx.prev+i),right);
            auto b=_mm512_permutex2var_epi32(left,_mm512_loadu_si512(idx.cur+i),right);
            auto c=_mm512_permutex2var_epi32(left,_mm512_loadu_si512(idx.next+i),right);
            auto s=_mm512_loadu_si512(idx.off+i);
            auto r=_mm512_sub_epi32(_mm512_set1_epi32(32),s);
            auto hi=_mm512_or_si512(_mm512_sllv_epi32(a,s),_mm512_srlv_epi32(b,r));
            auto lo=_mm512_or_si512(_mm512_sllv_epi32(b,s),_mm512_srlv_epi32(c,r));
            for (int t=0;t<8;++t) {
                int e=(t+1)*W/16;
                auto state=_mm512_or_si512(_mm512_sllv_epi32(hi,_mm512_set1_epi32(e)),
                                           _mm512_srlv_epi32(lo,_mm512_set1_epi32(32-e)));
                auto u=_mm512_mullo_epi32(_mm512_and_si512(state,_mm512_set1_epi32(65535)),_mm512_set1_epi32(0xdcd12d));
                auto bytes=_mm512_madd_epi16(_mm512_maddubs_epi16(u,_mm512_set1_epi8(1)),_mm512_set1_epi16(1));
                auto q=_mm512_srai_epi32(_mm512_sub_epi32(bytes,_mm512_set1_epi32(509)),2);
                sum=_mm512_fmadd_ps(_mm512_set1_ps(x[k*16+i/2+t]),_mm512_cvtepi32_ps(q),sum);
            }
        }
    }
    _mm512_storeu_ps(dst,sum);
}

float bf(float x) {
    uint32_t u=std::bit_cast<uint32_t>(x);
    return std::bit_cast<float>((u+0x7fff+((u>>16)&1))&0xffff0000u);
}
void rotate(float* v) {
    for (int h=1;h<128;h*=2)
        for (int j=0;j<128;j+=2*h)
            for (int i=j;i<j+h;++i) {
                float a=v[i], b=v[i+h];
                v[i]=a+b; v[i+h]=a-b;
            }
    for (int i=0;i<128;++i) v[i]*=0.08838834764831845f;
}
AVX2 void input(float* dst, const float* x, const uint16_t* scale, int n) {
    for (int i=0;i<n;++i) dst[i]=x[i]*_cvtsh_ss(scale[i]);
    for (int i=0;i<n;i+=128) rotate(dst+i);
}
AVX2 void output(float* v, const uint16_t* scale, float clamp) {
    for (int i=0;i<128;++i) v[i]*=4.0f*887/131072;
    rotate(v);
    for (int i=0;i<128;++i) {
        float x=bf(v[i]*_cvtsh_ss(scale[i]));
        if (clamp>0) {
            float r=x>0 ? clamp*std::tanh(x/clamp) : 0;
            x=bf(r*r);
        }
        v[i]=x;
    }
}

struct Scratch { Job job; alignas(64) float x[768], mid[4096]; };
class Workers final : public Pool {
    std::vector<Scratch> work;
    std::vector<std::thread> threads;
    std::mutex lock;
    std::condition_variable ready, done;
    std::atomic<int> cursor{0};
    int count=0, phase=0, pending=0;
    bool stop=false;
    const bool wide;
    void run() {
        std::unique_lock guard(lock);
        int seen=0;
        for (;;) {
            ready.wait(guard,[&]{return stop || (phase && phase!=seen);});
            if (stop) return;
            seen=phase;
            bool up=phase==1;
            int blocks=up ? 32 : 48;
            guard.unlock();
            for (;;) {
                int task=cursor++;
                if (task>=count*blocks) break;
                auto& w=work[task/blocks];
                auto& j=w.job;
                int b=task%blocks;
                Matrix m=up ? j.up : j.down;
                Gemv dot=m.words==48 ? (wide?dot16<48>:dot8<48>) : (wide?dot16<56>:dot8<56>);
                if (up) {
                    float* v=w.mid+128*b;
                    for (int t=0;t<8;++t) dot(m,w.x,v+t*16,b*8+t);
                    output(v,m.sv+128*b,j.clamp);
                    input(v,v,j.down.su+128*b,128);
                } else dot(m,w.mid,j.output+16*b,b);
            }
            guard.lock();
            if (--pending==0) {
                if (up) {
                    cursor=0; pending=threads.size(); phase=2; ready.notify_all();
                } else {
                    phase=0; done.notify_one();
                }
            }
        }
    }
    void shutdown() {
        { std::lock_guard guard(lock); stop=true; }
        ready.notify_all();
        for (auto& t:threads) t.join();
    }
public:
    Workers(int n,int cap,bool use512):work(cap),wide(use512) {
        try { while (n--) threads.emplace_back([this]{run();}); }
        catch (...) { shutdown(); throw; }
    }
    ~Workers() override { shutdown(); }
    const char* isa() const override { return wide?"AVX-512BW":"AVX2"; }
    void start(const Job* jobs,int n) override {
        for (int i=0;i<n;++i) {
            work[i].job=jobs[i];
            input(work[i].x,jobs[i].input,jobs[i].up.su,768);
        }
        std::lock_guard guard(lock);
        count=n; cursor=0; pending=threads.size(); phase=1; ready.notify_all();
    }
    void wait() override {
        std::unique_lock guard(lock);
        done.wait(guard,[&]{return phase==0;});
        for (int i=0;i<count;++i)
            for (int b=0;b<768;b+=128)
                output(work[i].job.output+b,work[i].job.down.sv+b,0);
    }
};
}
std::unique_ptr<Pool> create(int n,int cap) {
    if (n<1 || cap<1) return {};
    const char* env=std::getenv("STRATA_EXL3_CPU_MAX_ISA");
    std::string limit=env ? env : "";
    for (char& c:limit) c=(char)std::tolower((unsigned char)c);
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c") || limit=="scalar") return {};
    return std::make_unique<Workers>(n,cap,__builtin_cpu_supports("avx512bw") &&
                                    limit!="avx2");
}
}
#else
std::unique_ptr<m5cpu::Pool> m5cpu::create(int,int) { return {}; }
#endif
