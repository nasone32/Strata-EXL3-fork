#include "strata/kernels/cpu/exl3_moe.hpp"
#include "kernels/cpu/exl3_moe_fixture.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

using strata::kernels::cpu::Exl3CpuMatrix;
using strata::kernels::cpu::Exl3CpuMoe;
using strata::kernels::cpu::Exl3CpuTrellisLayout;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

uint16_t f32_to_f16_bits(float v)
{
    uint32_t x;
    std::memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00u);
    if (((x >> 23) & 0xff) == 0) return (uint16_t)sign;
    if (exp >= 0x1f) return (uint16_t)(sign | 0x7c00u);
    if (exp <= 0) return (uint16_t)sign;
    man >>= 13;
    uint16_t h = (uint16_t)(sign | ((uint32_t)exp << 10) | man);
    const uint32_t dropped = x & 0x1fffu;
    if (dropped > 0x1000u || (dropped == 0x1000u && (h & 1))) ++h;
    return h;
}

float f16_bits_to_f32(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0)
    {
        if (man == 0) bits = sign;
        else
        {
            uint32_t e = 0, m = man;
            while ((m & 0x400u) == 0) { m <<= 1; ++e; }
            bits = sign | ((127 - 15 - e + 1) << 23) | ((m & 0x3ffu) << 13);
        }
    }
    else if (exp == 0x1fu)
        bits = sign | 0x7f800000u | (man << 13);
    else
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

constexpr int H = 2560, FF = 640, EXPERTS = 96;
constexpr int BITS = 4, HB = 0;

size_t plane_words(int k, int n) { return (size_t)(k / 16) * (n / 16) * (16 * BITS + 8 * HB); }

struct Corpus
{
    std::vector<std::vector<uint16_t>> t[3];
    std::vector<std::vector<uint16_t>> suh[3], svh[3];
    double pack_ms = 0.0;
    double bytes_per_expert = 0.0;
};

void materialize(Corpus& c, bool packed)
{
    const int dk[3] = { H, H, FF }, dn[3] = { FF, FF, H };
    std::mt19937 rng(20261108);
    c.pack_ms = 0.0;
    c.bytes_per_expert = 0.0;
    for (int p = 0; p < 3; ++p)
        c.bytes_per_expert += plane_words(dk[p], dn[p]) * 2.0 + (double)(dk[p] + dn[p]) * 2.0;
    for (int p = 0; p < 3; ++p)
    {
        c.t[p].assign(EXPERTS, {});
        c.suh[p].assign(EXPERTS, {});
        c.svh[p].assign(EXPERTS, {});
        for (int e = 0; e < EXPERTS; ++e)
        {
            const size_t words = plane_words(dk[p], dn[p]);
            c.t[p][(size_t)e].resize(words);
            for (auto& v : c.t[p][(size_t)e]) v = (uint16_t)rng();
            if (packed)
            {
                std::vector<uint16_t> staged = std::move(c.t[p][(size_t)e]);
                c.t[p][(size_t)e].resize(words);
                const auto tp = Clock::now();
                strata::kernels::cpu::exl3cpu_fixture_pack_band8(c.t[p][(size_t)e].data(),
                                                                 staged.data(), dk[p], dn[p], BITS, HB);
                c.pack_ms += ms_since(tp);
            }
            c.suh[p][(size_t)e].resize((size_t)dk[p]);
            c.svh[p][(size_t)e].resize((size_t)dn[p]);
            for (auto& v : c.suh[p][(size_t)e]) v = f32_to_f16_bits((0.10f + (rng() % 32) * 0.001f) * (rng() % 2 ? 1 : -1));
            for (auto& v : c.svh[p][(size_t)e]) v = f32_to_f16_bits((0.10f + (rng() % 32) * 0.001f) * (rng() % 2 ? 1 : -1));
        }
    }
}

template <int G>
void build_t1(int i, int round, std::vector<int>& ids, std::vector<int>& t, std::vector<int>& r)
{
    const int base = (i * G + round * 3) % EXPERTS;
    ids.resize(G); t.resize(G); r.resize(G);
    for (int g = 0; g < G; ++g) { ids[(size_t)g] = (base + g) % EXPERTS; t[(size_t)g] = 0; r[(size_t)g] = g; }
}
void build_t4g1(int i, int round, std::vector<int>& ids, std::vector<int>& t, std::vector<int>& r)
{
    const int base = (i * 7 + round * 3) % EXPERTS;
    ids = { base }; t = { 0, 1 }; r = { 0, 1 };
}
void build_t4g2(int i, int round, std::vector<int>& ids, std::vector<int>& t, std::vector<int>& r)
{
    const int base = (i * 7 + round * 3) % EXPERTS;
    ids = { base, (base + 1) % EXPERTS }; t = { 0, 1, 2, 3 }; r = { 0, 1, 2, 3 };
}
void build_t4g4(int i, int round, std::vector<int>& ids, std::vector<int>& t, std::vector<int>& r)
{
    const int base = (i * 7 + round * 3) % EXPERTS;
    ids = { base, (base + 1) % EXPERTS, (base + 2) % EXPERTS, (base + 3) % EXPERTS, base };
    t = { 0, 1, 1, 2, 3 }; r = { 0, 1, 2, 3, 4 };
}
void build_t4worst(int i, int round, std::vector<int>& ids, std::vector<int>& t, std::vector<int>& r)
{
    const int base = (i * 7 + round * 3) % EXPERTS;
    ids.assign(4, base); t = { 0, 1, 2, 3 }; r = { 0, 1, 2, 3 };
}

struct Pattern
{
    const char* name;
    void (*build)(int, int, std::vector<int>&, std::vector<int>&, std::vector<int>&);
    int experts_per_job;
    int rows_per_job;
};
const Pattern PATTERNS[] = {
    { "t1g1",    build_t1<1>,  1, 1 },
    { "t1g2",    build_t1<2>,  2, 2 },
    { "t1g4",    build_t1<4>,  4, 4 },
    { "t1g8",    build_t1<8>,  8, 8 },
    { "t4g1",    build_t4g1,   1, 2 },
    { "t4g2",    build_t4g2,   2, 4 },
    { "t4g4",    build_t4g4,   4, 5 },
    { "t4worst", build_t4worst, 1, 4 },
};

double pct(std::vector<double> v, double p)
{
    std::sort(v.begin(), v.end());
    const size_t idx = (size_t)std::min<double>((double)(v.size() - 1), std::ceil(p * (v.size() - 1)));
    return v[(size_t)idx];
}

long peak_rss_kib()
{
    std::ifstream f("/proc/self/status");
    std::string key; long val = 0; std::string unit;
    while (f >> key) if (key == "VmHWM:") { f >> val >> unit; return val; }
    return 0;
}

long mem_available_kib()
{
    std::ifstream f("/proc/meminfo");
    std::string key; long val = 0;
    while (f >> key) if (key == "MemAvailable:") { f >> val; return val; }
    return 0;
}

}

int main(int argc, char** argv)
{
    const bool smoke = argc > 1 && std::strcmp(argv[1], "--smoke") == 0;
    const int worker_cfgs[] = { 8, 16 };
    const int jobs_per_round = smoke ? 8 : 48;
    const int rounds = smoke ? 1 : 3;

    setenv("STRATA_EXL3_CPU_SWIZZLE", "0", 1);
    setenv("STRATA_EXL3_CPU_CACHE_MIB", "0", 1);

    const long avail = mem_available_kib();
    std::printf("QWEN-BAND8-CPU-BENCH env=(CACHE_MIB=0,SWIZZLE=0) geometry=Qwen3.8-NEXT-exl3-4bpw "
                "H=%d FF=%d K%d.%s experts=%d(corpus %0.1f MiB, model has 48x512+MTP) "
                "isa_note=band-8 needs AVX-512BW MemAvailable_GiB=%.1f\n",
                H, FF, BITS, HB ? "5" : "0", EXPERTS,
                EXPERTS * (3.0 * (plane_words(H, FF) * 2.0 + (H + FF) * 2.0)) / 1048576.0,
                avail / 1048576.0);
    if (avail < 4LL << 20)
    {
        std::printf("REFUSED: less than 4 GiB MemAvailable\n");
        return 1;
    }

    std::vector<float> x((size_t)4 * H);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = f16_bits_to_f32(f32_to_f16_bits(((int)(i % 97) - 48) * 0.001f));

    std::unique_ptr<Exl3CpuMoe> svc;
    Corpus corpus;
    std::vector<Exl3CpuMatrix> gmat((size_t)EXPERTS), umat((size_t)EXPERTS), dmat((size_t)EXPERTS);
    std::vector<float> out((size_t)8 * H, 0.0f);
    std::vector<int> ids, tk, rr;

    struct Cell { double submit, total, join, p25, p75; long long native_reads; };
    std::map<std::string, std::map<std::string, Cell>> cells;
    int parity_failures = 0;

    for (int W : worker_cfgs)
    {
        if (smoke && W != 8) continue;
        for (int order = 0; order < 2; ++order)
        {
            for (int arm_pass = 0; arm_pass < 2; ++arm_pass)
            {
                const bool native_arm = order == 0 ? arm_pass == 0 : arm_pass == 1;
                corpus = Corpus{};
                materialize(corpus, !native_arm);
                if (!native_arm)
                    std::printf("PACK corpus_MiB=%.1f pack_only_ms=%.1f (untimed, once per sweep)\n",
                                EXPERTS * corpus.bytes_per_expert / 1048576.0, corpus.pack_ms);
                const Exl3CpuTrellisLayout layout = native_arm ? Exl3CpuTrellisLayout::Native
                                                                : Exl3CpuTrellisLayout::Band8;
                const int dk[3] = { H, H, FF }, dn[3] = { FF, FF, H };
                for (int e = 0; e < EXPERTS; ++e)
                    for (int p = 0; p < 3; ++p)
                    {
                        Exl3CpuMatrix m{ corpus.t[p][(size_t)e].data(), corpus.suh[p][(size_t)e].data(),
                                         corpus.svh[p][(size_t)e].data(), dk[p], dn[p], BITS, HB, layout };
                        (p == 0 ? gmat : p == 1 ? umat : dmat)[(size_t)e] = m;
                    }
                svc = std::make_unique<Exl3CpuMoe>();
                svc->add_layer(0, gmat.data(), umat.data(), dmat.data(), EXPERTS);
                svc->set_threads(W);

                for (const Pattern& pat : PATTERNS)
                {
                    if (smoke && std::strcmp(pat.name, "t1g2") != 0 && std::strcmp(pat.name, "t4worst") != 0)
                        continue;
                    for (int w = 0; w < 2; ++w)
                    {
                        pat.build(w, 0, ids, tk, rr);
                        svc->run_rows_bg(0, x.data(), H, ids.data(), tk.data(), rr.data(),
                                        (int)ids.size(), out.data(), H);
                        svc->run_rows_join();
                    }
                    std::vector<double> submit_ms, total_ms, join_ms;
                    submit_ms.reserve((size_t)jobs_per_round * rounds);
                    bool finite = true;
                    for (int round = 0; round < rounds; ++round)
                        for (int i = 0; i < jobs_per_round; ++i)
                        {
                            pat.build(i, round, ids, tk, rr);
                            const auto t0 = Clock::now();
                            svc->run_rows_bg(0, x.data(), H, ids.data(), tk.data(), rr.data(),
                                            (int)ids.size(), out.data(), H);
                            const auto t1 = Clock::now();
                            svc->run_rows_join();
                            const auto t2 = Clock::now();
                            submit_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                            join_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
                            total_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t0).count());
                            if ((round * jobs_per_round + i) % 8 == 0)
                                for (int rw = 0; rw < pat.rows_per_job; ++rw)
                                    for (int cxi = 0; cxi < H; cxi += 16)
                                        finite = finite && std::isfinite(out[(size_t)rw * H + cxi]);
                        }
                    if (!finite) { std::printf("FAIL non-finite output (%s)\n", pat.name); return 1; }
                    const auto st = svc->stats();
                    if (native_arm && st.repack_fills != 0)
                    { std::printf("FAIL native arm repacked (%lld fills)\n", (long long)st.repack_fills); return 1; }
                    if (!native_arm && (st.repack_fills != 0 || st.cache_bytes != 0))
                    { std::printf("FAIL band8 arm converted bytes (fills=%lld cache=%lld)\n",
                                  (long long)st.repack_fills, (long long)st.cache_bytes); return 1; }
                    Cell c{ pct(submit_ms, .5), pct(total_ms, .5), pct(join_ms, .5),
                            pct(total_ms, .25), pct(total_ms, .75), st.native_reads };
                    const std::string arm = native_arm ? "native" : "band8";
                    std::printf("W=%2d order=%d %-7s %-7s submit=%7.3f join=%7.3f total_med=%7.3f ms "
                                "[p25 %7.3f p75 %7.3f] isa=%d bg=%2d native_reads=%lld\n",
                                W, order, arm.c_str(), pat.name, c.submit, c.join, c.total,
                                c.p25, c.p75, st.isa, st.bg_workers, c.native_reads);
                    auto& bucket = cells[pat.name][arm];
                    if (bucket.total == 0.0) bucket = c;
                    else { bucket.total = (bucket.total + c.total) / 2; bucket.submit = (bucket.submit + c.submit) / 2;
                           bucket.join = (bucket.join + c.join) / 2; }
                }

                static std::vector<float> prev_t1g2, prev_t4worst;
                if (arm_pass == 0)
                {
                    build_t1<2>(3, 1, ids, tk, rr);
                    prev_t1g2.assign((size_t)2 * H, -1e30f);
                    svc->run_rows(0, x.data(), H, ids.data(), tk.data(), rr.data(), (int)ids.size(),
                                 prev_t1g2.data(), H);
                    build_t4worst(3, 1, ids, tk, rr);
                    prev_t4worst.assign((size_t)4 * H, -1e30f);
                    svc->run_rows(0, x.data(), H, ids.data(), tk.data(), rr.data(), (int)ids.size(),
                                 prev_t4worst.data(), H);
                }
                else
                {
                    std::vector<float> now;
                    build_t1<2>(3, 1, ids, tk, rr);
                    now.assign((size_t)2 * H, -1e30f);
                    svc->run_rows(0, x.data(), H, ids.data(), tk.data(), rr.data(), (int)ids.size(), now.data(), H);
                    if (std::memcmp(now.data(), prev_t1g2.data(), now.size() * sizeof(float)) != 0) ++parity_failures;
                    build_t4worst(3, 1, ids, tk, rr);
                    now.assign((size_t)4 * H, -1e30f);
                    svc->run_rows(0, x.data(), H, ids.data(), tk.data(), rr.data(), (int)ids.size(), now.data(), H);
                    if (std::memcmp(now.data(), prev_t4worst.data(), now.size() * sizeof(float)) != 0) ++parity_failures;
                    std::printf("W=%2d parity tripwire (t1g2, t4worst): %s\n", W,
                                parity_failures == 0 ? "bitwise equal across arms" : "MISMATCH");
                }
            }
        }
    }

    std::printf("\nPOOLED MEDIANS (mean of the two orders), band8/native ratio of total medians:\n");
    for (const auto& [name, arms] : cells)
    {
        const auto n = arms.find("native"), b = arms.find("band8");
        if (n == arms.end() || b == arms.end()) continue;
        const double logical_mib = 3.0 * (plane_words(H, FF) * 2.0 + (H + FF) * 2.0) / 1048576.0;
        std::printf("  %-7s native=%7.3f ms band8=%7.3f ms ratio=%5.3fx  (one expert streams "
                    "%.2f MiB; <1.0 = band-8 faster)\n",
                    name.c_str(), n->second.total, b->second.total,
                    n->second.total > 0 ? b->second.total / n->second.total : 0.0, logical_mib);
    }
    std::printf("VmHWM_KiB=%ld parity_failures=%d\n", peak_rss_kib(), parity_failures);
    return parity_failures == 0 ? 0 : 1;
}
