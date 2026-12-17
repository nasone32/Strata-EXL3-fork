#include "strata/core/pinned.hpp"
#include "strata/kernels/s_gemv.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

std::atomic<uint64_t> g_sink{0};

struct Run {
    double seconds = 0;
    double cpu_gb = 0;
    double gpu_experts = 0;
};

}

int main(int argc, char** argv) {
    std::string path;
    int experts = 4096;
    int cpu_threads = 6;
    int gpu_roles = 256;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--file") path = val();
        else if (a == "--experts") experts = std::atoi(val());
        else if (a == "--cpu-threads") cpu_threads = std::atoi(val());
        else if (a == "--gpu-roles") gpu_roles = std::atoi(val());
        else {
            std::fprintf(stderr, "usage: strata-concurrent --file experts.bin [--experts N] "
                                 "[--cpu-threads N] [--gpu-roles N]\n");
            return 2;
        }
    }
    if (path.empty()) { std::fprintf(stderr, "--file is required\n"); return 2; }

    const long long n_in = 2560, n_out = 640;
    const uint64_t role_codes = (uint64_t) n_out * n_in / 4;
    const uint64_t plane_bytes = role_codes;

    strata::core::PinnedArena arena((uint64_t) experts * role_codes);
    if (!arena.valid()) { std::fprintf(stderr, "arena allocation failed\n"); return 1; }
    {
        std::ifstream f(path, std::ios::binary);
        if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return 1; }
        for (int i = 0; i < experts; ++i) {
            f.seekg((std::streamoff) i * 1382400);
            f.read((char*) arena.data() + (uint64_t) i * role_codes, (std::streamsize) role_codes);
            if ((uint64_t) f.gcount() != role_codes) { std::fprintf(stderr, "short read\n"); return 1; }
        }
    }
    std::printf("arena %.2f GiB pinned; %d CPU threads; %d GPU roles\n",
                (double) arena.capacity / (1024.0 * 1024 * 1024), cpu_threads, gpu_roles);

    uint8_t* d_codes = nullptr;
    check(cudaMalloc(&d_codes, role_codes), "cudaMalloc codes");
    uint16_t* d_x = nullptr;
    float *d_scales = nullptr, *d_y = nullptr;
    check(cudaMalloc(&d_x, n_in * sizeof(uint16_t)), "cudaMalloc x");
    check(cudaMalloc(&d_scales, (size_t) n_out * (n_in / 64) * sizeof(float)), "cudaMalloc scales");
    check(cudaMalloc(&d_y, n_out * sizeof(float)), "cudaMalloc y");
    std::vector<uint16_t> hx((size_t) n_in, 0x3C00);
    std::vector<float> hs((size_t) n_out * (size_t) (n_in / 64), 0.001f);
    check(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy x");
    check(cudaMemcpy(d_scales, hs.data(), hs.size() * sizeof(float), cudaMemcpyHostToDevice), "copy scales");
    cudaStream_t s_copy{}, s_comp{};
    check(cudaStreamCreate(&s_copy), "stream copy");
    check(cudaStreamCreate(&s_comp), "stream compute");
    const strata::kernels::SForm form{2, -1, 64, strata::kernels::Codebook::Affine, false};

    auto cpu_work = [&](std::atomic<bool>& stop, std::atomic<uint64_t>& bytes) {
        uint64_t acc = 0, n = 0;
        const uint8_t* p = arena.data();
        while (!stop.load(std::memory_order_relaxed)) {
            for (uint64_t i = 0; i < plane_bytes * (uint64_t) experts; i += 64) acc += p[i];
            n += plane_bytes * (uint64_t) experts;
        }
        bytes.fetch_add(n);
        g_sink.fetch_add(acc);
    };

    auto gpu_work = [&](int roles) {
        cudaEvent_t ev[2];
        for (int b = 0; b < 2; ++b) check(cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming), "event");
        uint8_t* buf[2] = {d_codes, d_codes};
        check(cudaMemcpyAsync(buf[0], arena.data(), role_codes, cudaMemcpyHostToDevice, s_copy), "prologue");
        check(cudaEventRecord(ev[0], s_copy), "prologue event");
        for (int i = 0; i < roles; ++i) {
            const int cur = i & 1, nxt = (i + 1) & 1;
            if (i + 1 < roles) {
                check(cudaMemcpyAsync(buf[nxt], arena.data() + (uint64_t) ((i + 1) % experts) * role_codes,
                                      role_codes, cudaMemcpyHostToDevice, s_copy),
                      "copy");
                check(cudaEventRecord(ev[nxt], s_copy), "event");
            }
            check(cudaStreamWaitEvent(s_comp, ev[cur], 0), "wait");
            strata::kernels::s_gemv_split_async(d_x, buf[cur], d_scales, nullptr, d_y, n_in, n_out, form, 32,
                                                (void*) s_comp);
        }
        check(cudaStreamSynchronize(s_comp), "sync comp");
        check(cudaStreamSynchronize(s_copy), "sync copy");
        for (int b = 0; b < 2; ++b) cudaEventDestroy(ev[b]);
    };

    auto run = [&](bool do_cpu, bool do_gpu, const char* name) {
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> bytes{0};
        std::vector<std::thread> cpu;
        check(cudaStreamSynchronize(0), "pre");
        const auto t0 = std::chrono::steady_clock::now();
        if (do_cpu) for (int t = 0; t < cpu_threads; ++t) cpu.emplace_back(cpu_work, std::ref(stop), std::ref(bytes));
        if (do_gpu) {
            gpu_work(gpu_roles);
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(3000));
        }
        const auto t1 = std::chrono::steady_clock::now();
        stop = true;
        for (auto& t : cpu) t.join();
        Run r;
        r.seconds = std::chrono::duration<double>(t1 - t0).count();
        r.cpu_gb = (double) bytes.load() / 1e9 / r.seconds;
        r.gpu_experts = do_gpu ? (double) gpu_roles / r.seconds : 0.0;
        std::printf("  %-18s %7.3f s   CPU read %6.2f GB/s   GPU %7.1f roles/s\n", name, r.seconds, r.cpu_gb,
                    r.gpu_experts);
        return r;
    };

    std::printf("\n  mode                     wall   CPU read          GPU\n");
    const Run cpu_only = run(true, false, "CPU only");
    const Run gpu_only = run(false, true, "GPU only");
    const Run both = run(true, true, "BOTH");

    std::printf("\n  independence check (1.00 = perfectly shared, 0.00 = fully independent):\n");
    const double cpu_interference = cpu_only.cpu_gb > 0 ? 1.0 - both.cpu_gb / cpu_only.cpu_gb : 0.0;
    const double gpu_interference = gpu_only.gpu_experts > 0 ? 1.0 - both.gpu_experts / gpu_only.gpu_experts : 0.0;
    std::printf("    CPU throughput lost when the GPU also runs : %5.1f%%\n", cpu_interference * 100);
    std::printf("    GPU throughput lost when the CPU also runs : %5.1f%%\n", gpu_interference * 100);
    std::printf("    combined vs the sum of the parts           : CPU %6.2f + GPU-equivalent vs %6.2f measured\n",
                cpu_only.cpu_gb, both.cpu_gb);
    std::printf("\n  NOTE: the CPU side is a READ LOOP, not the VNNI kernel - it measures DRAM DEMAND, which is the\n"
                "        resource the question is about.  L9's 129 tok/s assumes these two do not contend.\n");

    cudaFree(d_codes);
    cudaFree(d_x);
    cudaFree(d_scales);
    cudaFree(d_y);
    cudaStreamDestroy(s_copy);
    cudaStreamDestroy(s_comp);
    return 0;
}
