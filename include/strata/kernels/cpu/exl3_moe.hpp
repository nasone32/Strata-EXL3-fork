#pragma once

#include <cstdint>
#include <memory>

namespace strata::kernels::cpu {

enum class Exl3CpuTrellisLayout {
    Native = 0,
    Band8 = 1,
    Avx2Swz2 = 2,
};

struct Exl3CpuMatrix {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int k = 0;
    int n = 0;
    int bits = 0;
    int hb = 0;
    Exl3CpuTrellisLayout layout = Exl3CpuTrellisLayout::Native;
};

class Exl3CpuMoe {
public:
    static bool supported();

    static bool band8_supported();

    static bool avx2_swz2_supported();

    Exl3CpuMoe();
    ~Exl3CpuMoe();
    Exl3CpuMoe(const Exl3CpuMoe&) = delete;
    Exl3CpuMoe& operator=(const Exl3CpuMoe&) = delete;

    void add_layer(int layer, const Exl3CpuMatrix* gates, const Exl3CpuMatrix* ups,
                   const Exl3CpuMatrix* downs, int num_experts);

    bool ready() const;

    void set_threads(int threads);

    void set_activation_limit(int layer, float limit);

    void set_cache_budget(size_t bytes);

    void run_rows(int layer, const float* x, int64_t x_stride, const int* ids, const int* t,
                  const int* r, int count, float* out, int64_t out_stride);

    void run_rows_bg(int layer, const float* x, int64_t x_stride, const int* ids, const int* t,
                     const int* r, int count, float* out, int64_t out_stride);
    void run_rows_join();

    struct Stats {
        int64_t calls = 0;
        int64_t rows = 0;
        int64_t repack_fills = 0;
        int64_t repack_evictions = 0;
        int64_t native_reads = 0;
        double ms = 0.0;
        double prepare_ms = 0.0;
        double join_ms = 0.0;
        double trellis_gb = 0.0;
        int threads = 0;
        int isa = 0;
        int bg_workers = 0;
        int64_t cache_bytes = 0;
    };
    Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
