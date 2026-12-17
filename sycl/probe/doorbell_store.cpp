#include <sycl/sycl.hpp>
#include <cstdio>
#include <chrono>
#include "strata/sycl_doorbell.hpp"

int main() {
    sycl::queue q{sycl::gpu_selector_v};
    uint32_t* flag = (uint32_t*) sycl::malloc_host(sizeof(uint32_t), q);
    *flag = 0;
    const auto t0 = std::chrono::steady_clock::now();
    q.submit([&](sycl::handler& h) {
        h.single_task([=]() {
            for (volatile long i = 0; i < 1000000; i++) {}
            strata::sys_store(flag, 12345u);
            for (volatile long i = 0; i < 10000000; i++) {}
        });
    });
    uint32_t v = 0;
    double seen_ms = -1.0;
    while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(6)) {
        v = *flag;
        if (v == 12345u) { seen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); break; }
    }
    q.wait();
    const double end_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
#ifdef STRATA_DOORBELL_ATOMIC_STORE
    const char* label = "ATOMIC_STORE ";
#else
    const char* label = "UNCACHED_WRITE";
#endif
    std::printf("%s: host %s flag=%u at %.1f ms; kernel ended at %.1f ms\n", label,
                seen_ms >= 0 ? "SAW" : "NEVER SAW", v, seen_ms, end_ms);
    return (seen_ms >= 0 && seen_ms < end_ms - 100.0) ? 0 : 3;
}
