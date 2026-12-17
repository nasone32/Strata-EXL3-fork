#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/core/pinned.hpp"
#include "strata/kernels/s_gemv.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

void check(dpct::err0 e, const char *what) {
}

struct Timing {
    double seconds = 0;
    const char* name = "";
};

}

int main(int argc, char** argv) {
    std::string path;
    int experts = 64;
    int threads_per_row = 32;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--file") path = val();
        else if (a == "--experts") experts = std::atoi(val());
        else if (a == "--tpr") threads_per_row = std::atoi(val());
        else {
            std::fprintf(stderr, "usage: strata-overlap --file experts.bin [--experts N] [--tpr N]\n");
            return 2;
        }
    }
    if (path.empty()) { std::fprintf(stderr, "--file is required\n"); return 2; }

    const long long n_in = 2560, n_out = 640;
    const uint64_t role_codes = (uint64_t) n_out * n_in / 4;
    const uint64_t role_bytes = role_codes + (uint64_t) n_out * (n_in / 64) * 4;
    std::printf("per role: %lld x %lld S2 weights, %.1f KB of planes\n", n_in, n_out, role_bytes / 1024.0);

    strata::core::PinnedArena arena((uint64_t) experts * role_codes);
    if (!arena.valid()) { std::fprintf(stderr, "arena allocation failed\n"); return 1; }
    {
        std::ifstream f(path, std::ios::binary);
        if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return 1; }
        for (int i = 0; i < experts; ++i) {
            f.seekg((std::streamoff) i * 1382400);
            f.read((char*) arena.data() + (uint64_t) i * role_codes, (std::streamsize) role_codes);
            if ((uint64_t) f.gcount() != role_codes) {
                std::fprintf(stderr, "short read on expert %d\n", i);
                return 1;
            }
        }
    }
    std::printf("loaded %d role-sized planes into a %s arena\n", experts, arena.note.c_str());

    uint8_t* d_codes[2] = {nullptr, nullptr};
    for (int b = 0; b < 2; ++b)
        check(DPCT_CHECK_ERROR(d_codes[b] = (uint8_t *)sycl::malloc_device(
                                   role_codes, dpct::get_in_order_queue())),
              "cudaMalloc codes");
    uint16_t* d_x = nullptr;
    float *d_scales = nullptr, *d_y = nullptr;
    check(DPCT_CHECK_ERROR(
              d_x = (uint16_t *)sycl::malloc_device(
                  n_in * sizeof(uint16_t), dpct::get_in_order_queue())),
          "cudaMalloc x");
    check(DPCT_CHECK_ERROR(d_scales = (float *)sycl::malloc_device(
                               (size_t)n_out * (n_in / 64) * sizeof(float),
                               dpct::get_in_order_queue())),
          "cudaMalloc scales");
    check(DPCT_CHECK_ERROR(
              d_y = (float *)sycl::malloc_device(n_out * sizeof(float),
                                                 dpct::get_in_order_queue())),
          "cudaMalloc y");
    std::vector<uint16_t> hx((size_t) n_in, 0x3C00);
    std::vector<float> hs((size_t) n_out * (size_t) (n_in / 64), 0.001f);
    check(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
              d_x, hx.data(), hx.size() * sizeof(uint16_t)).wait()),
          "copy x");
    check(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
              d_scales, hs.data(), hs.size() * sizeof(float)).wait()),
          "copy scales");

    dpct::queue_ptr s_copy{}, s_comp{};
    check(DPCT_CHECK_ERROR(s_copy =
                               dpct::get_current_device().create_queue(true)),
          "stream copy");
    check(DPCT_CHECK_ERROR(s_comp =
                               dpct::get_current_device().create_queue(true)),
          "stream compute");
    const strata::kernels::SForm form{2, -1, 64, strata::kernels::Codebook::Affine, false};

    check(DPCT_CHECK_ERROR(dpct::get_in_order_queue().wait()), "pre sync");
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < experts; ++i) {
        check(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                  d_codes[0], arena.data() + (uint64_t)i * role_codes,
                  role_codes).wait()),
              "serial copy");
        strata::kernels::s_gemv_split_async(
            d_x, d_codes[0], d_scales, nullptr, d_y, n_in, n_out, form,
            threads_per_row,
            (void *)(dpct::queue_ptr)&dpct::get_in_order_queue());
    }
    check(DPCT_CHECK_ERROR(dpct::get_in_order_queue().wait()),
          "serial final sync");
    const double serial = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    check(DPCT_CHECK_ERROR(dpct::get_in_order_queue().wait()), "pre sync 2");
    dpct::event_ptr ev[2];
    for (int b = 0; b < 2; ++b)
        check(DPCT_CHECK_ERROR(ev[b] = new sycl::event()), "event");
    t0 = std::chrono::steady_clock::now();
    check(
        DPCT_CHECK_ERROR(s_copy->memcpy(d_codes[0], arena.data(), role_codes)),
        "prologue");
    check(DPCT_CHECK_ERROR(dpct::sync_barrier(ev[0], s_copy)),
          "prologue event");
    for (int i = 0; i < experts; ++i) {
        const int cur = i & 1, nxt = (i + 1) & 1;
        if (i + 1 < experts) {
            check(
                DPCT_CHECK_ERROR(s_copy->memcpy(
                    d_codes[nxt], arena.data() + (uint64_t)(i + 1) * role_codes,
                    role_codes)),
                "overlap copy");
            check(DPCT_CHECK_ERROR(dpct::sync_barrier(ev[nxt], s_copy)),
                  "overlap event");
        }
        check(DPCT_CHECK_ERROR(s_comp->ext_oneapi_submit_barrier({*ev[cur]})),
              "wait");
        strata::kernels::s_gemv_split_async(d_x, d_codes[cur], d_scales, nullptr, d_y, n_in, n_out, form,
                                            threads_per_row, (void*) s_comp);
    }
    check(DPCT_CHECK_ERROR(s_comp->wait()), "final sync");
    check(DPCT_CHECK_ERROR(s_copy->wait()), "final sync 2");
    const double overlap = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::printf("\n  serial     %8.3f ms for %d experts  (%.1f us/expert)\n", serial * 1000, experts,
                serial * 1e6 / experts);
    std::printf("  overlapped %8.3f ms for %d experts  (%.1f us/expert)\n", overlap * 1000, experts,
                overlap * 1e6 / experts);
    std::printf("  ratio      %.3f  (1.00 = no overlap at all, <1.00 = overlap)\n", overlap / serial);
    std::printf("\nNOTE: the OVERLAPPED loop launches on `s_comp` without synchronising, so the copy and the\n"
                "      compute really are concurrent; the serial loop waits after each step.  What this does NOT\n"
                "      model is the CPU expert path, the router, or the fact that a real token has 1440 roles to\n"
                "      stream rather than %d.\n", experts);

    for (int b = 0; b < 2; ++b) {
        sycl::free(d_codes[b], dpct::get_in_order_queue());
        dpct::destroy_event(ev[b]);
    }
    sycl::free(d_x, dpct::get_in_order_queue());
    sycl::free(d_scales, dpct::get_in_order_queue());
    sycl::free(d_y, dpct::get_in_order_queue());
    dpct::get_current_device().destroy_queue(s_copy);
    dpct::get_current_device().destroy_queue(s_comp);
    return 0;
}
