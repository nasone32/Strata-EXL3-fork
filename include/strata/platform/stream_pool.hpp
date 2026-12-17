#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::platform {

enum StreamRole : int {
    kExpertComputeStream = 0,
    kWindowStream = 1,
    kExpertWorkStream = 2,
    kMainStream = 3,
};

inline bool create_pooled_stream(int role, cudaStream_t* out) {
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_STREAM_POOL");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    if (enabled && role >= 0 && role < 4) {
        struct Pool {
            cudaStream_t s[4] = {};
            bool taken[4] = {};
            int device = -1;
            Pool() {
                (void) cudaGetDevice(&device);
                for (auto& st : s)
                    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) st = nullptr;
                std::fprintf(stderr, "strata: window/expert streams placed on separate HIP hardware queues (stream pool)\n");
            }
        };
        static Pool pool;
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess || dev != pool.device) {
            (void) cudaGetLastError();
            return cudaStreamCreateWithFlags(out, cudaStreamNonBlocking) == cudaSuccess;
        }
        if (!pool.taken[role] && pool.s[role] != nullptr) {
            pool.taken[role] = true;
            *out = pool.s[role];
            return true;
        }
        (void) cudaGetLastError();
    }
#else
    (void) role;
#endif
    return cudaStreamCreateWithFlags(out, cudaStreamNonBlocking) == cudaSuccess;
}

}
