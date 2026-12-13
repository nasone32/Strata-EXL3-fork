#pragma once

// Windows HIP hands hardware queues to the first few streams created and shares the
// rest among later ones (rocclr palvirtual; issue #12).  A stream that shares the
// verify window's queue cannot run while the window graph spins on a host flag, so
// the main session stream (whose token graph spins the same way in generate), the
// window stream and the EXL3 expert compute/staging streams - which must make
// progress beside that spin - come from one pool created in a single burst:
// consecutive creations land on consecutive queues, so distinct pool slots never
// share a queue.  Each slot is handed out once; a later caller for the same role
// (or STRATA_STREAM_POOL=0, or a non-Windows build) gets a plain stream.
// WHICH SLOT GETS WHICH ROLE MATTERS TOO: queue k runs on compute engine k % 2, and a
// completion on one queue is heard late while another queue of the same engine is busy.
// The window graph spins for the whole window, so the stream whose completions the
// window waits for every layer - the expert staging copies - must not sit on the window's
// engine.  The two expert streams share engine 0; the window shares engine 1 only with
// the main stream, which is idle while a window runs.  Measured with misses (Qwen4
// EXL3 4.5 bpw, about half the experts in VRAM, RX 7900 XT): main, window, compute,
// staging decoded at 5-8 tok/s; this order at 42-53 tok/s.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::platform {

enum StreamRole : int {
    kExpertComputeStream = 0, // EXL3 expert FFN execution             (queue 0, engine 0)
    kWindowStream = 1,        // the verifier's window (graph) stream   (queue 1, engine 1)
    kExpertWorkStream = 2,    // EXL3 expert staging DMA                (queue 2, engine 0)
    kMainStream = 3,          // the session/token-graph stream         (queue 3, engine 1)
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
            int device = -1;   // the pool's streams live on the device current at creation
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

}  // namespace strata::platform
