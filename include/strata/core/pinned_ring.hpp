#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

class PinnedRing {
public:
    static constexpr int kSlots = 4;

    PinnedRing() = default;
    PinnedRing(const PinnedRing&) = delete;
    PinnedRing& operator=(const PinnedRing&) = delete;
    ~PinnedRing() { release(); }

    cudaError_t h2d(void* dst, const void* src, size_t bytes, cudaStream_t s) {
        if (bytes == 0) return cudaSuccess;
        void* stage = acquire(bytes);
        if (stage == nullptr) return direct(dst, src, bytes, s);
        std::memcpy(stage, src, bytes);
        return submit(dst, stage, bytes, s);
    }

    void* acquire(size_t bytes) {
        if (bytes == 0 || pageable_forced()) return nullptr;
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        if (dev_ < 0) dev_ = cur;
        if (cur != dev_) return nullptr;
        Slot& sl = slots_[next_];
        next_ = (next_ + 1) % kSlots;
        if (sl.pending) {
            sl.pending = false;
            if (cudaEventSynchronize(sl.ev) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        }
        if (sl.cap < bytes) {
            if (sl.p) { cudaFreeHost(sl.p); sl.p = nullptr; sl.cap = 0; }
            const size_t cap = bytes < kMinCap ? kMinCap : bytes;
            if (cudaHostAlloc(&sl.p, cap, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                sl.p = nullptr;
                return nullptr;
            }
            sl.cap = cap;
        }
        if (sl.ev == nullptr && cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            sl.ev = nullptr;
            return nullptr;
        }
        acquired_ = &sl;
        return sl.p;
    }

    cudaError_t submit(void* dst, const void* stage, size_t bytes, cudaStream_t s) {
        Slot* sl = acquired_;
        acquired_ = nullptr;
        cudaError_t e = cudaMemcpyAsync(dst, stage, bytes, cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "strata: pinned upload of %zu bytes failed: %s\n", bytes, cudaGetErrorString(e));
            return e;
        }
        if (sl != nullptr && cudaEventRecord(sl->ev, s) == cudaSuccess) {
            sl->pending = true;
            return cudaSuccess;
        }
        cudaGetLastError();
        return cudaStreamSynchronize(s);
    }

    static cudaError_t direct(void* dst, const void* src, size_t bytes, cudaStream_t s) {
        if (bytes == 0) return cudaSuccess;
        cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) std::fprintf(stderr, "strata: upload of %zu bytes failed: %s\n", bytes, cudaGetErrorString(e));
        return e;
    }

    cudaError_t d2h_sync(void* dst, const void* src, size_t bytes, cudaStream_t s) {
        if (bytes == 0) return cudaSuccess;
        void* stage = acquire(bytes);
        cudaError_t e = cudaMemcpyAsync(stage != nullptr ? stage : dst, src, bytes, cudaMemcpyDeviceToHost, s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        if (e == cudaSuccess && stage != nullptr) std::memcpy(dst, stage, bytes);
        if (stage != nullptr) acquired_ = nullptr;
        if (e != cudaSuccess) std::fprintf(stderr, "strata: download of %zu bytes failed: %s\n", bytes, cudaGetErrorString(e));
        return e;
    }

    void release() {
        for (Slot& sl : slots_) {
            if (sl.pending && sl.ev) cudaEventSynchronize(sl.ev);
            if (sl.ev) cudaEventDestroy(sl.ev);
            if (sl.p) cudaFreeHost(sl.p);
            sl = Slot{};
        }
        cudaGetLastError();
        acquired_ = nullptr;
        dev_ = -1;
        next_ = 0;
    }

private:
    static constexpr size_t kMinCap = 64 * 1024;
    struct Slot {
        void* p = nullptr;
        size_t cap = 0;
        cudaEvent_t ev = nullptr;
        bool pending = false;
    };
    static bool pageable_forced() {
        static const bool v = [] { const char* e = std::getenv("STRATA_TEST_PAGEABLE"); return e != nullptr && e[0] == '1'; }();
        return v;
    }
    Slot slots_[kSlots];
    Slot* acquired_ = nullptr;
    int next_ = 0;
    int dev_ = -1;
};

}
