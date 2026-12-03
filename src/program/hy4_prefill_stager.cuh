// src/program/hy4_prefill_stager.cuh - Persistent multi-threaded non-temporal background expert stager
// and micro-pipelined H2D DMA pump for Stage 5 Hy4 Flash EXL3 batched prefill.
#pragma once

#include <hip/hip_runtime.h>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
#include <immintrin.h>
#endif

#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
#include <pthread.h>
#include <sched.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "strata/core/exl3_band8_permute.hpp"

namespace strata::hy4p::detail {

constexpr int kColdWaveSlots = 32;
constexpr int kNumColdBufs = 3;      // 3 x 32 = 96 persistent cold slots in GPU 0 VRAM (~244.7 MiB)
constexpr int kMicroDmaSlots = 4;    // 4 experts (~10.2 MiB) per async H2D micro-transfer
constexpr int kStagerRing = 80;      // 80 pinned host slots (~203.9 MiB): 96 VRAM + 48 extra pinned = 144 experts
constexpr int kMaxStagerBatch = 144; // <= kStagerRing + 64 so wrapped slots always belong to auto-DMA jobs

inline void stager_cpu_relax() noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
__attribute__((target("avx2")))
inline void stager_nt_copy(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, size_t n) noexcept {
    if ((reinterpret_cast<uintptr_t>(dst) & 31u) != 0u) {
        std::memcpy(dst, src, n);
        return;
    }
    size_t i = 0;
    for (; i + 128 <= n; i += 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96), v3);
    }
    if (i < n) std::memcpy(dst + i, src + i, n - i);
    _mm_sfence();
}
#else
inline void stager_nt_copy(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, size_t n) noexcept {
    std::memcpy(dst, src, n);
}
#endif

inline void pin_stager_worker(int worker_idx, int total_workers) noexcept {
    (void)worker_idx;
    (void)total_workers;
#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
    const unsigned hw = std::min<unsigned>(std::thread::hardware_concurrency(), CPU_SETSIZE);
    if (hw < 4) return;

    // Escape OpenMP's single-core master mask (`OMP_PROC_BIND=close` pins the parent thread to core 0)
    // while respecting cgroup cpusets by probing which logical CPUs the OS permits.
    std::vector<int> allowed;
    allowed.reserve(hw);
    for (unsigned c = 0; c < hw; ++c) {
        cpu_set_t probe;
        CPU_ZERO(&probe);
        CPU_SET(int(c), &probe);
        if (pthread_setaffinity_np(pthread_self(), sizeof(probe), &probe) == 0) {
            allowed.push_back(int(c));
        }
    }
    if (allowed.size() < 4) {
        if (!allowed.empty()) {
            cpu_set_t restore;
            CPU_ZERO(&restore);
            for (int c : allowed) CPU_SET(c, &restore);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(restore), &restore);
        }
        return;
    }

    // Spread even/odd stager threads across the two halves of physical cores (e.g. CCD0 vs CCD1 on dual-CCD CPUs)
    // so non-temporal writes utilize both memory-controller / Infinity-Fabric write ports without pinning to 1 core.
    const size_t n = allowed.size();
    const size_t phys_est = n >= 8 ? (n / 2) : n;
    const size_t half = std::max<size_t>(1, phys_est / 2);
    const bool upper_half = (worker_idx & 1) != 0;

    cpu_set_t target;
    CPU_ZERO(&target);
    for (size_t i = 0; i < n; ++i) {
        const size_t core_ord = i % phys_est;
        const bool in_upper = (core_ord >= half);
        if (in_upper == upper_half) CPU_SET(allowed[i], &target);
    }
    if (CPU_COUNT(&target) == 0) {
        for (int c : allowed) CPU_SET(c, &target);
    }
    (void)pthread_setaffinity_np(pthread_self(), sizeof(target), &target);
#endif
}

class PrefillStager {
public:
    PrefillStager() = default;
    PrefillStager(const PrefillStager&) = delete;
    PrefillStager& operator=(const PrefillStager&) = delete;

    void init(size_t rec_bytes, const size_t trellis_off[3] = nullptr, const size_t suh_off[3] = nullptr,
              const size_t svh_off[3] = nullptr, uint32_t tiles = 96, int bits = 3, bool avx2_swz2 = false) {
        rec_bytes_ = rec_bytes;
        avx2_swz2_ = avx2_swz2 && trellis_off && suh_off && svh_off;
        tiles_ = tiles;
        bits_ = bits;
        if (avx2_swz2_) {
            for (int p = 0; p < 3; ++p) {
                trellis_off_[size_t(p)] = trellis_off[p];
                suh_off_[size_t(p)] = suh_off[p];
                svh_off_[size_t(p)] = svh_off[p];
            }
        }
        const size_t ring_bytes = size_t(kStagerRing) * rec_bytes_;
        if (hipHostMalloc(reinterpret_cast<void**>(&ring_), ring_bytes, hipHostMallocDefault) != hipSuccess)
            throw std::runtime_error("Hy4 Prefill: failed to allocate pinned stager ring");
        for (int i = 0; i < kStagerRing; ++i) {
            slot_busy_[size_t(i)].store(0, std::memory_order_relaxed);
            if (hipEventCreateWithFlags(&slot_ev_[size_t(i)], hipEventDisableTiming) != hipSuccess)
                throw std::runtime_error("Hy4 Prefill: failed to create stager ring event");
        }
        for (int i = 0; i < kMaxStagerBatch; ++i) {
            job_ready_[size_t(i)].store(0, std::memory_order_relaxed);
            job_dma_queued_[size_t(i)].store(0, std::memory_order_relaxed);
        }

        int nthreads = 4;
        if (const char* v = std::getenv("HY4_PREFILL_STAGER_THREADS")) {
            if (*v) nthreads = std::clamp(std::atoi(v), 1, 16);
        }
        workers_.reserve(size_t(nthreads));
        for (int t = 0; t < nthreads; ++t) {
            workers_.emplace_back([this, t, nthreads] {
                pin_stager_worker(t, nthreads);
                worker_loop();
            });
        }
    }

    void shutdown() noexcept {
        if (!workers_.empty()) {
            abort_.store(true, std::memory_order_release);
            head_.store(uint64_t(gen_) << 32, std::memory_order_release);
            while (active_.load(std::memory_order_acquire) != 0) stager_cpu_relax();
            {
                std::lock_guard<std::mutex> lk(mu_);
                quit_ = true;
            }
            cv_.notify_all();
            for (auto& w : workers_) {
                if (w.joinable()) w.join();
            }
            workers_.clear();
        }
        for (int i = 0; i < kStagerRing; ++i) {
            if (slot_ev_[size_t(i)]) {
                (void)hipEventDestroy(slot_ev_[size_t(i)]);
                slot_ev_[size_t(i)] = nullptr;
            }
        }
        if (ring_) {
            (void)hipHostFree(ring_);
            ring_ = nullptr;
        }
    }

    ~PrefillStager() { shutdown(); }

    uint8_t* slot_ptr(int rslot) const noexcept { return ring_ + size_t(rslot) * rec_bytes_; }
    int job_rslot(int j) const noexcept { return jobs_[size_t(j)].rslot; }
    int auto_dma_count() const noexcept { return n_auto_dma_; }
    int total_count() const noexcept { return n_jobs_; }

    void poll_busy_slots() noexcept {
        for (int s = 0; s < kStagerRing; ++s) {
            if (slot_busy_[size_t(s)].load(std::memory_order_relaxed) != 0) {
                const hipError_t st = hipEventQuery(slot_ev_[size_t(s)]);
                if (st == hipSuccess) {
                    slot_busy_[size_t(s)].store(0, std::memory_order_release);
                } else if (st != hipErrorNotReady) {
                    (void)hipGetLastError();
                    slot_busy_[size_t(s)].store(0, std::memory_order_release);
                }
            }
        }
    }

    void mark_slot_dma(int rslot, hipStream_t copy_st) {
        if (hipEventRecord(slot_ev_[size_t(rslot)], copy_st) != hipSuccess)
            throw std::runtime_error("Hy4 Prefill: failed to record slot DMA event");
        slot_busy_[size_t(rslot)].store(1, std::memory_order_release);
    }

    void start_batch(const uint8_t* const* srcs, int n_total, int n_auto_dma,
                     uint8_t* const cold_bufs[kNumColdBufs]) {
        finish_batch_workers_only();
        poll_busy_slots();

        n_auto_dma_ = std::clamp(n_auto_dma, 0, kNumColdBufs * kColdWaveSlots);
        n_jobs_ = std::clamp(n_total, 0, std::min(kMaxStagerBatch, kStagerRing + n_auto_dma_));
        dma_cursor_ = 0;
        for (int b = 0; b < kNumColdBufs; ++b) dst_cold_[b] = cold_bufs ? cold_bufs[b] : nullptr;
        if (n_jobs_ == 0) return;

        for (int j = 0; j < n_jobs_; ++j) {
            const int rs = (ring_cursor_ + j) % kStagerRing;
            const int prev = (j >= kStagerRing) ? (j - kStagerRing) : -1;
            jobs_[size_t(j)] = {srcs[j], rs, prev};
            job_ready_[size_t(j)].store(0, std::memory_order_relaxed);
            job_dma_queued_[size_t(j)].store(0, std::memory_order_relaxed);
        }
        ring_cursor_ = (ring_cursor_ + n_jobs_) % kStagerRing;
        abort_.store(false, std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lk(mu_);
            ++gen_;
            head_.store((uint64_t(gen_) << 32) | (uint64_t(uint16_t(n_jobs_)) << 16), std::memory_order_release);
        }
        cv_.notify_all();
    }

    // Pumps ready 4-expert micro-batches from `ring_` onto `copy_st` into `dst_cold_[0..2]` up to `limit_job`.
    // Safe to call inside spin-wait loops on the main host thread; never called by worker threads.
    bool pump_auto_dma(hipStream_t copy_st,
                       const std::array<bool, kNumColdBufs>& wave_in_use,
                       const std::array<hipEvent_t, kNumColdBufs>& wave_consumed_ev,
                       const std::array<hipEvent_t, kNumColdBufs>& wave_copied_ev,
                       int limit_job,
                       bool blocking) {
        poll_busy_slots();
        bool progressed = false;
        const int stop_at = std::min(n_auto_dma_, limit_job);

        while (dma_cursor_ < stop_at) {
            const int buf = dma_cursor_ / kColdWaveSlots;
            const int in_wave = dma_cursor_ % kColdWaveSlots;
            const int wave_end = std::min(n_auto_dma_, (buf + 1) * kColdWaveSlots);
            const int cnt = std::min(kMicroDmaSlots, std::min(wave_end, stop_at) - dma_cursor_);

            bool all_ready = true;
            for (int k = 0; k < cnt; ++k) {
                if (job_ready_[size_t(dma_cursor_ + k)].load(std::memory_order_acquire) == 0) {
                    all_ready = false;
                    break;
                }
            }
            if (!all_ready) {
                if (!blocking) break;
                for (int k = 0; k < cnt; ++k) {
                    while (job_ready_[size_t(dma_cursor_ + k)].load(std::memory_order_acquire) == 0) {
                        poll_busy_slots();
                        stager_cpu_relax();
                    }
                }
            }

            if (in_wave == 0 && wave_in_use[size_t(buf)]) {
                if (hipStreamWaitEvent(copy_st, wave_consumed_ev[size_t(buf)], 0) != hipSuccess)
                    throw std::runtime_error("Hy4 Prefill: hipStreamWaitEvent(wave_consumed) failed");
            }

            uint8_t* dst = dst_cold_[buf] + size_t(in_wave) * rec_bytes_;
            const int rslot0 = jobs_[size_t(dma_cursor_)].rslot;
            if (rslot0 + cnt <= kStagerRing) {
                if (hipMemcpyAsync(dst, slot_ptr(rslot0), size_t(cnt) * rec_bytes_,
                                   hipMemcpyHostToDevice, copy_st) != hipSuccess)
                    throw std::runtime_error("Hy4 Prefill: async cold micro-DMA failed");
            } else {
                const int part1 = kStagerRing - rslot0;
                const int part2 = cnt - part1;
                if (hipMemcpyAsync(dst, slot_ptr(rslot0), size_t(part1) * rec_bytes_,
                                   hipMemcpyHostToDevice, copy_st) != hipSuccess)
                    throw std::runtime_error("Hy4 Prefill: async cold micro-DMA part1 failed");
                if (hipMemcpyAsync(dst + size_t(part1) * rec_bytes_, slot_ptr(0), size_t(part2) * rec_bytes_,
                                   hipMemcpyHostToDevice, copy_st) != hipSuccess)
                    throw std::runtime_error("Hy4 Prefill: async cold micro-DMA part2 failed");
            }

            for (int k = 0; k < cnt; ++k) {
                const int j = dma_cursor_ + k;
                const int rs = jobs_[size_t(j)].rslot;
                mark_slot_dma(rs, copy_st);
                job_dma_queued_[size_t(j)].store(1, std::memory_order_release);
            }

            dma_cursor_ += cnt;
            progressed = true;

            if (dma_cursor_ == wave_end) {
                if (hipEventRecord(wave_copied_ev[size_t(buf)], copy_st) != hipSuccess)
                    throw std::runtime_error("Hy4 Prefill: failed to record wave_copied");
            }
        }
        return progressed;
    }

    const uint8_t* wait_extra_job(int j, int& out_rslot) noexcept {
        while (job_ready_[size_t(j)].load(std::memory_order_acquire) == 0) {
            poll_busy_slots();
            stager_cpu_relax();
        }
        out_rslot = jobs_[size_t(j)].rslot;
        return slot_ptr(out_rslot);
    }

    void finish_batch_workers_only() noexcept {
        head_.store(uint64_t(gen_) << 32, std::memory_order_release);
        abort_.store(true, std::memory_order_release);
        while (active_.load(std::memory_order_acquire) != 0) {
            poll_busy_slots();
            stager_cpu_relax();
        }
        n_jobs_ = 0;
        n_auto_dma_ = 0;
        dma_cursor_ = 0;
    }

private:
    struct Job {
        const uint8_t* src = nullptr;
        int rslot = 0;
        int prev_job = -1;
    };

    int claim_job(uint32_t seen_gen) noexcept {
        uint64_t cur = head_.load(std::memory_order_acquire);
        for (;;) {
            if (uint32_t(cur >> 32) != seen_gen) return -1;
            const int n = int((cur >> 16) & 0xffffu);
            const int j = int(cur & 0xffffu);
            if (j >= n) return -1;
            if (head_.compare_exchange_weak(cur, cur + 1u,
                                            std::memory_order_acq_rel, std::memory_order_acquire))
                return j;
        }
    }

    void worker_loop() noexcept {
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || gen_ != seen; });
                if (quit_) return;
                seen = gen_;
            }
            for (;;) {
                active_.fetch_add(1, std::memory_order_acq_rel);
                const int j = claim_job(seen);
                if (j < 0) {
                    active_.fetch_sub(1, std::memory_order_acq_rel);
                    break;
                }
                const Job jb = jobs_[size_t(j)];
                if (jb.prev_job >= 0) {
                    while (job_dma_queued_[size_t(jb.prev_job)].load(std::memory_order_acquire) == 0 &&
                           !abort_.load(std::memory_order_acquire)) {
                        stager_cpu_relax();
                    }
                }
                while (slot_busy_[size_t(jb.rslot)].load(std::memory_order_acquire) != 0 &&
                       !abort_.load(std::memory_order_acquire)) {
                    stager_cpu_relax();
                }
                if (!abort_.load(std::memory_order_acquire)) {
                    uint8_t* dst_rec = slot_ptr(jb.rslot);
                    if (avx2_swz2_) {
                        const size_t scale_n = size_t(tiles_) * 16 * sizeof(uint16_t);
                        for (int p = 0; p < 3; ++p) {
                            strata::exl3_avx2_swz2_unpermute(
                                reinterpret_cast<const uint16_t*>(jb.src + trellis_off_[size_t(p)]),
                                reinterpret_cast<uint16_t*>(dst_rec + trellis_off_[size_t(p)]),
                                tiles_, tiles_, bits_);
                            std::memcpy(dst_rec + suh_off_[size_t(p)], jb.src + suh_off_[size_t(p)], scale_n);
                            std::memcpy(dst_rec + svh_off_[size_t(p)], jb.src + svh_off_[size_t(p)], scale_n);
                        }
                    } else {
                        stager_nt_copy(dst_rec, jb.src, rec_bytes_);
                    }
                    job_ready_[size_t(j)].store(1, std::memory_order_release);
                }
                active_.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }

    size_t rec_bytes_ = 0;
    bool avx2_swz2_ = false;
    uint32_t tiles_ = 96;
    int bits_ = 3;
    size_t trellis_off_[3]{}, suh_off_[3]{}, svh_off_[3]{};
    uint8_t* ring_ = nullptr;
    std::array<hipEvent_t, kStagerRing> slot_ev_{};
    std::array<std::atomic<uint8_t>, kStagerRing> slot_busy_{};
    std::array<Job, kMaxStagerBatch> jobs_{};
    std::array<std::atomic<uint8_t>, kMaxStagerBatch> job_ready_{};
    std::array<std::atomic<uint8_t>, kMaxStagerBatch> job_dma_queued_{};
    uint8_t* dst_cold_[kNumColdBufs]{};

    std::atomic<uint64_t> head_{0};
    std::atomic<int> active_{0};
    std::atomic<bool> abort_{false};
    uint32_t gen_ = 0;
    bool quit_ = false;
    int ring_cursor_ = 0;
    int n_jobs_ = 0;
    int n_auto_dma_ = 0;
    int dma_cursor_ = 0;

    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> workers_;
};

} // namespace strata::hy4p::detail
