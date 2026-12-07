#pragma once
#include "strata/artifact/exl3_resident.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include <thread>
#if defined(STRATA_USE_HIP) && defined(__linux__)
#include <unistd.h>
#endif

namespace strata::kernels {

namespace detail {
#if defined(STRATA_USE_HIP) && defined(__linux__)
inline bool read_sysfs_u64(const std::string& path, uint64_t& out) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    unsigned long long v = 0;
    if (!(in >> v)) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline bool query_amdgpu_gtt_bytes(int dev, uint64_t& gtt_total, uint64_t& gtt_used) {
    gtt_total = 0;
    gtt_used = 0;
    char bdf[64] = {};
    if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf) - 1, dev) == cudaSuccess && bdf[0] != '\0') {
        std::string pci(bdf);
        for (char& ch : pci) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        const std::string dir = "/sys/bus/pci/devices/" + pci + "/";
        if (read_sysfs_u64(dir + "mem_info_gtt_total", gtt_total) && gtt_total > 0) {
            (void) read_sysfs_u64(dir + "mem_info_gtt_used", gtt_used);
            return true;
        }
    } else {
        (void) cudaGetLastError();
    }
    return false;
}
#endif
} // namespace detail

// Use the SAME available-RAM/cgroup calculation as the GGUF arena. Paced
// registration commits bounded chunks after physical pages are populated; on
// Linux HIP we also bound KFD userptr registration by the AMDGPU GTT window
// (default MemTotal/2) and avoid unlocked userptr zero-copy on discrete RDNA4
// (gfx1200/gfx1201, XNACK off) or swap-pressured hosts, letting Exl3ExpertStream
// stage through true kernel-allocated hipHostMalloc buffers instead.
inline Exl3ResidentBacking::Options exl3_resident_host_options(uint64_t arena_need_bytes = 0) {
    strata::core::detail::HostMemory memory;
    if (!strata::core::detail::host_available_memory(memory))
        throw std::runtime_error("resident EXL3: cannot determine available RAM/cgroup limit");
    uint64_t headroom = 1536ull << 20; // 1.5 GiB default floor so 64 GB hosts are not prematurely refused
    if (const char* env_hr = std::getenv("STRATA_EXL3_RESIDENT_HEADROOM_MIB"); env_hr && *env_hr) {
        const long mib = std::strtol(env_hr, nullptr, 10);
        if (mib >= 0) headroom = static_cast<uint64_t>(mib) << 20;
    }
    Exl3ResidentBacking::Options opt;
    opt.available_bytes = memory.available;
    opt.headroom_bytes = headroom;
    opt.check_headroom = [headroom](size_t extra_unfaulted, std::string& error) {
        strata::core::detail::HostMemory hm;
        if (!strata::core::detail::host_available_memory(hm) || hm.available < extra_unfaulted + headroom) {
            error = "available RAM fell below headroom floor during paced load";
            return false;
        }
        return true;
    };
    opt.lock = [headroom](void* p, size_t n, std::string& error) {
        (void) n;
        strata::core::detail::HostMemory hm;
        // Pages in [p, p + n) are already populated before lock() runs, so hm.available
        // already reflects their physical RAM commitment.
        if (!strata::core::detail::host_available_memory(hm) || hm.available < headroom) {
            error = "available RAM fell below headroom floor during paced registration";
            return false;
        }
        const auto rc = cudaHostRegister(p, n, cudaHostRegisterPortable);
        if (rc == cudaSuccess) return true;
        error = cudaGetErrorString(rc);
        (void) cudaGetLastError();
        return false;
    };
    opt.unlock = [](void* p, size_t) { (void) cudaHostUnregister(p); };
    opt.gpu_registered = true;

    const char* pin_env = std::getenv("STRATA_EXL3_PIN_GIB");
    if (!pin_env || !*pin_env) pin_env = std::getenv("STRATA_ARENA_PIN_GIB");
    if (pin_env && *pin_env && std::string(pin_env) != "auto") {
        const long gib = std::strtol(pin_env, nullptr, 10);
        if (gib <= 0) {
            opt.max_gpu_register_bytes = 0;
            opt.gpu_register_note = "GPU userptr registration disabled by STRATA_EXL3_PIN_GIB=0";
        } else {
            opt.max_gpu_register_bytes = static_cast<uint64_t>(gib) << 30;
            opt.gpu_register_note = "GPU userptr cap " + std::to_string(gib) + " GiB (STRATA_EXL3_PIN_GIB)";
        }
    }

#if defined(STRATA_USE_HIP) && defined(__linux__)
    const char* userptr_env = std::getenv("STRATA_EXL3_USERPTR_DMA");
    const int userptr_force = (userptr_env && *userptr_env) ? (userptr_env[0] != '0' ? 1 : 0) : -1;
    if (userptr_force == 0) {
        opt.max_gpu_register_bytes = 0;
        opt.gpu_register_note = "kernel-pinned hipHostMalloc staging (STRATA_EXL3_USERPTR_DMA=0)";
    } else if (userptr_force < 0 && opt.max_gpu_register_bytes > 0) {
        int dev = 0;
        cudaDeviceProp prop{};
        const bool have_prop = (cudaGetDevice(&dev) == cudaSuccess) &&
                               (cudaGetDeviceProperties(&prop, dev) == cudaSuccess);
        if (!have_prop) (void) cudaGetLastError();

        if (have_prop && gfx_arch_is_gfx12(prop.gcnArchName) &&
            prop.pageableMemoryAccessUsesHostPageTables == 0) {
            // Discrete RDNA4 (gfx1200/gfx1201, XNACK off): KFD userptr (hipHostRegister) relies on
            // MMU notifiers without page pinning, and background THP collapse / zram reclaim triggers
            // GCVM_L2_PROTECTION_FAULT_STATUS: 0x00801030 (TCP, PERMISSION_FAULTS: 0x3) or stale reads.
            // Stage through Exl3ExpertStream's kernel-allocated hipHostMalloc ring instead.
            opt.max_gpu_register_bytes = 0;
            opt.gpu_register_note = std::string(prop.gcnArchName) +
                                    " userptr-free hipHostMalloc staging (RDNA4 XNACK-off safety)";
        } else {
            constexpr uint64_t kGttReserve = 4ull << 30;      // leave 4 GiB GTT for KV/verify/staging/desktop
            constexpr uint64_t kSwapSafeMargin = 6ull << 30;  // avoid unlocked userptr under kswapd/zram pressure
            uint64_t gtt_total = 0, gtt_used = 0;
            const bool have_gtt = have_prop && detail::query_amdgpu_gtt_bytes(dev, gtt_total, gtt_used);
            if (!have_gtt) {
                const long pages = ::sysconf(_SC_PHYS_PAGES), psize = ::sysconf(_SC_PAGE_SIZE);
                if (pages > 0 && psize > 0)
                    gtt_total = (static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize)) / 2;
            }

            if (arena_need_bytes > 0 && memory.available < arena_need_bytes + kSwapSafeMargin) {
                opt.max_gpu_register_bytes = 0;
                opt.gpu_register_note = "tight-RAM userptr-free hipHostMalloc staging";
            } else if (gtt_total > 0) {
                const uint64_t gtt_free = gtt_total > gtt_used ? (gtt_total - gtt_used) : 0;
                const uint64_t gtt_budget = gtt_free > kGttReserve ? (gtt_free - kGttReserve) : 0;
                if (gtt_budget < opt.max_gpu_register_bytes &&
                    (arena_need_bytes == 0 || gtt_budget < arena_need_bytes)) {
                    opt.max_gpu_register_bytes = gtt_budget;
                    char buf[192];
                    std::snprintf(buf, sizeof(buf),
                                  "GPU userptr capped to %.2f GiB of %.2f GiB AMDGPU GTT (rest uses hipHostMalloc staging)",
                                  static_cast<double>(gtt_budget) / 1073741824.0,
                                  static_cast<double>(gtt_total) / 1073741824.0);
                    opt.gpu_register_note = buf;
                }
            }
        }
    }
#else
    (void) arena_need_bytes;
#endif

    int threads = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 2, 16);
    if (const char* env_t = std::getenv("STRATA_EXL3_LOAD_THREADS"); env_t && *env_t) {
        threads = std::clamp(std::atoi(env_t), 1, 64);
    }
    opt.load_threads = threads;
    opt.fast_coalesced_load = (threads > 1);
    return opt;
}
} // namespace strata::kernels
