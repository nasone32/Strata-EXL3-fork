#pragma once
#include "strata/artifact/exl3_resident.hpp"
#include "strata/core/expert_source.hpp"
#include <algorithm>
#include <cstdlib>
#include <cuda_runtime.h>
#include <thread>

namespace strata::kernels {
// Use the SAME available-RAM/cgroup calculation as the GGUF arena. Paced
// registration commits bounded chunks at a time; do not silently become pageable.
inline Exl3ResidentBacking::Options exl3_resident_host_options() {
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
    opt.lock = [headroom](void* p,size_t n,std::string& error) {
        strata::core::detail::HostMemory hm;
        if (!strata::core::detail::host_available_memory(hm) || hm.available < n + headroom) {
            error = "available RAM fell below headroom floor during paced registration"; return false;
        }
        const auto rc = cudaHostRegister(p,n,cudaHostRegisterPortable);
        if (rc == cudaSuccess) return true;
        error = cudaGetErrorString(rc); (void)cudaGetLastError(); return false;
    };
    opt.unlock = [](void* p,size_t) { (void)cudaHostUnregister(p); };
    opt.gpu_registered = true;
    int threads = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 2, 16);
    if (const char* env_t = std::getenv("STRATA_EXL3_LOAD_THREADS"); env_t && *env_t) {
        threads = std::clamp(std::atoi(env_t), 1, 64);
    }
    opt.load_threads = threads;
    opt.fast_coalesced_load = (threads > 1);
    return opt;
}
} // namespace strata::kernels
