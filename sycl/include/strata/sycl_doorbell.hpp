#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>
#include <cstdint>
#include <cstdlib>
#include <atomic>
#include <unordered_map>
#include <mutex>
#include <string>
#include "strata/sycl_queue.hpp"

namespace strata {
inline bool a770_fast() {
    static const bool on = [] { const char* v = std::getenv("STRATA_SYCL_A770_FAST"); return v != nullptr && v[0] == '1'; }();
    return on;
}
using sys_atomic_u32 = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system>;

template<class T> inline T sys_load_mapped(const T* p) {
    using read_props = decltype(sycl::ext::oneapi::experimental::properties(
        sycl::ext::intel::experimental::read_hint<sycl::ext::intel::experimental::cache_control<
            sycl::ext::intel::experimental::cache_mode::uncached,
            sycl::ext::oneapi::experimental::cache_level::L1,
            sycl::ext::oneapi::experimental::cache_level::L3>>));
    sycl::ext::oneapi::experimental::annotated_ptr<T, read_props> u(const_cast<T*>(p));
    return u[0];
}
inline sycl::float4 load_mapped_float4(const sycl::float4* p) {
    const uint64_t* words = reinterpret_cast<const uint64_t*>(p);
    const auto lo = sycl::bit_cast<sycl::float2>(sys_load_mapped(words));
    const auto hi = sycl::bit_cast<sycl::float2>(sys_load_mapped(words + 1));
    return sycl::float4(lo.x(), lo.y(), hi.x(), hi.y());
}

#ifndef STRATA_DOORBELL_ATOMIC_LOAD
using doorbell_uncached_read = decltype(sycl::ext::oneapi::experimental::properties(
    sycl::ext::intel::experimental::read_hint<sycl::ext::intel::experimental::cache_control<
        sycl::ext::intel::experimental::cache_mode::uncached,
        sycl::ext::oneapi::experimental::cache_level::L1, sycl::ext::oneapi::experimental::cache_level::L3>>));
inline uint32_t sys_load(const volatile uint32_t* p) {
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    sycl::ext::oneapi::experimental::annotated_ptr<uint32_t, doorbell_uncached_read> u(const_cast<uint32_t*>(p));
    return u[0];
}
#else
inline uint32_t sys_load(const volatile uint32_t* p) {
    return sys_atomic_u32(*const_cast<uint32_t*>(p)).load();
}
#endif
#ifndef STRATA_DOORBELL_ATOMIC_STORE
using doorbell_uncached_write = decltype(sycl::ext::oneapi::experimental::properties(
    sycl::ext::intel::experimental::write_hint<sycl::ext::intel::experimental::cache_control<
        sycl::ext::intel::experimental::cache_mode::uncached,
        sycl::ext::oneapi::experimental::cache_level::L1, sycl::ext::oneapi::experimental::cache_level::L3>>));
inline void sys_store(volatile uint32_t* p, uint32_t v) {
    sycl::ext::oneapi::experimental::annotated_ptr<uint32_t, doorbell_uncached_write> u(const_cast<uint32_t*>(p));
    u[0] = v;
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
}
template<class T> inline void sys_store_mapped(T* p, T v) {
    sycl::ext::oneapi::experimental::annotated_ptr<T, doorbell_uncached_write> u(p);
    u[0] = v;
}
#else
inline void sys_store(volatile uint32_t* p, uint32_t v) {
    sys_atomic_u32(*const_cast<uint32_t*>(p)).store(v);
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
}
template<class T> inline void sys_store_mapped(T* p, T v) {
    sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::system>(*p).store(v);
}
#endif
template<class T> inline void sys_store_mapped(bool plain, T* p, T v) {
    if (plain) *p = v; else sys_store_mapped(p, v);
}
inline bool doorbell_plain_payload() {
    static const bool v = [] {
        if (const char* e = std::getenv("STRATA_DOORBELL_PLAIN")) return e[0] == '1';
        return intel_gpu_driver() == "i915";
    }();
    return v;
}

inline std::atomic<bool>& spin_long_drafts_flag() { static std::atomic<bool> f{false}; return f; }
inline void spin_drafts_need_long_bound(bool on) { spin_long_drafts_flag() = on; }
inline uint32_t spin_max(const sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, uint32_t> cache;
    const sycl::device d = q.get_device();
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(d);
    if (it != cache.end()) return it->second;
    uint32_t v;
    if (const char* e = std::getenv("STRATA_SPIN_MAX"); e && std::atol(e) > 0) v = (uint32_t) std::atol(e);
#ifdef STRATA_SYCL_SPIN_MAX
    else v = STRATA_SYCL_SPIN_MAX;
#else
    else if (intel_gpu_driver() == "xe") v = 20000u;
    else if (intel_gpu_driver().empty() && intel_gpu_gen(d) == IntelGpuGen::Battlemage)
        v = spin_long_drafts_flag().load() ? 2000000u : 20000u;
    else v = 2000000u;
#endif
    cache.emplace(d, v);
    return v;
}
}
