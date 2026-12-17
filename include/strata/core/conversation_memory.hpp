#pragma once

#include <cstdint>
#include <istream>
#include <optional>
#include <string>

namespace strata::core {

enum class MemorySource { meminfo, cgroup, flag };

const char* memory_source_name(MemorySource source);

struct HostMemoryReading {
    uint64_t available = 0;
    MemorySource source = MemorySource::meminfo;
    uint64_t limit = 0;
    uint64_t current = 0;
    uint64_t credit = 0;
    uint64_t mem_available = 0;
};

struct MemoryProbePaths {
    std::string meminfo = "/proc/meminfo";
    std::string self_cgroup = "/proc/self/cgroup";
    std::string cgroup_root = "/sys/fs/cgroup";
};

void set_memory_limit_bytes(uint64_t bytes);
uint64_t memory_limit_bytes();

std::optional<HostMemoryReading> sample_host_memory(const MemoryProbePaths& paths, uint64_t explicit_limit);

std::optional<HostMemoryReading> sample_host_memory();

std::optional<uint64_t> available_host_bytes();

std::optional<uint64_t> conversation_mem_available(std::istream& meminfo);

inline bool conversation_memory_admit(std::optional<uint64_t> available,
                                      uint64_t allocation, uint64_t floor) {
    return available && *available >= floor && allocation <= *available - floor;
}

}
