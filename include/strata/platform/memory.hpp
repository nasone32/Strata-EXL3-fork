#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::platform {

struct LockResult {
    bool ok = false;
    uint64_t locked_bytes = 0;
    std::string note;
};

LockResult lock_resident(void* p, uint64_t bytes);

LockResult lock_resident_ranges(const std::vector<std::pair<void*, uint64_t>>& regions);

void unlock_resident(void* p, uint64_t bytes);

bool gpu_shared_memory_budget(const void* luid, uint64_t& budget, uint64_t& usage, std::string& why);

uint64_t total_physical_memory();

inline bool file_cache_keeps(uint64_t avail, uint64_t arena_bytes, uint64_t read_bytes,
                             uint64_t margin = 4ull << 30, double hot_fraction = 1.0, uint64_t floor_bytes = 0) {
    const uint64_t room = avail > arena_bytes + margin ? avail - arena_bytes - margin : 0;
    uint64_t need = (uint64_t) ((double) read_bytes * hot_fraction);
    if (need < floor_bytes) need = floor_bytes;
    if (need > read_bytes) need = read_bytes;
    return room >= need;
}

bool read_ahead_enabled();
void advise_willneed(const void* p, uint64_t bytes);
void advise_willneed(int fd, uint64_t offset, uint64_t bytes);

struct ProcIo {
    bool valid = false;
    uint64_t read_bytes = 0, major_faults = 0;
};
ProcIo proc_io_sample();

}
