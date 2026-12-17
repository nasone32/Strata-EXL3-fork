#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::platform::host_limits {

constexpr int64_t kWinHipAutoChunkCap = 6144;
constexpr int64_t kWinHipCrashChunk = 8192;

constexpr int64_t auto_chunk_cap(bool win_hip, bool bare_auto) {
    return win_hip && bare_auto ? kWinHipAutoChunkCap : 0;
}

constexpr bool warn_user_chunk(bool win_hip, bool bare_auto, int64_t chunk) {
    return win_hip && !bare_auto && chunk >= kWinHipCrashChunk;
}

struct CommitVerdict {
    bool warn = false;
    std::string text;
};

inline CommitVerdict commit_verdict(uint64_t avail, uint64_t limit, uint64_t planned, uint64_t floor_bytes) {
    CommitVerdict v;
    if (limit == 0) return v;
    if (planned + floor_bytes <= avail) return v;
    v.warn = true;
    const double gib = 1073741824.0;
    char buf[400];
    std::snprintf(buf, sizeof buf,
                  "WARNING the Windows commit limit is %.1f GiB (RAM + page file) and %.1f GiB of it is left, but this run "
                  "plans %.1f GiB of host allocations and keeps %.1f GiB free: it can end at the limit with no message "
                  "(exit code 0xC0000409, #1607) while RAM is still free. Raise the page file (System managed, or "
                  "RAM-sized) or lower --conversation-cache-mib / --max-context / --prefill",
                  (double) limit / gib, (double) avail / gib, (double) planned / gib, (double) floor_bytes / gib);
    v.text = buf;
    return v;
}

}
