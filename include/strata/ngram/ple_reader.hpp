#pragma once

#include "strata/platform/direct_file.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::ngram {

inline constexpr uint32_t ROW_BYTES = 90;
inline constexpr uint32_t PAGE = 4096;

struct ReaderStats {
    uint64_t requests = 0;
    uint64_t cache_hits = 0;
    uint64_t dedup_rows = 0;
    uint64_t reads = 0;
    uint64_t bytes = 0;
    double wait_us = 0;
    double submit_us = 0;
    double read_us_sum = 0;
    uint64_t late_injected = 0;
    uint64_t keepalive_reads = 0;
    double keepalive_us_max = 0;
    std::vector<float> read_us;
    double percentile(double q) const;
};

class PleReader {
public:
    struct Ticket {
        uint32_t id = 0;
    };

    PleReader();
    ~PleReader();
    PleReader(const PleReader&) = delete;
    PleReader& operator=(const PleReader&) = delete;

    bool open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
              uint64_t cache_rows, std::string& err, bool io_thread = true, uint32_t row_bytes = ROW_BYTES);
    uint32_t row_bytes() const;
    void close();
    bool is_open() const;

    Ticket issue(const uint32_t* rows, size_t n, uint8_t* out_raw);

    bool collect(Ticket t, std::string& err);

    void set_keepalive(double period_ms, double window_s);

    void set_injected_delay_us(double delay_us);

    const ReaderStats& stats() const;
    ReaderStats snapshot() const;
    void reset_stats();
    uint64_t cache_capacity() const;
    uint64_t cache_size() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}
