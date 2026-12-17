#pragma once

#include "strata/core/expert_source.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {

class GgufExpertSource : public ExpertSource {
public:
    GgufExpertSource() = default;
    ~GgufExpertSource() override;
    GgufExpertSource(const GgufExpertSource&) = delete;
    GgufExpertSource& operator=(const GgufExpertSource&) = delete;

    bool open(const std::string& shard1, int64_t n_layers, int64_t n_expert, std::string& err);
    void close();

    const uint8_t* blob(int64_t layer, int64_t expert) override;
    bool read_into(int64_t layer, int64_t expert, uint8_t* dst, size_t bytes) const;
    int64_t reads() const override { return reads_; }

    int64_t mirror(const std::vector<std::pair<int64_t, int64_t>>& pairs, uint64_t cap, int threads, std::string& err);
    bool pinned(int64_t layer, int64_t expert) const override;
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override;
    uint64_t mirrored_bytes() const { return mirror_bytes_; }

private:
    int fd_of(int64_t layer, int role, std::string& err);

    std::string shard_;
    std::string dir_;
    std::vector<int> fds_;
    std::vector<std::string> names_;
    std::vector<int> layer_fd_;
    std::vector<std::vector<uint8_t>> ring_;
    std::vector<int64_t> ring_key_;
    std::unordered_map<int64_t, size_t> where_;
    size_t ring_next_ = 0;
    std::mutex mu_;
    int64_t n_layers_ = 0, n_expert_ = 0;
    int64_t reads_ = 0;
    std::vector<uint8_t*> mirror_chunks_;
    uint64_t mirror_bytes_ = 0;
    std::vector<uint8_t*> mirror_ptr_;
    std::vector<const uint8_t*> layer_first_;
};

}
