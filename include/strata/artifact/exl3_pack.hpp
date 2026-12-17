#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "strata/core/weights.hpp"

namespace strata {

class Exl3Model;

namespace core {

class Exl3Pack {
public:
    explicit Exl3Pack(const std::string& dir);
    ~Exl3Pack();
    Exl3Pack(const Exl3Pack&) = delete;
    Exl3Pack& operator=(const Exl3Pack&) = delete;

    bool build(WeightTable& wt, std::string& err, void* stream = nullptr, int layer_lo = 0, int layer_hi = 48);

    uint64_t exl3_bytes() const { return exl3_bytes_; }
    uint64_t arena_bytes() const { return arena_bytes_; }
    uint64_t expert_bytes() const { return expert_bytes_; }

    uint64_t release_host_pages(std::string& note);

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
    uint64_t exl3_bytes_ = 0;
    uint64_t arena_bytes_ = 0;
    uint64_t expert_bytes_ = 0;
};

}
}
