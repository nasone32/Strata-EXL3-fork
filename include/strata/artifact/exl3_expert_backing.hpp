#pragma once

#include <cstddef>
#include <string>

#include "strata/core/exl3_layout.hpp"

namespace strata {

struct Exl3Linear;

class Exl3ExpertBacking {
public:
    virtual ~Exl3ExpertBacking() = default;
    virtual Exl3TrellisLayout layout() const noexcept = 0;

    virtual bool linear(const std::string& base, Exl3Linear& out) const = 0;

    virtual bool locate(const std::string& tensor, std::string& path,
                         size_t& offset, size_t& bytes) const = 0;

    virtual bool memory_only() const noexcept { return false; }
    virtual bool covers_tensor(const std::string&) const { return false; }

    virtual bool direct_dma_pinned(const void* ptr, size_t bytes) const noexcept {
        (void) ptr; (void) bytes; return false;
    }
};

}
