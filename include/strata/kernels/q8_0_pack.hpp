#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::kernels {

// GGUF Q8_0 as two contiguous planes: signed codes, then FP16 scales.
// Same byte count, no re-quantization. cols is a multiple of 32.
inline void pack_q8_0_planes(const void* gguf, void* packed, int cols, int rows) {
    const auto* blocks = static_cast<const uint8_t*>(gguf);
    auto* codes = static_cast<uint8_t*>(packed);
    auto* scales = codes + std::size_t(cols)*rows;
    const std::size_t count = std::size_t(cols / 32)*rows;
    for (std::size_t b = 0; b < count; ++b) {
        std::memcpy(codes + b*32, blocks + b*34 + 2, 32);
        std::memcpy(scales + b*2, blocks + b*34, 2);
    }
}

} // namespace strata::kernels
