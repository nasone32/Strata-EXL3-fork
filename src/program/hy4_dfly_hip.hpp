#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::hy4dfly {

class HipProjections {
public:
    struct Upload {
        const char* name;
        const uint16_t* bf16_rows;
        size_t rows, cols;
    };
    struct Gemm {
        const void* device_weights;
        int rows, cols;
        const float* x;
        float* y;
    };

    HipProjections();
    ~HipProjections();
    HipProjections(const HipProjections&) = delete;
    HipProjections& operator=(const HipProjections&) = delete;

    bool setup(int device, const Upload* matrices, int count, uint64_t free_reserve_bytes,
               std::string& err);
    bool run(const Gemm* gemms, int count, int batch, std::string& err);

    uint64_t weight_bytes() const;
    uint64_t scratch_bytes() const;
    int device() const;
    const void* handle(int index) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}
