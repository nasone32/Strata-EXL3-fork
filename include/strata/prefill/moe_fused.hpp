#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::prefill::fused {

constexpr int kTileRows = 64;
constexpr int kMaxBatch = 128;

bool built();
bool available();
bool enabled();
bool requested();

size_t act_bytes(int64_t rows, int64_t cols);
size_t group_bytes(int64_t n, int n_expert);

void quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream);

void group(const int32_t* ids, int64_t n, int k, int n_expert, void* scratch, int32_t* slot, int32_t* src,
           void* stream);

struct Batch {
    int e0 = 0, e1 = 0;
    const uint8_t* blob[kMaxBatch] = {};
};
void experts(const Batch& b, int n_expert, int64_t n, const void* scratch, const void* xa, const int32_t* src, void* ha,
             float* dm, void* stream);

}
