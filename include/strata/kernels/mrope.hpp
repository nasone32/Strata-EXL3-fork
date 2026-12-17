#pragma once

#include <cstdint>
#if defined(__HIPCC__) && defined(STRATA_HIP_GFX906)
#include <hip/hip_runtime.h>
#endif

#include "strata/kernels/rope_scaling.hpp"

namespace strata::kernels {

void mrope_table_set(const int32_t* device_table);
const int32_t* mrope_table();

constexpr int kMropeMaxSlots = 65;
void mrope_slot_set(int slice, const int32_t* device_table);
void mrope_slot_use(int slice);
void mrope_current_set(const int32_t* device_table);
bool mrope_slots();

struct RopeTab {
    const float* cos = nullptr;
    const float* sin = nullptr;
    int max_pos = 0;
};
void rope_table_set(const float* cos_tab, const float* sin_tab, int max_pos, const RopeScaling& scaling);
void rope_table_release(const float* cos_tab);
RopeTab rope_table_for(const RopeScaling& scaling);

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ int mrope_pos(const int32_t* tab, int pos, int pair) {
    return tab ? __ldg(tab + (size_t) pos * 3 + pair % 3) : pos;
}
__device__ __forceinline__ bool rope_tab_cs(const RopeTab& t, int p, int pair, float& c, float& s) {
    if (t.cos == nullptr || p < 0 || p >= t.max_pos) return false;
    c = __ldg(t.cos + (size_t) p * 32 + pair);
    s = __ldg(t.sin + (size_t) p * 32 + pair);
    return true;
}
#endif

}
