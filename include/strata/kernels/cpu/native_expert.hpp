#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels::cpu {

inline constexpr size_t kNativeActBytes = 4096;
inline constexpr size_t kNativeHBytes = 1024;

struct NativeFmt {
    int gu_type = -1, d_type = -1;
    int gu_act = -1, d_act = -1;
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;
    size_t up_off = 0, down_off = 0;
    size_t bytes = 0;
    size_t act_bytes = 0, h_bytes = 0;
    size_t tail_off = 0;
};
constexpr int kNvfp4Type = 40;
constexpr size_t kNvfp4Tail = 16;

bool native_experts_available() noexcept;
bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err);

void native_quant_act(const NativeFmt& f, const float* x, void* dst);
void native_quant_h(const NativeFmt& f, const float* h, void* dst);

int native_gu_mt_min(int gu_type);
void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1);
void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1);

}
