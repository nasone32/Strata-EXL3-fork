#pragma once

#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels::cpu {

struct ExpertLayout {
    bool native = false;
    int64_t n_layers = 0, n_expert = NE;
    std::vector<NativeFmt> fmt;
    std::vector<uint64_t> offset, bytes;
    std::vector<uint64_t> gguf_off;
    std::vector<std::string> gguf_file;
    int version = 0;
    uint64_t max_blob = BLOB;
    uint64_t total = 0;

    uint64_t blob_bytes(int64_t layer) const { return native ? bytes[(size_t) layer] : (uint64_t) BLOB; }
    uint64_t layer_offset(int64_t layer) const {
        return native ? offset[(size_t) layer] : (uint64_t) layer * (uint64_t) n_expert * (uint64_t) BLOB;
    }
    uint64_t blob_offset(int64_t layer, int64_t expert) const {
        return layer_offset(layer) + (uint64_t) expert * blob_bytes(layer);
    }
};

bool cpu_avx512_ok();
bool cpu_avx512bw_ok();
bool cpu_avx2_ok();
bool cpu_avx1_ok();
bool cpu_sse42_ok();
int cpu_isa_cap();
const char* isa_floor_build();
int iq256_gather_setting();
bool cpu_gather_fast();
bool cpu_gather_fast_here();
bool cpu_avxvnni_ok();
inline bool q2_native_kernels(int type) { return type == 42 && cpu_avx2_ok(); }
std::string cpu_name();
void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1);
void act_quant_any(const float* x, int n, ActQ& a);
void q2_rows_any_legacy(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                        int r0, int r1);

const ExpertLayout& expert_layout();
bool expert_layout_load(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, std::string& err);
inline constexpr int kExpertLayoutVersion = 4;

}
