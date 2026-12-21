#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

inline constexpr int kCvecMaxDirs = 4;

struct Cvec {
    const float* dir = nullptr;
    const float* s = nullptr;
    const int* on = nullptr;
    int mode = 0;
    int n_dirs = 1;
    int first = 0, last = -1;
    int64_t n_embd = 0, hc = 0;
    bool loaded() const { return dir != nullptr; }

    bool covers(int64_t l) const { return loaded() && l >= first && l <= last && l < (int64_t) steered.size() && steered[(size_t) l]; }
    std::vector<bool> steered;
};

const Cvec& cvec();

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err, int n_dirs = 1);

bool cvec_replicate(std::string& err);

void cvec_set_enabled(bool on);
bool cvec_enabled();

bool cvec_tables(const float** dir, const float** s, const int** on);

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream);

}
