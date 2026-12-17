#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::mimo {
int run_verify_logits(const char* exl3_dir, const std::vector<int>& widths,
                      std::vector<float>& logits, std::string& error,
                      bool calibrate_t1 = false, bool* small_m_enabled = nullptr);
int run_greedy_dflash(const char* exl3_dir, const char* draft_dir, int proposals, const int32_t* prompt,
                      int64_t n_prompt, int n_gen, int64_t ctx, int chunk,
                      std::vector<int32_t>& out, std::string& error);

int run(int argc, char** argv);

int run_greedy(const char* exl3_dir, const int32_t* prompt, int64_t n_prompt, int n_gen, int64_t ctx, int chunk,
               std::vector<int32_t>& out, std::string& err);

}
