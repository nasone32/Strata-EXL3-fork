#pragma once

#include <cstdint>
#include <string>

namespace strata::kernels {

#if defined(STRATA_QWEN4_35B)
inline constexpr int NG_N_EMBD = 2048;
inline constexpr int PLE_HEAD_DIM = 128;
#else
inline constexpr int NG_N_EMBD = 2560;
inline constexpr int PLE_HEAD_DIM = 160;
#endif
inline constexpr int NGRAM_SIZE = 3;
inline constexpr int HEADS_PER_NGRAM = 8;
inline constexpr int PLE_N_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM;
inline constexpr int PLE_CONV_KERNEL = 4;
inline constexpr int32_t PLE_EOS_TOKEN_ID = 248044;
inline constexpr int NG_HC = 4;
inline constexpr int NG_HC_DIM = NG_HC * NG_N_EMBD;
inline constexpr int NG_HIST = (PLE_CONV_KERNEL - 1) * NGRAM_SIZE;
inline constexpr int32_t TOKEN_NULL = -1;
inline constexpr float NG_RMS_EPS = 1e-6f;

#if defined(STRATA_QWEN4_35B)
inline constexpr uint64_t PLE_TABLE_ROWS = 160003584ull;
#else
inline constexpr uint64_t PLE_TABLE_ROWS = 320001536ull;
#endif
inline constexpr int PLE_ROW_BYTES = (PLE_HEAD_DIM / 32) * 18;
inline constexpr int PLE_ROW_BYTES_FP8 = PLE_HEAD_DIM;
inline constexpr int PLE_ROW_BYTES_Q5_1 = (PLE_HEAD_DIM / 32) * 24;
inline constexpr int PLE_ROW_BYTES_Q8_0 = (PLE_HEAD_DIM / 32) * 34;
inline constexpr int PLE_ROW_BYTES_BF16 = PLE_HEAD_DIM * 2;
inline constexpr int PLE_ROW_BYTES_EXL3_MAX = 2 * (1 + PLE_HEAD_DIM * 8 / 16);
inline constexpr int PLE_ROW_BYTES_MAX = PLE_ROW_BYTES_BF16;

enum class PleFormat : uint8_t { IQ4_NL, Q5_0, F8_E4M3, Q5_1, Q8_0, Q4_0, BF16 };

struct PleFormatInfo {
    PleFormat id;
    const char* name;
    const char* gguf_type;
    uint32_t row_bytes;
    bool needs_scale;
    void (*dequant)(const uint8_t* row, float scale, float* out160);
};

const PleFormatInfo* ple_formats();
int ple_format_count();
const PleFormatInfo& ple_format_info(PleFormat f);
const PleFormatInfo* ple_format_for_type(const char* gguf_type_name);
std::string ple_format_list();

struct PleConsts {
    uint64_t mult[NGRAM_SIZE];
    uint64_t vocab[PLE_N_HEADS];
    uint64_t offset[PLE_N_HEADS];
};
PleConsts ple_artifact_consts();

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n);

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out);

int iq4nl_code(int code);

void iq4nl_dequant_row(const uint8_t* row, float* out160);

void fp8_e4m3_dequant_row(const uint8_t* row, float scale, float* out160);

void bf16_dequant_row(const uint8_t* row, float* out160);

enum class PleIo { Direct, Mmap };

struct PleIoOptions {
    PleIo mode = PleIo::Direct;
    uint32_t max_inflight = 256;
    uint64_t cache_rows = 1u << 20;
    bool io_thread = true;
    bool lock = false;
    double keepalive_ms = 0;
    double keepalive_window_s = 60;
};

class PleTable {
public:
    PleTable();
    ~PleTable();
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;

    bool open(const std::string& gguf_path, std::string& err, const PleIoOptions& io);

    bool open_exl3(const std::string& safetensors_path, std::string& err, const PleIoOptions& io);

    bool issue(const uint32_t* rows16);
    bool collect(float* out2560, std::string& err);
    void prefetch_rows(const uint32_t* rows16);
    void wait_prefetches();
    bool gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err);

    void set_injected_delay_us(double us);

    bool open(const std::string& gguf_path, std::string& err);
    void close();
    bool is_open() const;
    bool locked() const;
    uint64_t rows() const;
    const char* format() const;

    void gather(const uint32_t* rows16, float* out2560) const;

    void read_row(uint32_t row, float* out160) const;

    uint64_t bytes_read() const;

    std::string io_report() const;
    PleIo mode() const;
    const PleConsts& consts() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

void ple_prefetch_enable(bool on);
bool ple_prefetch_enabled();

}
