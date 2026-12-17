#pragma once

#include "hy4_weights.hpp"

#include "strata/kernels/cpu/exl3_moe.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata {

class Exl3Model;
class SafetensorsFile;

}

namespace strata::hy4x {

using namespace strata::hy4;

bool is_checkpoint(const std::string& path);

struct Config {
    int layers = 0, hidden = 0, hc = 0, q_rank = 0, kv_rank = 0, rope = 0, nope = 0, v = 0;
    int index_heads = 0, index_dim = 0, index_topk = 0, index_group = 0, window = 0;
    int dense_ff = 0, n_experts = 0, top = 0, latent = 0, n_shared = 0, vocab = 0;
    int engram_max_ngram = 0, engram_heads_per_ngram = 0, engram_row_dim = 0, eos_id = -1;
    float eps = 0, hc_eps = 0, hc_magnitude = 0, theta_sparse = 0, theta_sliding = 0, route_scale = 0;
    std::vector<uint8_t> sparse;
    std::vector<uint8_t> moe;
    std::vector<int> heads;
    std::vector<float> clamp;
    std::vector<int> engram_layers;
};

struct Engram {
    int layer = 0;
    Tensor table;
    std::array<uint64_t,3> multipliers{};
    std::array<uint64_t,EN> vocab_sizes{}, offsets{};
};

struct Span {
    const void* data = nullptr;
    size_t bytes = 0;
};

class Checkpoint {
public:
    explicit Checkpoint(const std::string& dir);
    ~Checkpoint();
    Checkpoint(const Checkpoint&) = delete;
    Checkpoint& operator=(const Checkpoint&) = delete;

    const Config& config() const;
    const std::vector<Engram>& engram() const;
    const std::vector<uint64_t>& token_map() const;
    uint64_t pad() const;
    const std::vector<int>& no_ngram() const;
    struct Expert { TrellisLinear gate, up, down; };
    Expert expert(int il, int e) const;
    TrellisLinear find_linear(const std::string& name) const;

    void load_layer(int il, Layer& l);
    void load_head(Mix& mix, Tensor& norm, Tensor& head, Tensor& embedding);
    kernels::cpu::Exl3CpuMoe& experts();

    bool audited_pack() const;
    size_t trellis_bytes() const;
    size_t dense_bytes() const;
    size_t materialized_bytes() const;
    const std::string& timing() const;
    const std::vector<Span>& expert_spans() const;
    const std::vector<Span>& expert_file_spans() const;

    static constexpr size_t kArenaHeadroom = size_t(1) << 30;
    void stage_arena(bool release_file_pages, bool enable_band8 = true);
    bool arena_staged() const;
    bool arena_band8() const;
    bool arena_avx2_swz2() const;
    const uint8_t* expert_record(int il, int e) const;
    size_t arena_bytes() const;
    const std::string& arena_report() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

void decode_ring(const Exl3Ring& ring, size_t row, float* out);

constexpr size_t kRecordAlign = 256;
size_t record_align(size_t n);
size_t expert_record_bytes(const TrellisLinear& gate, const TrellisLinear& up, const TrellisLinear& down);
struct RecordParts { size_t trellis[3], suh[3], svh[3]; size_t bytes; };
RecordParts expert_record_layout(const TrellisLinear& gate, const TrellisLinear& up, const TrellisLinear& down);
void gather_expert_record(uint8_t* dst, const TrellisLinear& gate, const TrellisLinear& up,
                          const TrellisLinear& down);
void copy_expert_record_for_gpu(uint8_t* dst, const uint8_t* src, const RecordParts& p,
                                int ki, int nj, int bits, bool avx2_swz2);

constexpr int kReconstructChunk = 32;

void reconstruct(const TrellisLinear& linear, uint16_t* out);

bool self_test();

}
