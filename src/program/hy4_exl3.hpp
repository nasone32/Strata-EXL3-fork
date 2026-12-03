// src/program/hy4_exl3.hpp - the Hy4 Flash EXL3 checkpoint directory, for the native runner (opt-in).
//
// A DIRECTORY where the GGUF path takes a file selects this loader: config.json (model_type
// hy_v4_flash, quant_method exl3), model.safetensors.index.json and the shards, and one
// engram.layers.<idx>.safetensors per Engram module.  The runner's arithmetic is the same; the
// loader maps the pack's tensors onto the weights it reads:
//
//   HF name (model.layers.N.)                     runner weight
//   input_layernorm.weight                        attn_norm
//   self_attn.post_proj_norm.weight               post_attention_norm
//   post_attention_layernorm.weight               ffn_norm
//   mlp.post_fc2_norm / mlp.combine_output_norm   post_ffw_norm
//   self_attn.{q_a,q_b}_proj, linear_gate, o_proj the same projections, decoded from the trellis
//   self_attn.kv_a_proj_with_mqa                  attn_kv_a_mqa (576 of 640 stored outputs)
//   self_attn.kv_b_proj                           split into attn_k_b / attn_v_b, GGUF shape
//   self_attn.compressed_indexer.*                indexer.*
//   engram_layer.{key_projs,value_proj}           engram_kv (stacked) and engram_kv_b
//   engram_layer.{norm_key,norm_query}.k          engram_gate (their product)
//   mlp.gate.weight [E,H]                         ffn_gate_inp [H,E]
//
// Every one of these was checked tensor by tensor against the split GGUF of the same model, the
// unquantized ones bit for bit and the quantized ones to their quantization error.
// `strata-hy4 <dir> --check` validates a pack on its own: every tensor, dtype, shape, bitrate and
// hash parameter this loader reads.
//
// What the loader materializes, and nothing else: norms and other small vectors as F32 copies,
// the router as F32 (the pack keeps it in F16), the Engram projections stacked, and kv_b_proj
// reconstructed once to BF16 in the GGUF's per-head shape, because the runner multiplies its key
// half transposed, which a trellis cannot serve.  The rest stays mapped where it is.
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

} // namespace strata

namespace strata::hy4x {

using namespace strata::hy4;   // Tensor, Layer, Mix, the EXL3 tensor kinds and the geometry

// True when `path` is a directory holding the text model's config and the safetensors index.
bool is_checkpoint(const std::string& path);

struct Config {
    int layers = 0, hidden = 0, hc = 0, q_rank = 0, kv_rank = 0, rope = 0, nope = 0, v = 0;
    int index_heads = 0, index_dim = 0, index_topk = 0, index_group = 0, window = 0;
    int dense_ff = 0, n_experts = 0, top = 0, latent = 0, n_shared = 0, vocab = 0;
    int engram_max_ngram = 0, engram_heads_per_ngram = 0, engram_row_dim = 0, eos_id = -1;
    float eps = 0, hc_eps = 0, hc_magnitude = 0, theta_sparse = 0, theta_sliding = 0, route_scale = 0;
    std::vector<uint8_t> sparse;         // per layer: attention reads through the compressed indexer
    std::vector<uint8_t> moe;            // per layer: latent MoE (else the one dense MLP)
    std::vector<int> heads;              // per layer: attention heads
    std::vector<float> clamp;            // per layer: routed SwiGLU clamp
    std::vector<int> engram_layers;      // Engram module -> decoder layer that reads it
};

// One Engram module: its ring table and the hash layout (what the GGUF keeps as metadata).
struct Engram {
    int layer = 0;                                       // decoder layer that reads it
    Tensor table;                                        // kExl3Ring
    std::array<uint64_t,3> multipliers{};
    std::array<uint64_t,EN> vocab_sizes{}, offsets{};
};

// A byte range of the mapping (page-aligned by the producer) to fault in for --warm-experts.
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
    // Token id -> Engram vocabulary id: the pack's lookup_table, and the pad token's entry for
    // every id past it.  An id the table does not list never maps to a different row here.
    const std::vector<uint64_t>& token_map() const;
    uint64_t pad() const;                // the pad token's Engram vocabulary id
    // Token ids that own no n-gram of their own (the pad, image and video tokens): the reference
    // adds no Engram residual at their position while they still count as context.
    const std::vector<int>& no_ngram() const;
    // For checks: expert `e` of MoE layer `il`, its three trellis linears, and any trellis linear of
    // the index by name (validated like the ones the runner loads, registered nowhere).
    struct Expert { TrellisLinear gate, up, down; };
    Expert expert(int il, int e) const;
    TrellisLinear find_linear(const std::string& name) const;

    // The runner's weights, host side (nothing is uploaded here).  Called once each, in order:
    // load_layer registers the layer's routed experts on the CPU tier when it has any.
    void load_layer(int il, Layer& l);
    void load_head(Mix& mix, Tensor& norm, Tensor& head, Tensor& embedding);
    kernels::cpu::Exl3CpuMoe& experts();

    // True when the files opened so far are exactly the audited 3.08 bpw pack (the same thirteen
    // names and byte sizes), whose known-answer values strata-hy4 --verify-exl3 carries.
    bool audited_pack() const;
    // Byte counts for the startup report.
    size_t trellis_bytes() const;        // dense EXL3 linears (what a GPU upload holds)
    size_t dense_bytes() const;          // dense BF16 matrices ditto
    size_t materialized_bytes() const;   // host copies this loader made
    // The constructor's phases and their seconds since its start ("config 0.0 s, index 1.2 s, ...").
    const std::string& timing() const;
    // Every routed expert's bytes, merged per shard and page-aligned, for --warm-experts.
    const std::vector<Span>& expert_spans() const;
    // The same tensors' byte ranges in the files, staged arena or not (for a residency report).
    const std::vector<Span>& expert_file_spans() const;

    // ---- the owned host arena (opt-in) ----
    //
    // Stage every routed expert of every MoE layer as one record in ONE owned allocation with
    // stable addresses for the checkpoint's life: the pack's native bytes, read with pread from
    // the shards, nothing requantized or pruned.  Afterwards the CPU tier reads the arena, and
    // so does every device fill; nothing reads an expert from the files again.  `release_file_pages`
    // asks the kernel to drop the page-cache pages of the staged tensors: they would be a second,
    // reclaimable copy of the arena (the shards stay mapped for everything else they hold).  The
    // arena is anonymous memory and is NOT locked: under memory pressure the kernel may swap it.
    // A machine whose MemAvailable cannot hold the arena with kArenaHeadroom to spare is refused
    // before a byte is allocated, instead of being driven into swap.  Every record is compared
    // with the mapped file bytes before the tier is redirected to it.
    static constexpr size_t kArenaHeadroom = size_t(1) << 30;
    void stage_arena(bool release_file_pages, bool enable_band8 = true);
    bool arena_staged() const;
    bool arena_band8() const;
    bool arena_avx2_swz2() const;
    // Expert `e` of MoE layer `il` as a record (expert_record_bytes() long); throws when not staged.
    const uint8_t* expert_record(int il, int e) const;
    size_t arena_bytes() const;
    // The staging line: bytes, seconds, headroom, pages released.
    const std::string& arena_report() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// One Engram row of the ring table: decode_mul1(state_i) * scale + head_bias[head][i].
void decode_ring(const Exl3Ring& ring, size_t row, float* out);

// ---- an expert's packed record: the layout of the owned arena and of the device caches ----
// Gate, up and down, each its trellis then its two scale vectors, every part rounded up to
// kRecordAlign bytes; the bytes themselves are exactly the pack's (no requantization).
constexpr size_t kRecordAlign = 256;
size_t record_align(size_t n);
// What one expert's three linears take as a record.  Throws unless all three are 1536 x 1536
// native trellises of one integer bitrate and the mul1 codebook.
size_t expert_record_bytes(const TrellisLinear& gate, const TrellisLinear& up, const TrellisLinear& down);
// Where each of the nine parts sits in a record.
struct RecordParts { size_t trellis[3], suh[3], svh[3]; size_t bytes; };
RecordParts expert_record_layout(const TrellisLinear& gate, const TrellisLinear& up, const TrellisLinear& down);
// Copy one expert's three linears into `dst` as a record (unpermuting Avx2Swz2 -> Native for GPU consumers).
void gather_expert_record(uint8_t* dst, const TrellisLinear& gate, const TrellisLinear& up,
                          const TrellisLinear& down);
// Copy an owned-arena expert record into `dst` for GPU upload/staging, unpermuting Avx2Swz2 -> Native when active.
void copy_expert_record_for_gpu(uint8_t* dst, const uint8_t* src, const RecordParts& p,
                                int ki, int nj, int bits, bool avx2_swz2);

// Output tiles per task of the chunked reconstruction below: 512 outputs, so a row is 1 KiB.
constexpr int kReconstructChunk = 32;

// The original-basis weight of a trellis linear as fp16 [in][out] (Strata's CPU reference decode),
// reconstructed in column chunks across the OpenMP threads: bit-identical to
// kernels::cpu::exl3_reconstruct_weight on the whole matrix, and many times faster on a wide one,
// whose rows the whole-matrix form strides through.  `out` holds in() * nj * 16 values.
void reconstruct(const TrellisLinear& linear, uint16_t* out);

// strata-hy4 --self-test, no checkpoint: the JSON reader, a ring packed from the format's
// definition and read back, and the kv_b split against a whole reconstruction.  False after
// printing what failed.
bool self_test();

} // namespace strata::hy4x
