// src/program/hy4_dfly.hpp - the official Hy4 Flash DFly2 speculative drafter, CPU/reference edition.
//
// DFly2 is the 5-layer drafter bundled with Tencent Hy4 Flash ("a built-in 5-layer drafter, DFly2
// (0.85B parameters), reuses the target model's KV cache and sparse indices", tencent/Hy4-flash model
// card).  This file is a faithful, standalone CPU transcription of the official implementation - the
// SGLang hy4_flash_squash branch (PR #51159): python/sglang/srt/models/hunyuan_v4_flash_dfly.py,
// speculative/dfly_utils.py, dfly_worker_v2.py, configs/hy_v4_flash.py, over the Tencent BF16
// checkpoint - with every tensor shape checked against the real header of the official sidecar shard
// model-00148-of-00148.safetensors (87 BF16 tensors, 1,691,383,434 bytes; the DFly weights are the
// only tensors in that shard).
//
// The block, exactly as propose() runs it upstream (bs = 1 here):
//
//   block       [anchor, mask x (width-1)] at positions pos0 .. pos0+width-1; slot 0 only is fused
//               with the target's last accepted hidden (slot0 mtp_fusion, dfly_mtp_fusion="slot0"):
//               embeds[0] += gate * eh_proj(cat(enorm(embeds[0]), hnorm(target_hidden)))
//   5 layers    pre-norm residual decoder layers; per layer:
//                 rms -> gated MLA (q_a 3072->1024, q_a_norm, q_b 1024->8192 = 32 heads x (192+64),
//                 kv_a 3072->576 = 512 latent + 64 rope, kv_a_norm, absorbed kv_b 512->14336,
//                 output gate sigmoid on the per-head values, o_proj 8192->3072, post_proj_norm)
//                 over the target's latent KV rows selected by the target's own sparse indexer at
//                 target layer 25+4*i PLUS the block's own causal rows 0..j (kept local here)
//                 rms -> dense SwiGLU MLP (3072 -> 9216 -> 3072)
//   tail        final_norm, then width-1 greedy steps left to right: hidden_correction
//               (norms + SwiGLU 6144 -> 3072 -> 3072) of row step+1 and the previous pick's
//               embedding, then argmax over the target's own head (callback)
//
// The drafter holds NO cross-round state: every round re-drafts the block from the anchor, so a
// rejected draft leaves nothing to roll back (upstream keeps the block's keys outside the ring for
// the same reason).  All continuity lives in the caller's target state: the last accepted hidden,
// and the selected target latent KV rows.
//
// Layer residual scheme (HYV4FlashDFlyLayer.forward, exactly): with A the incoming hidden and B the
// returned residual, s = A + B; x = input_layernorm(s) feeds ONLY attention (and its output gate);
// B = s + attention(o_proj, post_proj_norm applied); A = MLP(post_attention_layernorm(B)); the
// block ends with final_norm(A + B).  The residual skip is the RAW pre-norm sum s - never the
// normed input (a subtle point this implementation once got wrong; the fixture mutation-tests it).
//
// The target hidden contract (dfly_worker_v2.py's tap): target_hidden is the target's
// post-final-norm hidden of the row whose head prediction became the anchor token - at verify, the
// bonus row (source row num_correct_drafts of the FULL hidden capture; at prefill, the LAST row's
// capture) - i.e., exactly the hidden the target's own head consumed for that row.
//
// Numerics: f32 activations and accumulation end to end; the BF16 checkpoint is widened per value
// exactly once (bit shift), rope angles are reduced in double.  Upstream runs the same math in BF16
// tensor cores, so outputs can drift by rounding - accepted for this reference.
//
// Two weight sources, one arithmetic (hy4_dfly.cpp):
//   load()       the BF16 sidecar shard above, mmap'd and read where it lies;
//   load_exl3()  the same DFly2 tensors as the EXL3 checkpoint DIRECTORY stores them
//                (model.dfly_layers.* in the safetensors index: 49 mul1 trellis linears plus the
//                BF16 norm, sink and gate vectors; hy4_dfly_exl3.hpp).  The trellis linears are
//                reconstructed ONCE at load into a bounded host arena of fp16 original-basis
//                weights, bit for bit the kernels::cpu::exl3_reconstruct_weight definition of
//                them, and the block arithmetic then runs unchanged over that arena.  Nothing is
//                written to disk and the checkpoint is only read.  Needs STRATA_HY4_EXL3.
// The TargetIO callbacks and the LayerKV contract are identical for both: the target keeps owning
// its embedding, its head and its selected latent KV rows.
#pragma once

#include <cstdint>
#include <string>

namespace strata::hy4dfly {

// The official geometry (tencent/Hy4-flash config.json + the sidecar header; see hy4_dfly.cpp).
inline constexpr int kHidden = 3072;   ///< hidden_size
inline constexpr int kLayers = 5;      ///< dfly_num_hidden_layers
inline constexpr int kHeads = 32;      ///< num_attention_heads (the target's sparse layers)
inline constexpr int kQLora = 1024;    ///< q_lora_rank
inline constexpr int kNope = 192;      ///< qk_nope_head_dim
inline constexpr int kRope = 64;       ///< qk_rope_head_dim
inline constexpr int kVLora = 512;     ///< kv_lora_rank
inline constexpr int kV = 256;         ///< v_head_dim
inline constexpr int kLatent = kVLora + kRope;  ///< 576: one cached target latent KV row
inline constexpr int kQHead = kNope + kRope;    ///< 256: one head of q_b output
inline constexpr int kHeadsV = kHeads * kV;     ///< 8192: the o_proj / linear_gate width
inline constexpr int kFfn = 9216;      ///< draft MLP intermediate size (checkpoint: gate/up [9216,3072])
inline constexpr int kCorrection = kHidden;  ///< hidden_correction width (checkpoint: down [3072,3072])
inline constexpr int kVocab = 120832;  ///< vocab_size
inline constexpr int kMaskToken = 120009;     ///< dfly_mask_token_id
inline constexpr int kTargetTopk = 2048;      ///< dfly_target_index_topk == index_topk
inline constexpr int kMinBlock = 2;   ///< parse_dfly_config: "DFly requires a draft block of 2..17 tokens"
inline constexpr int kMaxBlock = 17;
inline constexpr float kEps = 1e-5f;  ///< rms_norm_eps
inline constexpr float kTheta = 1e7f;  ///< rope_parameters.deepseek_sparse_attention.rope_theta
/// dfly_target_kv_layers == dfly_target_index_layer; the draft layer i attaches to target layer
/// kTargetLayers[i] (RadixAttention addresses that layer's KV pages upstream).
inline constexpr int kTargetLayers[kLayers] = {25, 29, 33, 37, 41};

/// The target side, as the drafter needs it.  Both callbacks stay the caller's: the drafter never
/// copies or re-formats the target's tables (upstream binds the target's embed_tokens and lm_head
/// the same way, bind_target()).
struct TargetIO {
    /// ctx is passed back untouched (engine handle).
    void* ctx = nullptr;
    /// Write the target's token embedding of `token` (3072 f32) to out.  Called for the anchor,
    /// the mask rows and each greedy step's previous pick - 2*(width-1)+1 calls per round.
    void (*embed)(void* ctx, int64_t token, float* out) = nullptr;
    /// Greedy head: return argmax_token(hidden @ head^T) over the whole vocabulary for the 3072
    /// f32 hidden; width-1 calls per round.  Ties resolve to the lowest index (torch's argmax).
    int64_t (*greedy)(void* ctx, const float* hidden) = nullptr;
};

/// One draft layer's view of the target's selected latent KV (what build_draft_topk selects
/// upstream): `count` rows gathered at the target indexer's chosen indices for the last committed
/// row, each row exactly as the target cached it - the kv_a_layernorm-ed 512-dim latent followed by
/// the roped 64-dim key tail.  count may be < kTargetTopk (the target pads its selection with -1;
/// the valid entries come first there and are simply absent here).
struct LayerKV {
    const float* rows = nullptr;  ///< [count][kLatent] f32
    int count = 0;                ///< 0..kTargetTopk
};

/// One draft round.  All pointers are read only inside propose() and may be freed after.
struct DraftInputs {
    int64_t anchor_token = 0;   ///< the bonus/last-accepted token; block slot 0
    int64_t pos0 = 0;           ///< the anchor's absolute position (== tokens committed before it)
    const float* target_hidden = nullptr;  ///< [kHidden] the target's post-final-norm hidden of the
                                           ///< row whose head prediction became anchor_token (the
                                           ///< bonus row's FULL-capture entry at verify, the LAST
                                           ///< row's at prefill - see the capture contract above)
    LayerKV kv[kLayers];        ///< per draft layer i: rows from target layer kTargetLayers[i]
};

class Drafter {
public:
    struct Options {
        /// Tokens per block including the anchor (upstream: speculative_num_draft_tokens, which
        /// parse_dfly_config requires to equal the DFly block size, 2..17).  4 => 3 drafts/round.
        int block = 4;
        /// The mask token that fills block slots 1.. (dfly_mask_token_id).
        int64_t mask_token = kMaskToken;
        /// 0: OpenMP's default; N>=1: use N threads.  Results are thread-count independent.
        int threads = 0;
        /// Opt-in HIP accelerator for the batched projections (hy4_dfly_hip.*): the device
        /// ordinal to upload the 26 major BF16 matrices to once (~1.49 GiB + bounded scratch),
        /// or -1 (default) for the CPU reference path.  There is no silent fallback: a setup
        /// failure (including insufficient free VRAM) fails load() with the reason, and a
        /// runtime accelerator error fails propose().  Needs a build with STRATA_HY4_DFLY_HIP.
        int hip_device = -1;
        /// Free VRAM that must REMAIN after the accelerator's upload (MiB; conservative default).
        int hip_vram_reserve_mib = 2048;
        /// load_exl3() only: refuse when the fp16 reconstruction would need more host bytes than
        /// this (0, the default: no limit beyond the format's own bound, 2 bytes per stored weight
        /// of the 49 validated linears - 1,693,188,096 for the official geometry).
        uint64_t max_reconstructed_bytes = 0;
    };

    Drafter();
    explicit Drafter(const Options& options);
    ~Drafter();  // defined in hy4_dfly.cpp: keeps Impl out of every includer
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;
    Drafter(Drafter&&) = delete;
    Drafter& operator=(Drafter&&) = delete;

    /// Maps the sidecar shard (POSIX; the safetensors reader is mmap-based) and widens the small
    /// tensors.  `path` is the official DFly2 shard, model-00148-of-00148.safetensors; every tensor
    /// name, dtype and shape is validated against the official header, so a wrong file is refused.
    bool load(const std::string& path, std::string& err);

    /// The DFly2 weights bundled in the Hy4 Flash EXL3 checkpoint DIRECTORY `dir` (the target
    /// model's own directory: config.json, model.safetensors.index.json and the shards).
    /// Reads config.json's dfly_* and text geometry against the constants above and the pack's
    /// quantization_config, validates every model.dfly_layers.* tensor (name, dtype, shape,
    /// bitrate, the mul1 marker) against the official layout, reconstructs the 49 trellis linears
    /// into the host arena and releases the mapping: after a successful call nothing but the
    /// arena is held.  A wrong or foreign checkpoint is refused with the reason, never approximated.
    /// Same Options as load(); Options::hip_device >= 0 is refused (the HIP projections upload
    /// BF16 rows).  Without STRATA_HY4_EXL3 this always fails with a message saying so.
    bool load_exl3(const std::string& dir, std::string& err);

    /// A directory goes to load_exl3(), anything else to load(): what `--draft PATH` calls.
    bool load_auto(const std::string& path, std::string& err);

    /// One round: proposes block-1 greedy draft tokens (positions pos0+1 .. pos0+block-1) into
    /// out_drafts.  Stateless across rounds.
    bool propose(const DraftInputs& in, const TargetIO& io, int64_t* out_drafts, std::string& err) const;
    bool propose_width(const DraftInputs& in, const TargetIO& io, int width, int64_t* out_drafts,
                       std::string& err) const;

    /// What the drafter loaded.
    enum class Source { none = 0, sidecar_bf16 = 1, checkpoint_exl3 = 2 };
    Source source() const;
    /// One line for a startup log: the source and its byte counts.
    std::string describe() const;
    int block() const { return block_; }
    bool loaded() const { return loaded_; }
    /// The drafter's own weights as stored: the sidecar's file size, or the payload bytes of the
    /// DFly2 tensors the checkpoint holds.
    uint64_t weight_bytes() const;
    /// Host bytes of the reconstructed fp16 arena (0 for the sidecar).
    uint64_t reconstructed_bytes() const;
    /// True when the opt-in HIP accelerator was set up (Options::hip_device >= 0) and propose()
    /// is using it.  Never true without an explicit request; the CPU reference never falls back.
    bool hip_active() const;
    /// Device-resident weight bytes of the accelerator (0 on the CPU path).
    uint64_t hip_weight_bytes() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;  // owned; the definition lives in hy4_dfly.cpp
    Options options_;
    int block_ = 0;
    bool loaded_ = false;
};

// Fixture hook (tools/tests/hy4_dfly_exl3), no checkpoint needed: the 16-bit widening kernels
// against scalar arithmetic (every BF16 and fp16 bit pattern, the vector lanes included, against
// strata::kernels::f32_from_f16 / f32_from_bf16, which share no code with them) and the batched
// product against one row at a time for both kinds.  In an EXL3 build also the reconstruction's
// float->fp16 rounding against kernels::f16_from_f32 over the fp16 midpoints.  True when all of it
// agrees; `report` (optional) collects one line per check.
bool numeric_selftest(std::string* report = nullptr);

}  // namespace strata::hy4dfly
