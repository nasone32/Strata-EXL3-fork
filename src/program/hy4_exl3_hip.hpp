// GPU side of the Hy4 EXL3 checkpoint path (STRATA_HY4_EXL3 with HIP): the dense trellis projections
// of the pack, device-resident, through Strata's EXL3 kernels (src/kernels/cuda/exl3.cu).
//
// The weights stay exactly as the pack stores them: the trellis and its two scale vectors are
// copied to the device and decoded there on every product.  Nothing is reconstructed or requantized
// at load.  Each gemv() is one round trip (activation up, kernels, result down, one sync), the
// shape the GGUF path's dense projections have.  Uploading keeps a VRAM reserve the caller names.
//
// The second half (HipExl3Experts, below) is the routed-expert cache of the same pack: hot experts
// of each MoE layer, native trellis, on a main or a peer device, and the kernels that run their
// clamped FFN chain there.  Its scratch is the object's own per device, and it calls nothing in
// exl3.cu, whose single-matrix workspaces belong to one device for the life of the process.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "hy4_hip.hpp"

namespace strata::hy4 { struct TrellisLinear; }

namespace strata::hy4x {

// One uploaded linear; the pointers are device memory owned by the HipExl3 that uploaded it.
struct DeviceLinear {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int ki = 0, nj = 0, bits = 0;
    int cb = 2;        // codebook (0 3inst, 1 mcg, 2 mul1), from the pack's marker tensor
    int frac = 0;
    int words() const { return 16 * bits + 8 * frac; }
};

class HipExl3 {
public:
    // The constructor checks that `weight_bytes` (everything about to be uploaded) fits next to
    // `reserve_bytes`, the scratch below and the kernels' own workspaces; upload() re-checks the
    // reserve before every allocation.
    HipExl3(int device, size_t weight_bytes, size_t reserve_bytes);
    ~HipExl3();
    HipExl3(const HipExl3&) = delete;
    HipExl3& operator=(const HipExl3&) = delete;

    // Copy one linear's trellis [ki, nj, 16*bits] and scales to the device.  The returned
    // descriptor stays valid for the object's life.  The multi-row workspace for this shape is
    // grown here as well, so no later product allocates.
    const DeviceLinear* upload(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                               int ki, int nj, int bits, int cb, int frac = 0);

    // y[t * out + o] = sum_i W[o][i] x[t * (ki*16) + i] for every o < out and `tokens` rows
    // (1..8).  `out` may cut the pack's padded tail (a projection stored with 640 outputs for 576).
    // Row t of a multi-row call equals the same row through a one-row call, bit for bit (the
    // kernel's contract; the model check in hy4.cpp holds it on real tensors).
    void gemv(const DeviceLinear& m, int out, const float* x, float* y, int tokens,
              hy4::GemvStats* stats = nullptr);

    size_t free_bytes() const;
    // True when this build has the gfx11 row-tiled kernel (fp32 in and out); false means the
    // scalar pipeline, which rounds the activation and the result to fp16.
    static bool multirow();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// ---- routed experts of the checkpoint, cached on one device (opt-in) ----
//
// Strata's shared EXL3 MoE kernels run the whole FFN chain with the plain silu(g) * u and round
// every stage to fp16, and their single-matrix GEMVs keep process-global scratch on one device;
// Hy4's routed experts clamp the SwiGLU, and a peer card needs scratch of its own.  So the cached
// experts run through the kernels below: the trellis decode, the 128-point Hadamards and the
// per-thread accumulation follow the shared scalar batched kernels (exl3.cu's GEMV_T = 4 and its
// tile permutation), the FFN chain stays fp32 from the activation to the row, and the clamp is the
// CPU tier's.  EVERY buffer is the object's own, allocated on its device after selecting it:
// weights, scratch, pinned staging.  Nothing is shared with another device or with the dense
// GEMV's global workspaces, so a main and a peer object run concurrently.
// One cached expert: its three trellis linears inside the device block that holds them.
struct DeviceExpert { DeviceLinear gate, up, down; };

class HipExl3Experts {
public:
    // The geometry of the Hy4 routed experts this is written for (hy4::F, E, NL).
    static constexpr int kDim = 1536, kExperts = 512, kLayers = 42;
    // A chain serves the routes of one layer over one tile of tokens: Top per token.
    static constexpr int kMaxTokens = 8, kMaxRoutes = 8 * 16, kUploadChunk = 16;

    // `reserve_bytes` is what every allocation here leaves free on the device, the scratch below
    // included; reserve_cache() and every upload of an unreserved cache re-check it.
    HipExl3Experts(int device, size_t reserve_bytes);
    ~HipExl3Experts();
    HipExl3Experts(const HipExl3Experts&) = delete;
    HipExl3Experts& operator=(const HipExl3Experts&) = delete;

    // What one expert's three linears take on the device, every part 256-byte aligned.  Throws unless
    // all three are kDim x kDim native trellises of one integer bitrate and the mul1 codebook.
    static size_t expert_bytes(const hy4::TrellisLinear& gate, const hy4::TrellisLinear& up, const hy4::TrellisLinear& down);

    // One expert's record as the device holds it: gate, up and down, each its trellis then its two
    // scale vectors, every part 256-byte aligned; expert_bytes() long.
    static void gather_expert(uint8_t* dst, const hy4::TrellisLinear& gate, const hy4::TrellisLinear& up,
                              const hy4::TrellisLinear& down);
    // Copy `count` (1..kUploadChunk) cached experts of MoE layer `layer` to the device:
    // `bytes` holds their gathered records back to back, each exactly as the pack stores it, and
    // `bits` is their bitrate (every record a kDim x kDim trellis at that integer rate).
    void upload(int layer, const int* expert_ids, int count, const uint8_t* bytes, int bits, int frac = 0);
    // One device block for the whole cache, `bytes` long, for the uploads that follow: the reserve
    // is checked once, here, and the device is not asked for an allocation per upload.  The uploads
    // fill it in order.
    void reserve_cache(size_t bytes);
    // The uploaded linears of a cached expert (throws when it is not cached).
    const DeviceExpert& expert(int layer, int expert) const;
    // Pointer to the uploaded linears when cached and ready, else nullptr (for fast prefill CSR build).
    const DeviceExpert* expert_if_held(int layer, int expert) const;
    // True when the device's copy of a cached expert is byte for byte `bytes`, its gathered record.
    bool verify_bytes(int layer, int expert, const uint8_t* bytes);

    // The FFN chain of `count` routes, each its own expert and token row: for route r,
    // row[r] of x (x_stride floats per token row), out[r] = down(swiglu(gate(x), up(x))) with the
    // layer's clamp (clamp > 0: silu(min(clamp, g)) * clamp(u, -clamp, clamp); else silu(g) * u).
    // Unweighted fp32 rows.  begin() stages and enqueues everything and returns; finish() waits.
    // A route's row is bit for bit the same whatever other routes, order or token count share the
    // call with it (the model's checks hold it).
    void begin(const DeviceExpert* routes, const int* rows, const float* x, size_t x_stride, int tokens,
               int count, float clamp);
    // The `count` rows of the last begin(), valid until the next one.
    const float* finish();
    // Same as finish(), unpacking directly into caller-supplied `dst` [count][kDim] to avoid a copy.
    void finish_into(float* dst);

    // Enable Band-8 tile layout addressing (`(((nt/8)*ki + kt)*8 + nt%8)*P`) for all uploaded/staged
    // experts on this cache (must match the layout of records passed to upload / submit_fill / enqueue_device).
    void set_band8(bool on);
    bool is_band8() const;
    // When the host RAM arena holds `Avx2Swz2` records (AVX2-only CPUs), `submit_fill` and `restore_tail`
    // unpermute records back to Native on the fly while copying into pinned DMA staging.
    void set_arena_avx2_swz2(bool on);
    bool is_arena_avx2_swz2() const;

    // Enqueue a device-resident chain onto `compute_stream` (hipStream_t): reads `x_dev` directly on
    // this device and scatters unweighted FP32 rows to `parts_dev + dst_slots[r] * kDim` on this device,
    // with zero activation H2D or output D2H copies.
    void enqueue_device(const DeviceExpert* routes, const int* rows, const int* dst_slots,
                        const float* x_dev, size_t x_stride, int tokens, int count, float clamp,
                        float* parts_dev, void* compute_stream);

    bool is_rdna34() const;

    // Enqueue a peer P2P chain on this device's stream: waits on `peer_xr_seq_dev == xr_gen` in local
    // uncached VRAM, reads `peer_xr_dev` from local VRAM, writes scaled FP16 rows + `dst_slots` directly
    // into `gpu0_pkt_dev` via BAR1 posted writes, and signals `gpu0_done_seq_dev = done_gen` in GPU 0
    // uncached VRAM with zero host blocking.
    void enqueue_p2p(const DeviceExpert* routes, const int* rows, const int* dst_slots,
                     const float* peer_xr_dev, const uint32_t* peer_xr_seq_dev, uint32_t xr_gen,
                     const uint32_t* abort_dev,
                     int tokens, int count, float clamp,
                     uint8_t* gpu0_pkt_dev, uint32_t* gpu0_done_seq_dev, uint32_t done_gen);

    size_t free_bytes() const;
    void set_stats(hy4::GemvStats* stats);
    // Device bytes of the cached experts so far.
    size_t cached_bytes() const;
    // Every fill submitted after this call waits for the work already enqueued on `compute_stream`
    // (hipStream_t): a device chain enqueued with enqueue_device() may still be reading the cache
    // while the host goes on, and a replacement must not overwrite a slot under it.
    void order_fills_after(void* compute_stream);

    // ---- runtime placement: slots and asynchronous fills (opt-in) ----
    //
    // The cache as `slots` records per layer of one reserved block: slot s of layer l at
    // ((l * slots) + s) records.  Layers are the caller's indices 0..layers-1 (the runner passes its
    // MoE-layer index).  upload() fills a layer's empty slots in order (the static preload puts rank
    // i into slot i).  A fill copies one record into an empty slot on a stream of its own and
    // returns at once: expert() names the expert only after poll_fills() has seen the copy land, and
    // a withdrawn slot is never named again.  A slot is written only while no chain can name it, so
    // a fill never races the chain kernels; results still come back through the pinned host buffer.
    static constexpr int kFillRing = 16;   // records in flight at most, each a pinned staging slot
    // Call after reserve_cache(): the block must hold layers * slots records of `bits` bitrate each.
    void configure_slots(int layers, int slots, size_t record_bytes, int bits, int frac = 0);
    int slots() const;
    // The lowest empty slot of `layer` below `limit`, or -1.
    int free_slot(int layer, int limit) const;
    // Staging slots free for submit_fill() right now (0..kFillRing).
    int fill_room() const;
    // Link-aware in-flight fill room so background H2D fills finish inside the draft window
    // without saturating narrow (e.g. chipset PCIe x4) links during verify/decode.
    int adapt_room() const;
    double pcie_gbps() const;
    int pcie_lanes() const;
    // Begin filling empty `slot` of `layer` with `expert`'s record.  Never waits.  submit_fill(),
    // withdraw(), poll_fills() and a second begin() are refused while a chain is in flight: a fill
    // writes the block a chain may be reading.  finish() is the only thing that ends a chain.
    void submit_fill(int layer, int slot, int expert, const uint8_t* record);
    // Publish every fill whose copy has landed - (layer, expert) pairs are appended to `landed` -
    // and never waits; returns how many landed.  Refused while a chain is in flight.
    int poll_fills(std::vector<std::pair<int,int>>& landed);
    // Wait for every fill in flight and publish it: the quiet cache a readback needs.
    void drain_fills(std::vector<std::pair<int,int>>& landed);
    // Forget a resident expert: its slot is empty from now on.  Returns the slot, or -1.
    int withdraw(int layer, int expert);
    bool holds(int layer, int expert) const;
    int slot_of(int layer, int expert) const;   // -1 when not held
    int owner(int layer, int slot) const;       // the expert a READY slot holds, else -1
    // True when the device's copy of the slot is byte for byte `record`.
    bool verify_slot(int layer, int slot, const uint8_t* record) const;
    uint64_t fills_submitted() const;
    int fills_in_flight() const;
    size_t fill_bytes() const;
    int device() const;
    size_t record_bytes() const;

    // ---- rank-major tail lending for batched prefill workspace ----
    // Slots are stored rank-major: ((slot * layers) + layer) * record_bytes, so the last `ranks`
    // slots [slots - ranks, slots) across all MoE layers form a single contiguous device block of
    // `ranks * layers * record_bytes` bytes (~104.5 MiB per rank).
    struct LentEntry { int layer, slot, expert; };
    uint8_t* lend_tail(int ranks, size_t* out_bytes, std::vector<LentEntry>& evicted);
    int active_slots() const;
    // Restore lent slots via the 16-slot pinned staging ring (never pageable hipMemcpyAsync) and
    // return elapsed restore wall time in milliseconds.
    double restore_tail(const std::vector<LentEntry>& evicted,
                        const uint8_t* (*get_record)(void* ctx, int moe_layer, int expert), void* ctx);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace strata::hy4x
