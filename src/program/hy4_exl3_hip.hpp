#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "hy4_hip.hpp"

namespace strata::hy4 { struct TrellisLinear; }

namespace strata::hy4x {

struct DeviceLinear {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int ki = 0, nj = 0, bits = 0;
    int cb = 2;
    int frac = 0;
    int words() const { return 16 * bits + 8 * frac; }
};

class HipExl3 {
public:
    HipExl3(int device, size_t weight_bytes, size_t reserve_bytes);
    ~HipExl3();
    HipExl3(const HipExl3&) = delete;
    HipExl3& operator=(const HipExl3&) = delete;

    const DeviceLinear* upload(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                               int ki, int nj, int bits, int cb, int frac = 0);

    void gemv(const DeviceLinear& m, int out, const float* x, float* y, int tokens,
              hy4::GemvStats* stats = nullptr);

    size_t free_bytes() const;
    static bool multirow();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

struct DeviceExpert { DeviceLinear gate, up, down; };

class HipExl3Experts {
public:
    static constexpr int kDim = 1536, kExperts = 512, kLayers = 42;
    static constexpr int kMaxTokens = 8, kMaxRoutes = 8 * 16, kUploadChunk = 16;

    HipExl3Experts(int device, size_t reserve_bytes);
    ~HipExl3Experts();
    HipExl3Experts(const HipExl3Experts&) = delete;
    HipExl3Experts& operator=(const HipExl3Experts&) = delete;

    static size_t expert_bytes(const hy4::TrellisLinear& gate, const hy4::TrellisLinear& up, const hy4::TrellisLinear& down);

    static void gather_expert(uint8_t* dst, const hy4::TrellisLinear& gate, const hy4::TrellisLinear& up,
                              const hy4::TrellisLinear& down);
    void upload(int layer, const int* expert_ids, int count, const uint8_t* bytes, int bits, int frac = 0);
    void reserve_cache(size_t bytes);
    const DeviceExpert& expert(int layer, int expert) const;
    const DeviceExpert* expert_if_held(int layer, int expert) const;
    bool verify_bytes(int layer, int expert, const uint8_t* bytes);

    void begin(const DeviceExpert* routes, const int* rows, const float* x, size_t x_stride, int tokens,
               int count, float clamp);
    const float* finish();
    void finish_into(float* dst);

    void set_band8(bool on);
    bool is_band8() const;
    void set_arena_avx2_swz2(bool on);
    bool is_arena_avx2_swz2() const;

    void enqueue_device(const DeviceExpert* routes, const int* rows, const int* dst_slots,
                        const float* x_dev, size_t x_stride, int tokens, int count, float clamp,
                        float* parts_dev, void* compute_stream);

    bool is_rdna34() const;

    void enqueue_p2p(const DeviceExpert* routes, const int* rows, const int* dst_slots,
                     const float* peer_xr_dev, const uint32_t* peer_xr_seq_dev, uint32_t xr_gen,
                     const uint32_t* abort_dev,
                     int tokens, int count, float clamp,
                     uint8_t* gpu0_pkt_dev, uint32_t* gpu0_done_seq_dev, uint32_t done_gen);

    size_t free_bytes() const;
    void set_stats(hy4::GemvStats* stats);
    size_t cached_bytes() const;
    void order_fills_after(void* compute_stream);

    static constexpr int kFillRing = 16;
    void configure_slots(int layers, int slots, size_t record_bytes, int bits, int frac = 0);
    int slots() const;
    int free_slot(int layer, int limit) const;
    int fill_room() const;
    int adapt_room() const;
    double pcie_gbps() const;
    int pcie_lanes() const;
    void submit_fill(int layer, int slot, int expert, const uint8_t* record);
    int poll_fills(std::vector<std::pair<int,int>>& landed);
    void drain_fills(std::vector<std::pair<int,int>>& landed);
    int withdraw(int layer, int expert);
    bool holds(int layer, int expert) const;
    int slot_of(int layer, int expert) const;
    int owner(int layer, int slot) const;
    bool verify_slot(int layer, int slot, const uint8_t* record) const;
    uint64_t fills_submitted() const;
    int fills_in_flight() const;
    size_t fill_bytes() const;
    int device() const;
    size_t record_bytes() const;

    struct LentEntry { int layer, slot, expert; };
    uint8_t* lend_tail(int ranks, size_t* out_bytes, std::vector<LentEntry>& evicted);
    int active_slots() const;
    double restore_tail(const std::vector<LentEntry>& evicted,
                        const uint8_t* (*get_record)(void* ctx, int moe_layer, int expert), void* ctx);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}
