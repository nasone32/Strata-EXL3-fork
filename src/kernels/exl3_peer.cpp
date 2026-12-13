// src/kernels/exl3_peer.cpp - see include/strata/kernels/exl3_peer.hpp for the API contract.
#include "strata/kernels/exl3_peer.hpp"

#include <atomic>

#include "strata/core/exl3_flags.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/cpu/f16_convert.hpp"
#include "strata/kernels/exl3_route_plan.hpp"

#include <cuda_runtime.h>

#include <array>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <utility>

namespace strata::kernels {

namespace {

/// Checked device switch; the caller restores its own device best-effort afterwards.
bool switch_to(int dev) { return cudaSetDevice(dev) == cudaSuccess; }

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("exl3 peer: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

bool mul_ok(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

bool add_ok(size_t a, size_t b, size_t* out) {
    if (a > SIZE_MAX - b) return false;
    *out = a + b;
    return true;
}

bool layout(const Exl3Peer::Entry& e, int n, int hidden, std::array<size_t, 9>& bytes) {
    const Exl3Mat mats[] = {e.g, e.u, e.d};
    if (e.layer < 0 || e.expert < 0) return false;
    for (int p = 0; p < 3; ++p) {
        const auto& m = mats[p];
        if (!m.trellis || !m.suh || !m.svh || m.ki <= 0 || m.nj <= 0 ||
            m.ki > INT32_MAX/16 || m.nj > INT32_MAX/16 || m.ki % 8 || m.nj % 8 ||
            m.bits < 1 || m.bits > 8 || (m.bits == 8 && m.frac != 0) || m.cb < 0 || m.cb > 2) return false;
        size_t tiles = 0;
        if (!mul_ok((size_t) m.ki, (size_t) m.nj, &tiles) ||
            !mul_ok(tiles, (size_t) (2 * m.words()), &bytes[p*3])) return false;
        bytes[p*3+1] = (size_t) m.ki * 32;
        bytes[p*3+2] = (size_t) m.nj * 32;
        for (int q = 0; q < 3; ++q) if (bytes[p*3+q] > ((size_t) 1 << 32)) return false;
    }
    return e.g.ki*16 == n && e.g.nj*16 == hidden && e.u.ki == e.g.ki &&
           e.u.nj == e.g.nj && e.d.ki == e.g.nj && e.d.nj == e.g.ki;
}

struct PackedPlan {
    size_t x, indices, gate, up, down, first, rows, bytes;
    PackedPlan(int tokens, int n, int routes, int groups) {
        size_t at = 0;
        auto take = [&](size_t bytes) { const size_t offset = at; at = (at + bytes + 255) & ~(size_t)255; return offset; };
        x = take((size_t)tokens * n * sizeof(float));
        indices = take((size_t)routes * sizeof(int));
        gate = take((size_t)groups * sizeof(Exl3Mat));
        up = take((size_t)groups * sizeof(Exl3Mat));
        down = take((size_t)groups * sizeof(Exl3Mat));
        first = take((size_t)groups * sizeof(int));
        rows = take((size_t)groups * sizeof(int));
        this->bytes = at;
    }
};

}  // namespace

struct Exl3Peer::Impl {
    int device = -1;
    int n_embd = 0;
    int hidden = 0;
    int max_tokens = 0, max_k = 0;
    int64_t max_routes = 0;
    bool failed = false;
    bool pending = false;
    bool deferred = false;
    int64_t launches = 0, rows = 0, enqueues = 0;
    int pending_rows = 0;
    bool profile_finish = false;
    bool vector_convert = false;
    int multirow = 0;
    bool singleton_grouped = false;
    bool pf_f16 = false;
    // STRATA_EXL3_PEER_MULTIROW_FRAC=1 (default off): admit half-integer-K (frac) experts into
    // the grouped arm.  The grouped RDNA twin decodes the TESTED frac configurations (K2/K2.5
    // mul1, K <= 4.5 ceiling host-validated in moe_rows_grouped_impl exactly like the indexed
    // entry; on the parity fixtures its fused output is byte-identical to the indexed entry at
    // the same call shape - exl3_moe_multi_parity's fused mixed-frac battery).  Measured
    // end-to-end results were MIXED (no reliable win; stream divergence at fp16-ulp row
    // differences), the admission was removed 2026-11-03 per the failed-experiment rule, and was
    // RESTORED the same day at the user's explicit request as a launcher trial
    // (run-mimo.sh exports it; engine default stays OFF; Qwen untouched).  Evidence and the
    // exact matched numbers: notes/MIMO-PEER-FRAC-GROUPED-2026-11-03.md.
    bool multirow_frac = false;
    bool pack_plan = false;
    uint8_t *h_plan = nullptr, *d_plan = nullptr;
    size_t plan_capacity = 0;
    int64_t packed_calls = 0, packed_bytes = 0;
    int64_t grouped_calls = 0, grouped_rows = 0, grouped_groups = 0;
    // STRATA_EXL3_PEER_NATIVE_WIDTH4 (default off): width-4 groups are permitted past the
    // established float-slice LDS rule ONLY while the native grouped core is armed.  This
    // field is the OPEN-TIME guard only (new gate + native envs present + the native fp16
    // budget fits); every launch re-validates the ACTUAL route descriptors through the
    // host-only exl3_native_grouped_plan and degrades 4 -> 2 -> indexed per call, never
    // sticky.  The counters below count launches that kept width 4 and their routed rows.
    bool native_width4 = false;
    int64_t native_width4_calls = 0, native_width4_rows = 0;
    int64_t finishes = 0;
    double wait_ms = 0, scatter_ms = 0;
    // The subset's ONE physical trellis layout (derived and validated at open: every entry,
    // every projection must declare the same tag; mixed Native/packed opens are refused before
    // any allocation).  All device-only descriptor work on `ws` reads it, and every refill
    // candidate must match it - an incoming entry of the other format is rejected BEFORE any
    // slot is withdrawn.  Native (the default) is byte-identical to the pre-layout behavior.
    Exl3TrellisLayout trellis_layout = Exl3TrellisLayout::Native;

    // per-instance test seam (no globals: independent instances cannot race):
    // STRATA_EXL3_PEER_FAULT=N fails the Nth injectable operation of the next open()/launch().
    int fault_target = -1;
    int64_t fault_ops = 0;
    void fault_arm(const char* env_name) {
        fault_ops = 0;
        const char* f = std::getenv(env_name);
        fault_target = (f && f[0]) ? std::atoi(f) : -1;
    }
    bool fault_trip(std::string& err, const char* what) {
        if (fault_target >= 0 && ++fault_ops == fault_target) {
            err = std::string("exl3 peer: injected fault at ") + what;
            return true;
        }
        return false;
    }

    struct DevEntry {
        int64_t layer = -1;
        int32_t expert = -1;
        // Ownership rule: a plane pointer becomes owned the moment its allocation succeeds
        // (published here immediately); the ONLY cleanup path is free_all(), exactly once.
        uint8_t* plane[9] = {};
        Exl3Mat g, u, d;            // device pointers
        size_t bytes = 0;
        std::array<size_t, 9> capacity{};
    };
    std::vector<DevEntry> dev;
    uint8_t* plane_arena = nullptr;    // opt-in: dev[].plane pointers borrow this allocation
    std::map<std::pair<int64_t, int32_t>, size_t> where;

    float* d_x32 = nullptr;
    uint16_t* d_x16 = nullptr;
    int* d_rows_idx = nullptr;
    uint16_t* d_rows16 = nullptr;

    float* h_x32 = nullptr;        // pinned: launch copies the request here before returning
    int32_t* h_rows_idx = nullptr;
    int *h_group_first = nullptr, *h_group_rows = nullptr;
    uint16_t* h_rows16 = nullptr;
    Exl3Mat *h_g = nullptr, *h_u = nullptr, *h_d = nullptr;   // pinned per-launch descriptors

    std::vector<int> row_of;

    cudaStream_t stream = nullptr;
    cudaStream_t refill = nullptr;
    cudaEvent_t refill_done = nullptr;
    cudaEvent_t refill_start = nullptr;
    double refill_ms = 0;
    uint8_t* h_refill = nullptr;
    size_t refill_capacity = 0;
    int refill_max = 0;
    std::vector<Replacement> replacing;
    std::vector<size_t> refill_slots;
    std::unique_ptr<Exl3MoeWorkspace> ws;   // created under the peer device guard (it binds to
                                            // the device current at construction)
    // STRATA_EXL3_PEER_PREFILL_BORROW's deferred mode: the prefill path's OWN workspace, so its
    // chunk-sized reserves (group scratch, the batch slabs, the lazily-grown base arrays) live
    // only between a lend and the next restore - never next to the full resident set at startup
    // and never through decode.  Null unless enable_prefill ran deferred; the decode workspace
    // `ws` and every buffer open() reserved for it are untouched.
    std::unique_ptr<Exl3MoeWorkspace> ws_pf;
    bool pf_own_ws = false;      // enable_prefill's deferred marker: launch_prefill uses ws_pf
    int pf_in = 0, pf_ff = 0;    // the prefill geometry (for ws_pf's reserves at each lend)

    // ---- STRATA_EXL3_PEER_PREFILL: the prompt chunks' peer-owned experts (enable_prefill) ----
    // Every buffer is allocated once by enable_prefill() at setup; a layer's work is enqueued by
    // launch_prefill() as: one H2D of the mapped FP16 activations, one pinned plan slab, the
    // grouped WMMA FFN per expert group into the unweighted rows slab, one scatter-add per group
    // into the per-token sums, and one D2H of the sums into mapped host memory.
    bool pf_on = false;
    bool pf_pending = false;
    bool pf_batch = false;             // STRATA_EXL3_PEER_BATCH=1: consecutive uniform groups per
                                       // launch through exl3_moe_expert_batch (the C1 launch
                                       // compaction on the peer's prefill chain)
    bool pf_recon = false;             // STRATA_EXL3_PEER_RECON_BATCH=1: the same compaction for
                                       // the experts the WMMA batch rejects (frac/low-K - MiMo),
                                       // through exl3_moe_recon_batch (C2's batched reconstruct)
    int pf_recon_max = 8;
    int64_t pf_recon_batches = 0;
    size_t pf_rgrp_off = 0;            // the slab's compacted batch-descriptor region
    std::vector<int> pf_recon_m;       // per layer, flattened: the batches' member groups in order
    std::vector<int> pf_recon_mbegin;  // per group: its batch's member-list start, or -1 (not a start)
    std::vector<int> pf_recon_mend;    // per group (starts only): one past the batch's members
    std::vector<int> pf_recon_base;    // per group (starts only): the batch's rire/rdest row base
    std::vector<int> pf_recon_desc;    // per group (starts only): the batch's rgrp descriptor offset
    std::vector<int> pf_recon_rows;    // per group (starts only): the batch's total rows
    int pf_k = 0;
    int64_t pf_n_expert = 0;
    int64_t pf_tokens_cap = 0, pf_rows_cap = 0;
    // ---- STRATA_EXL3_PEER_PREFILL_BORROW: the saved side of an open plane loan ----
    // A lent expert's DevEntry keeps its slot and per-plane capacities but its planes are
    // FREED and its identity withdrawn from `where` (not resident: every router re-asks).
    // restore_lent() re-allocates at the SAVED capacities and re-uploads the caller's bytes.
    struct LentEntry {
        int64_t layer = -1;
        int32_t expert = -1;
        size_t slot = 0;
        std::array<size_t, 9> capacity{};
        size_t bytes = 0;
    };
    std::vector<LentEntry> lent;
    size_t lent_bytes_total = 0;
    int64_t lent_restored_total = 0;
    int64_t pf_last_rows = 0, pf_layers = 0, pf_rows_total = 0, pf_groups_total = 0, pf_batches = 0;
    int64_t pf_small_wmma_groups = 0;
    bool pf_small_batch = false;
    bool pf_reuse_plan = false, pf_host_timing = false;
    Exl3RoutePlan pf_plan;
    double pf_plan_ms = 0, pf_submit_ms = 0, pf_wait_ms = 0;
    bool pf_down_accumulate = false;
    int64_t pf_down_accumulated = 0;
    int64_t pf_small_batches = 0, pf_small_batched_groups = 0;
    uint16_t* pf_d_x16 = nullptr;       // tokens x n_embd FP16 activations
    float* pf_d_rows = nullptr;         // rows_peer x n_embd unweighted FFN rows
    float* pf_d_sum = nullptr;          // tokens x n_embd weighted per-token sums
    float* pf_d_wk = nullptr;           // tokens x k router weights
    int32_t* pf_d_ires = nullptr;       // per peer route: its token's row in x16
    int32_t* pf_d_pair = nullptr;       // per peer route: its position in the ids array (t*k + kk)
    int32_t* pf_d_dest = nullptr;       // per route: its row in the rows slab (a static iota)
    int32_t* pf_d_rire = nullptr;       // STRATA_EXL3_PEER_RECON_BATCH: a batch's compacted token rows
    int32_t* pf_d_rdest = nullptr;      // ... and its compacted destination rows (absolute slab rows)
    Exl3Group* pf_d_grp = nullptr;      // per group descriptors (batched path; first = within-batch)
    float* pf_host_sum = nullptr;       // mapped+portable: the sums D2H target the caller reads
    cudaEvent_t pf_done = nullptr;
    // pinned staging, uploaded as one slab per layer: [ires | pair | wk | dest | groups]
    uint8_t* pf_h_slab = nullptr;
    uint8_t* pf_d_slab = nullptr;
    size_t pf_slab_bytes = 0;
    size_t pf_off[7] = {};              // slab layout: ires, pair, wk, dest, rire, rdest, groups
    int pf_groups = 0;
    std::vector<int> pf_first;          // per group: its absolute row in the rows slab (host-side)
    std::vector<int> pf_rowsn;          // per group: its row count (host-side)
    std::vector<int> pf_batch_end;      // per group: one-past its batch's last group, or -1: standalone

    // ---- Direct BAR1 P2P + uncached VRAM doorbell ----
    bool p2p_on = false;
    int p2p_primary_dev = -1;
    int p2p_layers = 0;
    size_t p2p_parts16_elems = 0;
    uint16_t* p2p_prim_x16 = nullptr;      // [n_layers][max_tokens * n_embd] uncached on primary
    uint16_t* p2p_peer_x16 = nullptr;      // [n_layers][max_tokens * n_embd] uncached on peer
    uint32_t* p2p_peer_x_seq = nullptr;    // [n_layers] uncached on peer
    uint32_t* p2p_peer_blk_cnt = nullptr;  // [n_layers] on peer
    uint32_t* p2p_peer_flag_view = nullptr;// peer view of p2p_h_win_gen[1] (abort)
    uint16_t* p2p_prim_parts16 = nullptr;  // [n_layers][p2p_parts16_elems] uncached on primary
    uint8_t* p2p_prim_state = nullptr;     // uncached on primary: [dev_win_gen | prim_done[n_layers] | peer_done[n_layers]]
    uint32_t* p2p_dev_win_gen = nullptr;
    uint32_t* p2p_prim_done = nullptr;
    uint32_t* p2p_peer_done = nullptr;
    uint32_t* p2p_h_win_gen = nullptr;     // mapped host word for latching win_gen at graph launch
    uint32_t* p2p_m_win_gen = nullptr;     // primary device view of p2p_h_win_gen
    int64_t p2p_calls = 0, p2p_routes = 0;

    void p2p_free() {
        int prev = -1;
        (void) cudaGetDevice(&prev);
        if (p2p_on) release_p2p_waits();
        if (device >= 0 && switch_to(device)) {
            if (stream) (void) cudaStreamSynchronize(stream);
            for (void** p : {(void**) &p2p_peer_x16, (void**) &p2p_peer_x_seq, (void**) &p2p_peer_blk_cnt})
                if (*p) { (void) cudaFree(*p); *p = nullptr; }
        }
        if (p2p_primary_dev >= 0 && switch_to(p2p_primary_dev)) {
            for (void** p : {(void**) &p2p_prim_x16, (void**) &p2p_prim_parts16, (void**) &p2p_prim_state})
                if (*p) { (void) cudaFree(*p); *p = nullptr; }
            if (p2p_h_win_gen) { (void) cudaFreeHost(p2p_h_win_gen); p2p_h_win_gen = nullptr; }
        }
        if (prev >= 0) (void) cudaSetDevice(prev);
        p2p_on = false;
        p2p_primary_dev = -1;
        p2p_layers = 0;
        p2p_parts16_elems = 0;
        p2p_peer_flag_view = nullptr;
        p2p_dev_win_gen = p2p_prim_done = p2p_peer_done = p2p_m_win_gen = nullptr;
    }

    void release_p2p_waits() {
        if (!p2p_h_win_gen) return;
        *(volatile uint32_t*) (p2p_h_win_gen + 1) = UINT32_MAX;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    void pf_free() {
        // device buffers (cudaFree) / host allocations (cudaFreeHost; covers pinned and mapped)
        for (void** p : {(void**) &pf_d_x16, (void**) &pf_d_rows, (void**) &pf_d_sum, (void**) &pf_d_wk,
                         (void**) &pf_d_ires, (void**) &pf_d_pair, (void**) &pf_d_dest,
                         (void**) &pf_d_grp, (void**) &pf_d_slab})
            if (*p) { (void) cudaFree(*p); *p = nullptr; }
        for (void** p : {(void**) &pf_h_slab, (void**) &pf_host_sum})
            if (*p) { (void) cudaFreeHost(*p); *p = nullptr; }
        if (pf_done) { (void) cudaEventDestroy(pf_done); pf_done = nullptr; }
        pf_on = pf_pending = false;
        pf_slab_bytes = 0;
        ws_pf.reset();      // the deferred mode's prefill workspace, if a lend built one
        pf_own_ws = false;
    }

    // The prefill path's DEVICE buffers again after a tight loan-restore released them: the same
    // four allocations and the same free-card check enable_prefill applied at setup (the card's
    // state at a re-allocation is not the startup state).  A partially-present set is fine: every
    // allocation is skipped when its pointer is set, and prefill_device_ready()/launch_prefill's
    // guard refuse to run on a partial set, so a later call heals it.  Runs on the tier device.
    bool pf_alloc_device(std::string& err) {
        size_t free_b = 0, total_b = 0;
        const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
        const size_t need = (size_t) pf_tokens_cap * n_embd * 2 +          // x16
                            (size_t) pf_rows_cap * n_embd * 4 +            // rows
                            (size_t) pf_tokens_cap * n_embd * 4 +          // sum
                            (size_t) pf_tokens_cap * pf_k * 4 * 3 + pf_slab_bytes * 2 + ((size_t) 1 << 20);
        if (have_free && free_b < need) {
            err = "exl3 peer: prefill buffers need " + std::to_string(need >> 20) + " MiB, the peer card has " +
                  std::to_string(free_b >> 20) + " MiB free";
            return false;
        }
        auto alloc_d = [](void** p, size_t bytes, const char* what, std::string& e) {
            if (*p) return true;
            if (cudaMalloc(p, bytes) != cudaSuccess) { e = std::string("exl3 peer: prefill ") + what; return false; }
            return true;
        };
        if (!alloc_d((void**) &pf_d_x16, (size_t) pf_tokens_cap * n_embd * 2, "x16", err) ||
            !alloc_d((void**) &pf_d_rows, (size_t) pf_rows_cap * n_embd * 4, "rows", err) ||
            !alloc_d((void**) &pf_d_sum, (size_t) pf_tokens_cap * n_embd * 4, "sum", err) ||
            !alloc_d((void**) &pf_d_slab, pf_slab_bytes, "plan slab", err))
            return false;
        // the slab views move with the new slab; the host slab (and its dest iota) never left
        pf_d_ires  = (int32_t*)  (pf_d_slab + pf_off[0]);
        pf_d_pair  = (int32_t*)  (pf_d_slab + pf_off[1]);
        pf_d_wk    = (float*)    (pf_d_slab + pf_off[2]);
        pf_d_dest  = (int32_t*)  (pf_d_slab + pf_off[3]);
        pf_d_rire  = (int32_t*)  (pf_d_slab + pf_off[4]);
        pf_d_rdest = (int32_t*)  (pf_d_slab + pf_off[5]);
        pf_d_grp   = (Exl3Group*) (pf_d_slab + pf_off[6]);
        return true;
    }

    void free_all() {
        for (DevEntry& e : dev)
            for (uint8_t*& p : e.plane) { if (p && !plane_arena) (void) cudaFree(p); p = nullptr; }
        if (plane_arena) { (void) cudaFree(plane_arena); plane_arena = nullptr; }
        dev.clear();
        where.clear();
        row_of.clear();
        lent.clear();   // lent planes were freed at lend time; only the bookkeeping remains
        lent_bytes_total = 0;
        for (void** p : {(void**) &d_x32, (void**) &d_x16, (void**) &d_rows_idx, (void**) &d_rows16, (void**) &d_plan})
            if (*p) { (void) cudaFree(*p); *p = nullptr; }
        for (void** p : {(void**) &h_x32, (void**) &h_rows_idx, (void**) &h_rows16,
                         (void**) &h_g, (void**) &h_u, (void**) &h_d,
                         (void**) &h_group_first, (void**) &h_group_rows, (void**) &h_plan})
            if (*p) { (void) cudaFreeHost(*p); *p = nullptr; }
        ws.reset();
        trellis_layout = Exl3TrellisLayout::Native;
        pack_plan = false; plan_capacity = 0;
        if (h_refill) { (void) cudaFreeHost(h_refill); h_refill = nullptr; }
        if (refill_done) { (void) cudaEventDestroy(refill_done); refill_done = nullptr; }
        if (refill_start) { (void) cudaEventDestroy(refill_start); refill_start = nullptr; }
        if (refill) { (void) cudaStreamDestroy(refill); refill = nullptr; }
        replacing.clear(); refill_slots.clear(); refill_capacity = 0; refill_max = 0; refill_ms = 0;
        if (stream) { (void) cudaStreamDestroy(stream); stream = nullptr; }
    }
    // A failed device switch at close: release nothing device-side (freeing across contexts is
    // not safe) - the process exit reclaims; tracking is dropped so nothing is double-freed.
    void drop_without_free() {
        plane_arena = nullptr;
        dev.clear();
        where.clear();
        row_of.clear();
        d_x32 = nullptr;
        d_x16 = nullptr;
        d_rows_idx = nullptr;
        d_rows16 = nullptr;
        h_x32 = nullptr;
        h_rows_idx = nullptr;
        h_group_first = h_group_rows = nullptr;
        h_rows16 = nullptr;
        h_g = h_u = h_d = nullptr;
        h_plan = d_plan = nullptr; pack_plan = false; plan_capacity = 0;
        pf_d_x16 = nullptr; pf_d_rows = pf_d_sum = nullptr;
        pf_d_slab = nullptr; pf_h_slab = nullptr; pf_host_sum = nullptr;
        pf_d_ires = pf_d_pair = nullptr; pf_d_wk = nullptr; pf_d_rire = pf_d_rdest = nullptr;
        pf_d_dest = nullptr; pf_d_grp = nullptr;
        pf_done = nullptr; pf_on = pf_pending = false; pf_slab_bytes = 0;
        p2p_on = false; p2p_primary_dev = -1; p2p_layers = 0; p2p_parts16_elems = 0;
        p2p_prim_x16 = p2p_peer_x16 = p2p_prim_parts16 = nullptr;
        p2p_peer_x_seq = p2p_peer_blk_cnt = p2p_peer_flag_view = nullptr;
        p2p_prim_state = nullptr;
        p2p_dev_win_gen = p2p_prim_done = p2p_peer_done = p2p_h_win_gen = p2p_m_win_gen = nullptr;
        ws.release();
        ws_pf.release();   // the loan's prefill workspace: same cross-context rule as ws
        stream = nullptr;
        refill = nullptr; refill_done = refill_start = nullptr; h_refill = nullptr;
        replacing.clear(); refill_slots.clear(); refill_capacity = 0; refill_max = 0;
    }
};

Exl3Peer::Exl3Peer() : impl_(new Impl()) {}
Exl3Peer::~Exl3Peer() { close(); }

bool Exl3Peer::valid() const { return impl_ && impl_->device >= 0 && !impl_->failed; }
int Exl3Peer::device() const { return impl_ ? impl_->device : -1; }
bool Exl3Peer::pending() const { return impl_ && impl_->pending; }
bool Exl3Peer::failed() const { return impl_ && impl_->failed; }
int64_t Exl3Peer::launches() const { return impl_ ? impl_->launches : 0; }
int64_t Exl3Peer::rows() const { return impl_ ? impl_->rows : 0; }
int64_t Exl3Peer::enqueues() const { return impl_ ? impl_->enqueues : 0; }

bool Exl3Peer::has(int64_t layer, int32_t expert) const {
    if (!valid()) return false;
    const auto it = impl_->where.find({layer, expert});
    return it != impl_->where.end() && it->second != SIZE_MAX;
}

int64_t Exl3Peer::resident() const {
    return valid() ? (int64_t) (impl_->where.size() - impl_->replacing.size()) : 0;
}

int64_t Exl3Peer::hidden_width() const {
    return impl_ != nullptr && impl_->device >= 0 ? (int64_t) impl_->hidden : 0;
}

Exl3TrellisLayout Exl3Peer::slot_layout(int64_t layer, int32_t expert) const {
    if (!valid()) return Exl3TrellisLayout::Native;
    const auto it = impl_->where.find({layer, expert});
    if (it == impl_->where.end() || it->second == SIZE_MAX) return Exl3TrellisLayout::Native;
    return impl_->dev[it->second].g.layout;
}

size_t Exl3Peer::bytes() const {
    if (!valid()) return 0;
    size_t total = 0;
    for (const Impl::DevEntry& e : impl_->dev) total += e.bytes;
    return total;
}

int64_t Exl3Peer::grouped_launches() const { return impl_ ? impl_->grouped_calls : 0; }
int64_t Exl3Peer::grouped_routes() const { return impl_ ? impl_->grouped_rows : 0; }
int64_t Exl3Peer::grouped_groups() const { return impl_ ? impl_->grouped_groups : 0; }
bool Exl3Peer::native_width4() const { return impl_ && impl_->native_width4; }
int64_t Exl3Peer::native_width4_calls() const { return impl_ ? impl_->native_width4_calls : 0; }
int64_t Exl3Peer::native_width4_rows() const { return impl_ ? impl_->native_width4_rows : 0; }

bool Exl3Peer::busy() const {
    if (impl_ == nullptr || impl_->device < 0) return false;
    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(impl_->device)) return false;
    struct Restore {
        int prev;
        ~Restore() { (void) cudaSetDevice(prev); }
    } restore{caller};
    return cudaStreamQuery(impl_->stream) != cudaSuccess;
}

bool Exl3Peer::refilling() const { return impl_ && !impl_->replacing.empty(); }
double Exl3Peer::refill_ms() const { return impl_->refill_ms; }

void Exl3Peer::residency(int layers, int experts, std::vector<int32_t>& out) const {
    out.assign((size_t) layers * experts, -1);
    if (!valid()) return;
    for (const auto& item : impl_->where)
        if (item.second != SIZE_MAX && item.first.first < layers && item.first.second < experts)
            out[(size_t) item.first.first * experts + item.first.second] = (int32_t) item.second;
}

bool Exl3Peer::enable_adaptation(int max_swaps, size_t byte_cap, std::string& err) {
    if (!valid() || pending() || refilling() || max_swaps <= 0 || impl_->refill) {
        err = "exl3 peer: adaptation setup needs a valid idle tier and positive swap cap"; return false;
    }
    auto& m = *impl_;
    size_t largest = 0, capacity = 0;
    for (const auto& e : m.dev) largest = std::max(largest, e.bytes);
    max_swaps = (int) std::min<size_t>((size_t) max_swaps, m.dev.size());
    if (!mul_ok(largest, (size_t) max_swaps, &capacity)) { err = "exl3 peer: refill capacity overflow"; return false; }
    if (byte_cap) capacity = std::min(capacity, byte_cap);
    if (capacity == 0 || capacity > ((size_t) 1 << 30)) { err = "exl3 peer: refill staging must fit in 1 GiB"; return false; }
    int caller = -1; (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer: refill device switch failed"; return false; }
    struct Restore { int prev; ~Restore() { (void) cudaSetDevice(prev); } } restore{caller};
    try {
        m.replacing.reserve(max_swaps);
        m.refill_slots.reserve(max_swaps);
        if (!ck(cudaStreamCreateWithFlags(&m.refill, cudaStreamNonBlocking), "refill stream", err) ||
            !ck(cudaEventCreateWithFlags(&m.refill_done, 0), "refill event", err) ||
            !ck(cudaEventCreateWithFlags(&m.refill_start, 0), "refill start event", err) ||
            !ck(cudaHostAlloc((void**) &m.h_refill, capacity, cudaHostAllocPortable), "refill staging", err)) {
            close(); return false;
        }
        m.refill_capacity = capacity; m.refill_max = max_swaps;
    } catch (const std::exception& e) { err = e.what(); close(); return false; }
    return true;
}

bool Exl3Peer::can_replace(const Replacement& r) const {
    if (!valid() || r.out == r.in.expert || has(r.in.layer, r.in.expert)) return false;
    // Refill format guard, BEFORE any slot is withdrawn: the tier's device-only descriptor
    // tables run in ONE physical layout (the open()-derived mode), so an incoming entry of the
    // other format - or with disagreeing projections - is simply ineligible.  A same-backing
    // adapter always proposes the tier's own mode, so this never fires for it.
    if (r.in.g.layout != impl_->trellis_layout || r.in.u.layout != impl_->trellis_layout ||
        r.in.d.layout != impl_->trellis_layout)
        return false;
    const auto it = impl_->where.find({r.in.layer, r.out});
    if (it == impl_->where.end() || it->second == SIZE_MAX) return false;
    std::array<size_t, 9> sizes{};
    if (!layout(r.in, impl_->n_embd, impl_->hidden, sizes)) return false;
    const auto& slot = impl_->dev[it->second];
    for (size_t i = 0; i < sizes.size(); ++i) if (sizes[i] > slot.capacity[i]) return false;
    return true;
}

size_t Exl3Peer::replacement_bytes(const Replacement& r) const {
    if (!can_replace(r)) return 0;
    std::array<size_t, 9> sizes{}; (void) layout(r.in, impl_->n_embd, impl_->hidden, sizes);
    size_t total = 0;
    for (size_t b : sizes) if (!add_ok(total, b, &total)) return 0;
    return total;
}

bool Exl3Peer::copy_to_host(const Entry& target, std::string& err) {
    if (!valid() || pending() || refilling() || !impl_->refill) {
        err = "exl3 peer: copy-back needs an idle configured tier"; return false;
    }
    auto& m = *impl_;
    const auto it = m.where.find({target.layer,target.expert});
    std::array<size_t,9> sizes{};
    if (it == m.where.end() || it->second == SIZE_MAX || !layout(target,m.n_embd,m.hidden,sizes)) {
        err = "exl3 peer: missing/invalid copy-back target"; return false;
    }
    const auto& slot = m.dev[it->second];
    const Exl3Mat dst[] = {target.g,target.u,target.d};
    const Exl3Mat src[] = {slot.g,slot.u,slot.d};
    for (int p = 0; p < 3; ++p)
        if (dst[p].layout != src[p].layout || dst[p].ki != src[p].ki || dst[p].nj != src[p].nj ||
                dst[p].bits != src[p].bits || dst[p].frac != src[p].frac || dst[p].cb != src[p].cb) {
            err = "exl3 peer: copy-back geometry/layout mismatch"; return false;
        }
    int caller = -1; (void)cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer: copy-back device switch failed"; return false; }
    struct Restore { int prev; ~Restore() { (void)cudaSetDevice(prev); } } restore{caller};
    m.fault_arm("STRATA_EXL3_PEER_FAULT_COPYBACK");
    for (int p = 0; p < 3; ++p) {
        const void* ptr[] = {dst[p].trellis,dst[p].suh,dst[p].svh};
        for (int q = 0; q < 3; ++q)
            if (m.fault_trip(err,"expert copy-back")) {
                (void)cudaStreamSynchronize(m.refill); return false;
            } else if (!ck(cudaMemcpyAsync(const_cast<void*>(ptr[q]),slot.plane[p*3+q],sizes[p*3+q],
                                   cudaMemcpyDeviceToHost,m.refill),"expert copy-back",err)) {
                (void)cudaStreamSynchronize(m.refill); m.failed = true; return false;
            }
    }
    if (!ck(cudaStreamSynchronize(m.refill),"expert copy-back completion",err)) { m.failed = true; return false; }
    return true;
}

bool Exl3Peer::replace(const std::vector<Replacement>& replacements, std::string& err) {
    auto& m = *impl_;
    if (!valid() || pending() || refilling() || !m.refill || replacements.size() > (size_t) m.refill_max) {
        err = "exl3 peer: refill needs an idle configured tier and a bounded batch"; return false;
    }
    if (replacements.empty()) return true;
    size_t total = 0;
    for (size_t i = 0; i < replacements.size(); ++i) {
        const auto& r = replacements[i]; const size_t b = replacement_bytes(r);
        if (!b || !add_ok(total, b, &total) || total > m.refill_capacity) {
            err = "exl3 peer: invalid/incompatible replacement or refill byte cap exceeded"; return false;
        }
        for (size_t j = 0; j < i; ++j) if (r.in.layer == replacements[j].in.layer &&
            (r.out == replacements[j].out || r.in.expert == replacements[j].in.expert)) {
            err = "exl3 peer: duplicate refill source/destination"; return false;
        }
    }
    int caller = -1; (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer: refill device switch failed"; return false; }
    struct Restore { int prev; ~Restore() { (void) cudaSetDevice(prev); } } restore{caller};
    m.fault_arm("STRATA_EXL3_PEER_FAULT_REFILL");
    try {
        // Preallocate map nodes before enqueuing anything. SIZE_MAX is an unpublished entry;
        // apply_refill performs only non-allocating assignments after DMA completion.
        for (const auto& r : replacements) m.where.emplace(std::make_pair(r.in.layer, r.in.expert), SIZE_MAX);
        size_t offset = 0;
        for (const auto& r : replacements) {
            const Exl3Mat mats[] = {r.in.g, r.in.u, r.in.d};
            std::array<size_t, 9> sizes{}; (void) layout(r.in, m.n_embd, m.hidden, sizes);
            for (int p = 0; p < 3; ++p) {
                const void* src[] = {mats[p].trellis, mats[p].suh, mats[p].svh};
                for (int q = 0; q < 3; ++q) {
                    const size_t b = sizes[p*3+q];
                    std::memcpy(m.h_refill + offset, src[q], b); offset += b;
                }
            }
        }
        m.replacing = replacements;
        m.refill_slots.clear();
        if (!ck(cudaEventRecord(m.refill_start, m.refill), "refill start", err)) { m.failed = true; return false; }
        // Source pointers are no longer read after this call: all bytes are in pinned staging.
        offset = 0;
        for (const auto& r : m.replacing) {
            const size_t slot = m.where.at({r.in.layer, r.out});
            m.refill_slots.push_back(slot);
            auto& d = m.dev[slot];
            std::array<size_t, 9> sizes{}; (void) layout(r.in, m.n_embd, m.hidden, sizes);
            m.where.erase({r.in.layer, r.out});
            for (int p = 0; p < 3; ++p) {
                for (int q = 0; q < 3; ++q) {
                    const size_t b = sizes[p*3+q];
                    if (m.fault_trip(err, "refill copy") || !ck(cudaMemcpyAsync(d.plane[p*3+q],
                            m.h_refill + offset, b, cudaMemcpyHostToDevice, m.refill), "refill copy", err)) {
                        m.failed = true; return false;
                    }
                    offset += b;
                }
            }
        }
        if (m.fault_trip(err, "refill event") || !ck(cudaEventRecord(m.refill_done, m.refill), "refill event", err)) {
            m.failed = true; return false;
        }
    } catch (const std::exception& e) {
        err = std::string("exl3 peer: refill: ") + e.what();
        if (!m.replacing.empty()) m.failed = true;
        else for (const auto& r : replacements) m.where.erase({r.in.layer, r.in.expert});
        return false;
    }
    return true;
}

bool Exl3Peer::apply_refill(bool wait, std::vector<Replacement>& landed, std::string& err) {
    landed.clear();
    if (!valid() || pending()) { err = "exl3 peer: refill publication needs a valid idle compute tier"; return false; }
    auto& m = *impl_;
    if (!refilling()) return true;
    int caller = -1; (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer: refill publication device switch failed"; return false; }
    struct Restore { int prev; ~Restore() { (void) cudaSetDevice(prev); } } restore{caller};
    const auto result = wait ? cudaEventSynchronize(m.refill_done) : cudaEventQuery(m.refill_done);
    if (!wait && result == cudaErrorNotReady) return true;
    if (!ck(result, "refill completion", err)) { m.failed = true; return false; }
    float elapsed = 0;
    if (!ck(cudaEventElapsedTime(&elapsed, m.refill_start, m.refill_done), "refill timing", err)) {
        m.failed = true; return false;
    }
    landed = m.replacing; // allocate before publishing; the caller normally reserves this capacity
    for (size_t i = 0; i < m.replacing.size(); ++i) {
        const auto& r = m.replacing[i];
        const size_t slot = m.refill_slots[i];
        auto& d = m.dev[slot];
        d.g = r.in.g; d.u = r.in.u; d.d = r.in.d;
        Exl3Mat* mats[] = {&d.g, &d.u, &d.d};
        for (int p = 0; p < 3; ++p) {
            mats[p]->trellis = (const uint16_t*) d.plane[p*3];
            mats[p]->suh = (const uint16_t*) d.plane[p*3+1];
            mats[p]->svh = (const uint16_t*) d.plane[p*3+2];
        }
        d.expert = r.in.expert; d.layer = r.in.layer;
        std::array<size_t, 9> sizes{}; (void) layout(r.in, m.n_embd, m.hidden, sizes);
        d.bytes = 0; for (size_t b : sizes) d.bytes += b;
        m.where.at({r.in.layer, r.in.expert}) = slot;
    }
    m.replacing.clear();
    m.refill_slots.clear();
    m.refill_ms += elapsed;
    return true;
}

bool Exl3Peer::open(int device, int n_embd, const std::vector<Entry>& subset,
                    int max_tokens, int max_k, std::string& err, size_t min_free_bytes,
                    bool* vram_short) {
    if (vram_short) *vram_short = false;
    close();
    Impl& m = *impl_;
    m.fault_arm("STRATA_EXL3_PEER_FAULT");
    // ---- validation BEFORE any allocation, any device switch and any host plane read
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || device < 0 || device >= ndev) {
        err = "exl3 peer: device out of range";
        return false;
    }
    if (n_embd <= 0 || n_embd % 16 != 0) { err = "exl3 peer: n_embd must be a positive multiple of 16"; return false; }
    if (subset.empty()) { err = "exl3 peer: empty subset"; return false; }
    if (max_tokens < 1 || max_k < 1) { err = "exl3 peer: max_tokens/max_k must be >= 1"; return false; }
    const int64_t routes_cap = (int64_t) max_tokens * (int64_t) max_k;
    if (routes_cap > 65535) { err = "exl3 peer: max_tokens x max_k exceeds 65535 (the indexed kernel's limit)"; return false; }
    const int k_max = INT32_MAX / 16;   // dims must fit *16 in int before any such multiply
    int hidden = 0;
    Exl3TrellisLayout layout_mode = subset[0].g.layout;
    std::vector<std::array<size_t, 9>> plane_bytes;
    size_t plane_total = 0;
    size_t arena_bytes = 0;
    const bool arena = strata::core::exl3_flag("STRATA_EXL3_PEER_ARENA", nullptr, false);
    try {
    plane_bytes.resize(subset.size());
    for (size_t i = 0; i < subset.size(); ++i) {
        const Entry& e = subset[i];
        const Exl3Mat mats[3] = {e.g, e.u, e.d};
        for (const Exl3Mat& mm : mats) {
            if (mm.ki < 1 || mm.ki > k_max || mm.nj < 1 || mm.nj > k_max) {
                err = "exl3 peer: entry " + std::to_string(i) + ": ki/nj must be in [1, INT32_MAX/16]";
                return false;
            }
            if (mm.ki % 8 || mm.nj % 8) {   // the kernels' H128 alignment requirement
                err = "exl3 peer: entry " + std::to_string(i) + ": ki/nj must be multiples of 8";
                return false;
            }
            if (mm.bits < 1 || mm.bits > 8 || (mm.bits == 8 && mm.frac != 0) || mm.cb < 0 || mm.cb > 2) {
                err = "exl3 peer: entry " + std::to_string(i) + ": bits must be 1..8 (0.5 steps) and cb 0..2";
                return false;
            }
            // Avx2Swz2 is a HOST layout (the AVX2 CPU tier's, STRATA_QWEN_AVX2_SWZ2): no GPU
            // kernel reads it, and this tier uploads its planes verbatim - refused at open,
            // before any allocation, never a silent native read of permuted bytes.
            if (mm.layout == Exl3TrellisLayout::Avx2Swz2) {
                err = "exl3 peer: entry " + std::to_string(i) + ": Avx2Swz2 is a host-only (CPU tier) "
                      "trellis layout the peer cannot read";
                return false;
            }
            if (!mm.trellis || !mm.suh || !mm.svh) {
                err = "exl3 peer: entry " + std::to_string(i) + ": null plane pointer";
                return false;
            }
            // ONE format per tier: the three projections of an entry agree, and every entry
            // agrees with the first.  A mixed Native/packed subset would read half its bytes
            // with the wrong tile address - refused here, before any allocation or upload.
            if (mm.layout != e.g.layout) {
                err = "exl3 peer: entry " + std::to_string(i) + ": mixed trellis layout tags within one entry";
                return false;
            }
            if (e.g.layout != layout_mode) {
                err = "exl3 peer: mixed trellis layouts across the subset are not supported";
                return false;
            }
            // A Band8 tier carries packed bytes: only the verified band8 rates (mul1
            // K2/K2.5/K3/K4) are admitted, and the refusal is here, at open, before the
            // planes are uploaded - never a launch-time fallback to a native reader.
            if (mm.layout == Exl3TrellisLayout::Band8 &&
                (mm.cb != 2 || mm.bits < 2 || mm.bits > 4 ||
                 (mm.bits == 4 && mm.frac != 0) || (mm.bits == 3 && mm.frac != 0) ||
                 (mm.bits == 2 && mm.frac > 1))) {
                err = "exl3 peer: entry " + std::to_string(i) +
                      ": band8 experts need cb=mul1 at K2/K2.5/K3/K4";
                return false;
            }
        }
        const bool rel = e.layer >= 0 && e.expert >= 0 &&
                         e.g.ki == e.u.ki && e.g.nj == e.u.nj &&
                         e.d.ki == e.g.nj && e.d.nj == e.g.ki &&
                         e.g.ki * 16 == n_embd;   // *16 now safe (ki <= INT32_MAX/16)
        if (!rel) {
            err = "exl3 peer: entry " + std::to_string(i) + ": mat relations/n_embd mismatch";
            return false;
        }
        const int h = e.g.nj * 16;
        if (i == 0) hidden = h;
        else if (h != hidden) { err = "exl3 peer: mixed hidden widths are not supported"; return false; }
        for (size_t j = 0; j < i; ++j)
            if (subset[j].layer == e.layer && subset[j].expert == e.expert) {
                err = "exl3 peer: entry " + std::to_string(i) + ": duplicate (layer, expert)";
                return false;
            }
        // ---- checked size math for EVERY entry before the first allocation or source read
        const size_t kPlaneCap = (size_t) 1 << 32;
        for (int p = 0; p < 3; ++p) {
            size_t tiles = 0, tr = 0;
            if (!mul_ok((size_t) mats[p].ki, (size_t) mats[p].nj, &tiles) ||
                !mul_ok(tiles, (size_t) (2 * mats[p].words()), &tr)) {
                err = "exl3 peer: plane size overflow";
                return false;
            }
            plane_bytes[i][(size_t) p * 3 + 0] = tr;
            plane_bytes[i][(size_t) p * 3 + 1] = (size_t) mats[p].ki * 16 * 2;
            plane_bytes[i][(size_t) p * 3 + 2] = (size_t) mats[p].nj * 16 * 2;
            for (int q = 0; q < 3; ++q) {
                const size_t b = plane_bytes[i][(size_t) p * 3 + q];
                if (b == 0 || b > kPlaneCap || !add_ok(plane_total, b, &plane_total)) {
                    err = "exl3 peer: plane size cap/overflow";
                    return false;
                }
                if (arena && !add_ok(arena_bytes, (b + 255) & ~(size_t)255, &arena_bytes)) {
                    err = "exl3 peer: arena size overflow";
                    return false;
                }
            }
        }
    }
    // ---- worst-case workspace/scratch accounting, checked (the workspace reserves its own):
    // descriptors 3 x r x Exl3Mat, weights, g/u/h/d rows, xh/z, the INDEXED PARTIALS
    // (r x max(ceil(n_in/256) x n_ff, ceil(n_ff/256) x n_out) floats) and pinv
    {
        size_t worst = 0;
        const size_t r = (size_t) routes_cap;
        const size_t wide = (size_t) std::max(n_embd, hidden);
        const size_t gate_parts = ((size_t) n_embd + 255) / 256, down_parts = ((size_t) hidden + 255) / 256;
        const size_t partial = std::max(gate_parts * (size_t) hidden, down_parts * (size_t) n_embd);
        const size_t terms[7] = {r * sizeof(Exl3Mat) * 3, r * sizeof(float), r * (size_t) hidden * sizeof(float) * 3,
                                 r * (size_t) n_embd * sizeof(float), wide * r * sizeof(float) * 2,
                                 std::max((size_t) hidden, (size_t) n_embd) * r * sizeof(float),
                                 r * partial * sizeof(float)};
        for (size_t t : terms)
            if (!add_ok(worst, t, &worst)) { err = "exl3 peer: workspace size overflow"; return false; }
        if (!add_ok(worst, 256 * sizeof(int), &worst) || worst > ((size_t) 1 << 34)) {
            err = "exl3 peer: workspace size cap/overflow";
            return false;
        }
    }
    } catch (const std::exception& e) {
        err = std::string("exl3 peer: open (validation phase): ") + e.what();
        return false;
    }
    // ---- resource phase: one ownership path.  Any failure - returned error, kernel/API
    // exception, or std::bad_alloc - unwinds through close() (free_all, exactly once).
    m.device = device;
    m.n_embd = n_embd;
    m.hidden = hidden;
    m.max_tokens = max_tokens;
    m.max_k = max_k;
    m.max_routes = routes_cap;
    m.profile_finish = std::getenv("STRATA_EXL3_PROF") != nullptr || std::getenv("STRATA_DECODE_TIMING") != nullptr;
    m.vector_convert = strata::core::exl3_flag("STRATA_EXL3_PEER_CONVERT", nullptr, true);
    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(device)) {
        err = "exl3 peer: cannot switch to the peer device";
        m.device = -1;
        return false;
    }
    struct Restore {
        int prev;
        ~Restore() { (void) cudaSetDevice(prev); }
    } restore{caller};
    try {
        auto room = [&](size_t bytes) {
            if (min_free_bytes == 0) return true;
            size_t free = 0, total = 0;
            if (!ck(cudaMemGetInfo(&free, &total), "reserve probe", err)) return false;
            // Leave an extra allocation-granularity margin. In particular, do not deliberately
            // exhaust a display device and rely on an OOM/retry to size the resident tier.
            const size_t margin = (size_t) 2 << 20;
            if (free < min_free_bytes || free - min_free_bytes < margin ||
                bytes > free - min_free_bytes - margin) {
                err = "exl3 peer: device reserve would be crossed";
                if (vram_short) *vram_short = true;
                return false;
            }
            return true;
        };
        auto alloc = [&](void** p, size_t bytes, bool host, const char* what) {
            if (m.fault_trip(err, what)) return false;
            if (!host && !room(bytes)) return false;
            const auto status = host ? cudaHostAlloc(p, bytes, cudaHostAllocPortable) : cudaMalloc(p, bytes);
            if (vram_short && !host && status == cudaErrorMemoryAllocation) *vram_short = true;
            return ck(status, what, err);
        };
        if (m.fault_trip(err, "stream create") ||
            !ck(cudaStreamCreateWithFlags(&m.stream, cudaStreamNonBlocking), "stream", err) ||
            !alloc((void**) &m.d_x32, (size_t) max_tokens * n_embd * sizeof(float), false, "x32") ||
            !alloc((void**) &m.d_x16, (size_t) max_tokens * n_embd * sizeof(uint16_t), false, "x16") ||
            !alloc((void**) &m.d_rows_idx, (size_t) routes_cap * sizeof(int), false, "rows idx") ||
            !alloc((void**) &m.d_rows16, (size_t) routes_cap * n_embd * sizeof(uint16_t), false, "rows") ||
            !alloc((void**) &m.h_x32, (size_t) max_tokens * n_embd * sizeof(float), true, "pinned x") ||
            !alloc((void**) &m.h_rows_idx, (size_t) routes_cap * sizeof(int), true, "pinned idx") ||
            !alloc((void**) &m.h_rows16, (size_t) routes_cap * n_embd * sizeof(uint16_t), true, "pinned rows") ||
            !alloc((void**) &m.h_g, (size_t) routes_cap * sizeof(Exl3Mat), true, "pinned g") ||
            !alloc((void**) &m.h_u, (size_t) routes_cap * sizeof(Exl3Mat), true, "pinned u") ||
            !alloc((void**) &m.h_d, (size_t) routes_cap * sizeof(Exl3Mat), true, "pinned d")) {
            close();
            return false;
        }
        m.row_of.assign((size_t) routes_cap, 0);   // inside the try; released by close()
        m.trellis_layout = layout_mode;
        m.ws = std::make_unique<Exl3MoeWorkspace>();   // binds to the peer device (we are on it)
        m.ws->reserve((int) routes_cap, n_embd, hidden, n_embd, true);
        // The routed AND prefill paths share this one workspace; both build device-only
        // descriptor tables (grouped/indexed plans, the prefill group slab).  It is BRAND NEW
        // here - the drained init window the layout mode contract requires; the entries this
        // tier uploads were all validated against `layout_mode` before the first allocation.
        m.ws->set_trellis_layout(layout_mode);
        const auto enabled = [](const char* name) {
            const char* v = std::getenv(name);
            return v && v[0] && v[0] != '0';
        };
        if (strata::core::exl3_flag("STRATA_EXL3_PEER_SPARSE", nullptr, true) || enabled("STRATA_EXL3_RESERVE_FUSED"))
            m.ws->reserve_runtime_scratch((int) routes_cap, n_embd, hidden, n_embd);
        const char* mr = std::getenv("STRATA_EXL3_PEER_MULTIROW");
        m.multirow = mr ? std::max(0, std::min(4, std::atoi(mr))) : 0;
        if (m.multirow == 1) m.multirow = 2;
        // STRATA_EXL3_PEER_NATIVE_WIDTH4 (default off): keep a REQUESTED width 4 past the
        // float-slice LDS rule ONLY when the native grouped core is armed at open
        // (fused-multirow support + STRATA_EXL3_RDNA_NATIVE=1 + STRATA_EXL3_NATIVE_GROUPED=1)
        // and its fp16-slice budget fits - the native kernel prices width x widest x 2 bytes,
        // so a 4096-wide geometry (64 KiB as float slices) fits as 32 KiB.  Without the arm
        // the startup behavior below is EXACTLY the old global downgrade (multirow = 0,
        // indexed FFNs).  The two native envs are re-read at EVERY launch, so a later flip
        // degrades that call's groups to width 2 (then indexed) instead of failing or
        // sticking; the float twin's own gate is untouched.
        m.native_width4 = false;
        if (m.multirow == 4 && exl3_fused_multirow_supported()) {
            const char* w4 = std::getenv("STRATA_EXL3_PEER_NATIVE_WIDTH4");
            const char* ng = std::getenv("STRATA_EXL3_NATIVE_GROUPED");
            const char* rn = std::getenv("STRATA_EXL3_RDNA_NATIVE");
            if (w4 && w4[0] != '\0' && w4[0] != '0' && ng && ng[0] != '\0' && ng[0] != '0' &&
                rn && rn[0] == '1' && (size_t) std::max(n_embd, hidden) * 4 * 2 <= 40 * 1024)
                m.native_width4 = true;
        }
        if (m.multirow && (!exl3_fused_multirow_supported() ||
            (size_t) std::max(n_embd, hidden) * (m.multirow <= 2 ? 2 : 4) * sizeof(float) > 40 * 1024)) {
            if (!m.native_width4) {
                std::fprintf(stderr, "exl3 peer multirow: unsupported mode/geometry; using indexed FFNs\n");
                m.multirow = 0;
            } else {
                std::fprintf(stderr, "exl3 peer multirow: width 4 kept under STRATA_EXL3_PEER_NATIVE_WIDTH4 "
                                     "(native fp16 slices fit the 40 KiB budget; each launch re-plans "
                                     "4 -> 2 -> indexed, never sticky)\n");
            }
        }
        if (m.multirow) {
            const char* sg = std::getenv("STRATA_EXL3_SINGLETON_GROUPED");
            m.singleton_grouped = sg && sg[0] == '1';
            const char* mf = std::getenv("STRATA_EXL3_PEER_MULTIROW_FRAC");
            m.multirow_frac = mf && mf[0] != '\0' && mf[0] != '0';
            if (m.multirow_frac)
                std::fprintf(stderr, "exl3 peer multirow: frac experts admitted (K <= 4.5, mul1); "
                                     "wider or non-mul1 tiles keep the indexed fallback\n");
            if (!alloc((void**) &m.h_group_first, (size_t) routes_cap * sizeof(int), true, "pinned group first") ||
                !alloc((void**) &m.h_group_rows, (size_t) routes_cap * sizeof(int), true, "pinned group rows")) {
                close(); return false;
            }
            m.ws->reserve_small_m((int) routes_cap, (int) routes_cap, n_embd, hidden, n_embd);
            m.ws->reserve_runtime_scratch((int) routes_cap, n_embd, hidden, n_embd);
            // default on: data transport only (one pinned plan slab per layer); the RDNA fused
            // kernels stay gated by PEER_MULTIROW above
            m.pack_plan = strata::core::exl3_flag("STRATA_EXL3_PEER_PACK_PLAN", nullptr, true);
            if (m.pack_plan) {
                m.plan_capacity = PackedPlan(max_tokens, n_embd, (int)routes_cap, (int)routes_cap).bytes;
                if (!alloc((void**)&m.h_plan, m.plan_capacity, true, "pinned packed plan") ||
                    !alloc((void**)&m.d_plan, m.plan_capacity, false, "device packed plan")) {
                    close(); return false;
                }
                std::memset(m.h_plan, 0, m.plan_capacity);
            }
        }
        // NOTE (2026-11-01, measured and removed): an opt-in STRATA_EXL3_PEER_PACK_INDEXED arm
        // that collapsed the indexed call's x/idx/descriptor H2Ds and output D2D into one packed
        // upload (the grouped arm's transport) produced byte-identical outputs and removed all
        // five small copies per decode layer-call, but peer_wait fell only 0.226 -> 0.209 ms and
        // end-to-end decode stayed within session variance: the peer chain's latency is bound by
        // GPU1 compute-launch gaps (desktop contention), not by copy dispatches. Evidence:
        // notes/MIMO-PROFILING-2026-11-01.md "Failed experiment".
        if (arena && !alloc((void**) &m.plane_arena, arena_bytes, false, "weight arena")) {
            close(); return false;
        }
        size_t arena_at = 0;
        size_t sampled_free = 0, uploaded = 0;
        if (!arena && min_free_bytes && vram_short) {
            size_t total = 0;
            if (!ck(cudaMemGetInfo(&sampled_free, &total), "plane budget baseline", err)) {
                close(); return false;
            }
        }
        for (size_t i = 0; i < subset.size(); ++i) {
            // Measure after enough real allocations to amortize driver accounting
            // granularity. Reject an oversized plan before pushing the allocator
            // into eviction or a long stall; room() still checks individual planes.
            if (sampled_free && i && i % 256 == 0) {
                size_t free = 0, total = 0;
                if (!ck(cudaMemGetInfo(&free, &total), "plane budget sample", err)) {
                    close(); return false;
                }
                const size_t consumed = sampled_free > free ? sampled_free - free : 0;
                const double multiplier = std::max(1.0, (double) consumed / uploaded);
                const double remaining = (plane_total - uploaded) * multiplier;
                if (free < min_free_bytes || remaining > (double)(free - min_free_bytes)) {
                    *vram_short = true;
                    err = "exl3 peer: after " + std::to_string(i) + " experts, measured " +
                          std::to_string(consumed >> 20) + " MiB for " +
                          std::to_string(uploaded >> 20) + " MiB of weights; projected tail exceeds reserve";
                    close();
                    return false;
                }
            }
            const Entry& e = subset[i];
            m.where[{e.layer, e.expert}] = m.dev.size();
            m.dev.emplace_back();   // owned from here; a failure below unwinds through close()
            Impl::DevEntry& d = m.dev.back();
            d.layer = e.layer;
            d.expert = e.expert;
            const Exl3Mat host[3] = {e.g, e.u, e.d};
            Exl3Mat* devm[3] = {&d.g, &d.u, &d.d};
            size_t total = 0;
            for (int p = 0; p < 3; ++p) {
                const void* src[3] = {host[p].trellis, host[p].suh, host[p].svh};
                for (int q = 0; q < 3; ++q) {
                    const size_t b = plane_bytes[i][(size_t) p * 3 + q];
                    d.capacity[(size_t) p * 3 + q] = b;
                    if (arena) {
                        d.plane[p * 3 + q] = m.plane_arena + arena_at;
                        arena_at += (b + 255) & ~(size_t)255;
                    }
                    if (m.fault_trip(err, "plane alloc/copy") ||
                        (!arena && [&] {
                            if (!room(b)) return true;
                            const auto status = cudaMalloc(&d.plane[p * 3 + q], b);
                            if (vram_short && status == cudaErrorMemoryAllocation) *vram_short = true;
                            return !ck(status, "plane alloc", err);
                        }()) ||
                        m.fault_trip(err, "plane copy") ||
                        !ck(cudaMemcpy(d.plane[p * 3 + q], src[q], b, cudaMemcpyHostToDevice), "plane copy", err)) {
                        close();   // free_all releases every plane published so far, exactly once
                        return false;
                    }
                    total += b;
                }
                devm[p]->trellis = (const uint16_t*) d.plane[p * 3 + 0];
                devm[p]->suh = (const uint16_t*) d.plane[p * 3 + 1];
                devm[p]->svh = (const uint16_t*) d.plane[p * 3 + 2];
                devm[p]->ki = host[p].ki;
                devm[p]->nj = host[p].nj;
                devm[p]->bits = host[p].bits;
                devm[p]->frac = host[p].frac;
                devm[p]->cb = host[p].cb;
                // The uploaded bytes keep the entry's physical format: without this the slot
                // carried the default Native tag over PACKED planes, and after the first
                // adapt refill (which copies the whole descriptor, tag included) one tier
                // held both tags - the mixed-layout guard then refused every launch (the
                // 2026-11-06 full-model band-8 peer run; negative-controlled in
                // mimo_band8_parity 5b).  Native entries set Native, unchanged.
                devm[p]->layout = host[p].layout;
            }
            d.bytes = total;
            uploaded += total;
        }
        if (!room(0)) { close(); return false; }
    } catch (const Exl3WorkspaceOom& e) {
        if (vram_short) *vram_short = true;
        err = std::string("exl3 peer: open: ") + e.what();
        close();
        return false;
    } catch (const std::exception& e) {
        err = std::string("exl3 peer: open: ") + e.what();
        close();
        return false;
    }
    m.failed = false;
    m.pending = false;
    return true;
}

void Exl3Peer::close() {
    if (!impl_) return;
    Impl& m = *impl_;
    if (m.packed_calls)
        std::fprintf(stderr, "exl3 peer packed plan: %lld calls, %lld H2D bytes; one upload and no output D2D per grouped call\n",
                     (long long)m.packed_calls, (long long)m.packed_bytes);
    m.packed_calls = m.packed_bytes = 0;
    if (m.multirow && m.grouped_calls)
        std::fprintf(stderr, "exl3 peer multirow: width %d, %lld calls, %lld routes / %lld groups\n",
                     m.multirow, (long long) m.grouped_calls, (long long) m.grouped_rows, (long long) m.grouped_groups);
    if (m.native_width4 && m.native_width4_calls)
        std::fprintf(stderr, "exl3 peer native width-4: %lld calls kept width 4 (%lld routes); the rest "
                             "re-chunked at width 2 or fell back indexed, per call\n",
                     (long long) m.native_width4_calls, (long long) m.native_width4_rows);
    m.multirow = 0;
    m.multirow_frac = false;
    m.native_width4 = false;
    m.grouped_calls = m.grouped_rows = m.grouped_groups = 0;
    m.native_width4_calls = m.native_width4_rows = 0;
    if (m.profile_finish && m.finishes > 0)
        std::fprintf(stderr, "exl3 peer finish split: %lld calls, wait %.3f ms/call, host fp16->fp32 scatter %.3f ms/call\n",
                     (long long) m.finishes, m.wait_ms / m.finishes, m.scatter_ms / m.finishes);
    m.finishes = 0;
    m.wait_ms = m.scatter_ms = 0;
    if (m.device >= 0) {
        int caller = -1;
        (void) cudaGetDevice(&caller);
        if (switch_to(m.device)) {
            struct Restore {
                int prev;
                ~Restore() { (void) cudaSetDevice(prev); }
            } restore{caller};
            if (m.stream) {
                cudaError_t e;
                while ((e = cudaStreamQuery(m.stream)) == cudaErrorNotReady) { }
                (void) e;
            }
            if (m.refill) (void) cudaStreamSynchronize(m.refill);
            if (m.pf_layers > 0) {
                const std::string batches = m.pf_batch
                    ? ", " + std::to_string(m.pf_batches) + " batched launch chains" : std::string();
                const std::string recon = m.pf_recon
                    ? ", " + std::to_string(m.pf_recon_batches) + " recon-batch chains" : std::string();
                std::fprintf(stderr, "exl3 peer prefill: %lld layers, %lld rows / %lld groups computed on the peer%s%s\n",
                             (long long) m.pf_layers, (long long) m.pf_rows_total,
                             (long long) m.pf_groups_total, batches.c_str(), recon.c_str());
                std::fprintf(stderr, "exl3 peer prefill: %lld standalone WMMA groups with 1..15 rows\n",
                             (long long) m.pf_small_wmma_groups);
                if (m.pf_small_batch)
                    std::fprintf(stderr, "exl3 peer prefill: %lld small groups in %lld batched chains\n",
                                 (long long) m.pf_small_batched_groups, (long long) m.pf_small_batches);
                if (m.pf_down_accumulate)
                    std::fprintf(stderr, "exl3 peer prefill: %lld groups with fused down accumulation\n",
                                 (long long) m.pf_down_accumulated);
                if (m.pf_host_timing)
                    std::fprintf(stderr, "exl3 peer prefill host: %lld layers; plan %.3f ms, submit %.3f ms, exposed wait %.3f ms\n",
                                 (long long) m.pf_layers, m.pf_plan_ms, m.pf_submit_ms, m.pf_wait_ms);
            }
            if (!m.lent.empty())
                std::fprintf(stderr, "exl3 peer loan: %lld experts (%.2f GiB, %lld restored earlier) "
                                     "were still lent at close\n",
                             (long long) m.lent.size(), (double) m.lent_bytes_total / 1073741824.0,
                             (long long) m.lent_restored_total);
            if (m.p2p_calls > 0)
                std::fprintf(stderr, "exl3 peer P2P: %lld BAR1 launches (%lld routes, zero host bounce)\n",
                             (long long) m.p2p_calls, (long long) m.p2p_routes);
            m.p2p_calls = m.p2p_routes = 0;
            m.p2p_free();
            m.free_all();
            m.pf_free();
        } else {
            m.drop_without_free();   // freeing across contexts is unsafe; the process exit reclaims
        }
    }
    m.device = -1;
    m.failed = m.pending = false;
    m.pending_rows = 0;
    m.launches = m.rows = m.enqueues = 0;
}

bool Exl3Peer::launch(int64_t layer, const float* x, const int32_t* ids, int tokens, int k,
                      const int32_t* kind, std::string& err, Exl3PeerOutput* device_output) {
    if (!valid()) { err = failed() ? "exl3 peer: tier failed earlier" : "exl3 peer: not open"; return false; }
    Impl& m = *impl_;
    m.fault_arm("STRATA_EXL3_PEER_FAULT_LAUNCH");   // launch-only seam (open has its own)
    if (m.pending || m.pf_pending) { err = "exl3 peer: a launch is already pending"; return false; }
    // ---- full validation before ANY device switch or enqueue
    if (tokens < 0 || tokens > m.max_tokens || k < 0 || k > m.max_k) {
        err = "exl3 peer: tokens/k out of the open() caps";
        return false;
    }
    if (tokens > 0 && (x == nullptr || ids == nullptr || kind == nullptr)) {
        err = "exl3 peer: null x/ids/kind";
        return false;
    }
    const int64_t routes = (int64_t) tokens * (int64_t) k;
    if (routes > m.max_routes) { err = "exl3 peer: tokens x k overflows the open() cap"; return false; }
    int64_t m_rows = 0;
    for (int64_t i = 0; i < routes; ++i) {
        if (kind[i] != 2) continue;
        const int32_t e = ids[i];
        if (e < 0 || !has(layer, e)) {
            err = "exl3 peer: route " + std::to_string(i) + " (expert " + std::to_string(e) +
                  ") is not resident on this tier - refused, nothing enqueued";
            return false;
        }
        ++m_rows;
    }
    if (m_rows == 0) {   // empty launch: explicit no-op success
        ++m.launches;
        return true;
    }
    m.pending_rows = (int) m_rows;
    m.deferred = device_output != nullptr;
    std::memcpy(m.h_x32, x, (size_t) tokens * m.n_embd * sizeof(float));   // copied before return
    int64_t j = 0;
    for (int64_t i = 0; i < routes; ++i) {
        if (kind[i] != 2) continue;
        m.row_of[(size_t) j++] = (int) i;
    }
    bool grouped = m.multirow > 0;
    if (grouped) {
        for (int64_t q = 0; q < m_rows; ++q) {
            const auto& e = m.dev[m.where.at({layer, ids[m.row_of[(size_t) q]]})];
            // frac != 0 (half-integer K, the MiMo v2 experts): the grouped RDNA twin decodes the
            // tested configurations only up to K 4.5 with the mul1 codebook (moe_rows_grouped_impl's
            // ceiling, the same one the indexed entry enforces).  STRATA_EXL3_PEER_MULTIROW_FRAC
            // (default off; launcher trial after mixed end-to-end results - Impl note above)
            // admits exactly that range; anything wider or non-mul1 keeps the frac-safe indexed
            // fallback.
            const bool frac_ok = m.multirow_frac &&
                e.g.bits <= 4 && e.u.bits <= 4 && e.d.bits <= 4;
            if (e.g.cb != 2 || e.u.cb != 2 || e.d.cb != 2 ||
                ((e.g.frac != 0 || e.u.frac != 0 || e.d.frac != 0) && !frac_ok)) { grouped = false; break; }
        }
    }
    if (grouped)
        std::sort(m.row_of.begin(), m.row_of.begin() + m_rows, [&](int a, int b) {
            return ids[a] != ids[b] ? ids[a] < ids[b] : a < b;
        });
    int groups = 0;
    for (int64_t q = 0; q < m_rows; ++q) {
        const int i = m.row_of[(size_t) q];
        const size_t at = m.where.at({layer, ids[i]});
        m.h_g[q] = m.dev[at].g;
        m.h_u[q] = m.dev[at].u;
        m.h_d[q] = m.dev[at].d;
        m.h_rows_idx[q] = (int32_t) (i / k);
        if (grouped) {
            if (q == 0 || ids[i] != ids[m.row_of[(size_t) q - 1]] || m.h_group_rows[groups - 1] == m.multirow) {
                m.h_group_first[groups] = (int) q;
                m.h_group_rows[groups++] = 0;
            }
            ++m.h_group_rows[groups - 1];
        }
    }
    grouped = grouped && (groups < m_rows || (m.singleton_grouped && groups <= m_rows));
    if (grouped) {
        // Compact the mats per group (the grouped entry and the plan below read one trio per
        // group).  ONE pass is safe: group g's first route is >= g (every group holds >= 1
        // row), so every read h_g[first] at slot first >= g happens before that slot is
        // written, and writes never clobber a slot a later group still needs.  A SECOND pass
        // over the same arrays is NOT safe: after this pass slot q holds GROUP q's mats, not
        // route q's (first_f >= f, and route f generally lies in an earlier group), so a
        // re-chunk's h_g[first] would read a stale group's descriptor.  The width-2 fallback
        // below therefore refills from the CANONICAL m.dev/where source, never from these.
        for (int g = 0; g < groups; ++g) {
            const int first = m.h_group_first[g];
            m.h_g[g] = m.h_g[first]; m.h_u[g] = m.h_u[first]; m.h_d[g] = m.h_d[first];
        }
        if (m.native_width4) {
            // EXACT dispatcher mirror, not a conservative superset: the same COMPACTED
            // per-group arrays, the same group count and widest group, and the same
            // armed/fused inputs the grouped entry below re-reads in this call - so the
            // decision is identical and an admit can never be refused downstream.  (A
            // per-ROUTE check at groups = m_rows would NOT be equivalent:
            // native_grouped_parts' occupancy floor ceil(288 / ((outputs/128) * groups))
            // moves with the group count, so the actual window could refuse a shape the
            // precheck admitted - the width-4 fused arm would then hit the float-LDS
            // bound at wide geometry and throw.  Running the plan on the real groups
            // closes that corner by construction.)
            int widest = 1;
            for (int g = 0; g < groups; ++g) widest = std::max(widest, m.h_group_rows[g]);
            const char* ng = std::getenv("STRATA_EXL3_NATIVE_GROUPED");
            const char* rn = std::getenv("STRATA_EXL3_RDNA_NATIVE");
            int rates[3] = {0, 0, 0}, parts[3] = {0, 0, 0};
            if (ng && ng[0] != '\0' && ng[0] != '0' && rn && rn[0] == '1' &&
                exl3_native_grouped_plan(m.h_g, m.h_u, m.h_d, groups, widest, true, true, rates, parts)) {
                ++m.native_width4_calls;
                m.native_width4_rows += m_rows;
            } else {
                // Refused (native envs flipped off after open, an unsupported rate among the
                // CURRENT experts - refills included - or an infeasible shape): rebuild the
                // group table at width 2 with the SAME per-route scan the builder above used
                // (it reads only ids/row_of, untouched).  Then refill the per-group mats
                // DIRECTLY from the canonical m.dev[m.where] source of each new group's first
                // route - NOT from m.h_g, which now holds the width-4 groups' compacted
                // descriptors (a stale-group read there would compute the wrong experts, the
                // AAAABBBBCCCC bug class).  No new buffer: the same pinned slabs.  The float
                // twin fits at width 2 wherever the native fp16-4 budget fit (both are
                // max(n_embd, hidden) x 8 bytes), so this fallback is always legal, per call
                // and never sticky; non-mul1 tiles never reach here (indexed fallback above).
                int regrouped = 0;
                for (int64_t q = 0; q < m_rows; ++q) {
                    const int i = m.row_of[(size_t) q];
                    if (q == 0 || ids[i] != ids[m.row_of[(size_t) q - 1]] ||
                        m.h_group_rows[regrouped - 1] == 2) {
                        m.h_group_first[regrouped] = (int) q;
                        m.h_group_rows[regrouped++] = 0;
                    }
                    ++m.h_group_rows[regrouped - 1];
                }
                groups = regrouped;
                for (int g = 0; g < groups; ++g) {
                    const int i = m.row_of[(size_t) m.h_group_first[g]];
                    const size_t at = m.where.at({layer, ids[i]});
                    m.h_g[g] = m.dev[at].g; m.h_u[g] = m.dev[at].u; m.h_d[g] = m.dev[at].d;
                }
            }
        }
        ++m.grouped_calls; m.grouped_rows += m_rows; m.grouped_groups += groups;
    }
    // ---- enqueue only (the seam the enqueues() counter marks): no sync, no alloc, no file IO
    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) {   // a failed switch must NOT enqueue on the caller's device
        err = "exl3 peer: cannot switch to the tier device";
        return false;
    }
    struct Restore {
        int prev;
        ~Restore() { (void) cudaSetDevice(prev); }
    } restore{caller};
    bool enq = false;
    try {
        ++m.enqueues;
        const uint16_t* result = m.d_rows16;
        if (m.pack_plan && grouped) {
            // A pending launch prevents host-buffer reuse; finish/close drains
            // this stream before another callback or residency replacement.
            const PackedPlan p(tokens, m.n_embd, (int)m_rows, groups);
            if (p.bytes > m.plan_capacity) throw std::runtime_error("packed plan exceeds reserved capacity");
            auto put = [&](size_t offset, const void* src, size_t bytes) { std::memcpy(m.h_plan + offset, src, bytes); };
            put(p.x, m.h_x32, (size_t)tokens * m.n_embd * sizeof(float));
            put(p.indices, m.h_rows_idx, (size_t)m_rows * sizeof(int));
            put(p.gate, m.h_g, (size_t)groups * sizeof(Exl3Mat));
            put(p.up, m.h_u, (size_t)groups * sizeof(Exl3Mat));
            put(p.down, m.h_d, (size_t)groups * sizeof(Exl3Mat));
            put(p.first, m.h_group_first, (size_t)groups * sizeof(int));
            put(p.rows, m.h_group_rows, (size_t)groups * sizeof(int));
            enq = !m.fault_trip(err, "launch packed plan H2D") &&
                ck(cudaMemcpyAsync(m.d_plan, m.h_plan, p.bytes, cudaMemcpyHostToDevice, m.stream), "packed plan H2D", err);
            if (enq) {
                f32_to_f16_bulk((const float*)(m.d_plan + p.x), m.d_x16,
                               (int64_t)tokens * m.n_embd, m.stream);
                enq = ck(cudaGetLastError(), "packed activation conversion", err);
            }
            if (enq) {
                const Exl3MoeDevicePlan plan{(const Exl3Mat*)(m.d_plan + p.gate),
                    (const Exl3Mat*)(m.d_plan + p.up), (const Exl3Mat*)(m.d_plan + p.down),
                    (const int*)(m.d_plan + p.first), (const int*)(m.d_plan + p.rows)};
                result = exl3_moe_rows_grouped_device_plan(m.h_g, m.h_u, m.h_d,
                    m.h_group_first, m.h_group_rows, groups, (int)m_rows, m.d_x16,
                    (const int*)(m.d_plan + p.indices), plan, m.stream, *m.ws, true);
                enq = ck(cudaGetLastError(), "packed grouped FFN", err);
                ++m.packed_calls; m.packed_bytes += (int64_t)p.bytes;
            }
        } else {
            enq =
            !m.fault_trip(err, "launch x H2D") &&
            ck(cudaMemcpyAsync(m.d_x32, m.h_x32, (size_t) tokens * m.n_embd * sizeof(float),
                               cudaMemcpyHostToDevice, m.stream), "x H2D", err) &&
            [&] { f32_to_f16_bulk(m.d_x32, m.d_x16, (int64_t) tokens * m.n_embd, m.stream);
                  return cudaGetLastError() == cudaSuccess; }() &&
            !m.fault_trip(err, "launch idx H2D") &&
            ck(cudaMemcpyAsync(m.d_rows_idx, m.h_rows_idx, (size_t) m_rows * sizeof(int),
                               cudaMemcpyHostToDevice, m.stream), "idx H2D", err) &&
            [&] {
                if (grouped)
                    exl3_moe_rows_grouped(m.h_g, m.h_u, m.h_d, m.h_group_first, m.h_group_rows,
                        groups, (int) m_rows, m.d_x16, m.d_rows_idx, m.d_rows16, m.stream, *m.ws, true);
                else
                    exl3_moe_rows_indexed(m.h_g, m.h_u, m.h_d, (int) m_rows,
                                          m.d_x16, m.d_rows_idx, m.d_rows16, m.stream, *m.ws);
                return cudaGetLastError() == cudaSuccess;
            }();
        }
        enq = enq && !m.fault_trip(err, "launch rows kernel") &&
            !m.fault_trip(err, "launch rows D2H") &&
            (device_output ? device_output->enqueue(result,m.row_of.data(),(int)m_rows,m.stream,err) :
                ck(cudaMemcpyAsync(m.h_rows16, result, (size_t) m_rows * m.n_embd * sizeof(uint16_t),
                                   cudaMemcpyDeviceToHost, m.stream), "rows D2H", err));
    } catch (const std::exception& e) {
        err = std::string("exl3 peer: enqueue: ") + e.what();
        enq = false;
    }
    if (!enq) {
        m.failed = true;       // sticky until close(); nothing valid is ever advertised
        m.pending_rows = 0;
        return false;
    }
    m.pending = true;
    ++m.launches;
    m.rows += m_rows;
    return true;
}

bool Exl3Peer::finish(float* out, std::string& err) {
    if (!valid()) { err = failed() ? "exl3 peer: tier failed earlier" : "exl3 peer: not open"; return false; }
    Impl& m = *impl_;
    if (out == nullptr) {   // explicit semantics: nullptr out is ALWAYS an error, even with no
        err = "exl3 peer: finish(nullptr out)";   // pending launch (it can never complete rows)
        return false;
    }
    if (!m.pending) return true;   // no-op when nothing (or an empty launch) is pending
    if (m.deferred) { err="exl3 peer: deferred output must be consumed by the primary graph"; return false; }
    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) {
        err = "exl3 peer: cannot switch to the tier device";
        return false;
    }
    struct Restore {
        int prev;
        ~Restore() { (void) cudaSetDevice(prev); }
    } restore{caller};
    using Clock = std::chrono::steady_clock;
    const auto t0 = m.profile_finish ? Clock::now() : Clock::time_point{};
    cudaError_t e;
    while ((e = cudaStreamQuery(m.stream)) == cudaErrorNotReady) { }
    if (!ck(e, "finish", err)) { m.failed = true; m.pending = false; return false; }
    const auto t1 = m.profile_finish ? Clock::now() : Clock::time_point{};
    for (int64_t j = 0; j < m.pending_rows; ++j) {   // host scatter; destinations unique
        float* dst = out + (size_t) m.row_of[(size_t) j] * (size_t) m.n_embd;
        const uint16_t* src = m.h_rows16 + (size_t) j * (size_t) m.n_embd;
        if (m.vector_convert) cpu::f16_to_f32_exact(src, dst, (size_t) m.n_embd);
        else for (int i = 0; i < m.n_embd; ++i) dst[i] = f32_from_f16(src[i]);
    }
    if (m.profile_finish) {
        m.wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        m.scatter_ms += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
        ++m.finishes;
    }
    m.pending = false;
    m.pending_rows = 0;
    return true;
}

bool Exl3Peer::finish_deferred(std::string& err) {
    if(!valid()) {err="exl3 peer: deferred completion on invalid tier";return false;}
    auto& m=*impl_;
    if(!m.pending) return true;
    if(!m.deferred) {err="exl3 peer: launch did not select device output";return false;}
    // Enter the peer driver once to submit/progress queued work. The host no
    // longer spin-queries this stream; deferring must not also defer its kick.
    int previous=0;(void)cudaGetDevice(&previous);
    if(!switch_to(m.device)) {err="exl3 peer: deferred device switch failed";return false;}
    const auto status=cudaStreamQuery(m.stream);
    (void)cudaSetDevice(previous);
    if(status!=cudaSuccess && status!=cudaErrorNotReady) {
        err=cudaGetErrorString(status);m.failed=true;return false;
    }
    m.pending=false; m.pending_rows=0; m.deferred=false;
    return true;
}

namespace {
bool alloc_p2p_coherent(void** ptr, size_t bytes) {
#if defined(__HIP_PLATFORM_AMD__)
    if (hipExtMallocWithFlags(ptr, bytes, hipDeviceMallocUncached) == hipSuccess) return true;
    (void) hipGetLastError();
#ifdef hipDeviceMallocFinegrained
    if (hipExtMallocWithFlags(ptr, bytes, hipDeviceMallocFinegrained) == hipSuccess) return true;
    (void) hipGetLastError();
#endif
    *ptr = nullptr;
    return false;
#else
    return cudaMalloc(ptr, bytes) == cudaSuccess;
#endif
}
}  // namespace

bool Exl3Peer::open_p2p(int primary_device, int n_layers, int win_routes_cap,
                        P2pMode mode, std::string& err) {
    static constexpr const char* kBiosHint =
#if defined(_WIN32)
        "direct peer access is unavailable on this Windows GPU/runtime configuration";
#else
        "optional: enable Above 4G Decoding / Resizable BAR in BIOS and boot Linux with amd_iommu=pt to unlock PCIe BAR1 P2P";
#endif
    if (mode == P2pMode::Off) {
        err = "disabled by configuration (--peer-p2p off)";
        return false;
    }
    if (!valid()) { err = "peer tier not open"; return false; }
    Impl& m = *impl_;
    if (m.p2p_on) return true;
    if (primary_device < 0 || primary_device == m.device || n_layers < 1 || n_layers > 256 ||
        win_routes_cap < 1 || win_routes_cap > kExl3P2pMaxRoutes ||
        win_routes_cap > m.max_routes || (m.n_embd % 8) != 0) {
        err = "unsupported geometry for P2P verify windows";
        return false;
    }
    int caller = -1;
    (void) cudaGetDevice(&caller);
    struct Restore { int prev; ~Restore() { if (prev >= 0) (void) cudaSetDevice(prev); } } restore{caller};

    int can01 = 0, can10 = 0;
    if (cudaDeviceCanAccessPeer(&can01, primary_device, m.device) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&can10, m.device, primary_device) != cudaSuccess || !can01 || !can10) {
        (void) cudaGetLastError();
        err = "bidirectional PCIe P2P unavailable between GPU " + std::to_string(primary_device) +
              " and GPU " + std::to_string(m.device) + " (" + kBiosHint + ")";
        return false;
    }
    if (!switch_to(primary_device)) { err = "primary device switch failed"; return false; }
    cudaError_t e0 = cudaDeviceEnablePeerAccess(m.device, 0);
    if (e0 == cudaErrorPeerAccessAlreadyEnabled) (void) cudaGetLastError();
    else if (e0 != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("enablePeerAccess GPU ") + std::to_string(primary_device) + " -> " +
              std::to_string(m.device) + " failed (" + kBiosHint + ")";
        return false;
    }

    if (!switch_to(m.device)) { err = "peer device switch failed"; return false; }
    cudaError_t e1 = cudaDeviceEnablePeerAccess(primary_device, 0);
    if (e1 == cudaErrorPeerAccessAlreadyEnabled) (void) cudaGetLastError();
    else if (e1 != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("enablePeerAccess GPU ") + std::to_string(m.device) + " -> " +
              std::to_string(primary_device) + " failed (" + kBiosHint + ")";
        return false;
    }

    m.p2p_primary_dev = primary_device;
    m.p2p_layers = n_layers;
    m.p2p_parts16_elems = (size_t) win_routes_cap * m.n_embd;
    const size_t x16_bytes = (size_t) n_layers * m.max_tokens * m.n_embd * sizeof(uint16_t);
    const size_t peer_seq_bytes = ((size_t) n_layers * sizeof(uint32_t) + 4095u) & ~size_t(4095u);
    const size_t prim_parts16_bytes = (size_t) n_layers * m.p2p_parts16_elems * sizeof(uint16_t);
    const size_t off_prim_done = 256;
    const size_t off_peer_done = (off_prim_done + (size_t) n_layers * sizeof(uint32_t) + 255u) & ~size_t(255u);
    const size_t prim_state_bytes = (off_peer_done + (size_t) n_layers * sizeof(uint32_t) + 4095u) & ~size_t(4095u);

    if (!alloc_p2p_coherent((void**) &m.p2p_peer_x16, x16_bytes) ||
        !alloc_p2p_coherent((void**) &m.p2p_peer_x_seq, peer_seq_bytes) ||
        cudaMalloc((void**) &m.p2p_peer_blk_cnt, (size_t) n_layers * sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(m.p2p_peer_x_seq, 0, peer_seq_bytes) != cudaSuccess ||
        cudaMemset(m.p2p_peer_blk_cnt, 0, (size_t) n_layers * sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        m.p2p_free();
        err = "peer coherent VRAM buffer allocation failed";
        return false;
    }
    if (!switch_to(primary_device) ||
        !alloc_p2p_coherent((void**) &m.p2p_prim_x16, x16_bytes) ||
        !alloc_p2p_coherent((void**) &m.p2p_prim_parts16, prim_parts16_bytes) ||
        !alloc_p2p_coherent((void**) &m.p2p_prim_state, prim_state_bytes) ||
        cudaMemset(m.p2p_prim_state, 0, prim_state_bytes) != cudaSuccess ||
        cudaHostAlloc((void**) &m.p2p_h_win_gen, 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &m.p2p_m_win_gen, m.p2p_h_win_gen, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        m.p2p_free();
        err = "primary coherent VRAM buffer allocation failed";
        return false;
    }
    std::memset(m.p2p_h_win_gen, 0, 64);
    void* peer_view = nullptr;
    if (!switch_to(m.device) || cudaHostGetDevicePointer(&peer_view, m.p2p_h_win_gen, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        m.p2p_free();
        err = "peer abort mapping failed";
        return false;
    }
    m.p2p_peer_flag_view = static_cast<uint32_t*>(peer_view) + 1;
    m.p2p_dev_win_gen = reinterpret_cast<uint32_t*>(m.p2p_prim_state);
    m.p2p_prim_done = reinterpret_cast<uint32_t*>(m.p2p_prim_state + off_prim_done);
    m.p2p_peer_done = reinterpret_cast<uint32_t*>(m.p2p_prim_state + off_peer_done);

    // ---- Automatic startup BAR1 RTT & sentinel integrity probe vs blocking host bounce ----
    cudaStream_t prim_probe_st = nullptr;
    uint8_t* h_probe = nullptr;
    const int probe_tok = std::min(4, m.max_tokens);
    const int probe_routes = std::min(16, win_routes_cap);
    const size_t act_bytes = (size_t) probe_tok * m.n_embd * sizeof(uint16_t);
    const size_t ret_bytes = (size_t) probe_routes * m.n_embd * sizeof(uint16_t);
    const int act_vec4 = (int) (act_bytes / sizeof(uint4));
    const int ret_vec4 = (int) (ret_bytes / sizeof(uint4));

    if (!switch_to(primary_device) ||
        cudaStreamCreateWithFlags(&prim_probe_st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaHostAlloc((void**) &h_probe, std::max(act_bytes, ret_bytes), cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        if (prim_probe_st) (void) cudaStreamDestroy(prim_probe_st);
        if (h_probe) (void) cudaFreeHost(h_probe);
        m.p2p_free();
        err = "startup P2P probe allocation failed";
        return false;
    }
    struct ProbeClean {
        int prim_dev;
        cudaStream_t st;
        uint8_t* h_buf;
        ~ProbeClean() {
            if (h_buf) (void) cudaFreeHost(h_buf);
            if (st) {
                int cur = -1;
                (void) cudaGetDevice(&cur);
                if (switch_to(prim_dev)) (void) cudaStreamDestroy(st);
                if (cur >= 0) (void) cudaSetDevice(cur);
            }
        }
    } probe_clean{primary_device, prim_probe_st, h_probe};

    uint32_t* d_probe_ok = m.p2p_prim_done;
    uint32_t* d_prim_seq = m.p2p_peer_done;
    uint32_t h_ok_init = 1u, h_ok_out = 0u;
    (void) cudaMemcpy(d_probe_ok, &h_ok_init, sizeof(uint32_t), cudaMemcpyHostToDevice);
    (void) cudaDeviceSynchronize();
    if (switch_to(m.device)) (void) cudaDeviceSynchronize();

    auto run_bar1_batch = [&](uint32_t r_begin, uint32_t r_end, double* out_us) -> bool {
        if (!switch_to(m.device)) return false;
        exl3_p2p_probe_pong(m.p2p_peer_x16, act_vec4, m.p2p_peer_x_seq,
                            m.p2p_prim_parts16, ret_vec4, d_prim_seq, r_begin, r_end, m.stream);
        (void) cudaStreamQuery(m.stream);
        if (!switch_to(primary_device)) return false;
        const auto t0 = std::chrono::steady_clock::now();
        exl3_p2p_probe_ping(m.p2p_peer_x16, act_vec4, m.p2p_peer_x_seq,
                            m.p2p_prim_parts16, ret_vec4, d_prim_seq, d_probe_ok, r_begin, r_end, prim_probe_st);
        (void) cudaStreamQuery(prim_probe_st);
        if (cudaStreamSynchronize(prim_probe_st) != cudaSuccess) return false;
        const auto t1 = std::chrono::steady_clock::now();
        if (out_us) *out_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(r_end - r_begin);
        if (!switch_to(m.device) || cudaStreamSynchronize(m.stream) != cudaSuccess) return false;
        if (!switch_to(primary_device)) return false;
        return cudaMemcpy(&h_ok_out, d_probe_ok, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
               h_ok_out == 1u;
    };

    using Clock = std::chrono::steady_clock;
    constexpr uint32_t kWarmup = 8, kBar1Rounds = 64;
    double bar1_us = 0.0;
    bool bar1_ok = run_bar1_batch(1, 1 + kWarmup, nullptr) &&
                   run_bar1_batch(1 + kWarmup, 1 + kWarmup + kBar1Rounds, &bar1_us);
    if (!bar1_ok) {
        (void) cudaGetLastError();
        m.p2p_free();
        err = "BAR1 round-trip probe failed or timed out between GPU " + std::to_string(primary_device) +
              " and GPU " + std::to_string(m.device) + " (" + kBiosHint + ")";
        return false;
    }

    auto run_host_round = [&]() -> bool {
        if (!switch_to(primary_device) ||
            cudaMemcpyAsync(h_probe, m.p2p_prim_x16, act_bytes, cudaMemcpyDeviceToHost, prim_probe_st) != cudaSuccess ||
            cudaStreamSynchronize(prim_probe_st) != cudaSuccess) return false;
        if (!switch_to(m.device) ||
            cudaMemcpyAsync(m.d_x16, h_probe, act_bytes, cudaMemcpyHostToDevice, m.stream) != cudaSuccess ||
            cudaMemcpyAsync(h_probe, m.d_rows16, ret_bytes, cudaMemcpyDeviceToHost, m.stream) != cudaSuccess ||
            cudaStreamSynchronize(m.stream) != cudaSuccess) return false;
        if (!switch_to(primary_device) ||
            cudaMemcpyAsync(m.p2p_prim_parts16, h_probe, ret_bytes, cudaMemcpyHostToDevice, prim_probe_st) != cudaSuccess ||
            cudaStreamSynchronize(prim_probe_st) != cudaSuccess) return false;
        return true;
    };
    double host_us = 0.0;
    bool host_ok = true;
    for (int i = 0; i < 4 && host_ok; ++i) host_ok = run_host_round();
    if (host_ok) {
        constexpr int kHostRounds = 24;
        const auto t2 = Clock::now();
        for (int i = 0; i < kHostRounds && host_ok; ++i) host_ok = run_host_round();
        const auto t3 = Clock::now();
        host_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / double(kHostRounds);
    }

    // Re-zero all doorbell words after the probe before live traffic begins.
    if (!switch_to(m.device) ||
        cudaMemset(m.p2p_peer_x_seq, 0, peer_seq_bytes) != cudaSuccess ||
        !switch_to(primary_device) ||
        cudaMemset(m.p2p_prim_state, 0, prim_state_bytes) != cudaSuccess ||
        cudaMemset(m.p2p_prim_parts16, 0, prim_parts16_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        m.p2p_free();
        err = "post-probe coherent state reset failed";
        return false;
    }

    if (mode == P2pMode::Auto && host_ok && !(bar1_us < host_us * 0.90)) {
        m.p2p_free();
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "BAR1 RTT %.1f us vs host %.1f us on GPU %d <-> GPU %d "
                      "(host staging faster on this PCIe topology; pass --peer-p2p on to force)",
                      bar1_us, host_us, primary_device, m.device);
        err = buf;
        return false;
    }

    m.p2p_on = true;
    std::fprintf(stderr, "strata generate: P2P active: BAR1 RTT %.1f us vs host %.1f us "
                         "(GPU %d <-> GPU %d%s, EXL3 peer P2P, BAR1 shader write + uncached VRAM doorbell; "
                         "%zu MiB primary / %zu MiB peer)\n",
                 bar1_us, host_us, primary_device, m.device,
                 (mode == P2pMode::On && host_ok && !(bar1_us < host_us * 0.90)) ? ", forced --peer-p2p on" : "",
                 (prim_parts16_bytes + x16_bytes) >> 20, (x16_bytes + peer_seq_bytes) >> 20);
    return true;
}

bool Exl3Peer::p2p_ready() const { return impl_ != nullptr && impl_->p2p_on && valid(); }
void Exl3Peer::release_p2p_waits() { if (impl_ && impl_->p2p_on) impl_->release_p2p_waits(); }
size_t Exl3Peer::p2p_parts16_stride() const { return impl_ ? impl_->p2p_parts16_elems : 0; }
uint16_t* Exl3Peer::p2p_prim_x16_base() const { return impl_ ? impl_->p2p_prim_x16 : nullptr; }
uint16_t* Exl3Peer::p2p_peer_x16_base() const { return impl_ ? impl_->p2p_peer_x16 : nullptr; }
uint32_t* Exl3Peer::p2p_peer_x_seq() const { return impl_ ? impl_->p2p_peer_x_seq : nullptr; }
uint16_t* Exl3Peer::p2p_primary_parts16_base() const { return impl_ ? impl_->p2p_prim_parts16 : nullptr; }
uint32_t* Exl3Peer::p2p_dev_win_gen() const { return impl_ ? impl_->p2p_dev_win_gen : nullptr; }
uint32_t* Exl3Peer::p2p_mapped_win_gen() const { return impl_ ? impl_->p2p_m_win_gen : nullptr; }
uint32_t* Exl3Peer::p2p_host_win_gen() const { return impl_ ? impl_->p2p_h_win_gen : nullptr; }
uint32_t* Exl3Peer::p2p_prim_done() const { return impl_ ? impl_->p2p_prim_done : nullptr; }
uint32_t* Exl3Peer::p2p_peer_done() const { return impl_ ? impl_->p2p_peer_done : nullptr; }

bool Exl3Peer::launch_p2p(int64_t layer, const int32_t* ids, int tokens, int k,
                          const int32_t* kind, uint32_t win_gen, std::string& err) {
    if (!p2p_ready()) { err = "exl3 peer P2P: not ready"; return false; }
    Impl& m = *impl_;
    if (layer < 0 || layer >= m.p2p_layers || tokens < 0 || tokens > m.max_tokens || k < 0 || k > m.max_k) {
        err = "exl3 peer P2P: bounds check failed";
        return false;
    }
        const int64_t routes = (int64_t) tokens * k;
    if (routes > m.max_routes || (size_t) routes * m.n_embd > m.p2p_parts16_elems) { err = "exl3 peer P2P: routes overflow"; return false; }
    int64_t m_rows = 0;
    for (int64_t i = 0; i < routes; ++i) {
        if (kind[i] != 2) continue;
        const int32_t e = ids[i];
        if (e < 0 || !has(layer, e)) {
            err = "exl3 peer P2P: route not resident on peer";
            return false;
        }
        m.row_of[(size_t) m_rows++] = (int) i;
    }
    if (m_rows == 0) {
        ++m.launches;
        return true;
    }
    bool grouped = m.multirow > 0;
    if (grouped) {
        for (int64_t q = 0; q < m_rows; ++q) {
            const auto& e = m.dev[m.where.at({layer, ids[m.row_of[(size_t) q]]})];
            const bool frac_ok = m.multirow_frac && e.g.bits <= 4 && e.u.bits <= 4 && e.d.bits <= 4;
            if (e.g.cb != 2 || e.u.cb != 2 || e.d.cb != 2 ||
                ((e.g.frac != 0 || e.u.frac != 0 || e.d.frac != 0) && !frac_ok)) { grouped = false; break; }
        }
    }
    if (grouped)
        std::sort(m.row_of.begin(), m.row_of.begin() + m_rows, [&](int a, int b) {
            return ids[a] != ids[b] ? ids[a] < ids[b] : a < b;
        });
    int groups = 0;
    for (int64_t q = 0; q < m_rows; ++q) {
        const int i = m.row_of[(size_t) q];
        const size_t at = m.where.at({layer, ids[i]});
        m.h_g[q] = m.dev[at].g;
        m.h_u[q] = m.dev[at].u;
        m.h_d[q] = m.dev[at].d;
        m.h_rows_idx[q] = (int32_t) (i / k);
        if (grouped) {
            if (q == 0 || ids[i] != ids[m.row_of[(size_t) q - 1]] || m.h_group_rows[groups - 1] == m.multirow) {
                m.h_group_first[groups] = (int) q;
                m.h_group_rows[groups++] = 0;
            }
            ++m.h_group_rows[groups - 1];
        }
    }
    grouped = grouped && (groups < m_rows || (m.singleton_grouped && groups <= m_rows));
    if (grouped) {
        for (int g = 0; g < groups; ++g) {
            const int first = m.h_group_first[g];
            m.h_g[g] = m.h_g[first]; m.h_u[g] = m.h_u[first]; m.h_d[g] = m.h_d[first];
        }
        if (m.native_width4) {
            int widest = 1;
            for (int g = 0; g < groups; ++g) widest = std::max(widest, m.h_group_rows[g]);
            const char* ng = std::getenv("STRATA_EXL3_NATIVE_GROUPED");
            const char* rn = std::getenv("STRATA_EXL3_RDNA_NATIVE");
            int rates[3] = {0, 0, 0}, parts[3] = {0, 0, 0};
            if (ng && ng[0] != '\0' && ng[0] != '0' && rn && rn[0] == '1' &&
                exl3_native_grouped_plan(m.h_g, m.h_u, m.h_d, groups, widest, true, true, rates, parts)) {
                ++m.native_width4_calls;
                m.native_width4_rows += m_rows;
            } else {
                int regrouped = 0;
                for (int64_t q = 0; q < m_rows; ++q) {
                    const int i = m.row_of[(size_t) q];
                    if (q == 0 || ids[i] != ids[m.row_of[(size_t) q - 1]] ||
                        m.h_group_rows[regrouped - 1] == 2) {
                        m.h_group_first[regrouped] = (int) q;
                        m.h_group_rows[regrouped++] = 0;
                    }
                    ++m.h_group_rows[regrouped - 1];
                }
                groups = regrouped;
                for (int g = 0; g < groups; ++g) {
                    const int i = m.row_of[(size_t) m.h_group_first[g]];
                    const size_t at = m.where.at({layer, ids[i]});
                    m.h_g[g] = m.dev[at].g; m.h_u[g] = m.dev[at].u; m.h_d[g] = m.dev[at].d;
                }
            }
        }
        ++m.grouped_calls; m.grouped_rows += m_rows; m.grouped_groups += groups;
    }

    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer P2P: switch to peer failed"; return false; }
    struct Restore { int prev; ~Restore() { if (prev >= 0) (void) cudaSetDevice(prev); } } restore{caller};

    bool enq = false;
    try {
        ++m.enqueues;
        const uint16_t* peer_x_src = m.p2p_peer_x16 + (size_t) layer * m.max_tokens * m.n_embd;
        exl3_p2p_wait_stage_x16(peer_x_src, m.d_x16, tokens * m.n_embd,
                                &m.p2p_peer_x_seq[layer], win_gen, m.p2p_peer_flag_view, m.stream);
        enq = ck(cudaGetLastError(), "P2P wait+stage x16", err);

        const uint16_t* result = m.d_rows16;
        const int32_t* d_row_of_ptr = nullptr;
        if (enq && m.pack_plan && grouped) {
            size_t at = 0;
            auto take = [&](size_t b) { const size_t o = at; at = (at + b + 255u) & ~size_t(255u); return o; };
            const size_t o_row_of = take((size_t) m_rows * sizeof(int32_t));
            const size_t o_idx = take((size_t) m_rows * sizeof(int));
            const size_t o_g = take((size_t) groups * sizeof(Exl3Mat));
            const size_t o_u = take((size_t) groups * sizeof(Exl3Mat));
            const size_t o_d = take((size_t) groups * sizeof(Exl3Mat));
            const size_t o_first = take((size_t) groups * sizeof(int));
            const size_t o_rows = take((size_t) groups * sizeof(int));
            if (at > m.plan_capacity) throw std::runtime_error("P2P packed plan exceeds capacity");
            std::memcpy(m.h_plan + o_row_of, m.row_of.data(), (size_t) m_rows * sizeof(int32_t));
            std::memcpy(m.h_plan + o_idx, m.h_rows_idx, (size_t) m_rows * sizeof(int));
            std::memcpy(m.h_plan + o_g, m.h_g, (size_t) groups * sizeof(Exl3Mat));
            std::memcpy(m.h_plan + o_u, m.h_u, (size_t) groups * sizeof(Exl3Mat));
            std::memcpy(m.h_plan + o_d, m.h_d, (size_t) groups * sizeof(Exl3Mat));
            std::memcpy(m.h_plan + o_first, m.h_group_first, (size_t) groups * sizeof(int));
            std::memcpy(m.h_plan + o_rows, m.h_group_rows, (size_t) groups * sizeof(int));
            enq = ck(cudaMemcpyAsync(m.d_plan, m.h_plan, at, cudaMemcpyHostToDevice, m.stream), "P2P plan H2D", err);
            if (enq) {
                d_row_of_ptr = (const int32_t*) (m.d_plan + o_row_of);
                const Exl3MoeDevicePlan plan{
                    (const Exl3Mat*) (m.d_plan + o_g),
                    (const Exl3Mat*) (m.d_plan + o_u),
                    (const Exl3Mat*) (m.d_plan + o_d),
                    (const int*) (m.d_plan + o_first),
                    (const int*) (m.d_plan + o_rows)};
                result = exl3_moe_rows_grouped_device_plan(
                    m.h_g, m.h_u, m.h_d, m.h_group_first, m.h_group_rows,
                    groups, (int) m_rows, m.d_x16, (const int*) (m.d_plan + o_idx),
                    plan, m.stream, *m.ws, true);
                enq = ck(cudaGetLastError(), "P2P grouped FFN", err);
                ++m.packed_calls;
                m.packed_bytes += (int64_t) at;
            }
        } else if (enq) {
            std::memcpy(m.h_x32, m.row_of.data(), (size_t) m_rows * sizeof(int32_t));
            enq = ck(cudaMemcpyAsync(m.d_rows_idx, m.h_rows_idx, (size_t) m_rows * sizeof(int),
                                     cudaMemcpyHostToDevice, m.stream), "P2P idx H2D", err) &&
                  ck(cudaMemcpyAsync(m.d_x32, m.h_x32, (size_t) m_rows * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, m.stream), "P2P dst H2D", err);
            if (enq) {
                d_row_of_ptr = reinterpret_cast<const int32_t*>(m.d_x32);
                if (grouped)
                    exl3_moe_rows_grouped(m.h_g, m.h_u, m.h_d, m.h_group_first, m.h_group_rows,
                                          groups, (int) m_rows, m.d_x16, m.d_rows_idx, m.d_rows16, m.stream, *m.ws, true);
                else
                    exl3_moe_rows_indexed(m.h_g, m.h_u, m.h_d, (int) m_rows,
                                          m.d_x16, m.d_rows_idx, m.d_rows16, m.stream, *m.ws);
                enq = ck(cudaGetLastError(), "P2P indexed FFN", err);
            }
        }
        if (enq) {
            exl3_p2p_push_f16_signal(result, d_row_of_ptr, (int) m_rows, m.n_embd,
                                     m.p2p_prim_parts16 + (size_t) layer * m.p2p_parts16_elems,
                                     &m.p2p_peer_blk_cnt[layer], &m.p2p_peer_done[layer],
                                     win_gen, m.stream);
            enq = ck(cudaGetLastError(), "P2P BAR1 push+signal", err);
        }
        if (enq) {
            const auto state = cudaStreamQuery(m.stream); // kick ROCm queue before returning
            enq = state == cudaErrorNotReady || ck(state, "P2P stream query", err);
        }
    } catch (const std::exception& e) {
        err = std::string("exl3 peer P2P: ") + e.what();
        enq = false;
    }
    if (!enq) {
        m.failed = true;
        return false;
    }
    ++m.launches;
    ++m.p2p_calls;
    m.rows += m_rows;
    m.p2p_routes += m_rows;
    return true;
}

// ---- STRATA_EXL3_PEER_PREFILL: the prompt chunks' peer-owned experts (see exl3_peer.hpp) ----

bool Exl3Peer::enable_prefill(int64_t max_tokens, int k, int64_t n_expert, int64_t max_rows, std::string& err,
                              bool defer_device, bool* vram_short) {
    if (vram_short) *vram_short = false;
    if (!valid()) { err = "exl3 peer: prefill needs an open tier"; return false; }
    Impl& m = *impl_;
    if (m.pf_on) return true;
    // k is a runtime width of the transport kernels (the scatter-add takes it per launch; the
    // route plan builds with it): any top-k in 1..64 works. The historical check pinned the
    // Qwen family's 10; MiMo v2's peer tier runs with 8.
    if (k < 1 || k > 64) { err = "exl3 peer: prefill transport needs top-k in 1..64"; return false; }
    if (max_tokens <= 0 || max_tokens > 1 << 20 || n_expert <= 0 || max_rows <= 0 ||
        max_tokens > INT64_MAX / k || max_tokens > INT64_MAX / (int64_t) m.n_embd) {
        err = "exl3 peer: prefill caps out of range"; return false;
    }
    if (m.dev.empty()) { err = "exl3 peer: prefill needs resident entries"; return false; }
    const int64_t routes = max_tokens * k;
    const int64_t n = m.n_embd;
    // One pinned/device slab per layer: [ires | pair | wk | dest | groups] plus, when the recon
    // batch is on, two compacted per-batch tables [rire | rdest] (a batch may take non-consecutive
    // groups, so its rows/destinations cannot be slices of the wave-contiguous arrays).
    // The per-group tables are sized for the degenerate one-expert-per-route case (n_expert
    // groups max); the per-route arrays for the caller's row cap.
    const char* pr_env = std::getenv("STRATA_EXL3_PEER_RECON_BATCH");
    m.pf_recon = pr_env && pr_env[0] && pr_env[0] != '0';
    if (const char* cap = std::getenv("STRATA_EXL3_PEER_RECON_BATCH_MAX"); cap && cap[0])
        m.pf_recon_max = std::max(2, std::min(16, std::atoi(cap)));
    size_t off = 0;
    const auto take = [&](size_t bytes) { const size_t at = off; off = (off + bytes + 255) & ~(size_t)255; return at; };
    const size_t o_ires = take((size_t) max_rows * sizeof(int32_t));
    const size_t o_pair = take((size_t) max_rows * sizeof(int32_t));
    const size_t o_wk   = take((size_t) routes * sizeof(float));
    const size_t o_dest = take((size_t) max_rows * sizeof(int32_t));
    // C2's compacted per-batch tables and descriptors exist only when the flag is on, so a
    // flag-off (Qwen) peer prefill keeps its exact previous slab layout and sizes
    const size_t o_rire = m.pf_recon ? take((size_t) max_rows * sizeof(int32_t)) : 0;
    const size_t o_rdest = m.pf_recon ? take((size_t) max_rows * sizeof(int32_t)) : 0;
    const size_t o_grp  = take((size_t) n_expert * sizeof(Exl3Group));
    const size_t o_rgrp = m.pf_recon ? take((size_t) n_expert * sizeof(Exl3Group)) : 0;
    const size_t slab = off;
    m.pf_rgrp_off = o_rgrp;
    m.pf_off[0] = o_ires; m.pf_off[1] = o_pair; m.pf_off[2] = o_wk; m.pf_off[3] = o_dest;
    m.pf_off[4] = o_rire; m.pf_off[5] = o_rdest; m.pf_off[6] = o_grp;
    // The workspace's group buffers (wmma_x, group_y, the f16 slabs) for a whole-chunk group,
    // grown once here: no allocation under queued work.  `ws` binds to the device current at
    // each call, so this must run under the peer-device guard below.  DEFERRED mode (the peer
    // loan): these are PREFILL-ONLY buffers, so they move to the loan's own workspace
    // (ws_pf, built at each lend by prefill_ensure_device and dropped at each restore) instead
    // of sitting next to the full resident set through startup and decode; the flag-off and
    // non-deferred path keeps this exact reserve, byte for byte.
    const int in = m.dev[0].g.ki * 16, ff = m.dev[0].g.nj * 16;
    m.pf_in = in;
    m.pf_ff = ff;
    const char* pb_env = std::getenv("STRATA_EXL3_PEER_BATCH");
    m.pf_batch = pb_env && pb_env[0] && pb_env[0] != '0';
    const bool pf_qwen_geom = (in == 2560 && ff == 640) || (in == 2048 && ff == 512);
    const char* small = std::getenv("STRATA_EXL3_PEER_SMALL_BATCH");
    m.pf_small_batch = m.pf_batch && pf_qwen_geom &&
                       m.trellis_layout == Exl3TrellisLayout::Native &&
                       small && small[0] == '1' && !small[1];
    const char* accum = std::getenv("STRATA_EXL3_PEER_DOWN_ACCUMULATE");
    m.pf_down_accumulate = pf_qwen_geom &&
                           m.trellis_layout == Exl3TrellisLayout::Native &&
                           accum && accum[0] == '1' && !accum[1];
    const auto enabled = [](const char* name) {
        const char* v = std::getenv(name);
        return v && v[0] == '1' && !v[1];
    };
    m.pf_reuse_plan = enabled("STRATA_EXL3_PEER_REUSE_PREFILL_PLAN");
    m.pf_host_timing = enabled("STRATA_EXL3_PEER_PREFILL_HOST_TIMING");

    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer: cannot switch to the tier device"; return false; }
    struct Restore { int prev; ~Restore() { (void) cudaSetDevice(prev); } } restore{caller};
    m.pf_own_ws = defer_device;
    try {
        if (!defer_device)
            m.ws->reserve_group_scratch((int) max_tokens, in, ff, in, true);
        if (m.pf_batch && !defer_device)
            m.ws->reserve_expert_batch(24, (int) std::min<int64_t>(4096, max_rows), in, ff, in);
    } catch (const Exl3WorkspaceOom& e) {
        if (vram_short) *vram_short = true;
        err = e.what();
        return false;
    }
    {   // surface and clear any sticky error the setup left (the retry loop's freed attempts, a
        // refused batch reserve), so the first prefill layer's kernel checks see only their own
        // launches - the engine already does this at setup_peer; embeded callers get it here
        const cudaError_t de = cudaGetLastError();
        if (de != cudaSuccess)
            std::fprintf(stderr, "exl3 peer prefill: setup left a cuda error state: %s (cleared)\n",
                         cudaGetErrorString(de));
    }
    if (m.pf_recon && !defer_device) {   // C2's slab (2 x cap F16 matrices + padded activations): a growth failure
        try {           // is a soft refusal - the peer's prefill keeps the standalone group chain
            m.ws->reserve_recon_batch(m.pf_recon_max, (int) std::min<int64_t>(4096, max_rows), in, ff, in);
        } catch (const std::exception&) {
            std::fprintf(stderr, "exl3 peer prefill recon batch: slab did not fit; standalone groups\n");
            m.pf_recon = false;
        }
    }
    size_t free_b = 0, total_b = 0;
    const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
    const size_t need = (size_t) max_tokens * n * 2 +          // x16
                        (size_t) max_rows * n * 4 +            // rows
                        (size_t) max_tokens * n * 4 +          // sum
                        (size_t) routes * 4 * 3 + slab * 2 + ((size_t) 1 << 20);
    // STRATA_EXL3_PEER_PREFILL_BORROW's deferred mode: with the loan on, the four DEVICE buffers
    // (x16/rows/sum/slab, ~the whole `need` above) are NOT taken next to the full resident set
    // at startup - the first lend() allocates them through pf_alloc_device, into plane bytes
    // the loan just freed.  prefill_enabled() is still true and launch_prefill's existing guard
    // refuses any launch until the buffers exist, so a bug cannot compute on missing buffers.
    if (!defer_device && have_free && free_b < need) {
        if (vram_short) *vram_short = true;
        err = "exl3 peer: prefill buffers need " + std::to_string(need >> 20) + " MiB, the peer card has " +
              std::to_string(free_b >> 20) + " MiB free";
        return false;
    }
    auto alloc_d = [&](void** p, size_t bytes, const char* what) {
        if (*p) return true;
        const auto status = cudaMalloc(p, bytes);
        if (vram_short && status == cudaErrorMemoryAllocation) *vram_short = true;
        return ck(status, what, err);
    };
    if ((!defer_device &&
         (!alloc_d((void**) &m.pf_d_x16, (size_t) max_tokens * n * 2, "x16") ||
          !alloc_d((void**) &m.pf_d_rows, (size_t) max_rows * n * 4, "rows") ||
          !alloc_d((void**) &m.pf_d_sum, (size_t) max_tokens * n * 4, "sum") ||
          !alloc_d((void**) &m.pf_d_slab, slab, "plan slab"))) ||
        cudaHostAlloc((void**) &m.pf_h_slab, slab, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &m.pf_host_sum, (size_t) max_tokens * n * 4,
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaEventCreateWithFlags(&m.pf_done, cudaEventDisableTiming) != cudaSuccess) {
        m.pf_free();
        if (err.empty()) err = "exl3 peer: prefill pinned/event allocation";
        return false;
    }
    std::memset(m.pf_h_slab, 0, slab);
    {   // the destination table is a static iota: route r's rows slab position is r itself
        auto* dest = (int32_t*) ((unsigned char*) m.pf_h_slab + o_dest);
        for (int64_t i = 0; i < max_rows; ++i) dest[i] = (int32_t) i;
    }
    if (m.pf_d_slab != nullptr) {   // deferred mode leaves the views null until the first lend
        m.pf_d_ires = (int32_t*)  (m.pf_d_slab + o_ires);
        m.pf_d_pair = (int32_t*)  (m.pf_d_slab + o_pair);
        m.pf_d_wk   = (float*)    (m.pf_d_slab + o_wk);
        m.pf_d_dest = (int32_t*)  (m.pf_d_slab + o_dest);
        m.pf_d_rire = (int32_t*)  (m.pf_d_slab + o_rire);
        m.pf_d_rdest = (int32_t*) (m.pf_d_slab + o_rdest);
        m.pf_d_grp  = (Exl3Group*) (m.pf_d_slab + o_grp);
    }
    m.pf_k = (int) k;
    m.pf_n_expert = n_expert;
    m.pf_tokens_cap = max_tokens;
    m.pf_rows_cap = max_rows;
    m.pf_slab_bytes = slab;
    {
        const char* p16 = std::getenv("STRATA_EXL3_PEER_PF_F16");
        m.pf_f16 = p16 && p16[0] == '1';
    }
    m.pf_on = true;
    return true;
}

bool Exl3Peer::prefill_enabled() const { return impl_ && impl_->pf_on; }
int64_t Exl3Peer::prefill_rows_cap() const { return impl_ ? impl_->pf_rows_cap : 0; }
const float* Exl3Peer::prefill_sums_host() const { return impl_ ? impl_->pf_host_sum : nullptr; }
bool Exl3Peer::prefill_sums_f16() const { return impl_ && impl_->pf_f16; }
const uint16_t* Exl3Peer::prefill_sums16_host() const { return impl_ ? reinterpret_cast<const uint16_t*>(impl_->pf_host_sum) : nullptr; }
int64_t Exl3Peer::prefill_last_rows() const { return impl_ ? impl_->pf_last_rows : 0; }
int64_t Exl3Peer::prefill_layers() const { return impl_ ? impl_->pf_layers : 0; }
int64_t Exl3Peer::prefill_rows_total() const { return impl_ ? impl_->pf_rows_total : 0; }

// ---- STRATA_EXL3_PEER_PREFILL_BORROW ----
bool Exl3Peer::prefill_device_ready() const {
    return impl_ != nullptr && impl_->pf_d_x16 != nullptr && impl_->pf_d_rows != nullptr &&
           impl_->pf_d_sum != nullptr && impl_->pf_d_slab != nullptr;
}

bool Exl3Peer::prefill_release_device(std::string& err) {
    if (!impl_ || impl_->device < 0) { err = "exl3 peer: prefill release needs an open tier"; return false; }
    Impl& m = *impl_;
    if (m.pf_pending) { err = "exl3 peer: prefill release needs an idle prefill layer"; return false; }
    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer: prefill release device switch failed"; return false; }
    struct Restore { int prev; ~Restore() { (void) cudaSetDevice(prev); } } restore{caller};
    if (m.stream && cudaStreamSynchronize(m.stream) != cudaSuccess) {
        err = "exl3 peer: prefill release drain failed";
        return false;
    }
    // only the DEVICE buffers; the pinned slab, the mapped sums and the event stay allocated
    for (void** p : {(void**) &m.pf_d_x16, (void**) &m.pf_d_rows, (void**) &m.pf_d_sum, (void**) &m.pf_d_slab})
        if (*p) { (void) cudaFree(*p); *p = nullptr; }
    for (void** p : {(void**) &m.pf_d_ires, (void**) &m.pf_d_pair, (void**) &m.pf_d_wk, (void**) &m.pf_d_dest,
                     (void**) &m.pf_d_rire, (void**) &m.pf_d_rdest, (void**) &m.pf_d_grp})
        *p = nullptr;
    // the deferred mode's own prefill workspace goes with them (the decode workspace stays):
    // the destructor drains nothing itself, and the caller is between prompts with the tier idle
    m.ws_pf.reset();
    return true;
}

bool Exl3Peer::prefill_ensure_device(std::string& err) {
    if (!impl_ || !impl_->pf_on) { err = "exl3 peer: prefill buffers need prefill enabled"; return false; }
    if (prefill_device_ready()) return true;
    Impl& m = *impl_;
    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer: prefill re-allocation device switch failed"; return false; }
    struct Restore { int prev; ~Restore() { (void) cudaSetDevice(prev); } } restore{caller};
    if (m.pf_own_ws && !m.ws_pf) {
        // the deferred mode's prefill workspace: the reserves enable_prefill skipped, built here
        // into the lend's freed bytes (the same sizes, the same order, its own buffers).  A
        // failure destroys it and leaves the loan untouched - the next boundary retries.
        try {
            m.ws_pf = std::make_unique<Exl3MoeWorkspace>();   // binds to the peer device
            m.ws_pf->set_trellis_layout(m.trellis_layout);
            m.ws_pf->reserve_group_scratch((int) m.pf_tokens_cap, m.pf_in, m.pf_ff, m.pf_in, true);
            if (m.pf_batch)
                m.ws_pf->reserve_expert_batch(24, (int) std::min<int64_t>(4096, m.pf_rows_cap),
                                              m.pf_in, m.pf_ff, m.pf_in);
            if (m.pf_recon)
                m.ws_pf->reserve_recon_batch(m.pf_recon_max, (int) std::min<int64_t>(4096, m.pf_rows_cap),
                                             m.pf_in, m.pf_ff, m.pf_in);
        } catch (const std::exception& e) {
            m.ws_pf.reset();
            err = std::string("exl3 peer: prefill workspace re-allocation failed: ") + e.what();
            return false;
        }
    }
    return m.pf_alloc_device(err);
}

int64_t Exl3Peer::lent_experts() const { return impl_ ? (int64_t) impl_->lent.size() : 0; }
size_t Exl3Peer::lent_expert_bytes() const { return impl_ ? impl_->lent_bytes_total : 0; }
std::vector<std::pair<int32_t, int32_t>> Exl3Peer::lent_list() const {
    std::vector<std::pair<int32_t, int32_t>> out;
    if (impl_ == nullptr) return out;
    out.reserve(impl_->lent.size());
    for (const Impl::LentEntry& l : impl_->lent) out.emplace_back((int32_t) l.layer, l.expert);
    return out;
}

bool Exl3Peer::lend_experts(int count, std::string& err) {
    if (count <= 0) return true;
    if (!valid()) { err = failed() ? "exl3 peer: lend on a failed tier" : "exl3 peer: lend needs an open tier"; return false; }
    Impl& m = *impl_;
    if (m.plane_arena) { err = "exl3 peer: lend refuses the plane-arena mode (one allocation, no tail)"; return false; }
    if (m.pending || m.pf_pending) { err = "exl3 peer: lend needs an idle tier"; return false; }
    if (!m.replacing.empty()) { err = "exl3 peer: lend needs the refill stream landed"; return false; }
    const int64_t resident_now = (int64_t) (m.where.size() - m.replacing.size());
    // a quarter of the ORIGINAL subset, enforced across every lend/escalation call: computing
    // the cap from the CURRENT resident count would let successive calls creep past it
    const int64_t total_cap = (int64_t) (m.dev.size() / 4);
    const int64_t want_total = std::min<int64_t>((int64_t) m.lent.size() + count, total_cap);
    if (want_total <= (int64_t) m.lent.size()) return true;
    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer: lend device switch failed"; return false; }
    struct Restore { int prev; ~Restore() { (void) cudaSetDevice(prev); } } restore{caller};
    if (cudaStreamSynchronize(m.stream) != cudaSuccess || cudaStreamSynchronize(m.refill) != cudaSuccess) {
        err = "exl3 peer: lend stream drain failed";
        return false;
    }
    // the primary computes a lent expert's rows through its bounded one-wave scratch; keep any
    // one layer's lent share far inside it.  The subset's fill interleaves layers, so the tail
    // spreads roughly evenly and this cap only bites a drifted distribution.
    constexpr int64_t kMaxPerLayer = 32;
    std::map<int64_t, int64_t> per_layer;
    for (const Impl::LentEntry& l : m.lent) ++per_layer[l.layer];
    const auto t0 = std::chrono::steady_clock::now();
    size_t freed = 0;
    int64_t lent_before = (int64_t) m.lent.size();
    for (size_t i = m.dev.size(); i-- > 0 && (int64_t) m.lent.size() < want_total; ) {
        Impl::DevEntry& d = m.dev[i];
        const auto it = m.where.find({d.layer, d.expert});
        if (it == m.where.end() || it->second != i) continue;   // already lent (or not resident)
        if (per_layer[d.layer] >= kMaxPerLayer) continue;
        size_t bytes = 0;
        for (int p = 0; p < 9; ++p) {
            if (d.plane[p]) { (void) cudaFree(d.plane[p]); d.plane[p] = nullptr; }
            bytes += d.capacity[(size_t) p];
        }
        m.where.erase(it);
        d.g = {}; d.u = {}; d.d = {};
        d.bytes = 0;
        m.lent.push_back({d.layer, d.expert, i, d.capacity, bytes});
        m.lent_bytes_total += bytes;
        freed += bytes;
        ++per_layer[d.layer];
    }
    const int64_t n_lent = (int64_t) m.lent.size() - lent_before;
    if (n_lent > 0) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "exl3 peer loan: lent %lld tail experts (%.2f GiB freed, %lld of %lld slots) "
                             "for the prompt; %lld resident while lent, in %.1f ms\n",
                     (long long) n_lent, (double) freed / 1073741824.0, (long long) m.lent.size(),
                     (long long) m.dev.size(), (long long) resident_now - n_lent, ms);
    }
    return true;
}

// The preview is the lend walk's selection read again: per-layer caps counted from m.lent,
// the quarter-of-original-subset total cap, tail order over resident slots only.  lend_experts
// applies the identical state mutations; nothing here touches m.  A divergence between the two
// (only possible through a concurrent mutation, which the single-owner contract forbids) would
// be caught by the caller's post-lend RAM-ownership check, not silently mismatched.
bool Exl3Peer::lend_tail_preview(int count, std::vector<std::pair<int32_t, int32_t>>& out) const {
    out.clear();
    if (impl_ == nullptr || count <= 0 || !valid()) return true;
    const Impl& m = *impl_;
    const int64_t total_cap = (int64_t) (m.dev.size() / 4);
    const int64_t want_total = std::min<int64_t>((int64_t) m.lent.size() + count, total_cap);
    if (want_total <= (int64_t) m.lent.size()) return true;
    constexpr int64_t kMaxPerLayer = 32;
    std::map<int64_t, int64_t> per_layer;
    for (const Impl::LentEntry& l : m.lent) ++per_layer[l.layer];
    for (size_t i = m.dev.size(); i-- > 0 && (int64_t) m.lent.size() + (int64_t) out.size() < want_total; ) {
        const Impl::DevEntry& d = m.dev[i];
        const auto it = m.where.find({d.layer, d.expert});
        if (it == m.where.end() || it->second != i) continue;   // already lent (or not resident)
        if (per_layer[d.layer] >= kMaxPerLayer) continue;
        out.emplace_back((int32_t) d.layer, d.expert);
        ++per_layer[d.layer];
    }
    return true;
}
bool Exl3Peer::restore_lent(const std::vector<Entry>& sources, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    if (impl_ == nullptr || impl_->lent.empty()) return true;   // nothing out: a no-op, not an error
    if (!valid()) { err = failed() ? "exl3 peer: restore on a failed tier" : "exl3 peer: restore needs an open tier"; return false; }
    Impl& m = *impl_;
    if (m.pending || m.pf_pending) { err = "exl3 peer: restore needs an idle tier"; return false; }
    if (!m.replacing.empty()) { err = "exl3 peer: restore needs the refill stream landed"; return false; }
    // plan first (nothing mutated): match caller sources to lent records.  A source whose expert
    // is not lent is skipped exactly once, and one the adapt path re-admitted meanwhile (it was
    // hot in decode) is only DROPPED from the loan - restoring it would leave two slots for one
    // identity and leak the adapt's planes.
    std::vector<size_t> take;
    std::vector<const Entry*> src_of(m.lent.size(), nullptr);
    for (const Entry& s : sources) {
        for (size_t i = 0; i < m.lent.size(); ++i) {
            if (src_of[i] != nullptr || m.lent[i].layer != s.layer || m.lent[i].expert != s.expert) continue;
            if (has(s.layer, s.expert)) {   // re-admitted by adapt: the loan's record ends here
                src_of[i] = &s;
                break;
            }
            std::array<size_t, 9> sizes{};
            if (!layout(s, m.n_embd, m.hidden, sizes)) {
                err = "exl3 peer: restore source layer " + std::to_string(s.layer) + " expert " +
                      std::to_string(s.expert) + " has the wrong geometry";
                return false;
            }
            for (int p = 0; p < 9; ++p)
                if (sizes[(size_t) p] != m.lent[i].capacity[(size_t) p]) {
                    err = "exl3 peer: restore source layer " + std::to_string(s.layer) + " expert " +
                          std::to_string(s.expert) + " plane sizes changed since the lend";
                    return false;
                }
            src_of[i] = &s;
            take.push_back(i);
            break;
        }
    }
    if (take.empty()) return true;
    size_t total = 0;
    for (const size_t i : take) total += m.lent[i].bytes;
    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer: restore device switch failed"; return false; }
    struct Restore { int prev; ~Restore() { (void) cudaSetDevice(prev); } } restore{caller};
    if (cudaStreamSynchronize(m.stream) != cudaSuccess || cudaStreamSynchronize(m.refill) != cudaSuccess) {
        err = "exl3 peer: restore stream drain failed";
        return false;
    }
    // a full peer card is the NORMAL state after a prompt (the workspace grew), and the raw
    // byte check under-counts allocator rounding across thousands of plane allocations (a
    // 220-of-242 partial restore was observed that way) - so the prefill device buffers are
    // released FIRST, unconditionally, and only a still-short card is an error.  The next lend
    // re-allocates them before its first chunk launches.
    if (prefill_device_ready()) {
        std::string rel;
        if (!prefill_release_device(rel)) { err = rel; return false; }
        std::fprintf(stderr, "exl3 peer loan: released the prefill device buffers for the restore "
                             "(the next prompt re-allocates them)\n");
    }
    {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < total + ((size_t) 64 << 20)) {
            err = "exl3 peer: restore needs " + std::to_string(total >> 20) + " MiB, the peer card has " +
                  std::to_string(free_b >> 20) + " MiB free even with the prefill buffers released";
            return false;
        }
    }
    // allocate every plane first (a failure frees exactly this call's planes - the loan stays
    // exactly as it was, and the next boundary retries), then upload, then publish
    struct Restored { size_t lent_at; uint8_t* plane[9]; };
    std::vector<Restored> done;
    auto unwind = [&]() {
        for (Restored& r : done)
            for (int p = 0; p < 9; ++p)
                if (r.plane[p]) { (void) cudaFree(r.plane[p]); r.plane[p] = nullptr; }
    };
    for (const size_t i : take) {
        Restored r{};
        r.lent_at = i;
        bool ok = true;
        for (int p = 0; p < 9 && ok; ++p) {
            const size_t b = m.lent[i].capacity[(size_t) p];
            if (cudaMalloc((void**) &r.plane[p], b) != cudaSuccess) {
                err = "exl3 peer: restore plane allocation failed (" + std::to_string(done.size()) + " of " +
                      std::to_string(take.size()) + " experts back)";
                ok = false;
            }
        }
        if (!ok) { for (int p = 0; p < 9; ++p) if (r.plane[p]) (void) cudaFree(r.plane[p]); unwind(); return false; }
        done.push_back(r);
    }
    for (const Restored& r : done) {
        const Entry& s = *src_of[r.lent_at];
        const Exl3Mat mats[3] = {s.g, s.u, s.d};
        bool ok = true;
        for (int p = 0; p < 3 && ok; ++p) {
            const void* from[] = {mats[p].trellis, mats[p].suh, mats[p].svh};
            for (int q = 0; q < 3 && ok; ++q)
                ok = cudaMemcpyAsync(r.plane[(size_t) p * 3 + q], from[q],
                                     m.lent[r.lent_at].capacity[(size_t) (p * 3 + q)],
                                     cudaMemcpyHostToDevice, m.refill) == cudaSuccess;
        }
        if (!ok) {
            (void) cudaStreamSynchronize(m.refill);
            unwind();
            m.failed = true;   // the stream state is suspect: refuse everything until close()
            err = "exl3 peer: restore upload failed";
            return false;
        }
    }
    if (cudaStreamSynchronize(m.refill) != cudaSuccess) {
        unwind();
        m.failed = true;
        err = "exl3 peer: restore upload completion failed";
        return false;
    }
    // publish (noexcept from here): the open() descriptor rules, plane pointers redirected
    size_t bytes = 0;
    for (const Restored& r : done) {
        const Entry& s = *src_of[r.lent_at];
        Impl::DevEntry& d = m.dev[m.lent[r.lent_at].slot];
        const Exl3Mat host[3] = {s.g, s.u, s.d};
        Exl3Mat* devm[3] = {&d.g, &d.u, &d.d};
        for (int p = 0; p < 3; ++p) {
            devm[p]->trellis = (const uint16_t*) r.plane[(size_t) p * 3 + 0];
            devm[p]->suh = (const uint16_t*) r.plane[(size_t) p * 3 + 1];
            devm[p]->svh = (const uint16_t*) r.plane[(size_t) p * 3 + 2];
            devm[p]->ki = host[p].ki;
            devm[p]->nj = host[p].nj;
            devm[p]->bits = host[p].bits;
            devm[p]->frac = host[p].frac;
            devm[p]->cb = host[p].cb;
            devm[p]->layout = host[p].layout;
            for (int q = 0; q < 3; ++q) d.plane[(size_t) p * 3 + q] = r.plane[(size_t) p * 3 + q];
        }
        d.bytes = m.lent[r.lent_at].bytes;
        m.where[{m.lent[r.lent_at].layer, m.lent[r.lent_at].expert}] = m.lent[r.lent_at].slot;
        bytes += d.bytes;
    }
    // drop the loan's ended records: every restored one and every one the adapt path
    // re-admitted (matched but skipped above); unmatched records stay for the next boundary
    std::vector<bool> keep(m.lent.size(), true);
    size_t ended_bytes = 0;
    for (const Restored& r : done) { keep[r.lent_at] = false; ended_bytes += m.lent[r.lent_at].bytes; }
    for (size_t i = 0; i < m.lent.size(); ++i)
        if (src_of[i] != nullptr) {
            if (keep[i]) ended_bytes += m.lent[i].bytes;
            keep[i] = false;
        }
    std::vector<Impl::LentEntry> next;
    next.reserve(m.lent.size() - done.size());
    for (size_t i = 0; i < m.lent.size(); ++i)
        if (keep[i]) next.push_back(std::move(m.lent[i]));
    m.lent = std::move(next);
    m.lent_bytes_total -= std::min(m.lent_bytes_total, ended_bytes);
    m.lent_restored_total += (int64_t) done.size();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "exl3 peer loan: restored %lld experts (%.2f GiB) before decode in %.1f ms; "
                         "%lld still lent\n",
                 (long long) done.size(), (double) bytes / 1073741824.0, ms, (long long) m.lent.size());
    return true;
}

bool Exl3Peer::launch_prefill(int64_t layer, const uint16_t* x16, int64_t tokens,
                              const int32_t* ids, const uint8_t* peer_mask, const float* weights,
                              std::string& err) {
    if (!valid()) { err = failed() ? "exl3 peer: tier failed earlier" : "exl3 peer: not open"; return false; }
    Impl& m = *impl_;
    if (!m.pf_on) { err = "exl3 peer: prefill not enabled"; return false; }
    if (m.pf_d_x16 == nullptr || m.pf_d_rows == nullptr || m.pf_d_sum == nullptr || m.pf_d_slab == nullptr) {
        err = "exl3 peer: prefill device buffers are released (a loan restore freed them; the next "
              "lend re-allocates them before its first chunk)";
        return false;
    }
    if (m.pending || m.pf_pending) { err = "exl3 peer: a launch is already pending"; return false; }
    if (tokens <= 0 || tokens > m.pf_tokens_cap) { err = "exl3 peer: prefill tokens out of the enabled cap"; return false; }
    if (!x16 || !ids || !peer_mask || !weights) { err = "exl3 peer: prefill null x16/ids/mask/weights"; return false; }
    const int64_t routes = tokens * m.pf_k;

    // ---- host plan (before any enqueue): the masked routes, expert-major, per route validated
    using Clock = std::chrono::steady_clock;
    const auto plan_start = m.pf_host_timing ? Clock::now() : Clock::time_point{};
    Exl3RoutePlan local_plan;
    auto& plan = m.pf_reuse_plan ? m.pf_plan : local_plan;
    plan.build(ids, (int) tokens, m.pf_k, (int) m.pf_n_expert);
    unsigned char* h = (unsigned char*) m.pf_h_slab;
    std::memcpy((float*) (h + m.pf_off[2]), weights, (size_t) routes * sizeof(float));
    auto* out_ires = (int32_t*) (h + m.pf_off[0]);
    auto* out_pair = (int32_t*) (h + m.pf_off[1]);
    auto* out_grp  = (Exl3Group*) (h + m.pf_off[6]);
    m.pf_first.clear();
    m.pf_rowsn.clear();
    m.pf_batch_end.clear();
    int64_t total = 0;
    int groups = 0;
    struct Cand { size_t plan_g; size_t slot; int taken; int bits; int frac; };
    std::vector<Cand> cands;
    cands.reserve(plan.experts.size());
    for (size_t g = 0; g < plan.experts.size(); ++g) {
        const int32_t e = plan.experts[g];
        size_t slot = SIZE_MAX;
        int taken = 0;
        for (int r = plan.offsets[g]; r < plan.offsets[g + 1]; ++r) {
            const int dst = plan.destinations[(size_t) r];
            if (!peer_mask[dst]) continue;
            if (taken == 0) {
                const auto it = m.where.find({layer, e});
                if (it != m.where.end()) slot = it->second;
                if (slot == SIZE_MAX) {
                    err = "exl3 peer: prefill mask routes expert " + std::to_string(e) +
                          " (layer " + std::to_string(layer) + ") not resident on this tier";
                    return false;
                }
            }
            ++taken;
        }
        if (taken == 0) continue;
        const auto& d = m.dev[slot];
        cands.push_back(Cand{g, slot, taken, d.g.bits, d.g.frac});
    }
    if (m.pf_batch && !m.pf_recon && cands.size() > 1) {
        std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.bits != b.bits) return a.bits < b.bits;
            if (a.frac != b.frac) return a.frac < b.frac;
            return a.taken > b.taken;
        });
    }
    for (const Cand& c : cands) {
        int taken = 0;
        for (int r = plan.offsets[c.plan_g]; r < plan.offsets[c.plan_g + 1]; ++r) {
            const int dst = plan.destinations[(size_t) r];
            if (!peer_mask[dst]) continue;
            out_ires[total + taken] = dst / m.pf_k;
            out_pair[total + taken] = dst;
            ++taken;
        }
        const auto& d = m.dev[c.slot];
        out_grp[groups] = Exl3Group{d.g, d.u, d.d, 0, taken};
        m.pf_first.push_back((int) total);
        m.pf_rowsn.push_back(taken);
        ++groups;
        total += taken;
    }
    if (total == 0) return true;   // nothing peer-owned this layer: explicit no-op success
    if (total > m.pf_rows_cap) { err = "exl3 peer: prefill rows over the enabled cap"; return false; }
    // STRATA_EXL3_PEER_BATCH: consecutive groups with >= 16 rows each, one row-tile regime and
    // <= 4096 rows total run as one exl3_moe_expert_batch launch chain (the group descriptors'
    // `first` becomes the within-batch prefix, as that entry validates).  Anything else -
    // small groups, regime changes, lone tails - stays a standalone group_wmma call.
    m.pf_batch_end.assign((size_t) groups, -1);
    int recon_batches = 0, recon_rows = 0;
    if (m.pf_recon) {
        // STRATA_EXL3_PEER_RECON_BATCH: >=16-row groups (the reconstruct+BLAS regime - the
        // frac/low-K experts the WMMA batch rejects) batch through exl3_moe_recon_batch.  Members
        // may be NON-CONSECUTIVE (the expert-ID plan interleaves big and small groups freely), so
        // each batch gets compacted token-row/destination tables [rire | rdest] and a compacted
        // descriptor run in the slab - the destination values are the members' own slab rows, so
        // every member's weighted sum still scatters from its consecutive [first, first+rows)
        // range.  Padding to the batch's widest group stays within a factor of two; cap
        // pf_recon_max experts and 4096 padded rows.  Lone/small groups stay standalone.
        auto* rire = (int32_t*) (h + m.pf_off[4]);
        auto* rdest = (int32_t*) (h + m.pf_off[5]);
        auto* rgrp = (Exl3Group*) (h + m.pf_rgrp_off);
        std::vector<uint8_t> taken((size_t) groups, 0);
        int compact = 0, rgrp_at = 0;
        m.pf_recon_m.clear();
        m.pf_recon_mbegin.assign((size_t) groups, -1);
        m.pf_recon_mend.assign((size_t) groups, 0);
        m.pf_recon_base.assign((size_t) groups, 0);
        m.pf_recon_desc.assign((size_t) groups, 0);
        m.pf_recon_rows.assign((size_t) groups, 0);
        int i = 0;
        while (i < groups) {
            if (taken[(size_t) i] || m.pf_rowsn[(size_t) i] < 16 || m.pf_rowsn[(size_t) i] > 4096) { ++i; continue; }
            const int base = compact;                    // this batch's rire/rdest base
            const int desc = rgrp_at;                    // ... and its rgrp descriptor offset
            int members = 0, rows_total = 0, widest = 0;
            const int member_begin = (int) m.pf_recon_m.size();
            for (int q = i; q < groups; ++q) {
                const int rows = m.pf_rowsn[(size_t) q];
                if (taken[(size_t) q] || rows < 16 || rows > 4096) continue;
                if (widest > 0 && (rows < (widest + 1) / 2 || rows > 2 * widest)) continue;  // padding <= 2x
                if ((members + 1) * std::max(widest, rows) > 4096 || members >= m.pf_recon_max) break;
                for (int r = 0; r < rows; ++r) {
                    rire[(size_t) base + rows_total + r] = out_ires[(size_t) m.pf_first[(size_t) q] + r];
                    rdest[(size_t) base + rows_total + r] = m.pf_first[(size_t) q] + r;
                }
                rgrp[rgrp_at + members] =
                    Exl3Group{out_grp[q].gate, out_grp[q].up, out_grp[q].down, rows_total, rows};
                m.pf_recon_m.push_back(q);
                taken[(size_t) q] = 1;
                rows_total += rows;
                widest = std::max(widest, rows);
                ++members;
            }
            if (members >= 2) {
                m.pf_recon_mbegin[(size_t) i] = member_begin;
                m.pf_recon_mend[(size_t) i] = (int) m.pf_recon_m.size();
                m.pf_recon_base[(size_t) i] = base;
                m.pf_recon_desc[(size_t) i] = desc;
                m.pf_recon_rows[(size_t) i] = rows_total;
                for (int q = member_begin; q < (int) m.pf_recon_m.size(); ++q)
                    m.pf_batch_end[(size_t) m.pf_recon_m[(size_t) q]] = -2;   // consumed by a batch
                ++recon_batches;
                recon_rows += rows_total;
                compact += rows_total;
                rgrp_at += members;
            } else {   // a lone anchor: not worth a batch, leave it standalone
                m.pf_recon_m.resize((size_t) member_begin);
                taken[(size_t) i] = 0;
            }
            ++i;
        }
    } else if (m.pf_batch) {
        int i = 0;
        while (i < groups) {
            const bool small = m.pf_rowsn[(size_t) i] < 16;
            if (small && !m.pf_small_batch) { ++i; continue; }
            int j = i, rows = 0;
            // one K per launch (the WMMA batch's stride/decode are per-(bits, frac)): a K2/K2.5
            // mix ends the run and the next K starts its own batch on the following pass
            while (j < groups && j - i < 24 &&
                   (m.pf_rowsn[(size_t) j] < 16) == small &&
                   (m.pf_rowsn[(size_t) j] >= 24) == (m.pf_rowsn[(size_t) i] >= 24) &&
                   (m.pf_rowsn[(size_t) j] >= 56) == (m.pf_rowsn[(size_t) i] >= 56) &&
                   out_grp[j].gate.bits == out_grp[i].gate.bits &&
                   out_grp[j].gate.frac == out_grp[i].gate.frac &&
                   rows + m.pf_rowsn[(size_t) j] <= 4096) {
                rows += m.pf_rowsn[(size_t) j];
                ++j;
            }
            if (j - i >= 2) {
                int prefix = 0;
                for (int q = i; q < j; ++q) {
                    out_grp[q].first = prefix;           // the batched entry's within-batch prefix
                    prefix += m.pf_rowsn[(size_t) q];
                    m.pf_batch_end[(size_t) q] = j;      // every member points one past the batch
                }
                i = j;
            } else {
                ++i;
            }
        }
    }
    m.pf_groups = groups;
    m.pf_last_rows = total;

    const auto submit_start = m.pf_host_timing ? Clock::now() : Clock::time_point{};

    // ---- enqueue only
    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer: cannot switch to the tier device"; return false; }
    struct Restore { int prev; ~Restore() { (void) cudaSetDevice(prev); } } restore{caller};
    // the deferred mode's prefill workspace when the loan built one, the shared tier workspace
    // otherwise (the flag-off and non-deferred path sees exactly its previous workspace)
    Exl3MoeWorkspace& ws = m.ws_pf ? *m.ws_pf : *m.ws;
    bool enq = true;
    try {
        // the recon batches' descriptor count (their slab region follows grp); the mbegin/mend
        // tables exist only when the recon arm built them this layer - reading them with the arm
        // off (the PEER_BATCH-only combination) indexes empty vectors.  The upload covers the
        // whole slab through its last live region: the rgrp run when the recon arm is on (its
        // offset already sits past the grp region), the grp region itself otherwise (the
        // PEER_BATCH-only arm still needs its descriptors on the device).
        int recon_desc = 0;
        size_t used;
        if (m.pf_recon) {
            for (int g = 0; g < groups; ++g)
                if (m.pf_recon_mbegin[(size_t) g] >= 0)
                    recon_desc = m.pf_recon_mend[(size_t) g];
            used = m.pf_rgrp_off + (size_t) recon_desc * sizeof(Exl3Group);
        } else {
            used = m.pf_off[6] + (size_t) groups * sizeof(Exl3Group);
        }
        enq = ck(cudaMemcpyAsync(m.pf_d_slab, m.pf_h_slab, used, cudaMemcpyHostToDevice, m.stream),
                 "prefill plan H2D", err) &&
              ck(cudaMemcpyAsync(m.pf_d_x16, x16, (size_t) tokens * m.n_embd * sizeof(uint16_t),
                                 cudaMemcpyHostToDevice, m.stream), "prefill x16 H2D", err) &&
              ck(cudaMemsetAsync(m.pf_d_sum, 0, (size_t) tokens * m.n_embd * sizeof(float), m.stream),
                 "prefill sums clear", err);
        // A batch's rows are consecutive in the rows slab, so its scatter-add is ONE launch over
        // the whole range; the batched FFN scatters its output rows through the iota dest table.
        auto standalone = [&](int g) {
            const int rowsn = m.pf_rowsn[(size_t) g];
            const int h_first = m.pf_first[(size_t) g];
            const auto& mat = out_grp[g];
            if (m.pf_down_accumulate) {
                // The stable route plan emits each expert's rows in token order;
                // strict monotonicity proves no two blocks update the same sum row.
                bool unique = true;
                for (int r = 1; r < rowsn && unique; ++r)
                    unique = out_ires[h_first+r-1] < out_ires[h_first+r];
                if (unique && exl3_moe_group_wmma_accumulate(mat.gate, mat.up, mat.down, rowsn,
                        m.pf_d_x16, m.pf_d_ires + h_first, m.pf_d_sum, m.pf_d_wk,
                        m.pf_d_pair + h_first, m.pf_k, m.stream, ws)) {
                    ++m.pf_down_accumulated;
                    if (rowsn < 16) ++m.pf_small_wmma_groups;
                    return;
                }
            }
            float* dst = m.pf_d_rows + (size_t) h_first * m.n_embd;
            if (!exl3_moe_group_wmma(out_grp[g].gate, out_grp[g].up, out_grp[g].down, rowsn,
                                     m.pf_d_x16, m.pf_d_ires + h_first, dst, m.stream, ws))
                exl3_moe_group_gemm(out_grp[g].gate, out_grp[g].up, out_grp[g].down, rowsn,
                                    m.pf_d_x16, m.pf_d_ires + h_first, dst, m.stream, ws);
            else if (rowsn < 16)
                ++m.pf_small_wmma_groups;
            exl3_pf_scatter_add(m.pf_d_sum, dst, m.pf_d_wk, m.pf_d_pair + h_first,
                                rowsn, m.pf_k, m.n_embd, m.stream);
        };
        int g = 0;
        while (enq && g < groups) {
            if (m.pf_recon) {
                const int mb = m.pf_recon_mbegin[(size_t) g];
                if (mb >= 0) {
                    // the batch's compacted descriptors live in the slab's rgrp run (uploaded with
                    // the plan); its rows scatter to the members' OWN slab ranges, so every
                    // member's weighted sum stays its consecutive [first, first+rows) launch
                    const int me = m.pf_recon_mend[(size_t) g];
                    auto* rgrp = (Exl3Group*) ((unsigned char*) m.pf_h_slab + m.pf_rgrp_off);
                    if (exl3_moe_recon_batch(rgrp + m.pf_recon_desc[(size_t) g], me - mb, m.pf_d_x16,
                                             m.pf_d_rire + m.pf_recon_base[(size_t) g],
                                             m.pf_d_rdest + m.pf_recon_base[(size_t) g],
                                             m.pf_d_rows, m.stream, ws)) {
                        for (int q = mb; q < me; ++q) {
                            const int member = m.pf_recon_m[(size_t) q];
                            const int first = m.pf_first[(size_t) member];
                            exl3_pf_scatter_add(m.pf_d_sum, m.pf_d_rows + (size_t) first * m.n_embd,
                                                m.pf_d_wk, m.pf_d_pair + first,
                                                m.pf_rowsn[(size_t) member], m.pf_k, m.n_embd, m.stream);
                        }
                        ++m.pf_recon_batches;
                        ++g;
                        continue;
                    }
                    // refused (unexpected): this group falls through to its standalone chain
                } else if (m.pf_batch_end[(size_t) g] == -2) {
                    ++g;   // consumed by an earlier batch of this layer
                    continue;
                }
                standalone(g);
                ++g;
                continue;
            }
            const int j = m.pf_batch_end[(size_t) g];
            const bool small = m.pf_rowsn[(size_t) g] < 16;
            if (j >= g + 2 &&
                exl3_moe_expert_batch((const Exl3Group*) ((unsigned char*) m.pf_h_slab + m.pf_off[6]) + g,
                                      j - g, m.pf_d_x16, m.pf_d_ires + m.pf_first[(size_t) g],
                                      m.pf_d_dest + m.pf_first[(size_t) g], m.pf_d_rows, m.stream, ws, small,
                                      m.pf_d_grp + g)) {
                if (small) {
                    // Several experts can contribute to one token. Keep the
                    // standalone per-expert accumulation order and launches.
                    for (int q = g; q < j; ++q) {
                        const int first = m.pf_first[(size_t) q];
                        exl3_pf_scatter_add(m.pf_d_sum, m.pf_d_rows + (size_t) first * m.n_embd,
                                            m.pf_d_wk, m.pf_d_pair + first,
                                            m.pf_rowsn[(size_t) q], m.pf_k, m.n_embd, m.stream);
                    }
                    ++m.pf_small_batches;
                    m.pf_small_batched_groups += j - g;
                    g = j;
                    continue;
                }
                const int rows = (int) ((j < groups ? (int64_t) m.pf_first[(size_t) j] : total) -
                                        (int64_t) m.pf_first[(size_t) g]);
                exl3_pf_scatter_add(m.pf_d_sum, m.pf_d_rows + (size_t) m.pf_first[(size_t) g] * m.n_embd,
                                    m.pf_d_wk, m.pf_d_pair + m.pf_first[(size_t) g],
                                    rows, m.pf_k, m.n_embd, m.stream);
                ++m.pf_batches;
                g = j;   // the whole batch is dispatched; skip its members
                continue;
            }
            standalone(g);   // a batch start that the entry refused (unexpected) or a lone group
            ++g;
        }
        if (enq && m.pf_f16) {
            f32_to_f16_bulk(m.pf_d_sum, m.pf_d_x16, tokens * m.n_embd, m.stream);
            enq = ck(cudaGetLastError(), "prefill sums f16 convert", err) &&
                  ck(cudaMemcpyAsync(m.pf_host_sum, m.pf_d_x16, (size_t) tokens * m.n_embd * sizeof(uint16_t),
                                     cudaMemcpyDeviceToHost, m.stream), "prefill sums16 D2H", err) &&
                  ck(cudaEventRecord(m.pf_done, m.stream), "prefill done event", err);
        } else {
            enq = enq && ck(cudaGetLastError(), "prefill FFN chain", err) &&
                  ck(cudaMemcpyAsync(m.pf_host_sum, m.pf_d_sum, (size_t) tokens * m.n_embd * sizeof(float),
                                     cudaMemcpyDeviceToHost, m.stream), "prefill sums D2H", err) &&
                  ck(cudaEventRecord(m.pf_done, m.stream), "prefill done event", err);
        }
    } catch (const std::exception& e) {
        err = std::string("exl3 peer: prefill enqueue: ") + e.what();
        enq = false;
    }
    if (!enq) {
        m.failed = true;   // sticky until close(); same contract as the decode launch
        m.pf_last_rows = 0;
        return false;
    }
    m.pf_pending = true;
    ++m.pf_layers;
    m.pf_rows_total += total;
    m.pf_groups_total += groups;
    if (m.pf_host_timing) {
        m.pf_plan_ms += std::chrono::duration<double, std::milli>(submit_start - plan_start).count();
        m.pf_submit_ms += std::chrono::duration<double, std::milli>(Clock::now() - submit_start).count();
    }
    return true;
}

bool Exl3Peer::finish_prefill(std::string& err) {
    if (!valid()) { err = failed() ? "exl3 peer: tier failed earlier" : "exl3 peer: not open"; return false; }
    Impl& m = *impl_;
    if (!m.pf_pending) return true;
    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer: cannot switch to the tier device"; return false; }
    struct Restore { int prev; ~Restore() { (void) cudaSetDevice(prev); } } restore{caller};
    using Clock = std::chrono::steady_clock;
    const auto start = m.pf_host_timing ? Clock::now() : Clock::time_point{};
    cudaError_t e;
    while ((e = cudaEventQuery(m.pf_done)) == cudaErrorNotReady) { }
    if (m.pf_host_timing)
        m.pf_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (e != cudaSuccess) {
        err = std::string("exl3 peer: prefill layer failed: ") + cudaGetErrorString(e);
        m.failed = true;
        return false;
    }
    m.pf_pending = false;
    return true;
}

}  // namespace strata::kernels
