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

}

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

    bool multirow_frac = false;
    bool pack_plan = false;
    uint8_t *h_plan = nullptr, *d_plan = nullptr;
    size_t plan_capacity = 0;
    int64_t packed_calls = 0, packed_bytes = 0;
    int64_t grouped_calls = 0, grouped_rows = 0, grouped_groups = 0;

    bool native_width4 = false;
    bool native_width8 = false;
    int64_t native_width4_calls = 0, native_width4_rows = 0;
    int64_t finishes = 0;
    double wait_ms = 0, scatter_ms = 0;

    Exl3TrellisLayout trellis_layout = Exl3TrellisLayout::Native;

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

        uint8_t* plane[9] = {};
        Exl3Mat g, u, d;
        size_t bytes = 0;
        std::array<size_t, 9> capacity{};
    };
    std::vector<DevEntry> dev;
    uint8_t* plane_arena = nullptr;
    std::map<std::pair<int64_t, int32_t>, size_t> where;
    int64_t fast_n_layers = 0;
    int32_t fast_n_expert = 0;
    std::vector<int32_t> fast_where;

    inline int32_t fast_slot(int64_t layer, int32_t expert) const {
        if ((uint64_t) layer < (uint64_t) fast_n_layers && (uint32_t) expert < (uint32_t) fast_n_expert)
            return fast_where[(size_t) layer * (size_t) fast_n_expert + (size_t) expert];
        const auto it = where.find({layer, expert});
        return (it != where.end() && it->second != SIZE_MAX) ? (int32_t) it->second : -1;
    }
    inline void fast_set(int64_t layer, int32_t expert, int32_t slot) {
        if ((uint64_t) layer < (uint64_t) fast_n_layers && (uint32_t) expert < (uint32_t) fast_n_expert)
            fast_where[(size_t) layer * (size_t) fast_n_expert + (size_t) expert] = slot;
    }

    float* d_x32 = nullptr;
    uint16_t* d_x16 = nullptr;
    int* d_rows_idx = nullptr;
    uint16_t* d_rows16 = nullptr;

    float* h_x32 = nullptr;
    int32_t* h_rows_idx = nullptr;
    int *h_group_first = nullptr, *h_group_rows = nullptr;
    uint16_t* h_rows16 = nullptr;
    Exl3Mat *h_g = nullptr, *h_u = nullptr, *h_d = nullptr;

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
    std::unique_ptr<Exl3MoeWorkspace> ws;

    std::unique_ptr<Exl3MoeWorkspace> p2p_graph_ws;

    std::unique_ptr<Exl3MoeWorkspace> ws_pf;
    bool pf_own_ws = false;
    int pf_in = 0, pf_ff = 0;

    bool pf_on = false;
    bool pf_pending = false;
    bool pf_batch = false;

    bool pf_recon = false;

    int pf_recon_max = 8;
    int64_t pf_recon_batches = 0;
    size_t pf_rgrp_off = 0;
    std::vector<int> pf_recon_m;
    std::vector<int> pf_recon_mbegin;
    std::vector<int> pf_recon_mend;
    std::vector<int> pf_recon_base;
    std::vector<int> pf_recon_desc;
    std::vector<int> pf_recon_rows;
    int pf_k = 0;
    int64_t pf_n_expert = 0;
    int64_t pf_tokens_cap = 0, pf_rows_cap = 0;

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
    uint16_t* pf_d_x16 = nullptr;
    float* pf_d_rows = nullptr;
    float* pf_d_sum = nullptr;
    float* pf_d_wk = nullptr;
    int32_t* pf_d_ires = nullptr;
    int32_t* pf_d_pair = nullptr;
    int32_t* pf_d_dest = nullptr;
    int32_t* pf_d_rire = nullptr;
    int32_t* pf_d_rdest = nullptr;
    Exl3Group* pf_d_grp = nullptr;
    float* pf_host_sum = nullptr;
    cudaEvent_t pf_done = nullptr;

    uint8_t* pf_h_slab = nullptr;
    uint8_t* pf_d_slab = nullptr;
    size_t pf_slab_bytes = 0;
    size_t pf_off[7] = {};
    int pf_groups = 0;
    std::vector<int> pf_first;
    std::vector<int> pf_rowsn;
    std::vector<int> pf_batch_end;
    struct PfCand { size_t plan_g; size_t slot; int taken; int bits; int frac; };
    std::vector<PfCand> pf_cands;
    std::vector<uint8_t> pf_taken;

    bool p2p_on = false;
    bool p2p_graph_on = false;
    int p2p_primary_dev = -1;
    int p2p_layers = 0;
    int p2p_win_routes_cap = 0;
    int p2p_table_stride = 512;
    size_t p2p_parts16_elems = 0;
    uint16_t* p2p_prim_x16 = nullptr;
    uint16_t* p2p_peer_x16 = nullptr;
    int32_t* p2p_peer_ids = nullptr;
    uint32_t* p2p_peer_x_seq = nullptr;
    uint32_t* p2p_peer_blk_cnt = nullptr;
    uint32_t* p2p_peer_gen_view = nullptr;
    uint32_t* p2p_peer_flag_view = nullptr;
    uint16_t* p2p_prim_parts16 = nullptr;
    uint8_t* p2p_prim_state = nullptr;
    uint8_t* p2p_prim_peer_bitmap = nullptr;
    std::vector<uint8_t> p2p_h_bitmap;
    Exl3Mat* p2p_h_table = nullptr;
    Exl3Mat* p2p_d_table = nullptr;
    uint32_t* p2p_d_peer_win_gen = nullptr;
    uint32_t* p2p_d_peer_aborted = nullptr;
    int* p2p_d_peer_ng = nullptr;
    Exl3Mat *p2p_graph_gate = nullptr, *p2p_graph_up = nullptr, *p2p_graph_down = nullptr;
    int *p2p_graph_gfirst = nullptr, *p2p_graph_grows = nullptr;
    int *p2p_graph_in_rows = nullptr, *p2p_graph_dest = nullptr;
    std::vector<int> p2p_rate_gu, p2p_rate_d;
    static constexpr int kP2pMaxGraphT = 8;
    std::array<cudaGraph_t, kP2pMaxGraphT + 1> p2p_graph{};
    std::array<cudaGraphExec_t, kP2pMaxGraphT + 1> p2p_graph_exec{};
    std::array<int, kP2pMaxGraphT + 1> p2p_graph_k{};
    uint32_t* p2p_dev_win_gen = nullptr;
    uint32_t* p2p_prim_done = nullptr;
    uint32_t* p2p_peer_done = nullptr;
    uint32_t* p2p_h_win_gen = nullptr;
    uint32_t* p2p_m_win_gen = nullptr;
    int64_t p2p_calls = 0, p2p_routes = 0, p2p_graph_windows = 0;
    double pf_bw_gbs = 0.0;

    void p2p_destroy_graphs_on_peer() {
        for (int t = 0; t <= kP2pMaxGraphT; ++t) {
            if (p2p_graph_exec[(size_t) t]) {
                (void) cudaGraphExecDestroy(p2p_graph_exec[(size_t) t]);
                p2p_graph_exec[(size_t) t] = nullptr;
            }
            if (p2p_graph[(size_t) t]) {
                (void) cudaGraphDestroy(p2p_graph[(size_t) t]);
                p2p_graph[(size_t) t] = nullptr;
            }
            p2p_graph_k[(size_t) t] = 0;
        }
    }

    bool p2p_rebuild_tables(bool sync_all, const std::vector<int>* dirty_layers = nullptr) {
        if (p2p_layers <= 0 || p2p_table_stride <= 0 || !p2p_prim_peer_bitmap) return true;
        int prev = -1;
        (void) cudaGetDevice(&prev);
        struct Restore { int p; ~Restore() { if (p >= 0) (void) cudaSetDevice(p); } } restore{prev};
        const bool band8 = (trellis_layout == Exl3TrellisLayout::Band8);
        std::vector<uint8_t> dirty((size_t) p2p_layers, sync_all ? 1u : 0u);
        if (!sync_all && dirty_layers) {
            for (int l : *dirty_layers)
                if (l >= 0 && l < p2p_layers) dirty[(size_t) l] = 1u;
        }
        bool invalidate_graphs = false;
        for (int l = 0; l < p2p_layers; ++l) {
            if (!dirty[(size_t) l]) continue;
            uint8_t* bm = p2p_h_bitmap.data() + (size_t) l * p2p_table_stride;
            std::memset(bm, 0, (size_t) p2p_table_stride);
            Exl3Mat* tbl = p2p_h_table ? (p2p_h_table + (size_t) l * 3 * p2p_table_stride) : nullptr;
            if (tbl) std::fill_n(tbl, 3 * (size_t) p2p_table_stride, Exl3Mat{});
            int r_gu = 0, r_d = 0;
            for (int e = 0; e < p2p_table_stride; ++e) {
                const int32_t s = fast_slot(l, e);
                if (s < 0) continue;
                bm[e] = 1u;
                if (tbl) {
                    const auto& de = dev[(size_t) s];
                    tbl[e] = de.g;
                    tbl[p2p_table_stride + e] = de.u;
                    tbl[2 * p2p_table_stride + e] = de.d;
                    r_gu |= exl3_native_rate_bit(de.g.bits, de.g.frac, band8) |
                            exl3_native_rate_bit(de.u.bits, de.u.frac, band8);
                    r_d  |= exl3_native_rate_bit(de.d.bits, de.d.frac, band8);
                }
            }
            if (p2p_graph_on && l < (int) p2p_rate_gu.size()) {
                const int old_gu = p2p_rate_gu[(size_t) l], old_d = p2p_rate_d[(size_t) l];
                if (!sync_all && ((r_gu & ~old_gu) != 0 || (r_d & ~old_d) != 0 ||
                                  ((old_gu == 0) != (r_gu == 0)) || ((old_d == 0) != (r_d == 0))))
                    invalidate_graphs = true;
                p2p_rate_gu[(size_t) l] = sync_all ? r_gu : (old_gu | r_gu);
                p2p_rate_d[(size_t) l] = sync_all ? r_d : (old_d | r_d);
                if (r_gu == 0 || r_d == 0) {
                    p2p_rate_gu[(size_t) l] = r_gu;
                    p2p_rate_d[(size_t) l] = r_d;
                }
            }
        }
        if (p2p_d_table && p2p_h_table) {
            if (!switch_to(device)) return false;
            if (invalidate_graphs) {
                if (stream) (void) cudaStreamSynchronize(stream);
                p2p_destroy_graphs_on_peer();
            }
            if (sync_all) {
                if (cudaMemcpy(p2p_d_table, p2p_h_table,
                               (size_t) p2p_layers * 3 * p2p_table_stride * sizeof(Exl3Mat),
                               cudaMemcpyHostToDevice) != cudaSuccess)
                    return false;
            } else {
                const size_t row_b = 3 * (size_t) p2p_table_stride * sizeof(Exl3Mat);
                for (int l = 0; l < p2p_layers; ++l) {
                    if (!dirty[(size_t) l]) continue;
                    const size_t off = (size_t) l * 3 * p2p_table_stride;
                    if (cudaMemcpyAsync(p2p_d_table + off, p2p_h_table + off, row_b,
                                        cudaMemcpyHostToDevice, stream) != cudaSuccess)
                        return false;
                }
                if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            }
        }
        if (p2p_primary_dev >= 0 && switch_to(p2p_primary_dev)) {
            if (sync_all) {
                if (cudaMemcpy(p2p_prim_peer_bitmap, p2p_h_bitmap.data(),
                               (size_t) p2p_layers * p2p_table_stride,
                               cudaMemcpyHostToDevice) != cudaSuccess)
                    return false;
            } else {
                for (int l = 0; l < p2p_layers; ++l) {
                    if (!dirty[(size_t) l]) continue;
                    const size_t off = (size_t) l * p2p_table_stride;
                    if (cudaMemcpy(p2p_prim_peer_bitmap + off, p2p_h_bitmap.data() + off,
                                   (size_t) p2p_table_stride, cudaMemcpyHostToDevice) != cudaSuccess)
                        return false;
                }
            }
        }
        return true;
    }

    void pf_measure_link_bw() {
        if (pf_bw_gbs > 0.0 || !pf_d_sum || !pf_host_sum || !stream) return;
        const size_t cap_b = (size_t) pf_tokens_cap * (size_t) n_embd * sizeof(float);
        if (cap_b < (2u << 20)) return;
        const size_t h2d_b = std::min<size_t>(cap_b, 4u << 20);
        const size_t d2h_b = std::min<size_t>(cap_b, 2u << 20);
        if (cudaMemcpyAsync(pf_d_sum, pf_host_sum, h2d_b, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(pf_host_sum, pf_d_sum, d2h_b, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        constexpr int kRounds = 2;
        for (int i = 0; i < kRounds; ++i) {
            (void) cudaMemcpyAsync(pf_d_sum, pf_host_sum, h2d_b, cudaMemcpyHostToDevice, stream);
            (void) cudaMemcpyAsync(pf_host_sum, pf_d_sum, d2h_b, cudaMemcpyDeviceToHost, stream);
        }
        if (cudaStreamSynchronize(stream) == cudaSuccess) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (sec > 1e-6) pf_bw_gbs = (double(kRounds) * double(h2d_b + d2h_b) / 1e9) / sec;
        } else {
            (void) cudaGetLastError();
        }
    }

    void p2p_free() {
        int prev = -1;
        (void) cudaGetDevice(&prev);
        if (p2p_on) release_p2p_waits();
        if (device >= 0 && switch_to(device)) {
            if (stream) (void) cudaStreamSynchronize(stream);
            p2p_destroy_graphs_on_peer();
            for (void** p : {(void**) &p2p_peer_x16, (void**) &p2p_peer_ids,
                             (void**) &p2p_peer_x_seq, (void**) &p2p_peer_blk_cnt,
                             (void**) &p2p_d_table, (void**) &p2p_d_peer_win_gen,
                             (void**) &p2p_d_peer_aborted, (void**) &p2p_d_peer_ng,
                             (void**) &p2p_graph_gate, (void**) &p2p_graph_up, (void**) &p2p_graph_down,
                             (void**) &p2p_graph_gfirst, (void**) &p2p_graph_grows,
                             (void**) &p2p_graph_in_rows, (void**) &p2p_graph_dest})
                if (*p) { (void) cudaFree(*p); *p = nullptr; }
            if (p2p_h_table) { (void) cudaFreeHost(p2p_h_table); p2p_h_table = nullptr; }
            p2p_graph_ws.reset();
        }
        if (p2p_primary_dev >= 0 && switch_to(p2p_primary_dev)) {
            for (void** p : {(void**) &p2p_prim_x16, (void**) &p2p_prim_parts16,
                             (void**) &p2p_prim_state, (void**) &p2p_prim_peer_bitmap})
                if (*p) { (void) cudaFree(*p); *p = nullptr; }
            if (p2p_h_win_gen) { (void) cudaFreeHost(p2p_h_win_gen); p2p_h_win_gen = nullptr; }
        }
        if (prev >= 0) (void) cudaSetDevice(prev);
        p2p_on = false;
        p2p_graph_on = false;
        p2p_primary_dev = -1;
        p2p_layers = 0;
        p2p_win_routes_cap = 0;
        p2p_parts16_elems = 0;
        p2p_h_bitmap.clear();
        p2p_rate_gu.clear();
        p2p_rate_d.clear();
        p2p_peer_gen_view = p2p_peer_flag_view = nullptr;
        p2p_dev_win_gen = p2p_prim_done = p2p_peer_done = p2p_m_win_gen = nullptr;
    }

    void release_p2p_waits() {
        if (!p2p_h_win_gen) return;
        *(volatile uint32_t*) (p2p_h_win_gen + 1) = UINT32_MAX;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    void pf_free() {

        for (void** p : {(void**) &pf_d_x16, (void**) &pf_d_rows, (void**) &pf_d_sum, (void**) &pf_d_wk,
                         (void**) &pf_d_ires, (void**) &pf_d_pair, (void**) &pf_d_dest,
                         (void**) &pf_d_grp, (void**) &pf_d_slab})
            if (*p) { (void) cudaFree(*p); *p = nullptr; }
        for (void** p : {(void**) &pf_h_slab, (void**) &pf_host_sum})
            if (*p) { (void) cudaFreeHost(*p); *p = nullptr; }
        if (pf_done) { (void) cudaEventDestroy(pf_done); pf_done = nullptr; }
        pf_on = pf_pending = false;
        pf_slab_bytes = 0;
        ws_pf.reset();
        pf_own_ws = false;
    }

    bool pf_alloc_device(std::string& err) {
        size_t free_b = 0, total_b = 0;
        const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
        const size_t need = (size_t) pf_tokens_cap * n_embd * 2 +
                            (size_t) pf_rows_cap * n_embd * 4 +
                            (size_t) pf_tokens_cap * n_embd * 4 +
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

        pf_d_ires  = (int32_t*)  (pf_d_slab + pf_off[0]);
        pf_d_pair  = (int32_t*)  (pf_d_slab + pf_off[1]);
        pf_d_wk    = (float*)    (pf_d_slab + pf_off[2]);
        pf_d_dest  = (int32_t*)  (pf_d_slab + pf_off[3]);
        pf_d_rire  = (int32_t*)  (pf_d_slab + pf_off[4]);
        pf_d_rdest = (int32_t*)  (pf_d_slab + pf_off[5]);
        pf_d_grp   = (Exl3Group*) (pf_d_slab + pf_off[6]);
        pf_measure_link_bw();
        return true;
    }

    void free_all() {
        for (DevEntry& e : dev)
            for (uint8_t*& p : e.plane) { if (p && !plane_arena) (void) cudaFree(p); p = nullptr; }
        if (plane_arena) { (void) cudaFree(plane_arena); plane_arena = nullptr; }
        dev.clear();
        where.clear();
        fast_where.clear();
        fast_n_layers = 0;
        fast_n_expert = 0;
        row_of.clear();
        lent.clear();
        lent_bytes_total = 0;
        for (void** p : {(void**) &d_x32, (void**) &d_x16, (void**) &d_rows_idx, (void**) &d_rows16, (void**) &d_plan})
            if (*p) { (void) cudaFree(*p); *p = nullptr; }
        for (void** p : {(void**) &h_x32, (void**) &h_rows_idx, (void**) &h_rows16,
                         (void**) &h_g, (void**) &h_u, (void**) &h_d,
                         (void**) &h_group_first, (void**) &h_group_rows, (void**) &h_plan})
            if (*p) { (void) cudaFreeHost(*p); *p = nullptr; }
        ws.reset();
        p2p_graph_ws.reset();
        trellis_layout = Exl3TrellisLayout::Native;
        pack_plan = false; plan_capacity = 0;
        if (h_refill) { (void) cudaFreeHost(h_refill); h_refill = nullptr; }
        if (refill_done) { (void) cudaEventDestroy(refill_done); refill_done = nullptr; }
        if (refill_start) { (void) cudaEventDestroy(refill_start); refill_start = nullptr; }
        if (refill) { (void) cudaStreamDestroy(refill); refill = nullptr; }
        replacing.clear(); refill_slots.clear(); refill_capacity = 0; refill_max = 0; refill_ms = 0;
        if (stream) { (void) cudaStreamDestroy(stream); stream = nullptr; }
    }

    void drop_without_free() {
        plane_arena = nullptr;
        dev.clear();
        where.clear();
        fast_where.clear();
        fast_n_layers = 0;
        fast_n_expert = 0;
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
        p2p_on = false; p2p_graph_on = false;
        p2p_primary_dev = -1; p2p_layers = 0; p2p_win_routes_cap = 0; p2p_parts16_elems = 0;
        p2p_prim_x16 = p2p_peer_x16 = p2p_prim_parts16 = nullptr;
        p2p_peer_ids = nullptr;
        p2p_peer_x_seq = p2p_peer_blk_cnt = p2p_peer_gen_view = p2p_peer_flag_view = nullptr;
        p2p_prim_state = p2p_prim_peer_bitmap = nullptr;
        p2p_h_bitmap.clear(); p2p_rate_gu.clear(); p2p_rate_d.clear();
        p2p_h_table = p2p_d_table = nullptr;
        p2p_d_peer_win_gen = p2p_d_peer_aborted = nullptr;
        p2p_d_peer_ng = nullptr;
        p2p_graph_gate = p2p_graph_up = p2p_graph_down = nullptr;
        p2p_graph_gfirst = p2p_graph_grows = p2p_graph_in_rows = p2p_graph_dest = nullptr;
        p2p_graph.fill(nullptr); p2p_graph_exec.fill(nullptr); p2p_graph_k.fill(0);
        p2p_dev_win_gen = p2p_prim_done = p2p_peer_done = p2p_h_win_gen = p2p_m_win_gen = nullptr;
        ws.release();
        p2p_graph_ws.release();
        ws_pf.release();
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
    return valid() && impl_->fast_slot(layer, expert) >= 0;
}

int64_t Exl3Peer::resident() const {
    return valid() ? (int64_t) (impl_->where.size() - impl_->replacing.size()) : 0;
}

int64_t Exl3Peer::hidden_width() const {
    return impl_ != nullptr && impl_->device >= 0 ? (int64_t) impl_->hidden : 0;
}

Exl3TrellisLayout Exl3Peer::slot_layout(int64_t layer, int32_t expert) const {
    if (!valid()) return Exl3TrellisLayout::Native;
    const int32_t s = impl_->fast_slot(layer, expert);
    return s >= 0 ? impl_->dev[(size_t) s].g.layout : Exl3TrellisLayout::Native;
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

    if (r.in.g.layout != impl_->trellis_layout || r.in.u.layout != impl_->trellis_layout ||
        r.in.d.layout != impl_->trellis_layout)
        return false;
    const int32_t out_slot = impl_->fast_slot(r.in.layer, r.out);
    if (out_slot < 0) return false;
    std::array<size_t, 9> sizes{};
    if (!layout(r.in, impl_->n_embd, impl_->hidden, sizes)) return false;
    const auto& slot = impl_->dev[(size_t) out_slot];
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
    const int32_t tslot = m.fast_slot(target.layer, target.expert);
    std::array<size_t,9> sizes{};
    if (tslot < 0 || !layout(target,m.n_embd,m.hidden,sizes)) {
        err = "exl3 peer: missing/invalid copy-back target"; return false;
    }
    const auto& slot = m.dev[(size_t) tslot];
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

        for (const auto& r : replacements) m.where.emplace(std::make_pair(r.in.layer, r.in.expert), SIZE_MAX);

        auto is_gpu_registered_host = [](const void* ptr) -> bool {
            if (!ptr) return false;
#if defined(__HIP_PLATFORM_AMD__)
            hipPointerAttribute_t attr{};
            if (hipPointerGetAttributes(&attr, ptr) != hipSuccess) { (void) hipGetLastError(); return false; }
            return attr.type == hipMemoryTypeHost && attr.devicePointer != nullptr;
#else
            cudaPointerAttributes attr{};
            if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) { (void) cudaGetLastError(); return false; }
            return attr.type == cudaMemoryTypeHost && attr.devicePointer != nullptr;
#endif
        };
        std::vector<uint8_t> direct_ok(replacements.size(), 0u);
        size_t offset = 0;
        for (size_t ri = 0; ri < replacements.size(); ++ri) {
            const auto& r = replacements[ri];
            const Exl3Mat mats[] = {r.in.g, r.in.u, r.in.d};
            std::array<size_t, 9> sizes{}; (void) layout(r.in, m.n_embd, m.hidden, sizes);
            bool all_reg = (m.fault_target < 0);
            for (int p = 0; p < 3 && all_reg; ++p) {
                all_reg = is_gpu_registered_host(mats[p].trellis) &&
                          is_gpu_registered_host(mats[p].suh) &&
                          is_gpu_registered_host(mats[p].svh);
            }
            if (all_reg) {
                direct_ok[ri] = 1u;
                continue;
            }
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
        offset = 0;
        for (size_t ri = 0; ri < m.replacing.size(); ++ri) {
            const auto& r = m.replacing[ri];
            const size_t slot = m.where.at({r.in.layer, r.out});
            m.refill_slots.push_back(slot);
            auto& d = m.dev[slot];
            std::array<size_t, 9> sizes{}; (void) layout(r.in, m.n_embd, m.hidden, sizes);
            m.where.erase({r.in.layer, r.out});
            m.fast_set(r.in.layer, r.out, -1);
            const Exl3Mat mats[] = {r.in.g, r.in.u, r.in.d};
            for (int p = 0; p < 3; ++p) {
                const void* reg_src[] = {mats[p].trellis, mats[p].suh, mats[p].svh};
                for (int q = 0; q < 3; ++q) {
                    const size_t b = sizes[p*3+q];
                    const void* dma_src = direct_ok[ri] ? reg_src[q] : (const void*)(m.h_refill + offset);
                    if (m.fault_trip(err, "refill copy") || !ck(cudaMemcpyAsync(d.plane[p*3+q],
                            dma_src, b, cudaMemcpyHostToDevice, m.refill), "refill copy", err)) {
                        m.failed = true; return false;
                    }
                    if (!direct_ok[ri]) offset += b;
                }
            }
        }
        if (m.fault_trip(err, "refill event") || !ck(cudaEventRecord(m.refill_done, m.refill), "refill event", err)) {
            m.failed = true; return false;
        }
        if (m.p2p_on) {
            std::vector<int> dirty;
            dirty.reserve(m.replacing.size());
            for (const auto& r : m.replacing) dirty.push_back((int) r.in.layer);
            if (!m.p2p_rebuild_tables(false, &dirty)) {
                err = "exl3 peer: P2P table withdrawal sync failed";
                m.failed = true;
                return false;
            }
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
    landed = m.replacing;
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
        m.fast_set(r.in.layer, r.in.expert, (int32_t) slot);
    }
    m.replacing.clear();
    m.refill_slots.clear();
    m.refill_ms += elapsed;
    if (m.p2p_on && !landed.empty()) {
        std::vector<int> dirty;
        dirty.reserve(landed.size());
        for (const auto& r : landed) dirty.push_back((int) r.in.layer);
        if (!m.p2p_rebuild_tables(false, &dirty)) {
            err = "exl3 peer: P2P table refill publication failed";
            m.failed = true;
            return false;
        }
    }
    return true;
}

bool Exl3Peer::open(int device, int n_embd, const std::vector<Entry>& subset,
                    int max_tokens, int max_k, std::string& err, size_t min_free_bytes,
                    bool* vram_short) {
    if (vram_short) *vram_short = false;
    close();
    Impl& m = *impl_;
    m.fault_arm("STRATA_EXL3_PEER_FAULT");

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
    const int k_max = INT32_MAX / 16;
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
            if (mm.ki % 8 || mm.nj % 8) {
                err = "exl3 peer: entry " + std::to_string(i) + ": ki/nj must be multiples of 8";
                return false;
            }
            if (mm.bits < 1 || mm.bits > 8 || (mm.bits == 8 && mm.frac != 0) || mm.cb < 0 || mm.cb > 2) {
                err = "exl3 peer: entry " + std::to_string(i) + ": bits must be 1..8 (0.5 steps) and cb 0..2";
                return false;
            }

            if (mm.layout == Exl3TrellisLayout::Avx2Swz2) {
                err = "exl3 peer: entry " + std::to_string(i) + ": Avx2Swz2 is a host-only (CPU tier) "
                      "trellis layout the peer cannot read";
                return false;
            }
            if (!mm.trellis || !mm.suh || !mm.svh) {
                err = "exl3 peer: entry " + std::to_string(i) + ": null plane pointer";
                return false;
            }

            if (mm.layout != e.g.layout) {
                err = "exl3 peer: entry " + std::to_string(i) + ": mixed trellis layout tags within one entry";
                return false;
            }
            if (e.g.layout != layout_mode) {
                err = "exl3 peer: mixed trellis layouts across the subset are not supported";
                return false;
            }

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
                         e.g.ki * 16 == n_embd;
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
        m.row_of.assign((size_t) routes_cap, 0);
        m.trellis_layout = layout_mode;
        m.ws = std::make_unique<Exl3MoeWorkspace>();
        m.ws->reserve((int) routes_cap, n_embd, hidden, n_embd, true);

        m.ws->set_trellis_layout(layout_mode);
        const auto enabled = [](const char* name) {
            const char* v = std::getenv(name);
            return v && v[0] && v[0] != '0';
        };
        if (strata::core::exl3_flag("STRATA_EXL3_PEER_SPARSE", nullptr, true) || enabled("STRATA_EXL3_RESERVE_FUSED"))
            m.ws->reserve_runtime_scratch((int) routes_cap, n_embd, hidden, n_embd);
        const char* mr = std::getenv("STRATA_EXL3_PEER_MULTIROW");
        const bool mr_auto = mr && (mr[0] == 'a' || mr[0] == 'A');
        m.multirow = mr_auto ? (n_embd <= 2048 ? 8 : 4)
                             : (mr ? std::max(0, std::min(8, std::atoi(mr))) : 0);
        if (m.multirow == 1) m.multirow = 2;

        m.native_width4 = false;
        m.native_width8 = false;
        if (m.multirow > 4 && exl3_fused_multirow_supported()) {
            const char* ng = std::getenv("STRATA_EXL3_NATIVE_GROUPED");
            const char* rn = std::getenv("STRATA_EXL3_RDNA_NATIVE");
            if (ng && ng[0] != '\0' && ng[0] != '0' && rn && rn[0] == '1')
                m.native_width8 = true;
            else
                m.multirow = 4;
        }
        if (m.multirow == 4 && exl3_fused_multirow_supported()) {
            const char* w4 = std::getenv("STRATA_EXL3_PEER_NATIVE_WIDTH4");
            const char* ng = std::getenv("STRATA_EXL3_NATIVE_GROUPED");
            const char* rn = std::getenv("STRATA_EXL3_RDNA_NATIVE");
            if ((mr_auto || (w4 && w4[0] != '\0' && w4[0] != '0')) &&
                ng && ng[0] != '\0' && ng[0] != '0' &&
                rn && rn[0] == '1' && (size_t) std::max(n_embd, hidden) * 4 * 2 <= 40 * 1024)
                m.native_width4 = !mr_auto ? true : ((size_t) std::max(n_embd, hidden) * 4 * sizeof(float) > 40 * 1024);
        }
        if (m.multirow && (!exl3_fused_multirow_supported() ||
            (!m.native_width8 &&
             (size_t) std::max(n_embd, hidden) * (m.multirow <= 2 ? 2 : 4) * sizeof(float) > 40 * 1024))) {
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
        {
            int64_t max_l = 0;
            int32_t max_e = 0;
            for (const Entry& e : subset) {
                max_l = std::max(max_l, e.layer);
                max_e = std::max(max_e, e.expert);
            }
            if (max_l < 4096 && max_e < 16384) {
                m.fast_n_layers = std::max<int64_t>(max_l + 1, 128);
                m.fast_n_expert = std::max<int32_t>(max_e + 1, 512);
                m.fast_where.assign((size_t) m.fast_n_layers * (size_t) m.fast_n_expert, -1);
            }
        }
        for (size_t i = 0; i < subset.size(); ++i) {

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
            const size_t cur_slot = m.dev.size();
            m.where[{e.layer, e.expert}] = cur_slot;
            m.fast_set(e.layer, e.expert, (int32_t) cur_slot);
            m.dev.emplace_back();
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
                        close();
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
    m.native_width8 = false;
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
            if (m.p2p_graph_windows > 0)
                std::fprintf(stderr, "exl3 peer P2P graph: %lld captured window replays (%lld layer nodes, zero host launches)\n",
                             (long long) m.p2p_graph_windows, (long long) m.p2p_calls);
            else if (m.p2p_calls > 0)
                std::fprintf(stderr, "exl3 peer P2P: %lld BAR1 launches (%lld routes, zero host bounce)\n",
                             (long long) m.p2p_calls, (long long) m.p2p_routes);
            m.p2p_calls = m.p2p_routes = m.p2p_graph_windows = 0;
            m.p2p_free();
            m.free_all();
            m.pf_free();
        } else {
            m.drop_without_free();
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
    m.fault_arm("STRATA_EXL3_PEER_FAULT_LAUNCH");
    if (m.pending || m.pf_pending) { err = "exl3 peer: a launch is already pending"; return false; }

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
    if (m_rows == 0) {
        ++m.launches;
        return true;
    }
    m.pending_rows = (int) m_rows;
    m.deferred = device_output != nullptr;
    std::memcpy(m.h_x32, x, (size_t) tokens * m.n_embd * sizeof(float));
    int64_t j = 0;
    for (int64_t i = 0; i < routes; ++i) {
        if (kind[i] != 2) continue;
        m.row_of[(size_t) j++] = (int) i;
    }
    bool grouped = m.multirow > 0;
    if (grouped) {
        for (int64_t q = 0; q < m_rows; ++q) {
            const auto& e = m.dev[(size_t) m.fast_slot(layer, ids[m.row_of[(size_t) q]])];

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
        const size_t at = (size_t) m.fast_slot(layer, ids[i]);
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
        if (m.native_width4 || m.native_width8) {
            int widest = 1;
            for (int g = 0; g < groups; ++g) widest = std::max(widest, m.h_group_rows[g]);
            const bool float4_fits = (size_t) std::max(m.n_embd, m.hidden) * 4 * sizeof(float) <= 40 * 1024;
            if (m.native_width4 || widest > 4 || !float4_fits) {
                const char* ng = std::getenv("STRATA_EXL3_NATIVE_GROUPED");
                const char* rn = std::getenv("STRATA_EXL3_RDNA_NATIVE");
                int rates[3] = {0, 0, 0}, parts[3] = {0, 0, 0};
                if (ng && ng[0] != '\0' && ng[0] != '0' && rn && rn[0] == '1' &&
                    exl3_native_grouped_plan(m.h_g, m.h_u, m.h_d, groups, widest, true, true, rates, parts)) {
                    if (m.native_width4) {
                        ++m.native_width4_calls;
                        m.native_width4_rows += m_rows;
                    }
                } else {
                    const int fb_w = (!m.native_width4 && float4_fits) ? 4 : 2;
                    int regrouped = 0;
                    for (int64_t q = 0; q < m_rows; ++q) {
                        const int i = m.row_of[(size_t) q];
                        if (q == 0 || ids[i] != ids[m.row_of[(size_t) q - 1]] ||
                            m.h_group_rows[regrouped - 1] == fb_w) {
                            m.h_group_first[regrouped] = (int) q;
                            m.h_group_rows[regrouped++] = 0;
                        }
                        ++m.h_group_rows[regrouped - 1];
                    }
                    groups = regrouped;
                    for (int g = 0; g < groups; ++g) {
                        const int i = m.row_of[(size_t) m.h_group_first[g]];
                        const size_t at = (size_t) m.fast_slot(layer, ids[i]);
                        m.h_g[g] = m.dev[at].g; m.h_u[g] = m.dev[at].u; m.h_d[g] = m.dev[at].d;
                    }
                }
            }
        }
        ++m.grouped_calls; m.grouped_rows += m_rows; m.grouped_groups += groups;
    }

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
    bool enq = false;
    try {
        ++m.enqueues;
        const uint16_t* result = m.d_rows16;
        if (m.pack_plan && grouped) {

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
        m.failed = true;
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
    if (out == nullptr) {
        err = "exl3 peer: finish(nullptr out)";
        return false;
    }
    if (!m.pending) return true;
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
    for (int64_t j = 0; j < m.pending_rows; ++j) {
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
}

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
    m.p2p_win_routes_cap = win_routes_cap;
    m.p2p_table_stride = std::max<int>(512, m.fast_n_expert);
    m.p2p_parts16_elems = (size_t) win_routes_cap * m.n_embd;
    const size_t x16_bytes = (size_t) n_layers * m.max_tokens * m.n_embd * sizeof(uint16_t);
    const size_t peer_seq_bytes = ((size_t) n_layers * sizeof(uint32_t) + 4095u) & ~size_t(4095u);
    const size_t prim_parts16_bytes = (size_t) n_layers * m.p2p_parts16_elems * sizeof(uint16_t);
    const size_t prim_bitmap_bytes = (size_t) n_layers * (size_t) m.p2p_table_stride;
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
        cudaMalloc((void**) &m.p2p_prim_peer_bitmap, prim_bitmap_bytes) != cudaSuccess ||
        cudaMemset(m.p2p_prim_state, 0, prim_state_bytes) != cudaSuccess ||
        cudaMemset(m.p2p_prim_peer_bitmap, 0, prim_bitmap_bytes) != cudaSuccess ||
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
    m.p2p_peer_gen_view = static_cast<uint32_t*>(peer_view);
    m.p2p_peer_flag_view = static_cast<uint32_t*>(peer_view) + 1;
    m.p2p_dev_win_gen = reinterpret_cast<uint32_t*>(m.p2p_prim_state);
    m.p2p_prim_done = reinterpret_cast<uint32_t*>(m.p2p_prim_state + off_prim_done);
    m.p2p_peer_done = reinterpret_cast<uint32_t*>(m.p2p_prim_state + off_peer_done);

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

    m.p2p_h_bitmap.assign((size_t) n_layers * (size_t) m.p2p_table_stride, 0u);

    if (switch_to(m.device) && exl3_ar_device_supported() &&
        strata::core::exl3_flag("STRATA_EXL3_PEER_GRAPH", nullptr, true)) {
        const bool band8 = (m.trellis_layout == Exl3TrellisLayout::Band8);
        bool rates_ok = (m.n_embd % 128 == 0) && (m.hidden % 128 == 0);
        for (const auto& de : m.dev) {
            if (de.bytes == 0) continue;
            if (de.g.cb != 2 || de.u.cb != 2 || de.d.cb != 2 ||
                !exl3_native_rate_bit(de.g.bits, de.g.frac, band8) ||
                !exl3_native_rate_bit(de.u.bits, de.u.frac, band8) ||
                !exl3_native_rate_bit(de.d.bits, de.d.frac, band8)) {
                rates_ok = false;
                break;
            }
        }
        if (rates_ok) {
            const size_t ids_bytes = ((size_t) n_layers * kExl3P2pMaxRoutes * sizeof(int32_t) + 4095u) & ~size_t(4095u);
            const size_t tbl_elems = (size_t) n_layers * 3 * (size_t) m.p2p_table_stride;
            bool g_ok = false;
            try {
                m.p2p_graph_ws = std::make_unique<Exl3MoeWorkspace>();
                m.p2p_graph_ws->set_trellis_layout(m.trellis_layout);
                exl3_ar_reserve_workspace(*m.p2p_graph_ws, win_routes_cap, m.n_embd, m.hidden, m.n_embd);
                g_ok = alloc_p2p_coherent((void**) &m.p2p_peer_ids, ids_bytes) &&
                       cudaMemset(m.p2p_peer_ids, 0xFF, ids_bytes) == cudaSuccess &&
                       cudaHostAlloc((void**) &m.p2p_h_table, tbl_elems * sizeof(Exl3Mat), cudaHostAllocPortable) == cudaSuccess &&
                       cudaMalloc((void**) &m.p2p_d_table, tbl_elems * sizeof(Exl3Mat)) == cudaSuccess &&
                       cudaMalloc((void**) &m.p2p_d_peer_win_gen, sizeof(uint32_t)) == cudaSuccess &&
                       cudaMalloc((void**) &m.p2p_d_peer_aborted, sizeof(uint32_t)) == cudaSuccess &&
                       cudaMalloc((void**) &m.p2p_d_peer_ng, (size_t) n_layers * sizeof(int)) == cudaSuccess &&
                       cudaMemset(m.p2p_d_peer_win_gen, 0, sizeof(uint32_t)) == cudaSuccess &&
                       cudaMemset(m.p2p_d_peer_aborted, 0, sizeof(uint32_t)) == cudaSuccess &&
                       cudaMemset(m.p2p_d_peer_ng, 0, (size_t) n_layers * sizeof(int)) == cudaSuccess &&
                       cudaMalloc((void**) &m.p2p_graph_gate, kExl3P2pMaxRoutes * sizeof(Exl3Mat)) == cudaSuccess &&
                       cudaMalloc((void**) &m.p2p_graph_up, kExl3P2pMaxRoutes * sizeof(Exl3Mat)) == cudaSuccess &&
                       cudaMalloc((void**) &m.p2p_graph_down, kExl3P2pMaxRoutes * sizeof(Exl3Mat)) == cudaSuccess &&
                       cudaMalloc((void**) &m.p2p_graph_gfirst, kExl3P2pMaxRoutes * sizeof(int)) == cudaSuccess &&
                       cudaMalloc((void**) &m.p2p_graph_grows, kExl3P2pMaxRoutes * sizeof(int)) == cudaSuccess &&
                       cudaMalloc((void**) &m.p2p_graph_in_rows, kExl3P2pMaxRoutes * sizeof(int)) == cudaSuccess &&
                       cudaMalloc((void**) &m.p2p_graph_dest, kExl3P2pMaxRoutes * sizeof(int)) == cudaSuccess;
            } catch (const std::exception&) {
                g_ok = false;
            }
            if (g_ok) {
                m.p2p_rate_gu.assign((size_t) n_layers, 0);
                m.p2p_rate_d.assign((size_t) n_layers, 0);
                m.p2p_graph_on = true;
            } else {
                (void) cudaGetLastError();
                for (void** p : {(void**) &m.p2p_peer_ids, (void**) &m.p2p_d_table,
                                 (void**) &m.p2p_d_peer_win_gen, (void**) &m.p2p_d_peer_aborted,
                                 (void**) &m.p2p_d_peer_ng,
                                 (void**) &m.p2p_graph_gate, (void**) &m.p2p_graph_up, (void**) &m.p2p_graph_down,
                                 (void**) &m.p2p_graph_gfirst, (void**) &m.p2p_graph_grows,
                                 (void**) &m.p2p_graph_in_rows, (void**) &m.p2p_graph_dest})
                    if (*p) { (void) cudaFree(*p); *p = nullptr; }
                if (m.p2p_h_table) { (void) cudaFreeHost(m.p2p_h_table); m.p2p_h_table = nullptr; }
                m.p2p_graph_ws.reset();
            }
        }
    }
    if (!m.p2p_rebuild_tables(true)) {
        (void) cudaGetLastError();
        m.p2p_free();
        err = "initial P2P residency table upload failed";
        return false;
    }

    m.p2p_on = true;
    std::fprintf(stderr, "strata generate: P2P active: BAR1 RTT %.1f us vs host %.1f us "
                         "(GPU %d <-> GPU %d%s, EXL3 peer P2P, %d layers, BAR1 shader write + uncached VRAM doorbell%s; "
                         "%zu MiB primary / %zu MiB peer)\n",
                 bar1_us, host_us, primary_device, m.device,
                 (mode == P2pMode::On && host_ok && !(bar1_us < host_us * 0.90)) ? ", forced --peer-p2p on" : "",
                 m.p2p_layers, m.p2p_graph_on ? ", captured peer graph + fused BAR1 postscale" : "",
                 (prim_parts16_bytes + x16_bytes) >> 20, (x16_bytes + peer_seq_bytes) >> 20);
    return true;
}

bool Exl3Peer::p2p_ready() const { return impl_ != nullptr && impl_->p2p_on && valid(); }
bool Exl3Peer::p2p_graph_ready() const { return p2p_ready() && impl_->p2p_graph_on; }
void Exl3Peer::release_p2p_waits() { if (impl_ && impl_->p2p_on) impl_->release_p2p_waits(); }
size_t Exl3Peer::p2p_parts16_stride() const { return impl_ ? impl_->p2p_parts16_elems : 0; }
uint16_t* Exl3Peer::p2p_prim_x16_base() const { return impl_ ? impl_->p2p_prim_x16 : nullptr; }
uint16_t* Exl3Peer::p2p_peer_x16_base() const { return impl_ ? impl_->p2p_peer_x16 : nullptr; }
int32_t* Exl3Peer::p2p_peer_ids_base() const { return impl_ ? impl_->p2p_peer_ids : nullptr; }
uint32_t* Exl3Peer::p2p_peer_x_seq() const { return impl_ ? impl_->p2p_peer_x_seq : nullptr; }
uint16_t* Exl3Peer::p2p_primary_parts16_base() const { return impl_ ? impl_->p2p_prim_parts16 : nullptr; }
uint32_t* Exl3Peer::p2p_dev_win_gen() const { return impl_ ? impl_->p2p_dev_win_gen : nullptr; }
uint32_t* Exl3Peer::p2p_mapped_win_gen() const { return impl_ ? impl_->p2p_m_win_gen : nullptr; }
uint32_t* Exl3Peer::p2p_host_win_gen() const { return impl_ ? impl_->p2p_h_win_gen : nullptr; }
uint32_t* Exl3Peer::p2p_prim_done() const { return impl_ ? impl_->p2p_prim_done : nullptr; }
uint32_t* Exl3Peer::p2p_peer_done() const { return impl_ ? impl_->p2p_peer_done : nullptr; }
const uint8_t* Exl3Peer::p2p_primary_peer_bitmap() const { return impl_ ? impl_->p2p_prim_peer_bitmap : nullptr; }
int Exl3Peer::p2p_table_stride() const { return impl_ ? impl_->p2p_table_stride : 0; }

bool Exl3Peer::launch_p2p_window_graph(int tokens, int k, std::string& err) {
    if (!p2p_graph_ready()) { err = "exl3 peer P2P graph: not ready"; return false; }
    Impl& m = *impl_;
    if (tokens < 1 || tokens > Impl::kP2pMaxGraphT || tokens > m.max_tokens ||
        k < 1 || k > m.max_k || tokens * k > m.p2p_win_routes_cap ||
        tokens * k > kExl3P2pMaxRoutes) {
        err = "exl3 peer P2P graph: window dimensions out of range";
        return false;
    }
    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer P2P graph: device switch failed"; return false; }
    struct Restore { int prev; ~Restore() { if (prev >= 0) (void) cudaSetDevice(prev); } } restore{caller};

    if (m.p2p_graph_exec[(size_t) tokens] != nullptr && m.p2p_graph_k[(size_t) tokens] != k) {
        (void) cudaStreamSynchronize(m.stream);
        (void) cudaGraphExecDestroy(m.p2p_graph_exec[(size_t) tokens]);
        m.p2p_graph_exec[(size_t) tokens] = nullptr;
        if (m.p2p_graph[(size_t) tokens]) {
            (void) cudaGraphDestroy(m.p2p_graph[(size_t) tokens]);
            m.p2p_graph[(size_t) tokens] = nullptr;
        }
    }
    if (m.p2p_graph_exec[(size_t) tokens] == nullptr) {
        if (!ck(cudaStreamBeginCapture(m.stream, cudaStreamCaptureModeThreadLocal), "peer P2P graph beginCapture", err)) {
            m.failed = true;
            return false;
        }
        const bool band8 = (m.trellis_layout == Exl3TrellisLayout::Band8);
        exl3_p2p_peer_latch_window_gen(m.p2p_peer_gen_view, m.p2p_d_peer_win_gen, m.p2p_d_peer_aborted, m.stream);
        for (int l = 0; l < m.p2p_layers; ++l) {
            const Exl3Mat* d_tbl_l = m.p2p_d_table + (size_t) l * 3 * (size_t) m.p2p_table_stride;
            const uint16_t* peer_x16_l = m.p2p_peer_x16 + (size_t) l * m.max_tokens * m.n_embd;
            const int32_t* peer_ids_l = m.p2p_peer_ids + (size_t) l * kExl3P2pMaxRoutes;
            uint16_t* prim_parts16_l = m.p2p_prim_parts16 + (size_t) l * m.p2p_parts16_elems;
            exl3_p2p_peer_graph_layer(
                d_tbl_l, m.p2p_rate_gu[(size_t) l], m.p2p_rate_d[(size_t) l], band8,
                m.p2p_table_stride, m.multirow,
                peer_x16_l, peer_ids_l, &m.p2p_peer_x_seq[l],
                m.p2p_d_peer_win_gen, m.p2p_d_peer_aborted, m.p2p_peer_flag_view,
                m.d_x16,
                m.p2p_graph_gate, m.p2p_graph_up, m.p2p_graph_down,
                m.p2p_graph_gfirst, m.p2p_graph_grows, m.p2p_graph_in_rows, m.p2p_graph_dest,
                &m.p2p_d_peer_ng[l],
                tokens, k, m.n_embd, m.hidden,
                prim_parts16_l, &m.p2p_peer_blk_cnt[l], &m.p2p_peer_done[l],
                m.stream, *m.p2p_graph_ws);
        }
        cudaGraph_t graph = nullptr;
        if (!ck(cudaStreamEndCapture(m.stream, &graph), "peer P2P graph endCapture", err)) {
            m.failed = true;
            return false;
        }
        cudaGraphExec_t exec = nullptr;
        if (!ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "peer P2P graph instantiate", err)) {
            (void) cudaGraphDestroy(graph);
            m.failed = true;
            return false;
        }
        m.p2p_graph[(size_t) tokens] = graph;
        m.p2p_graph_exec[(size_t) tokens] = exec;
        m.p2p_graph_k[(size_t) tokens] = k;
    }
    if (!ck(cudaGraphLaunch(m.p2p_graph_exec[(size_t) tokens], m.stream), "peer P2P graph launch", err)) {
        m.failed = true;
        return false;
    }
    const auto state = cudaStreamQuery(m.stream);
    if (state != cudaSuccess && state != cudaErrorNotReady) {
        (void) ck(state, "peer P2P graph stream query", err);
        m.failed = true;
        return false;
    }
    ++m.p2p_graph_windows;
    m.launches += m.p2p_layers;
    m.enqueues += 1;
    m.p2p_calls += m.p2p_layers;
    return true;
}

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
            const auto& e = m.dev[(size_t) m.fast_slot(layer, ids[m.row_of[(size_t) q]])];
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
        const size_t at = (size_t) m.fast_slot(layer, ids[i]);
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
        if (m.native_width4 || m.native_width8) {
            int widest = 1;
            for (int g = 0; g < groups; ++g) widest = std::max(widest, m.h_group_rows[g]);
            const bool float4_fits = (size_t) std::max(m.n_embd, m.hidden) * 4 * sizeof(float) <= 40 * 1024;
            if (m.native_width4 || widest > 4 || !float4_fits) {
                const char* ng = std::getenv("STRATA_EXL3_NATIVE_GROUPED");
                const char* rn = std::getenv("STRATA_EXL3_RDNA_NATIVE");
                int rates[3] = {0, 0, 0}, parts[3] = {0, 0, 0};
                if (ng && ng[0] != '\0' && ng[0] != '0' && rn && rn[0] == '1' &&
                    exl3_native_grouped_plan(m.h_g, m.h_u, m.h_d, groups, widest, true, true, rates, parts)) {
                    if (m.native_width4) {
                        ++m.native_width4_calls;
                        m.native_width4_rows += m_rows;
                    }
                } else {
                    const int fb_w = (!m.native_width4 && float4_fits) ? 4 : 2;
                    int regrouped = 0;
                    for (int64_t q = 0; q < m_rows; ++q) {
                        const int i = m.row_of[(size_t) q];
                        if (q == 0 || ids[i] != ids[m.row_of[(size_t) q - 1]] ||
                            m.h_group_rows[regrouped - 1] == fb_w) {
                            m.h_group_first[regrouped] = (int) q;
                            m.h_group_rows[regrouped++] = 0;
                        }
                        ++m.h_group_rows[regrouped - 1];
                    }
                    groups = regrouped;
                    for (int g = 0; g < groups; ++g) {
                        const int i = m.row_of[(size_t) m.h_group_first[g]];
                        const size_t at = (size_t) m.fast_slot(layer, ids[i]);
                        m.h_g[g] = m.dev[at].g; m.h_u[g] = m.dev[at].u; m.h_d[g] = m.dev[at].d;
                    }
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
            const auto state = cudaStreamQuery(m.stream);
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

bool Exl3Peer::enable_prefill(int64_t max_tokens, int k, int64_t n_expert, int64_t max_rows, std::string& err,
                              bool defer_device, bool* vram_short) {
    if (vram_short) *vram_short = false;
    if (!valid()) { err = "exl3 peer: prefill needs an open tier"; return false; }
    Impl& m = *impl_;
    if (m.pf_on) return true;

    if (k < 1 || k > 64) { err = "exl3 peer: prefill transport needs top-k in 1..64"; return false; }
    if (max_tokens <= 0 || max_tokens > 1 << 20 || n_expert <= 0 || max_rows <= 0 ||
        max_tokens > INT64_MAX / k || max_tokens > INT64_MAX / (int64_t) m.n_embd) {
        err = "exl3 peer: prefill caps out of range"; return false;
    }
    if (m.dev.empty()) { err = "exl3 peer: prefill needs resident entries"; return false; }
    const int64_t routes = max_tokens * k;
    const int64_t n = m.n_embd;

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

    const size_t o_rire = m.pf_recon ? take((size_t) max_rows * sizeof(int32_t)) : 0;
    const size_t o_rdest = m.pf_recon ? take((size_t) max_rows * sizeof(int32_t)) : 0;
    const size_t o_grp  = take((size_t) n_expert * sizeof(Exl3Group));
    const size_t o_rgrp = m.pf_recon ? take((size_t) n_expert * sizeof(Exl3Group)) : 0;
    const size_t slab = off;
    m.pf_rgrp_off = o_rgrp;
    m.pf_off[0] = o_ires; m.pf_off[1] = o_pair; m.pf_off[2] = o_wk; m.pf_off[3] = o_dest;
    m.pf_off[4] = o_rire; m.pf_off[5] = o_rdest; m.pf_off[6] = o_grp;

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
    {

        const cudaError_t de = cudaGetLastError();
        if (de != cudaSuccess)
            std::fprintf(stderr, "exl3 peer prefill: setup left a cuda error state: %s (cleared)\n",
                         cudaGetErrorString(de));
    }
    if (m.pf_recon && !defer_device) {
        try {
            m.ws->reserve_recon_batch(m.pf_recon_max, (int) std::min<int64_t>(4096, max_rows), in, ff, in);
        } catch (const std::exception&) {
            std::fprintf(stderr, "exl3 peer prefill recon batch: slab did not fit; standalone groups\n");
            m.pf_recon = false;
        }
    }
    size_t free_b = 0, total_b = 0;
    const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
    const size_t need = (size_t) max_tokens * n * 2 +
                        (size_t) max_rows * n * 4 +
                        (size_t) max_tokens * n * 4 +
                        (size_t) routes * 4 * 3 + slab * 2 + ((size_t) 1 << 20);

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
    {
        auto* dest = (int32_t*) ((unsigned char*) m.pf_h_slab + o_dest);
        for (int64_t i = 0; i < max_rows; ++i) dest[i] = (int32_t) i;
    }
    if (m.pf_d_slab != nullptr) {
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
    if (!defer_device) m.pf_measure_link_bw();
    m.pf_on = true;
    return true;
}

bool Exl3Peer::prefill_enabled() const { return impl_ && impl_->pf_on; }
int64_t Exl3Peer::prefill_rows_cap() const { return impl_ ? impl_->pf_rows_cap : 0; }
const float* Exl3Peer::prefill_sums_host() const { return impl_ ? impl_->pf_host_sum : nullptr; }
bool Exl3Peer::prefill_sums_f16() const { return impl_ && impl_->pf_f16; }
const uint16_t* Exl3Peer::prefill_sums16_host() const { return impl_ ? reinterpret_cast<const uint16_t*>(impl_->pf_host_sum) : nullptr; }
double Exl3Peer::prefill_link_bw_gbs() const { return impl_ ? impl_->pf_bw_gbs : 0.0; }
int64_t Exl3Peer::prefill_last_rows() const { return impl_ ? impl_->pf_last_rows : 0; }
int64_t Exl3Peer::prefill_layers() const { return impl_ ? impl_->pf_layers : 0; }
int64_t Exl3Peer::prefill_rows_total() const { return impl_ ? impl_->pf_rows_total : 0; }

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

    for (void** p : {(void**) &m.pf_d_x16, (void**) &m.pf_d_rows, (void**) &m.pf_d_sum, (void**) &m.pf_d_slab})
        if (*p) { (void) cudaFree(*p); *p = nullptr; }
    for (void** p : {(void**) &m.pf_d_ires, (void**) &m.pf_d_pair, (void**) &m.pf_d_wk, (void**) &m.pf_d_dest,
                     (void**) &m.pf_d_rire, (void**) &m.pf_d_rdest, (void**) &m.pf_d_grp})
        *p = nullptr;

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

        try {
            m.ws_pf = std::make_unique<Exl3MoeWorkspace>();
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

    constexpr int64_t kMaxPerLayer = 32;
    std::map<int64_t, int64_t> per_layer;
    for (const Impl::LentEntry& l : m.lent) ++per_layer[l.layer];
    const auto t0 = std::chrono::steady_clock::now();
    size_t freed = 0;
    int64_t lent_before = (int64_t) m.lent.size();
    for (size_t i = m.dev.size(); i-- > 0 && (int64_t) m.lent.size() < want_total; ) {
        Impl::DevEntry& d = m.dev[i];
        const auto it = m.where.find({d.layer, d.expert});
        if (it == m.where.end() || it->second != i) continue;
        if (per_layer[d.layer] >= kMaxPerLayer) continue;
        size_t bytes = 0;
        for (int p = 0; p < 9; ++p) {
            if (d.plane[p]) { (void) cudaFree(d.plane[p]); d.plane[p] = nullptr; }
            bytes += d.capacity[(size_t) p];
        }
        m.where.erase(it);
        m.fast_set(d.layer, d.expert, -1);
        d.g = {}; d.u = {}; d.d = {};
        d.bytes = 0;
        m.lent.push_back({d.layer, d.expert, i, d.capacity, bytes});
        m.lent_bytes_total += bytes;
        freed += bytes;
        ++per_layer[d.layer];
    }
    const int64_t n_lent = (int64_t) m.lent.size() - lent_before;
    if (n_lent > 0) {
        if (m.p2p_on && !m.p2p_rebuild_tables(true)) {
            err = "exl3 peer: P2P table sync after lend failed";
            return false;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "exl3 peer loan: lent %lld tail experts (%.2f GiB freed, %lld of %lld slots) "
                             "for the prompt; %lld resident while lent, in %.1f ms\n",
                     (long long) n_lent, (double) freed / 1073741824.0, (long long) m.lent.size(),
                     (long long) m.dev.size(), (long long) resident_now - n_lent, ms);
    }
    return true;
}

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
        if (it == m.where.end() || it->second != i) continue;
        if (per_layer[d.layer] >= kMaxPerLayer) continue;
        out.emplace_back((int32_t) d.layer, d.expert);
        ++per_layer[d.layer];
    }
    return true;
}
bool Exl3Peer::restore_lent(const std::vector<Entry>& sources, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    if (impl_ == nullptr || impl_->lent.empty()) return true;
    if (!valid()) { err = failed() ? "exl3 peer: restore on a failed tier" : "exl3 peer: restore needs an open tier"; return false; }
    Impl& m = *impl_;
    if (m.pending || m.pf_pending) { err = "exl3 peer: restore needs an idle tier"; return false; }
    if (!m.replacing.empty()) { err = "exl3 peer: restore needs the refill stream landed"; return false; }

    std::vector<size_t> take;
    std::vector<const Entry*> src_of(m.lent.size(), nullptr);
    for (const Entry& s : sources) {
        for (size_t i = 0; i < m.lent.size(); ++i) {
            if (src_of[i] != nullptr || m.lent[i].layer != s.layer || m.lent[i].expert != s.expert) continue;
            if (has(s.layer, s.expert)) {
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
            m.failed = true;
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
        m.fast_set(m.lent[r.lent_at].layer, m.lent[r.lent_at].expert, (int32_t) m.lent[r.lent_at].slot);
        bytes += d.bytes;
    }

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
    if (m.p2p_on && !done.empty() && !m.p2p_rebuild_tables(true)) {
        err = "exl3 peer: P2P table sync after restore failed";
        return false;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "exl3 peer loan: restored %lld experts (%.2f GiB) before decode in %.1f ms; "
                         "%lld still lent\n",
                 (long long) done.size(), (double) bytes / 1073741824.0, ms, (long long) m.lent.size());
    return true;
}

bool Exl3Peer::launch_prefill(int64_t layer, const uint16_t* x16, int64_t tokens,
                              const int32_t* ids, const uint8_t* peer_mask, const float* weights,
                              std::string& err, void* x16_ready_event) {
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
    auto& cands = m.pf_cands;
    cands.clear();
    cands.reserve(plan.experts.size());
    for (size_t g = 0; g < plan.experts.size(); ++g) {
        const int32_t e = plan.experts[g];
        size_t slot = SIZE_MAX;
        int taken = 0;
        for (int r = plan.offsets[g]; r < plan.offsets[g + 1]; ++r) {
            const int dst = plan.destinations[(size_t) r];
            if (!peer_mask[dst]) continue;
            if (taken == 0) {
                const int32_t fs = m.fast_slot(layer, e);
                if (fs >= 0) slot = (size_t) fs;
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
        cands.push_back(Impl::PfCand{g, slot, taken, d.g.bits, d.g.frac});
    }
    if (m.pf_batch && !m.pf_recon && cands.size() > 1) {
        std::stable_sort(cands.begin(), cands.end(), [](const Impl::PfCand& a, const Impl::PfCand& b) {
            if (a.bits != b.bits) return a.bits < b.bits;
            if (a.frac != b.frac) return a.frac < b.frac;
            return a.taken > b.taken;
        });
    }
    for (const Impl::PfCand& c : cands) {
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
    if (total == 0) return true;
    if (total > m.pf_rows_cap) { err = "exl3 peer: prefill rows over the enabled cap"; return false; }

    m.pf_batch_end.assign((size_t) groups, -1);
    int recon_batches = 0, recon_rows = 0;
    if (m.pf_recon) {

        auto* rire = (int32_t*) (h + m.pf_off[4]);
        auto* rdest = (int32_t*) (h + m.pf_off[5]);
        auto* rgrp = (Exl3Group*) (h + m.pf_rgrp_off);
        auto& taken = m.pf_taken;
        taken.assign((size_t) groups, 0);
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
            const int base = compact;
            const int desc = rgrp_at;
            int members = 0, rows_total = 0, widest = 0;
            const int member_begin = (int) m.pf_recon_m.size();
            for (int q = i; q < groups; ++q) {
                const int rows = m.pf_rowsn[(size_t) q];
                if (taken[(size_t) q] || rows < 16 || rows > 4096) continue;
                if (widest > 0 && (rows < (widest + 1) / 2 || rows > 2 * widest)) continue;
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
                    m.pf_batch_end[(size_t) m.pf_recon_m[(size_t) q]] = -2;
                ++recon_batches;
                recon_rows += rows_total;
                compact += rows_total;
                rgrp_at += members;
            } else {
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
                    out_grp[q].first = prefix;
                    prefix += m.pf_rowsn[(size_t) q];
                    m.pf_batch_end[(size_t) q] = j;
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

    int caller = -1;
    (void) cudaGetDevice(&caller);
    if (!switch_to(m.device)) { err = "exl3 peer: cannot switch to the tier device"; return false; }
    struct Restore { int prev; ~Restore() { (void) cudaSetDevice(prev); } } restore{caller};

    Exl3MoeWorkspace& ws = m.ws_pf ? *m.ws_pf : *m.ws;
    bool enq = true;
    try {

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
              ck(cudaMemsetAsync(m.pf_d_sum, 0, (size_t) tokens * m.n_embd * sizeof(float), m.stream),
                 "prefill sums clear", err) &&
              (!x16_ready_event ||
               ck(cudaStreamWaitEvent(m.stream, (cudaEvent_t) x16_ready_event, 0), "prefill x16 ready wait", err)) &&
              ck(cudaMemcpyAsync(m.pf_d_x16, x16, (size_t) tokens * m.n_embd * sizeof(uint16_t),
                                 cudaMemcpyHostToDevice, m.stream), "prefill x16 H2D", err);

        auto standalone = [&](int g) {
            const int rowsn = m.pf_rowsn[(size_t) g];
            const int h_first = m.pf_first[(size_t) g];
            const auto& mat = out_grp[g];
            if (m.pf_down_accumulate) {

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

                } else if (m.pf_batch_end[(size_t) g] == -2) {
                    ++g;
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
                g = j;
                continue;
            }
            standalone(g);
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
        m.failed = true;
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

}
