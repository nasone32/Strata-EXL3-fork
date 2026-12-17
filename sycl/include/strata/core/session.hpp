#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/core/hit_hook.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

struct SessionState {
    int64_t max_cells = 0;

    GdnBuffers gdn;
    float* gdn_state = nullptr;

    QsaState* qsa_states = nullptr;
    void* qsa_state_arena = nullptr;
    QsaBuffers qsa_bufs;
    void* qsa_buf_arena = nullptr;

    MoEBuffers moe;
    void* moe_arena = nullptr;
    BlockBuffers block;
    void* block_arena = nullptr;

    float* R = nullptr;
    int64_t k = 10;

    int64_t layer_lo = 0, layer_hi = 0;
    int64_t qsa_ord0 = 0;
    int64_t qsa_alloc = 0;
    int64_t gdn_ord0 = 0;
    int64_t gdn_alloc = 0;
    int qsa_primary() const { return (int) qsa_ord0; }
    const Doorbell* db = nullptr;

    int32_t ple_prev[2] = {-1, -1};
    int32_t ple_token = -1;
    float* ple_hist = nullptr;
    PleRun ple;
};

uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo = 0,
                       int64_t layer_hi = -1);
uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                      int64_t layer_lo = 0, int64_t layer_hi = -1);
void session_release(SessionState& s);
void session_zero(SessionState& s, const ModelGeometry& g, const float* R_init, void* stream);

bool session_token(const WeightTable& tables, const ModelGeometry& g, int64_t pos, int32_t pos_base,
                   SessionState& s, const float* parts, void* stream, bool sync_every_layer,
                   std::string& err);

struct SessionGraphs {
    dpct::experimental::command_graph_exec_ptr *execs =
        nullptr;
    int64_t n = 0;
    dpct::experimental::command_graph_exec_ptr *posts = nullptr;
    bool captured = false;
    float* parts_dev = nullptr;

    int64_t rings_mid_graph = 0;

    double ms_to_ring = 0;

    dpct::experimental::command_graph_exec_ptr *preP[5] = {
        nullptr, nullptr, nullptr, nullptr, nullptr};
    dpct::experimental::command_graph_exec_ptr *preA =
        nullptr;
    dpct::experimental::command_graph_exec_ptr *preB =
        nullptr;
    bool split_captured = false;

    int64_t calls_total = 0;

    double ms_host = 0;
};

bool session_capture(const WeightTable& tables, const ModelGeometry& g, SessionState& s, const float* parts,
                     SessionGraphs& gr, std::string& err, bool split = false, int64_t layer_lo = 0,
                     int64_t layer_hi = -1);

bool session_replay(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                    void* stream, std::string& err);

bool session_replay_full(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                         SessionGraphs& gr, void* stream, std::string& err);

bool session_replay_stage_prefixes(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                   SessionGraphs& gr, void* stream, std::vector<double>& stage_ms,
                                   std::vector<double>& mixer_per_layer, std::string& err);

bool session_replay_stage_sweep(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                SessionGraphs& gr, void* stream, int k, double& ms, std::string& err);

bool session_replay_stages(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                           SessionGraphs& gr, void* stream, double& ms_mixer, double& ms_ffn, double& ms_post,
                           std::string& err);

bool session_replay_stages_per_layer(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                     SessionGraphs& gr, void* stream, std::vector<double>& mixer_per_layer,
                                     double& ms_ffn, double& ms_post, std::string& err);

void session_graphs_free(SessionGraphs& gr);

using PoolFn = void (*)(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd,
                        int64_t k, float* out);

struct SessionLoopScratch {
    float* y_miss = nullptr;
    size_t parts_bytes = 0;
    dpct::event_ptr probe = nullptr;
    strata::kernels::cpu::ThreadAffinity pinned_core{};
    bool pinned = false;

    bool init(size_t parts_bytes_in, std::string& err);
    void free();
};

bool session_loop(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                  PoolFn pool, HitFn hits, void* user, bool overlap, void* stream, std::string& err,
                  float* dump_layers = nullptr, SessionLoopScratch* scratch = nullptr);

struct TokenGraph {
    dpct::experimental::command_graph_exec_ptr exec = nullptr;
    bool captured = false;
    int64_t n_layers = 0;
    const float* y_src = nullptr;
    size_t parts_bytes = 0;
    int64_t calls = 0;
    double ms_wait = 0;
    double ms_pool = 0;
    int64_t flushes = 0;
};

struct TokenHits {
    const int32_t* d_res = nullptr;
    int64_t n_expert = 0;
    const uint8_t* cache_base = nullptr;
    int64_t blob = 0;
    int32_t* d_slot = nullptr;
    int32_t* d_dst = nullptr;
    int32_t* d_count = nullptr;
    uint8_t* x_q8 = nullptr;
    float* x_scale = nullptr;
    void* scratch = nullptr;
    float* hit_out = nullptr;
    bool on() const { return d_res && cache_base && d_slot && d_dst && d_count && x_q8 && x_scale && scratch && hit_out; }
};

bool session_capture_token(const WeightTable& tables, const ModelGeometry& g, SessionState& s, float* parts_dev,
                           const float* y_miss_host, size_t parts_bytes, TokenGraph& tg, std::string& err,
                           const TokenHits* hits = nullptr);
bool session_run_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, TokenGraph& tg,
                       PoolFn pool, void* user, float* y_miss_host, void* stream, std::string& err);
void token_graph_free(TokenGraph& tg);

}
