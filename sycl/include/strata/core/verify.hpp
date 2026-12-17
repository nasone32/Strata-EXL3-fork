#pragma once
#include <functional>

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstdio>

#include "strata/core/expert_source.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/sampler.hpp"

#include <atomic>
#include <chrono>
#include <map>
#include <cstdint>
#include <chrono>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;
class RemoteExpertOpt;

using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                             int64_t layer);

struct VerifyHits {
    const int32_t* d_res = nullptr;
    const int32_t* h_res = nullptr;
    const uint8_t* cache_base = nullptr;
    const uint64_t* slot_off = nullptr;
    int64_t n_slots = 0;
    int64_t blob = 0;
};

class Verifier {
public:
    Verifier() = default;
    ~Verifier();
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;
    void set_remote_expert_opt(RemoteExpertOpt* opt) { remote_opt_ = opt; }

    void diag(std::FILE* f) const;
    void trace_dump(std::FILE* f) const;

    bool release_gpu_waits(int timeout_ms);

    bool init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
              const NativeHead* head, int max_t, std::string& err);

    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    bool copy_logits(int t, float* host) const;
    int64_t vocab() const { return next_ ? next_->vocab() : n_vocab_; }
    void set_sampling(const strata::kernels::SamplerParams& sp) {
        sampling_ = sp;
        if (next_) next_->set_sampling(sp);
    }

    void set_history(const int32_t* history, int history_len) {
        hist_d_ = history;
        hist_len_ = history_len;
        if (next_) next_->set_history(history, history_len);
    }
    void set_head_sampling(bool on) { head_sampling_ = on; if (next_) next_->set_head_sampling(on); }

    void set_stage(int64_t layer_begin, int64_t layer_end, const float* handoff_in, float* handoff_out) {
        lb_ = layer_begin; le_ = layer_end; hand_in_ = handoff_in; hand_out_ = handoff_out;
    }
    void set_next(Verifier* next, void* next_user) { next_ = next; next_user_ = next_user; }
    static int64_t handoff_floats(const ModelGeometry& g) { return (int64_t) g.hc * g.n_embd + g.n_embd + g.hc; }

    bool warm(std::string& err);
    bool commit(int n_keep, std::string& err);

    bool init_slots(const std::vector<SessionState*>& slots, std::string& err);
    int n_slots() const { return (int) slots_.size(); }
    bool run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err);
    bool run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user,
                       int32_t* out, std::string& err);
    bool commit_slots(std::string& err);
    bool commit_slot_prefixes(const int* keep, std::string& err);
    void set_batch_graph_limit(size_t n) { batch_graph_limit_ = n; }

    bool batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err);
    int batch_poll(PoolMultiFn pool, void* user, std::string& err);
    bool batch_busy() const { return b_running_; }
    void set_slot_sampling(int slot, const strata::kernels::SamplerParams& sp) {
        if (slot >= 0 && slot < (int) slot_sp_.size()) slot_sp_[(size_t) slot] = sp;
        if (next_) next_->set_slot_sampling(slot, sp);
    }
    const int32_t* batch_out() const { return b_out_; }
    bool last_stage() const { return g_ != nullptr && le_ == g_->n_layers; }
    static void set_commit_async(bool on);
    bool wait_commit(std::string& err);

    void set_stream(dpct::queue_ptr s) { ext_stream_ = s; }
    void set_always_publish(bool on) { always_publish_ = on; }
    dpct::queue_ptr stream() const { return cs_; }
    int device() const { return device_; }
    bool capture_all(std::string& err);
    bool pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err);
    bool prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err);
    int service(PoolMultiFn pool, void* user, std::string& err);
    bool in_flight() const { return fl_active_; }
    bool done(std::string& err);
    bool pl_finish(int32_t* out, std::string& err);
    bool pl_commit_async(int n_keep, std::string& err);
    void absorb_stats(Verifier& o);
    void diag_pipelined(std::FILE* f, const char* name) const;

    bool window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                         std::string& err);

    const float* final_R(int t) const;
    const float* final_R_all() const { return next_ ? next_->final_R_all() : R_; }

    GpuPlanSink* plan_sink() { return &sink_; }
    void set_split(bool on) { split_ = on; }
    void set_pcie_mode(int mode) { sink_.pcie_mode = mode; }

    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0;
    int64_t windows = 0;
    std::string profile_report();

private:
    RemoteExpertOpt* remote_opt_ = nullptr;
    bool capture(int T, std::string& err);
    std::vector<SessionState*> slots_;
    bool batch_rec_ = false;
    int row_base_ = 0;
    int brow_[8] = {};
    bool last_batch_ = false;
    std::map<std::vector<int>, dpct::experimental::command_graph_exec_ptr>
        exec_bm_, commit_bm_;
    std::map<std::vector<int>, uint64_t> bm_used_;
    uint64_t bm_tick_ = 0;
    size_t batch_graph_limit_ = 0;
    int last_rows_[8] = {};
    std::vector<int> bkey(const int* rows, int S, int hbase) const {
        std::vector<int> k = batch_key(rows, S, hbase);
        k.push_back(ar_off_ ? 1 : 0);
        return k;
    }
    static std::vector<int> batch_key(const int* rows, int S, int hbase) {
        std::vector<int> k;
        k.reserve((size_t) S + 1);
        k.push_back(hbase);
        for (int t = 0; t < S; ++t) k.push_back(rows[t]);
        return k;
    }
    bool b_running_ = false;
    int64_t b_k_ = 0, b_steps_ = 0;
    std::chrono::steady_clock::time_point b_last_;
    int32_t b_out_[8] = {};
    std::vector<strata::kernels::SamplerParams> slot_sp_;
    bool sample_rows(int S, std::string& err);
    int32_t* h_commitb_ = nullptr; int32_t* m_commitb_ = nullptr;
    int32_t* commitb_ = nullptr;
    float* tail_snap_b_ = nullptr;
    void* arena_b_ = nullptr;
    int64_t last_pos_b_[8] = {};
    bool capture_batch(const int* rows, int S, int hbase, std::string& err);
    void collect_profile();
    void accumulate_profile(const unsigned long long* stamps);
    dpct::queue_ptr ext_stream_ = nullptr;
    bool always_publish_ = false;
    void pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]);
    dpct::event_ptr ev_done_ = nullptr, ev_commit_ = nullptr;
    unsigned long long* prof_pin_ = nullptr;
    bool fl_active_ = false, fl_prof_ = false, fl_ple_ = false, commit_live_ = false, pl_prestaged_ = false;
    int fl_T_ = 0;
    int64_t fl_k_ = 0, fl_total_ = 0;
    double fl_since_ms_ = 0, fl_flush_ms_ = 0, fl_launch_ms_ = 0;
    int32_t pl_prev_[2] = {-1, -1};
    std::vector<uint32_t> pl_ple_rows_;
    bool capture_commit_batch(const int* rows, int S, int hbase, std::string& err);
    bool stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos, std::string& err);
    strata::kernels::SamplerParams sampling_ = [] {
        strata::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();
    const int32_t* hist_d_ = nullptr;
    int hist_len_ = 0;
    bool head_sampling_ = true;
    int device_ = -1;
    std::atomic<bool> released_{false};
    bool all_resident_ = false;
    bool ar_off_ = false;
    bool ar_on() const { return all_resident_ && !ar_off_; }
    void refresh_ar();
    uint32_t* h_plan_err_ = nullptr; uint32_t* m_plan_err_ = nullptr;
    const int32_t* h_res_ = nullptr;
    bool device_plan_ = false;
    uint32_t* skip_ = nullptr;
    unsigned* qcnt_ = nullptr;
    unsigned long long* slot_off_d_ = nullptr;
    int64_t lb_ = 0, le_ = -1;
    const float* hand_in_ = nullptr;
    float* hand_out_ = nullptr;
    Verifier* next_ = nullptr;
    void* next_user_ = nullptr;
    bool ple_stage() const { return lb_ <= 1 && 1 < le_; }
    void stage_inputs(int T, const int32_t* tokens, int64_t pos0);
    bool staged_ = false;
    bool copy_used_ = false;
    bool capture_commit(std::string& err);
    bool record_window(int T, dpct::queue_ptr cs, std::string &err);
    std::function<bool(int64_t, int)> step_hook_;
    std::function<bool(int64_t, int)> step_hook2_;
    std::vector<dpct::experimental::command_graph_exec_ptr> seg_[9];
    std::vector<std::pair<int64_t, int>> seg_at_[9];
    std::vector<char> seg_kind_[9];
    bool capture_segments(int T, std::string& err);
    void trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const;
    unsigned long long* trace_h_ = nullptr;
    unsigned long long* trace_m_ = nullptr;
    size_t trace_n_ = 0;
    static constexpr int kProfPer = 33;
    bool prof_on_ = false;
    unsigned long long* prof_ = nullptr;
    std::vector<unsigned long long> prof_h_;
    double prof_sum_[2][kProfPer] = {};
    int64_t prof_windows_ = 0;

    const WeightTable* wt_ = nullptr;
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeHead* head_ = nullptr;
    int max_t_ = 0;
    float* ple_key_ = nullptr;
    float* ple_val_ = nullptr;
    int last_t_ = 0;
    int64_t last_pos0_ = 0;
    int32_t last_tokens_[8] = {};
    int64_t n_vocab_ = 0;
    dpct::queue_ptr cs_ = &dpct::get_in_order_queue();
    float* dbgR_ = nullptr;
    float* dbgM_ = nullptr;
    dpct::queue_ptr sh_cs_ = &dpct::get_in_order_queue();
    dpct::event_ptr ev_fork_ = nullptr, ev_join_ = nullptr;
    dpct::experimental::command_graph_exec_ptr exec_[9] = {};
    dpct::experimental::command_graph_exec_ptr exec_nr_[9] =
        {};
    dpct::experimental::command_graph_exec_ptr commit_exec_ = nullptr;

    int32_t* h_tok_ = nullptr;   int32_t* m_tok_ = nullptr;
    int32_t* h_step_ = nullptr;  int32_t* m_step_ = nullptr;
    int32_t* h_pos_ = nullptr;   int32_t* m_pos_ = nullptr;
    int32_t* h_commit_ = nullptr; int32_t* m_commit_ = nullptr;
    float* h_ple_ = nullptr;     float* m_ple_ = nullptr;
    int32_t* h_out_ = nullptr;   int32_t* m_out_ = nullptr;
    float* h_x_ = nullptr;       float* m_x_ = nullptr;
    int32_t* h_ids_ = nullptr;   int32_t* m_ids_ = nullptr;
    float* h_w_ = nullptr;       float* m_w_ = nullptr;
    uint32_t* h_seq_ = nullptr;  uint32_t* m_seq_ = nullptr;
    uint32_t* h_flag_ = nullptr; uint32_t* m_flag_ = nullptr;
    uint32_t* h_flagA_ = nullptr; uint32_t* m_flagA_ = nullptr;
    uint32_t* h_flagB_ = nullptr; uint32_t* m_flagB_ = nullptr;
    dpct::event_ptr commit_done_ =
        nullptr;
    bool commit_pending_ = false;
    dpct::queue_ptr copy_ =
        &dpct::get_in_order_queue();
    struct FlagSet { uint32_t* flag; uint32_t value; };
    FlagSet flag_sets_[2 * 64 * 2] = {};
    static void fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes);
    static void raise_flag(uint32_t* flag, uint32_t value);
    int32_t* h_plan_ = nullptr;  int32_t* m_plan_ = nullptr;
    int64_t plan_i32_ = 0;
    GpuPlanSink sink_;
    uint32_t cur_layer_ = 0;
    static void publish_plan(void* ctx);
    void set_plan_slot(int grp);
    bool split_ = false;
    int groups_[9] = {};
    float* h_ymiss_ = nullptr;   float* m_ymiss_ = nullptr;

    void* arena_ = nullptr;
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr;
    float *ple_ = nullptr, *emb_ = nullptr, *R_ = nullptr, *mixed_ = nullptr, *bo_ = nullptr;
    float *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *xn_ = nullptr;
    uint8_t* xq_ = nullptr;
    uint8_t* sh_xq_ = nullptr;
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;
    float *z_ = nullptr, *y_ = nullptr, *y_dummy_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *idx_raw_L_ = nullptr;
    float *qidx_ = nullptr, *scores_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr, *attn_scratch_ = nullptr;
    float* tail_snap_ = nullptr;
    int32_t* sel_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *hit_out_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr;
    int32_t* plan_ = nullptr;
    uint8_t* staging_ = nullptr;
    static constexpr int64_t kStagingBlobs = 16;
    static constexpr int64_t kPcieGroupRows = 4;
    uint8_t* hit_xq_ = nullptr;
    uint8_t* nat_xq_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float *head_mixed_ = nullptr, *head_inj_ = nullptr, *head_logits_ = nullptr;
    uint16_t* sh_bf16_ = nullptr;
    uint8_t* arg_scratch_ = nullptr;
    int32_t* one_ = nullptr;
    float *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr;
    float* hist_snap_ = nullptr;
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0;
};

}
