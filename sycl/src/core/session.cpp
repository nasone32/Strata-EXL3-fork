#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/core/progress.hpp"

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/ngram.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define STRATA_SPIN_PAUSE() _mm_pause()
#else
#define STRATA_SPIN_PAUSE() ((void) 0)
#endif

namespace strata::core {
namespace {

constexpr uint64_t SESSION_STATE_ALIGN = 256;

uint64_t align_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

uint64_t gdn_state_floats(const ModelGeometry& g) {
    return (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
           (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
}

}

static uint64_t ple_hist_bytes() {
    return (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * sizeof(float);
}

uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo, int64_t layer_hi) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_lo = layer_lo / I, q_hi = layer_hi / I;
    const int64_t q_n = std::max<int64_t>(q_hi - q_lo, g.n_qsa_layers() > 0 ? 1 : 0);
    const int64_t gdn_n = std::max<int64_t>((layer_hi - layer_lo) - std::max<int64_t>(q_hi - q_lo, 0), 0);
    uint64_t n = 0;
    n += gdn_buffers_bytes(g);
    n += (uint64_t) gdn_n * gdn_state_floats(g) * 4;
    if (g.n_qsa_layers() > 0)
        n += qsa_state_bytes(g, max_cells, true) + (uint64_t) (q_n - 1) * qsa_state_bytes(g, max_cells, false);
    n += qsa_buffers_bytes(g, max_cells);
    n += moe_buffers_bytes(g, k);
    n += block_buffers_bytes(g);
    n += ple_hist_bytes();
    return align_up(n, SESSION_STATE_ALIGN) + 4096;
}

uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                      int64_t layer_lo, int64_t layer_hi) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    uint8_t* p = (uint8_t*) base;
    uint64_t used = 0;
    auto take = [&](uint64_t bytes) {
        uint8_t* r = p + used;
        used = align_up(used + bytes, SESSION_STATE_ALIGN);
        return r;
    };

    s.max_cells = max_cells;
    s.k = k;
    s.layer_lo = layer_lo;
    s.layer_hi = layer_hi;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_n_range = layer_hi / I - layer_lo / I;
    s.qsa_ord0 = layer_lo / I;
    s.qsa_alloc = std::max<int64_t>(q_n_range, g.n_qsa_layers() > 0 ? 1 : 0);
    s.gdn_ord0 = layer_lo - layer_lo / I;
    s.gdn_alloc = std::max<int64_t>((layer_hi - layer_lo) - q_n_range, 0);

    gdn_buffers_init(g, take(gdn_buffers_bytes(g)), s.gdn);
    s.gdn_state = (float*) take((uint64_t) s.gdn_alloc * gdn_state_floats(g) * 4);

    const uint64_t first = qsa_state_bytes(g, max_cells, true), rest = qsa_state_bytes(g, max_cells, false);
    s.qsa_state_arena = take(g.n_qsa_layers() > 0 ? first + (uint64_t) (s.qsa_alloc - 1) * rest : 0);
    s.qsa_states = new QsaState[(size_t) g.n_qsa_layers()]();
    s.qsa_buf_arena = take(qsa_buffers_bytes(g, max_cells));

    uint8_t* qp = (uint8_t*) s.qsa_state_arena;
    for (int64_t j = 0; j < s.qsa_alloc; ++j)
        if (qsa_state_init(g, max_cells, qp + (j == 0 ? 0 : first + (uint64_t) (j - 1) * rest),
                           s.qsa_states[s.qsa_ord0 + j], j == 0 ? nullptr : &s.qsa_states[s.qsa_ord0]) == 0)
            return 0;
    qsa_buffers_init(g, max_cells, s.qsa_buf_arena, s.qsa_bufs);

    s.moe_arena = take(moe_buffers_bytes(g, k));
    moe_buffers_init(g, k, s.moe_arena, s.moe);
    s.block_arena = take(block_buffers_bytes(g));
    block_buffers_init(g, s.block_arena, s.block);
    s.ple_hist = (float*) take(ple_hist_bytes());
    s.R = s.block.R;
    return used;
}

void session_release(SessionState& s) {
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (s.qsa_states[j].owns_rope) {
            strata::kernels::rope_table_release(s.qsa_states[j].cos_tab);
            s.qsa_states[j].owns_rope = false;
        }
}

void session_zero(SessionState& s, const ModelGeometry& g, const float* R_init, void* stream) {
    dpct::queue_ptr cs = strata::q_of(stream);
    if (R_init != nullptr) {
        for (int64_t c = 0; c < g.hc; ++c)
            cs->memcpy(s.block.R + (size_t)c * g.n_embd, R_init,
                       (size_t)g.n_embd * 4);
    } else {
        cs->memset(s.block.R, 0, (size_t)g.hc * g.n_embd * 4);
    }
    cs->memset(s.gdn_state, 0, (size_t)s.gdn_alloc * gdn_state_floats(g) * 4);
    for (int64_t j = 0; j < s.qsa_alloc; ++j) qsa_state_zero(s.qsa_states[s.qsa_ord0 + j], g, stream);
    cs->memset(s.ple_hist, 0, (size_t)ple_hist_bytes());
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
}

void gdn_point_at(const ModelGeometry& g, int64_t layer, SessionState& s) {
    if (is_qsa_layer(g, layer)) return;
    int64_t gdn_index = 0;
    for (int64_t l = 0; l < layer; ++l) if (!is_qsa_layer(g, l)) ++gdn_index;
    s.gdn.state = s.gdn_state + (size_t) (gdn_index - s.gdn_ord0) * gdn_state_floats(g);
    s.gdn.conv_state = s.gdn.state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
}

void stage_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s) {
    const strata::kernels::QsaShapes sh = qsa_shapes(g);
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        QsaState& q = s.qsa_states[s.qsa_ord0 + j];
        qsa_step_fill(q.host_step, pos, sh);
        for (int64_t h = 0; h < g.n_head; ++h) q.host_pos[h] = (int32_t) (pos_base + pos);
    }
}

bool session_capture(const WeightTable& tables, const ModelGeometry& g, SessionState& s, const float* parts,
                     SessionGraphs& gr, std::string& err, bool split, int64_t layer_lo, int64_t layer_hi) {
    if (gr.captured) return true;
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    gr.execs =
        new dpct::experimental::command_graph_exec_ptr[(size_t)g.n_layers]();
    gr.posts =
        new dpct::experimental::command_graph_exec_ptr[(size_t)g.n_layers]();
    for (int64_t i = 0; i < g.n_layers; ++i) gr.posts[i] = nullptr;
    if (split) {
        gr.preA =
            new dpct::experimental::command_graph_exec_ptr[(size_t)
                                                               g.n_layers]();
        gr.preB =
            new dpct::experimental::command_graph_exec_ptr[(size_t)
                                                               g.n_layers]();
        for (int64_t i = 0; i < g.n_layers; ++i) { gr.preA[i] = nullptr; gr.preB[i] = nullptr; }
        for (int k = 0; k < 5; ++k) {
            gr.preP[k] =
                new dpct::experimental::command_graph_exec_ptr[(size_t)g
                                                                   .n_layers]();
            for (int64_t i = 0; i < g.n_layers; ++i) gr.preP[k][i] = nullptr;
        }
    }
    gr.split_captured = split;
    gr.n = 0;

    int64_t qsa_index = s.qsa_ord0;
    for (int64_t l = layer_lo; l < layer_hi; ++l) {
        gdn_point_at(g, l, s);
        const bool qsa = is_qsa_layer(g, l);
        QsaState& qst = qsa ? s.qsa_states[qsa_index] : s.qsa_states[s.qsa_primary()];

        auto capture =
            [&](bool post, dpct::experimental::command_graph_exec_ptr *out,
                const char *what, int half = 0, int stage_prefix = 0) -> bool {
            try {
                           dpct::queue_ptr cs = &dpct::get_in_order_queue();
            if (DPCT_CHECK_ERROR(
                    cs = dpct::get_current_device().create_queue(true)) != 0) {
                err = std::string("session_capture: stream create failed");
                return false;
            }
            if (DPCT_CHECK_ERROR(dpct::experimental::begin_recording(cs)) !=
                0) {
                err = "session_capture: begin failed at layer " + std::to_string(l);
                return false;
            }
            err.clear();
            const bool ok = post
                                ? block_layer_post(tables, g, l, s.k, s.moe, s.block, parts, (void*) cs, err)
                                : block_layer_pre(tables, g, l, 0, 0, s.gdn, qst, s.qsa_bufs, s.moe, s.k,
                                                  s.block, (void*) cs, err, s.db, s.ple.ready() ? &s.ple : nullptr,
                                                  half, stage_prefix);
            if (!ok) {
                err = "session_capture: " + std::string(what) + " layer " + std::to_string(l) + ": " + err;
                return false;
            }
            dpct::experimental::command_graph_ptr graph = nullptr;
            const dpct::err0 ce =
                DPCT_CHECK_ERROR(dpct::experimental::end_recording(cs, &graph));
            dpct::get_current_device().destroy_queue(cs);
            if (ce != 0) {
                err = "session_capture: " + std::string(what) + " layer " +
                      std::to_string(l) + ": " +
                      dpct::get_error_string_dummy(ce) +
                      " (a synchronous call in the layer?)";
                return false;
            }
            if (DPCT_CHECK_ERROR(
                        *out =
                            new sycl::ext::oneapi::experimental::command_graph<
                                sycl::ext::oneapi::experimental::graph_state::
                                    executable>(graph->finalize())) != 0) {
                err = "session_capture: instantiate failed at layer " + std::to_string(l);
                return false;
            }
            delete (graph);
            return true;
        }
                           catch (sycl::exception const &exc) {
                             std::cerr
                                 << exc.what()
                                 << "Exception caught at file:" << __FILE__
                                 << ", line:" << __LINE__ << std::endl;
                             std::exit(1);
                           }
        };
        if (!capture( false, &gr.execs[l], "pre")) return false;
        if (!capture( true, &gr.posts[l], "post")) return false;
        if (split) {
            if (!capture( false, &gr.preA[l], "preA", 1)) return false;
            if (!capture( false, &gr.preB[l], "preB", 2)) return false;
            for (int k = 1; k <= 5; ++k)
                if (!capture( false, &gr.preP[k - 1][l], "preP", 0, k))
                    return false;
        }
        ++gr.n;
        if (qsa) ++qsa_index;
    }
    gr.captured = true;
    gr.parts_dev = const_cast<float*>(parts);
    return true;
}

bool session_replay(const ModelGeometry &g, int64_t pos, int32_t pos_base,
                    SessionState &s, SessionGraphs &gr, void *stream,
                    std::string &err) try {
    if (!gr.captured || gr.n != g.n_layers) { err = "session_replay: not captured"; return false; }
    dpct::queue_ptr cs = strata::q_of(stream);
    stage_token(g, pos, pos_base, s);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const dpct::err0 e =
            DPCT_CHECK_ERROR(cs->ext_oneapi_graph(*gr.execs[l]));
        if (e != 0) {
            err = "session_replay: layer " + std::to_string(l) + ": " +
                  dpct::get_error_string_dummy(e);
            return false;
        }
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool session_replay_full(const ModelGeometry &g, int64_t pos, int32_t pos_base,
                         SessionState &s, SessionGraphs &gr, void *stream,
                         std::string &err) try {
    if (!gr.captured || gr.n != g.n_layers || gr.posts == nullptr) {
        err = "session_replay_full: not captured with post graphs";
        return false;
    }
    dpct::queue_ptr cs = strata::q_of(stream);
    stage_token(g, pos, pos_base, s);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        dpct::err0 e = DPCT_CHECK_ERROR(cs->ext_oneapi_graph(*gr.execs[l]));
        if (e != 0) {
            err = "session_replay_full: pre[" + std::to_string(l) +
                  "]: " + dpct::get_error_string_dummy(e);
            return false;
        }
        e = DPCT_CHECK_ERROR(cs->ext_oneapi_graph(*gr.posts[l]));
        if (e != 0) {
            err = "session_replay_full: post[" + std::to_string(l) +
                  "]: " + dpct::get_error_string_dummy(e);
            return false;
        }
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool session_replay_stages_per_layer(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                     SessionGraphs& gr, void* stream, std::vector<double>& mixer_per_layer,
                                     double& ms_ffn, double& ms_post, std::string& err) {
    if (!gr.split_captured || gr.preA == nullptr || gr.preB == nullptr) {
        err = "session_replay_stages: not captured with the split";
        return false;
    }
    dpct::queue_ptr cs = strata::q_of(stream);
    stage_token(g, pos, pos_base, s);

    const int64_t n = g.n_layers;
    std::vector<dpct::event_ptr> ev((size_t)(n * 4));
    for (auto& e : ev) {
        if (DPCT_CHECK_ERROR(e = new sycl::event()) != 0) {
            err = "session_replay_stages: event create"; return false;
        }
    }
    struct Free {
        std::vector<dpct::event_ptr> *v;
        ~Free() { for (auto &e : *v) DPCT_CHECK_ERROR(dpct::destroy_event(e)); }
    } frees{&ev};

    for (int64_t l = 0; l < n; ++l) {
        dpct::sync_barrier(ev[(size_t)(l * 4 + 0)], cs);
        if (DPCT_CHECK_ERROR(cs->ext_oneapi_graph(*gr.preA[l])) != 0) {
            err = "stages: preA"; return false;
        }
        dpct::sync_barrier(ev[(size_t)(l * 4 + 1)], cs);
        if (DPCT_CHECK_ERROR(cs->ext_oneapi_graph(*gr.preB[l])) != 0) {
            err = "stages: preB"; return false;
        }
        dpct::sync_barrier(ev[(size_t)(l * 4 + 2)], cs);
        if (DPCT_CHECK_ERROR(cs->ext_oneapi_graph(*gr.posts[l])) != 0) {
            err = "stages: post"; return false;
        }
        dpct::sync_barrier(ev[(size_t)(l * 4 + 3)], cs);
    }
    if (DPCT_CHECK_ERROR(cs->wait()) != 0) {
        err = "stages: final sync"; return false;
    }

    mixer_per_layer.assign((size_t) n, 0.0);
    ms_ffn = 0; ms_post = 0;
    for (int64_t l = 0; l < n; ++l) {
        float a = 0, b = 0, c = 0;
        a = (ev[(size_t)(l * 4 + 1)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_end>() -
             ev[(size_t)(l * 4 + 0)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_start>()) /
            1000000.0f;
        b = (ev[(size_t)(l * 4 + 2)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_end>() -
             ev[(size_t)(l * 4 + 1)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_start>()) /
            1000000.0f;
        c = (ev[(size_t)(l * 4 + 3)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_end>() -
             ev[(size_t)(l * 4 + 2)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_start>()) /
            1000000.0f;
        mixer_per_layer[(size_t) l] = (double) a;
        ms_ffn += b; ms_post += c;
    }
    return true;
}

bool session_replay_stages(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                           SessionGraphs& gr, void* stream, double& ms_mixer, double& ms_ffn, double& ms_post,
                           std::string& err) {
    std::vector<double> per;
    if (!session_replay_stages_per_layer(g, pos, pos_base, s, gr, stream, per, ms_ffn, ms_post, err)) return false;
    ms_mixer = 0;
    for (double v : per) ms_mixer += v;
    return true;
}

bool session_replay_stage_sweep(const ModelGeometry &g, int64_t pos,
                                int32_t pos_base, SessionState &s,
                                SessionGraphs &gr, void *stream, int k,
                                double &ms, std::string &err) try {
    if (!gr.split_captured || gr.preP[0] == nullptr) {
        err = "session_replay_stage_sweep: not captured with the split";
        return false;
    }
    if (k < 1 || k > 5) { err = "session_replay_stage_sweep: k must be 1..5"; return false; }
    dpct::queue_ptr cs = strata::q_of(stream);
    stage_token(g, pos, pos_base, s);

    dpct::event_ptr a, b;
    if (DPCT_CHECK_ERROR(a = new sycl::event()) != 0 ||
        DPCT_CHECK_ERROR(b = new sycl::event()) != 0) {
        err = "session_replay_stage_sweep: event create";
        return false;
    }
    dpct::sync_barrier(a, cs);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const dpct::err0 e =
            DPCT_CHECK_ERROR(cs->ext_oneapi_graph(*gr.preP[k - 1][l]));
        if (e != 0) {
            dpct::destroy_event(a);
            dpct::destroy_event(b);
            err = std::string("session_replay_stage_sweep: launch: ") +
                  dpct::get_error_string_dummy(e);
            return false;
        }
    }
    dpct::sync_barrier(b, cs);
    if (DPCT_CHECK_ERROR(cs->wait()) != 0) {
        dpct::destroy_event(a);
        dpct::destroy_event(b);
        err = "session_replay_stage_sweep: sync";
        return false;
    }
    float v = 0;
    v = (b->get_profiling_info<sycl::info::event_profiling::command_end>() -
         a->get_profiling_info<sycl::info::event_profiling::command_start>()) /
        1000000.0f;
    dpct::destroy_event(a);
    dpct::destroy_event(b);
    ms = (double) v;
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool session_replay_stage_prefixes(const ModelGeometry &g, int64_t pos,
                                   int32_t pos_base, SessionState &s,
                                   SessionGraphs &gr, void *stream,
                                   std::vector<double> &stage_ms,
                                   std::vector<double> &mixer_per_layer,
                                   std::string &err) try {
    if (!gr.split_captured || gr.preP[0] == nullptr) {
        err = "session_replay_stage_prefixes: not captured with the split";
        return false;
    }
    dpct::queue_ptr cs = strata::q_of(stream);
    stage_token(g, pos, pos_base, s);
    const int64_t n = g.n_layers;
    const size_t r_floats = (size_t) g.hc * (size_t) g.n_embd;

    float* saved = nullptr;
    if (DPCT_CHECK_ERROR(saved = sycl::malloc_device<float>(
                             r_floats, dpct::get_in_order_queue())) != 0) {
        err = "session_replay_stage_prefixes: could not save the residual";
        return false;
    }
    std::vector<dpct::event_ptr> ev((size_t)(n * 6));
    bool ev_ok = true;
    for (auto &e : ev) if (DPCT_CHECK_ERROR(e = new sycl::event()) != 0) {
        ev_ok = false; break;
    }
    if (!ev_ok) {
        for (auto &e : ev) DPCT_CHECK_ERROR(dpct::destroy_event(e));
        sycl::free(saved, dpct::get_in_order_queue());
        err = "session_replay_stage_prefixes: event create";
        return false;
    }
    struct Cleanup {
        std::vector<dpct::event_ptr> *v;
        float* p;
        ~Cleanup() {
            for (auto &e : *v) DPCT_CHECK_ERROR(dpct::destroy_event(e));
            sycl::free(p, dpct::get_in_order_queue());
        }
    } cleanup{&ev, saved};

    double t[5] = {0, 0, 0, 0, 0};
    mixer_per_layer.assign((size_t) n, 0.0);
    for (int64_t l = 0; l < n; ++l) {
        cs->memcpy(saved, s.block.R, r_floats * sizeof(float));
        for (int k = 1; k <= 5; ++k) {
            if (k > 1) cs->memcpy(s.block.R, saved, r_floats * sizeof(float));
            dpct::sync_barrier(ev[(size_t)(l * 6 + k - 1)], cs);
            const dpct::experimental::command_graph_exec_ptr ge =
                (k == 5) ? gr.execs[l] : gr.preP[k - 1][l];
            const dpct::err0 e = DPCT_CHECK_ERROR(cs->ext_oneapi_graph(*ge));
            if (e != 0) {
                err = std::string(
                          "session_replay_stage_prefixes: launch prefix ") +
                      std::to_string(k) + ": " +
                      dpct::get_error_string_dummy(e);
                return false;
            }
        }
        dpct::sync_barrier(ev[(size_t)(l * 6 + 5)], cs);
    }
    if (DPCT_CHECK_ERROR(cs->wait()) != 0) {
        err = "prefixes: final sync"; return false;
    }

    float t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0;
    for (int64_t l = 0; l < n; ++l) {
        float a = 0, b = 0, c = 0, d = 0, e = 0;
        a = (ev[(size_t)(l * 6 + 1)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_end>() -
             ev[(size_t)(l * 6 + 0)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_start>()) /
            1000000.0f;
        b = (ev[(size_t)(l * 6 + 2)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_end>() -
             ev[(size_t)(l * 6 + 1)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_start>()) /
            1000000.0f;
        c = (ev[(size_t)(l * 6 + 3)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_end>() -
             ev[(size_t)(l * 6 + 2)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_start>()) /
            1000000.0f;
        d = (ev[(size_t)(l * 6 + 4)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_end>() -
             ev[(size_t)(l * 6 + 3)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_start>()) /
            1000000.0f;
        e = (ev[(size_t)(l * 6 + 5)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_end>() -
             ev[(size_t)(l * 6 + 4)]
                 ->get_profiling_info<
                     sycl::info::event_profiling::command_start>()) /
            1000000.0f;
        t1 += a; t2 += b; t3 += c; t4 += d; t5 += e;
        mixer_per_layer[(size_t) l] = (double) c;
    }
    t[0] = t1;
    t[1] = t2 - t1;
    t[2] = t3 - t2;
    t[3] = t4 - t3;
    t[4] = t5 - t4;
    stage_ms.assign(t, t + 5);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void session_graphs_free(SessionGraphs& gr) {
    if (gr.execs) {
        for (int64_t i = 0; i < gr.n; ++i) delete (gr.execs[i]);
        delete[] gr.execs;
    }
    if (gr.posts) {
        for (int64_t i = 0; i < gr.n; ++i)
            if (gr.posts[i] != nullptr) delete (gr.posts[i]);
        delete[] gr.posts;
    }
    if (gr.preA) {
        for (int64_t i = 0; i < gr.n; ++i)
            if (gr.preA[i] != nullptr) delete (gr.preA[i]);
        delete[] gr.preA;
    }
    if (gr.preB) {
        for (int64_t i = 0; i < gr.n; ++i)
            if (gr.preB[i] != nullptr) delete (gr.preB[i]);
        delete[] gr.preB;
    }
    for (int k = 0; k < 5; ++k) {
        if (gr.preP[k] == nullptr) continue;
        for (int64_t i = 0; i < gr.n; ++i)
            if (gr.preP[k][i] != nullptr) delete (gr.preP[k][i]);
        delete[] gr.preP[k];
        gr.preP[k] = nullptr;
    }
    gr.preA = nullptr;
    gr.preB = nullptr;
    gr.split_captured = false;
    gr.posts = nullptr;
    gr.execs = nullptr;
    gr.parts_dev = nullptr;
    gr.n = 0;
    gr.captured = false;
}

bool SessionLoopScratch::init(size_t parts_bytes_in, std::string &err) try {
    if (y_miss != nullptr || probe != nullptr) {
        err = "SessionLoopScratch::init: already initialised";
        return false;
    }
    parts_bytes = parts_bytes_in;
    if (DPCT_CHECK_ERROR(y_miss = (float *)strata::host_malloc_polled(
                             parts_bytes, dpct::get_in_order_queue())) != 0 || y_miss == nullptr) {
        err = "SessionLoopScratch: cudaHostAlloc for the pool's staging failed";
        return false;
    }
    std::memset(y_miss, 0, parts_bytes);
    if (DPCT_CHECK_ERROR(probe = new sycl::event()) != 0) {
        err = "SessionLoopScratch: cudaEventCreate failed";
        free();
        return false;
    }
    const int host_core = strata::kernels::cpu::planned_host_core();
    if (host_core >= 0) {
        pinned_core = strata::kernels::cpu::pin_current_thread(host_core);
        pinned = pinned_core.valid;
    } else {
        const std::vector<int> cores = strata::kernels::cpu::physical_cores(false);
        if (!cores.empty()) {
            pinned_core = strata::kernels::cpu::pin_current_thread(cores[0]);
            pinned = pinned_core.valid;
        }
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void SessionLoopScratch::free() {
    if (pinned) {
        strata::kernels::cpu::restore_thread_affinity(pinned_core);
        pinned = false;
        pinned_core = {};
    }
    if (probe != nullptr) { dpct::destroy_event(probe); probe = nullptr; }
    if (y_miss != nullptr) {
        strata::host_free_polled(y_miss, dpct::get_in_order_queue()); y_miss = nullptr;
    }
    parts_bytes = 0;
}

bool session_loop(const ModelGeometry &g, int64_t pos, int32_t pos_base,
                  SessionState &s, SessionGraphs &gr, PoolFn pool, HitFn hits,
                  void *user, bool overlap, void *stream, std::string &err,
                  float *dump_layers, SessionLoopScratch *scratch) try {
    if (!gr.captured || gr.n != g.n_layers) { err = "session_loop: not captured"; return false; }
    if (gr.parts_dev == nullptr) { err = "session_loop: the graphs were captured without a parts buffer"; return false; }
    if (s.db == nullptr) { err = "session_loop: no doorbell; the loop has nothing to poll"; return false; }

    dpct::queue_ptr cs = strata::q_of(stream);
    const int64_t k = s.k;
    const size_t parts_bytes = (size_t) k * g.n_embd * 4;
    ++gr.calls_total;

    stage_token(g, pos, pos_base, s);

    SessionLoopScratch local;
    if (scratch == nullptr) {
        if (!local.init(parts_bytes, err)) return false;
        scratch = &local;
    }
    struct LocalFree {
        SessionLoopScratch* p;
        ~LocalFree() { if (p != nullptr) p->free(); }
    } local_free{scratch == &local ? &local : nullptr};
    if (scratch->parts_bytes != parts_bytes) {
        err = "session_loop: the scratch was sized for a different k or n_embd";
        return false;
    }

    float* y_miss = scratch->y_miss;
    dpct::event_ptr probe = scratch->probe;

    cs->memcpy(gr.parts_dev, y_miss, parts_bytes);
    doorbell_reset(*s.db);
    uint32_t expected = 0;

    if (dump_layers != nullptr) {
        const size_t n = (size_t) g.hc * (size_t) g.n_embd;
        const dpct::err0 de =
            DPCT_CHECK_ERROR(cs->memcpy(dump_layers, s.R, n * sizeof(float)));
        if (de != 0) {
            err = "session_loop: dump the input residual: " +
                  std::string(dpct::get_error_string_dummy(de));
            return false;
        }
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        const dpct::err0 le =
            DPCT_CHECK_ERROR(cs->ext_oneapi_graph(*gr.execs[0]));
        if (le != 0) {
            err = "session_loop: launch pre[0]: " +
                  std::string(dpct::get_error_string_dummy(le));
            return false;
        }
        dpct::sync_barrier(probe, cs);
        (void) t0;
    }

    for (int64_t l = 0; l < g.n_layers; ++l) {
        const auto t_launch = std::chrono::steady_clock::now();

        const uint32_t want = ++expected;
        bool rang = false;
        bool mid_graph = false;
        volatile uint32_t* const seq = s.db->h_seq;
        for (;;) {
            const dpct::err0 q = dpct::sycl_event_query(probe);
            if (!rang && *seq >= want) {
                rang = true;
                mid_graph = (q != 0);
            }
            if (q == 0) break;
            if (q != 1) {
                err = "session_loop: query at layer " + std::to_string(l) +
                      ": " + dpct::get_error_string_dummy(q);
                return false;
            }
            if (rang) break;
            STRATA_SPIN_PAUSE();
        }
        if (mid_graph) ++gr.rings_mid_graph;
        const auto t_ring = std::chrono::steady_clock::now();
        gr.ms_to_ring += std::chrono::duration<double, std::milli>(t_ring - t_launch).count();
        if (!rang) {
            err = "session_loop: layer " + std::to_string(l) + " ended without ringing";
            return false;
        }

        if (!strata::kernels::doorbell_wait_payload(s.db->h_seq, s.db->h_x_f, g.n_embd, s.db->h_ids,
                                                    s.db->h_weights, k, (uint32_t) want)) {
            err = "session_loop: layer " + std::to_string(l) + " rang but its payload never arrived whole";
            return false;
        }

        if (hits != nullptr) hits(user, cs, HitPhase::Launch, s.db->h_ids, k);

        if (pool != nullptr) pool(user, s.db->h_x_f, s.db->h_ids, s.db->h_weights, g.n_embd, k, y_miss);

        cs->memcpy(gr.parts_dev, y_miss, parts_bytes);
        if (hits != nullptr) hits(user, cs, HitPhase::Combine, nullptr, 0);
        {
            const dpct::err0 pe =
                DPCT_CHECK_ERROR(cs->ext_oneapi_graph(*gr.posts[l]));
            if (pe != 0) {
                err = "session_loop: launch post[" + std::to_string(l) +
                      "]: " + dpct::get_error_string_dummy(pe);
                return false;
            }
        }
        if (dump_layers != nullptr) {
            const size_t n = (size_t) g.hc * (size_t) g.n_embd;
            const dpct::err0 de = DPCT_CHECK_ERROR(cs->memcpy(
                dump_layers + (size_t)(l + 1) * n, s.R, n * sizeof(float)));
            if (de != 0) {
                err = "session_loop: dump layer " + std::to_string(l) + ": " +
                      dpct::get_error_string_dummy(de);
                return false;
            }
        }
        if (!overlap) {
            if (DPCT_CHECK_ERROR(cs->wait()) != 0) {
                err = "session_loop: sync at layer " + std::to_string(l);
                return false;
            }
        }
        if (l + 1 < g.n_layers) {
            const dpct::err0 ne =
                DPCT_CHECK_ERROR(cs->ext_oneapi_graph(*gr.execs[l + 1]));
            if (ne != 0) {
                err = "session_loop: launch pre[" + std::to_string(l + 1) +
                      "]: " + dpct::get_error_string_dummy(ne);
                return false;
            }
            dpct::sync_barrier(probe, cs);
        }
        gr.ms_host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ring).count();
    }
    if (DPCT_CHECK_ERROR(cs->wait()) != 0) {
        err = "session_loop: final sync"; return false;
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool session_token(const WeightTable &tables, const ModelGeometry &g,
                   int64_t pos, int32_t pos_base, SessionState &s,
                   const float *parts, void *stream, bool sync_every_layer,
                   std::string &err) try {
    dpct::queue_ptr cs = strata::q_of(stream);
    int64_t qsa_index = 0;
    int64_t gdn_index = 0;

    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!is_qsa_layer(g, l)) {
            s.gdn.state = s.gdn_state + (size_t) gdn_index * gdn_state_floats(g);
            s.gdn.conv_state = s.gdn.state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
            ++gdn_index;
        }

        err.clear();
        const bool ok = is_qsa_layer(g, l)
            ? block_layer(tables, g, l, pos, pos_base, s.gdn, s.qsa_states[qsa_index], s.qsa_bufs, s.moe, s.k,
                          s.block, parts, stream, err, nullptr, s.ple.ready() ? &s.ple : nullptr)
            : block_layer(tables, g, l, pos, pos_base, s.gdn, s.qsa_states[0], s.qsa_bufs, s.moe, s.k,
                          s.block, parts, stream, err, nullptr, s.ple.ready() ? &s.ple : nullptr);
        if (!ok) {
            err = "layer " + std::to_string(l) + ": " + err;
            return false;
        }
        if (is_qsa_layer(g, l)) ++qsa_index;

        if (sync_every_layer) {
            const dpct::err0 e = DPCT_CHECK_ERROR(cs->wait());
            if (e != 0) {
                err = "layer " + std::to_string(l) + ": " +
                      dpct::get_error_string_dummy(e);
                return false;
            }
        }
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}

namespace strata::core {

bool session_capture_token(const WeightTable &tables, const ModelGeometry &g,
                           SessionState &s, float *parts_dev,
                           const float *y_miss_host, size_t parts_bytes,
                           TokenGraph &tg, std::string &err,
                           const TokenHits *hits) try {
    if (hits != nullptr && !hits->on()) { err = "session_capture_token: incomplete hit configuration"; return false; }
    if (tg.captured) return true;
    if (s.db == nullptr || s.db->d_flag == nullptr || s.db->d_seq == nullptr) {
        err = "session_capture_token: the doorbell has no flag";
        return false;
    }
    if (parts_dev == nullptr || y_miss_host == nullptr || parts_bytes == 0) {
        err = "session_capture_token: parts buffers are required";
        return false;
    }
    float* y_dev = nullptr;
    if (DPCT_CHECK_ERROR(*(void **)&y_dev =
                             (float *)const_cast<float *>(y_miss_host)) != 0 ||
        !y_dev) {
        err = "session_capture_token: the parts staging is not mapped pinned memory";
        return false;
    }
    dpct::queue_ptr cs = &dpct::get_in_order_queue();
    if (DPCT_CHECK_ERROR(cs = dpct::get_current_device().create_queue(true)) !=
        0) {
        err = "session_capture_token: stream create failed"; return false;
    }
    if (DPCT_CHECK_ERROR(dpct::experimental::begin_recording(cs)) != 0) {
        dpct::get_current_device().destroy_queue(cs);
        err = "session_capture_token: begin capture failed";
        return false;
    }
    int64_t qsa_index = 0;
    bool ok = true;
    for (int64_t l = 0; l < g.n_layers && ok; ++l) {
        gdn_point_at(g, l, s);
        const bool qsa = is_qsa_layer(g, l);
        QsaState& qst = qsa ? s.qsa_states[qsa_index] : s.qsa_states[0];
        err.clear();
        ok = block_layer_pre(tables, g, l, 0, 0, s.gdn, qst, s.qsa_bufs, s.moe, s.k, s.block, (void*) cs, err, s.db,
                             s.ple.ready() ? &s.ple : nullptr);
        if (!ok) { err = "session_capture_token: pre layer " + std::to_string(l) + ": " + err; break; }
        if (hits != nullptr) {
            strata::kernels::moe_hit_select(s.moe.ids, hits->d_res + l * hits->n_expert, (int) s.k,
                                            (int) hits->n_expert, hits->d_slot, hits->d_dst, hits->d_count, (void*) cs);
            strata::kernels::quantize_q8_0_scaled(s.block.mixed, hits->x_q8, hits->x_scale, g.n_embd, (void*) cs);
            strata::kernels::moe_hit_grouped_s2_dev(hits->cache_base, hits->d_slot, hits->d_dst, hits->d_count, s.k,
                                                    hits->blob, hits->x_q8, hits->scratch, hits->hit_out, (void*) cs,
                                                    hits->x_scale);
        }
        strata::kernels::doorbell_wait(s.db->d_flag, s.db->d_seq, (void*) cs);
        strata::kernels::copy_from_mapped(parts_dev, y_dev, (int64_t) (parts_bytes / sizeof(float)), (void*) cs);
        if (hits != nullptr)
            strata::kernels::moe_hit_add(parts_dev, hits->hit_out, hits->d_dst, hits->d_count, s.k, g.n_embd, (void*) cs);
        ok = block_layer_post(tables, g, l, s.k, s.moe, s.block, parts_dev, (void*) cs, err);
        if (!ok) { err = "session_capture_token: post layer " + std::to_string(l) + ": " + err; break; }
        if (qsa) ++qsa_index;
    }
    dpct::experimental::command_graph_ptr graph = nullptr;
    const dpct::err0 ce =
        DPCT_CHECK_ERROR(dpct::experimental::end_recording(cs, &graph));
    dpct::get_current_device().destroy_queue(cs);
    if (!ok) { if (graph) delete (graph); return false; }
    if (ce != 0) {
        err = std::string("session_capture_token: end capture: ") +
              dpct::get_error_string_dummy(ce);
        return false;
    }
    const dpct::err0 ie = DPCT_CHECK_ERROR(
        tg.exec = new sycl::ext::oneapi::experimental::command_graph<
            sycl::ext::oneapi::experimental::graph_state::executable>(
            graph->finalize()));
    delete (graph);
    if (ie != 0) {
        err = std::string("session_capture_token: instantiate: ") +
              dpct::get_error_string_dummy(ie);
        return false;
    }
    tg.captured = true;
    tg.n_layers = g.n_layers;
    tg.y_src = y_miss_host;
    tg.parts_bytes = parts_bytes;
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool session_run_token(const ModelGeometry &g, int64_t pos, int32_t pos_base,
                       SessionState &s, TokenGraph &tg, PoolFn pool, void *user,
                       float *y_miss_host, void *stream, std::string &err) try {
    if (!tg.captured) { err = "session_run_token: not captured"; return false; }
    if (y_miss_host != tg.y_src) { err = "session_run_token: the staging buffer is not the captured one"; return false; }
    dpct::queue_ptr cs = strata::q_of(stream);
    ++tg.calls;
    stage_token(g, pos, pos_base, s);
    doorbell_reset(*s.db);
    const dpct::err0 le = DPCT_CHECK_ERROR(cs->ext_oneapi_graph(*tg.exec));
    if (le != 0) {
        err = std::string("session_run_token: launch: ") +
              dpct::get_error_string_dummy(le);
        return false;
    }
    (void)DPCT_CHECK_ERROR(
        (cs->ext_oneapi_empty()));
    static const int flush_us = [] {
        const char* e = std::getenv("STRATA_TG_FLUSH_US");
        return e ? std::atoi(e) : 2000;
    }();
    volatile uint32_t* const seq = s.db->h_seq;
    volatile uint32_t* const flag = s.db->h_flag;
    using Clock = std::chrono::steady_clock;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const uint32_t want = (uint32_t) (l + 1);
        const auto t0 = Clock::now();
        auto last_flush = t0;
        uint32_t spins = 0;
        progress_at("token: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            STRATA_SPIN_PAUSE();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(flush_us)) {
                last_flush = now;
                ++tg.flushes;
                const dpct::err0 q = cs->ext_oneapi_empty() ? 0 : 1;
                if (q != 1 && *seq < want) {
                    err = "session_run_token: layer " + std::to_string(l) +
                          " never rang (" +
                          (q == 0
                               ? std::string("graph finished")
                               : std::string(dpct::get_error_string_dummy(q))) +
                          ")";
                    return false;
                }
            }
            if (now - t0 > std::chrono::seconds(20)) {
                err = "session_run_token: timed out waiting for layer " + std::to_string(l);
                return false;
            }
        }
        const auto t1 = Clock::now();
        progress_at("token: the CPU experts of layer", l);
        if (pool != nullptr) pool(user, s.db->h_x_f, s.db->h_ids, s.db->h_weights, g.n_embd, s.k, y_miss_host);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        *flag = want;
        const auto t2 = Clock::now();
        tg.ms_wait += std::chrono::duration<double, std::milli>(t1 - t0).count();
        tg.ms_pool += std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    progress_at("token: waiting for the GPU to finish the token");
    const dpct::err0 se = DPCT_CHECK_ERROR(cs->wait());
    if (se != 0) {
        err = std::string("session_run_token: ") +
              dpct::get_error_string_dummy(se);
        return false;
    }
    progress_at("decode");
    progress_beat();
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void token_graph_free(TokenGraph& tg) {
    if (tg.exec) delete (tg.exec);
    tg = TokenGraph{};
}

}
