#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/core/graph.hpp"

#include <immintrin.h>

#include <chrono>
#include <cstdio>
#include <chrono>

namespace strata::core {
namespace {

bool fail(std::string &err, const char *what, dpct::err0 e) {
    err = std::string(what) + ": " + dpct::get_error_string_dummy(e);
    return false;
}

}

CapturedGraph& CapturedGraph::operator=(CapturedGraph&& o) noexcept {
    if (this != &o) {
        reset();
        graph_ = o.graph_;
        exec_ = o.exec_;
        done_ = o.done_;
        nodes_ = o.nodes_;
        o.graph_ = nullptr;
        o.exec_ = nullptr;
        o.done_ = nullptr;
        o.nodes_ = 0;
    }
    return *this;
}

void CapturedGraph::reset() {
    if (exec_) { delete (exec_); exec_ = nullptr; }
    if (graph_) { delete (graph_); graph_ = nullptr; }
    if (done_) { dpct::destroy_event(done_); done_ = nullptr; }
    nodes_ = 0;
}

bool CapturedGraph::begin(void *stream, std::string &err) try {
    if (graph_ || exec_) { err = "begin: this CapturedGraph is already recorded"; return false; }
    const dpct::err0 e = DPCT_CHECK_ERROR(
        dpct::experimental::begin_recording(strata::q_of(stream)));
    if (e != 0) return fail(err, "cudaStreamBeginCapture", e);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool CapturedGraph::end(void *stream, std::string &err) try {
    dpct::err0 e = DPCT_CHECK_ERROR(
        dpct::experimental::end_recording(strata::q_of(stream), &graph_));
    if (e != 0) {
        graph_ = nullptr; return fail(err, "cudaStreamEndCapture", e);
    }

    nodes_ = 0;
    e = DPCT_CHECK_ERROR(
        dpct::experimental::get_nodes(graph_, nullptr, &nodes_));
    if (e != 0) return fail(err, "cudaGraphGetNodes", e);
    if (nodes_ == 0) { err = "end: the capture recorded ZERO nodes - the body launched nothing"; reset(); return false; }

    e = DPCT_CHECK_ERROR(
        exec_ = new sycl::ext::oneapi::experimental::command_graph<
            sycl::ext::oneapi::experimental::graph_state::executable>(
            (graph_)->finalize()));
    if (e != 0) return fail(err, "cudaGraphInstantiate", e);

    e = DPCT_CHECK_ERROR(done_ = new sycl::event());
    if (e != 0) return fail(err, "cudaEventCreateWithFlags", e);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool CapturedGraph::launch(void *stream, std::string &err) const try {
    if (!exec_) { err = "launch: not recorded"; return false; }
    dpct::err0 e =
        DPCT_CHECK_ERROR(strata::q_of(stream)->ext_oneapi_graph(*exec_));
    if (e != 0) return fail(err, "cudaGraphLaunch", e);
    done__ct1 = std::chrono::steady_clock::now();
    e = DPCT_CHECK_ERROR(*done_ = strata::q_of(stream)
                                      ->ext_oneapi_submit_barrier());
    if (e != 0) return fail(err, "cudaEventRecord", e);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool CapturedGraph::wait_ms(int timeout_ms) const try {
    if (!done_) return false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const dpct::err0 q = dpct::sycl_event_query(done_);
        if (q == 0) return true;
        if (q != 1) return false;
        if (std::chrono::steady_clock::now() >= deadline) return false;
        for (int i = 0; i < 64; ++i) _mm_pause();
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool GraphRegistry::record(LayerType type, int n_tokens, const std::function<void()>& body, std::string& err) {
    const Key k{(int) type, n_tokens};
    if (graphs_.count(k)) return true;

    CapturedGraph g;
    if (!g.begin(stream_, err)) return false;
    body();
    const dpct::err0 body_err = 0;
    if (body_err != 0) {
        dpct::experimental::command_graph_ptr junk = nullptr;
        dpct::experimental::end_recording(strata::q_of(stream_), &junk);
        if (junk) delete (junk);
        return fail(err, "the capture body left a CUDA error", body_err);
    }
    if (!g.end(stream_, err)) return false;

    graphs_.emplace(k, std::move(g));
    ++captures_;
    return true;
}

const CapturedGraph* GraphRegistry::find(LayerType type, int n_tokens) const {
    const auto it = graphs_.find(Key{(int) type, n_tokens});
    return it == graphs_.end() ? nullptr : &it->second;
}

bool GraphRegistry::launch(LayerType type, int n_tokens, int timeout_ms, std::string& err) const {
    const CapturedGraph* g = find(type, n_tokens);
    if (!g) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "launch: no graph recorded for %s n=%d", to_string(type), n_tokens);
        err = buf;
        return false;
    }
    if (!g->launch(stream_, err)) return false;
    if (!g->wait_ms(timeout_ms)) { err = "launch: timed out waiting for the graph to complete"; return false; }
    return true;
}

}
