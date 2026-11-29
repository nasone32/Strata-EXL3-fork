// tests/core/hy4_verify_test.cpp - src/program/hy4_verify.hpp rollback and greedy acceptance on
// a synthetic engine that mirrors hy4.cpp's append semantics exactly: history push, ring KV for
// sliding layers (position i at row i % Window), appended KV rows plus pooled group rows and the
// partial group's index_v/index_g slots for sparse layers, where a pooled row is computed from all
// Group slots so a wrong partial-group rollback shows up in the pooled state too. No model, no
// GPU.
//
//   * every guarded window is compared bit for bit against a serial reference that only ever saw
//     the accepted tokens, both at commit time and after three further common tokens (the state
//     must not merely look right, it must roll forward correctly);
//   * forced rejections at the sliding-ring wrap (a window crossing the ring multiple overwrites
//     rows of still-live tokens), at the sparse selection boundary 2048, with everything accepted,
//     nothing accepted, and a partial k-pool state whose accepted slots a later rejected window
//     token rewrote (positions p and p + Group share a slot);
//   * serial windows (token-major taps) and batched windows in eval_batch's exact shape: the whole
//     window appended to history first, then each layer writing all its rows with a layer-major
//     tap_layer hook right after every row, before the next token can reuse the slot;
//   * early-exit taps (fewer tokens evaluated than planned), guarded misuse (double commit, out-of
//     order taps, kept past the evaluated count, history mismatch, window longer than the ring);
//   * commit atomicity: a layer that has not journaled the accepted prefix refuses commit before
//     anything is mutated and the guard stays usable; tap_layer bounds are enforced;
//   * the same windows through a layer type with hy4.cpp's exact member shapes
//     (std::array<float, Group*I> index state) to prove the duck-typed compatibility;
//   * greedy(): full and empty acceptance, the correction bonus, EOS truncating the accepted
//     prefix (a matching tail behind an accepted eos is not committed), a bonus eos the cap
//     removes, the output cap clamping the prefix and dropping the bonus, and argmax taking the
//     first index on ties;
//   * sanity that the comparison itself can fail: the same window without the guard diverges;
//   * the anchor-inclusive round of hy4_verify.hpp (Pending, open_round, plan_round) on a
//     deterministic mock target and a drafter that knows it: every run against plain greedy
//     decode for the emitted ids, the committed state and routes after each round, and the row
//     each draft was given - the first round and consecutive rounds that accepted nothing,
//     mixed verdicts, eos and the budget at every phase, the ring and pool boundaries of both
//     geometries - and mutants that each break one of those checks.
#include "../../src/program/hy4_verify.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace hyv = strata::hy4v;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// index state as plain vectors (small geometries)
struct VecLayer {
    bool sliding = false;
    std::vector<float> kv, pooled;
    std::vector<float> index_v, index_g;
};

// hy4.cpp's exact member shapes: Layer::index_v/index_g are std::array<float, Group*I>
struct ArrayLayer {
    bool sliding = false;
    std::vector<float> kv, pooled;
    std::array<float, 4 * 128> index_v{}, index_g{};
};

template <class LayerT>
struct TModel {
    std::vector<LayerT> layers;
    std::vector<int> history;
};
using Model = TModel<VecLayer>;

// deterministic per (layer, position, token, component) values: every rejected write is detectable
float val(int layer, int pos, int token, int c) {
    const uint32_t h = uint32_t(layer) * 1315423911u + uint32_t(pos) * 2654435761u +
                       uint32_t(token) * 40503u + uint32_t(c) * 97u;
    return float(h & 0xffffu) / 1024.f - 32.f;
}

template <class LayerT>
TModel<LayerT> make_model(const hyv::Geometry& g, int layers) {
    TModel<LayerT> m;
    m.layers.resize(size_t(layers));
    for (int i = 0; i < layers; ++i) {
        auto& l = m.layers[size_t(i)];
        l.sliding = i % 2 == 0; // interleave sliding and sparse like hy4's window pattern
        if (l.sliding) l.kv.assign(size_t(g.window) * g.kv_row, 0.f);
        l.index_v.assign(size_t(g.group) * g.index_len, -1.f);
        l.index_g.assign(size_t(g.group) * g.index_len, -2.f);
    }
    return m;
}

// one layer's writes for one token: the exact state hy4.cpp's attend/select touch for that layer
template <class LayerT>
void eval_layer(LayerT& l, const hyv::Geometry& g, int i, int pos, int token) {
    if (l.sliding) {
        float* row = l.kv.data() + size_t(pos % g.window) * g.kv_row;
        for (int c = 0; c < g.kv_row; ++c) row[c] = val(i, pos, token, c);
        return;
    }
    l.kv.resize(l.kv.size() + g.kv_row);
    float* krow = l.kv.data() + l.kv.size() - g.kv_row;
    for (int c = 0; c < g.kv_row; ++c) krow[c] = val(i, pos, token, c + 5);
    const int slot = pos % g.group;
    for (int c = 0; c < g.index_len; ++c) {
        l.index_v[size_t(slot) * g.index_len + c] = val(i, pos, token, c + 11);
        l.index_g[size_t(slot) * g.index_len + c] = val(i, pos, token, c + 17);
    }
    if (slot == g.group - 1) {
        l.pooled.resize(l.pooled.size() + g.index_len);
        float* prow = l.pooled.data() + l.pooled.size() - g.index_len;
        for (int c = 0; c < g.index_len; ++c) {
            float v = 0.f, s = 0.f;
            for (int q = 0; q < g.group; ++q) { // a pooled row reads every partial slot
                v += l.index_v[size_t(q) * g.index_len + c];
                s += l.index_g[size_t(q) * g.index_len + c];
            }
            prow[c] = v + 2.f * s;
        }
    }
}

// one token through every layer, in hy4.cpp's eval order
template <class LayerT>
void eval_token(TModel<LayerT>& m, const hyv::Geometry& g, int pos, int token) {
    m.history.push_back(token);
    for (size_t i = 0; i < m.layers.size(); ++i) eval_layer(m.layers[i], g, int(i), pos, token);
}

template <class LayerT>
bool same_model(const TModel<LayerT>& a, const TModel<LayerT>& b) {
    if (a.history != b.history || a.layers.size() != b.layers.size()) return false;
    for (size_t i = 0; i < a.layers.size(); ++i) {
        const auto& x = a.layers[i];
        const auto& y = b.layers[i];
        if (x.sliding != y.sliding || x.kv != y.kv || x.pooled != y.pooled) return false;
        if (!std::equal(x.index_v.begin(), x.index_v.end(), y.index_v.begin())) return false;
        if (!std::equal(x.index_g.begin(), x.index_g.end(), y.index_g.begin())) return false;
    }
    return true;
}

// Serial-evaluates `start` tokens into a reference and a mimic, runs a guarded tentative window of
// n tokens (only `taps` of them evaluated, `kept` accepted), commits, then continues both with
// three common tokens. Both checkpoints must match the reference bit for bit.
template <class LayerT = VecLayer>
void window_case(const char* what, const hyv::Geometry& g, int layers, int start, int n, int taps,
                 int kept) {
    auto ref = make_model<LayerT>(g, layers);
    for (int p = 0; p < start; ++p) eval_token(ref, g, p, 500 + p);
    auto mimic = ref;
    hyv::WindowRollback guard(mimic.layers.data(), int(mimic.layers.size()), &mimic.history, g,
                              start, n);
    std::vector<int> draft(size_t(n), 0);
    for (int t = 0; t < n; ++t) draft[size_t(t)] = 900 + t;
    for (int t = 0; t < taps; ++t) {
        eval_token(mimic, g, start + t, draft[size_t(t)]);
        guard.tap(t);
    }
    guard.commit(kept);
    for (int t = 0; t < kept; ++t) eval_token(ref, g, start + t, draft[size_t(t)]);
    const bool at_commit = same_model(ref, mimic);
    for (int j = 0; j < 3; ++j) {
        eval_token(ref, g, start + kept + j, 700 + j);
        eval_token(mimic, g, start + kept + j, 700 + j);
    }
    check(at_commit && same_model(ref, mimic), what);
}

// The batched shape hy4.cpp's eval_batch uses: the whole window enters history first, then each
// layer writes all its rows in its own token loop, and the layer-major tap_layer hook journals
// each sparse slot immediately after it is written - before the loop's next token can reuse the
// slot. Compared against the serial reference and continued serially, like window_case.
template <class LayerT = VecLayer>
void batch_case(const char* what, const hyv::Geometry& g, int layers, int start, int n, int kept) {
    auto ref = make_model<LayerT>(g, layers);
    for (int p = 0; p < start; ++p) eval_token(ref, g, p, 500 + p);
    auto mimic = ref;
    hyv::WindowRollback guard(mimic.layers.data(), int(mimic.layers.size()), &mimic.history, g,
                              start, n);
    std::vector<int> draft(size_t(n), 0);
    for (int t = 0; t < n; ++t) draft[size_t(t)] = 900 + t;
    mimic.history.insert(mimic.history.end(), draft.begin(), draft.end()); // eval_batch inserts first
    for (size_t i = 0; i < mimic.layers.size(); ++i) // layer-major, like attention_batch
        for (int t = 0; t < n; ++t) {
            eval_layer(mimic.layers[i], g, int(i), start + t, draft[size_t(t)]);
            guard.tap_layer(int(i), t);
        }
    guard.commit(kept);
    for (int t = 0; t < kept; ++t) eval_token(ref, g, start + t, draft[size_t(t)]);
    const bool at_commit = same_model(ref, mimic);
    for (int j = 0; j < 3; ++j) {
        eval_token(ref, g, start + kept + j, 700 + j);
        eval_token(mimic, g, start + kept + j, 700 + j);
    }
    check(at_commit && same_model(ref, mimic), what);
}

// the same window with no guard at all: the reference comparison must catch it
void no_guard_case(const char* what, const hyv::Geometry& g, int layers, int start, int n,
                   int kept) {
    auto ref = make_model<VecLayer>(g, layers);
    for (int p = 0; p < start; ++p) eval_token(ref, g, p, 500 + p);
    auto mimic = ref;
    for (int t = 0; t < n; ++t) eval_token(mimic, g, start + t, 900 + t); // never rolled back
    for (int t = 0; t < kept; ++t) eval_token(ref, g, start + t, 900 + t);
    check(!same_model(ref, mimic), what);
}

template <class Fn>
void throws(const char* what, Fn&& fn) {
    try {
        fn();
    } catch (const std::runtime_error&) {
        check(true, what);
        return;
    } catch (...) {
    }
    check(false, what);
}

// ---- anchor-inclusive rounds: Pending, open_round and plan_round of hy4_verify.hpp ----
//
// A deterministic mock target and a drafter that knows it. The target's greedy pick
// depends only on the context; a row's hidden, sparse selection and expert routes depend
// only on (layer, position, token). A run is then checked against plain greedy decode on
// the same mock at three levels: the emitted ids; the committed state after every round
// (history, KV, pooled and partial-group slots as one hash, plus the route counts); and
// what every draft was given - which row's hidden and selection.

// The target. eos never comes out of the hash; it comes where eos_at says.
struct Toy {
    static constexpr int V = 4096, Experts = 16, Top = 3, Hidden = 4;
    int eos = 7;                    // the id that ends generation
    size_t prompt = 0;              // where the generated tokens start
    std::vector<uint8_t> eos_at;    // generated index whose greedy pick is eos
    int pick(const std::vector<int>& ctx) const {
        const size_t k = ctx.size() - prompt;
        if (k < eos_at.size() && eos_at[k]) return eos;
        uint32_t h = 2166136261u ^ uint32_t(ctx.size());
        for (size_t i = ctx.size() > 4 ? ctx.size() - 4 : 0; i < ctx.size(); ++i)
            h = (h ^ (uint32_t(ctx[i]) + 1u)) * 16777619u;
        const int r = int(h % uint32_t(V - 1));
        return r >= eos ? r + 1 : r;
    }
    static void hidden(int pos, int token, float* out) {
        for (int c = 0; c < Hidden; ++c) out[c] = val(101, pos, token, c);
    }
    // The rows a sparse layer's indexer keeps for a row: itself and a hashed choice among
    // its three predecessors. No two rows share one.
    static std::vector<int> selection(int layer, int pos, int token) {
        std::vector<int> rows{pos};
        for (int k = 1; k <= std::min(pos, 3); ++k)
            if (uint32_t(layer * 7 + pos * 3 + token) / uint32_t(k) % 2u == 0u) rows.push_back(pos - k);
        std::sort(rows.begin(), rows.end());
        return rows;
    }
    static int route(int layer, int pos, int token, int slot) {
        return int((uint32_t(layer) * 2654435761u ^ uint32_t(pos) * 40503u ^
                    uint32_t(token + 1) * 69069u ^ uint32_t(slot) * 7919u) %
                   uint32_t(Experts));
    }
};

// The mock engine over the synthetic layers above: eval_layer's row write plus the three
// expert routes every layer counts for it. Routes count committed rows only (a window
// subtracts the rows it does not keep); `seen` lists, per position, every row evaluated
// there as (token, the context it was evaluated under), committed or not.
template <class LayerT>
struct ToyModel {
    TModel<LayerT> m;
    std::vector<std::array<uint64_t, Toy::Experts>> routes;
    std::vector<std::vector<std::pair<int, uint64_t>>> seen;
};

// A context as one number: the tokens of the prefix, folded in order.
inline uint64_t fold(uint64_t h, int token) {
    return (h ^ uint64_t(uint32_t(token))) * 1099511628211ull;
}

inline uint64_t context_of(const std::vector<int>& prefix) {
    uint64_t h = 1469598103934665603ull;
    for (int token : prefix) h = fold(h, token);
    return h;
}

template <class LayerT>
ToyModel<LayerT> toy_make(const hyv::Geometry& g, int layers) {
    ToyModel<LayerT> t;
    if constexpr (std::is_same_v<LayerT, ArrayLayer>) {
        // hy4.cpp's member shapes: the index slots are a fixed std::array (the real
        // geometry's 4 x 128), so only the sliding rings are sized here.
        t.m.layers.resize(size_t(layers));
        for (int i = 0; i < layers; ++i) {
            auto& l = t.m.layers[size_t(i)];
            l.sliding = i % 2 == 0;
            if (l.sliding) l.kv.assign(size_t(g.window) * size_t(g.kv_row), 0.f);
        }
    } else {
        t.m = make_model<LayerT>(g, layers);
    }
    t.routes.assign(size_t(layers), {});
    return t;
}

// One row of one layer: eval_layer's write plus the three expert routes the layer
// counts for it.
template <class LayerT>
void toy_row(ToyModel<LayerT>& t, const hyv::Geometry& g, int i, int pos, int token) {
    eval_layer(t.m.layers[size_t(i)], g, i, pos, token);
    for (int slot = 0; slot < Toy::Top; ++slot)
        ++t.routes[size_t(i)][size_t(Toy::route(i, pos, token, slot))];
}

// A row the target evaluates at `pos`: its token and its context. A refused draft can
// carry, by coincidence, the id that is later committed at its position; behind another
// context it is another row, and only a committed row must never come round twice.
template <class LayerT>
void toy_note(ToyModel<LayerT>& t, int pos, int token, uint64_t context) {
    if (t.seen.size() <= size_t(pos)) t.seen.resize(size_t(pos) + 1);
    t.seen[size_t(pos)].emplace_back(token, context);
}

// One serial token through every layer, in eval()'s order.
template <class LayerT>
void toy_eval(ToyModel<LayerT>& t, const hyv::Geometry& g, int token) {
    const int pos = int(t.m.history.size());
    toy_note(t, pos, token, context_of(t.m.history));
    t.m.history.push_back(token);
    for (size_t i = 0; i < t.m.layers.size(); ++i) toy_row(t, g, int(i), pos, token);
}

// The committed state as one number: the history and every layer's KV, pooled and
// partial-group slots, by their float bit patterns.
template <class LayerT>
uint64_t state_hash(const ToyModel<LayerT>& t) {
    uint64_t h = 1469598103934665603ull;
    const auto mix = [&](const void* data, size_t bytes) {
        const auto* p = static_cast<const unsigned char*>(data);
        while (bytes >= 8) {
            uint64_t word;
            std::memcpy(&word, p, 8);
            (h ^= word) *= 1099511628211ull;
            p += 8;
            bytes -= 8;
        }
        for (size_t i = 0; i < bytes; ++i) (h ^= p[i]) *= 1099511628211ull;
    };
    for (int token : t.m.history) mix(&token, sizeof token);
    for (const auto& l : t.m.layers) {
        const uint8_t sliding = l.sliding;
        mix(&sliding, 1);
        mix(l.kv.data(), l.kv.size() * sizeof(float));
        mix(l.pooled.data(), l.pooled.size() * sizeof(float));
        mix(l.index_v.data(), l.index_v.size() * sizeof(float));
        mix(l.index_g.data(), l.index_g.size() * sizeof(float));
    }
    return h;
}

using Routes = std::vector<std::array<uint64_t, Toy::Experts>>;

// Plain greedy decode on the mock: the reference. After e tokens are emitted the e-th is
// not evaluated yet - or ever, when it is final.
template <class LayerT>
struct Serial {
    std::vector<int> out;
    std::vector<uint64_t> state;   // after e tokens are emitted: state[e - 1]
    std::vector<Routes> routes;
    ToyModel<LayerT> model;
};

template <class LayerT>
Serial<LayerT> toy_serial(const hyv::Geometry& g, int layers, const std::vector<int>& prompt, const Toy& toy,
                          int64_t cap) {
    Serial<LayerT> r;
    r.model = toy_make<LayerT>(g, layers);
    for (int p : prompt) toy_eval(r.model, g, p);
    while (cap <= 0 || int64_t(r.out.size()) < cap) {
        const int next = toy.pick(r.model.m.history);
        r.out.push_back(next);
        r.state.push_back(state_hash(r.model));
        r.routes.push_back(r.model.routes);
        // as hy4.cpp's loop: a token is evaluated only when another one will follow it
        if (next == toy.eos || (cap > 0 && int64_t(r.out.size()) >= cap)) break;
        toy_eval(r.model, g, next);
    }
    return r;
}

// What a sabotage breaks. Each mutant stands for one way to get a round wrong.
enum class Mutate { none, keep_final_row, count_final_row, own_row_source, stale_source, no_gate };

// What a published row hands the next draft: what plan.source_row selects.
struct Source {
    std::array<float, Toy::Hidden> hidden{};
    std::vector<std::vector<int>> selection;   // per layer; sparse layers carry entries
};

struct DraftCall {
    int anchor = 0, pos0 = 0, drafts = 0;
    Source source;
};

// A drafter that knows the target. It proposes the true greedy continuation for a scripted
// number of leading drafts, then ids the target refuses (or eos). Its inputs never change
// its proposals, so a wrong source row costs lineage alone and the other checks keep their
// meaning. It records what it was given.
struct Oracle {
    const Toy* toy;
    std::vector<int> schedule;      // correct leading drafts per round, cycled
    bool wrong_is_eos = false;      // the refused tail is eos, not a wrong id
    std::vector<DraftCall> calls;
    void propose(int anchor, int pos0, const Source& source, int n, const std::vector<int>& committed,
                 int* out) {
        calls.push_back({anchor, pos0, n, source});
        std::vector<int> ctx(committed.begin(), committed.begin() + pos0);
        ctx.push_back(anchor);
        const int want = std::min(std::max(schedule[(calls.size() - 1) % schedule.size()], 0), n);
        for (int i = 0; i < n; ++i) {
            const int t = toy->pick(ctx);
            out[i] = i < want ? t : (wrong_is_eos ? toy->eos : (t + 1) % Toy::V);
            ctx.push_back(out[i]);
        }
    }
};

template <class LayerT>
struct Spec {
    std::vector<int> out;
    std::vector<hyv::RoundPlan> plan;   // one per round
    std::vector<int> before;            // tokens emitted as each round opened
    std::vector<int> rows;              // window rows of each round
    std::vector<int> matched;           // leading drafts that equaled the target's pick, before
                                        // eos and the budget cut the run
    std::vector<size_t> held;           // history length after each commit
    std::vector<uint64_t> state;        // committed state after each round
    std::vector<Routes> routes;
    std::vector<DraftCall> calls;
    hyv::Stop halt = hyv::Stop::none;   // how the loop ended
    bool by_gate = false;               // ... by open_round, not by a round
    int illegal = 0;                    // rounds the mutant ran after open_round said 0
    ToyModel<LayerT> model;
};

// Anchor-inclusive rounds on the mock, in the shape hy4.cpp's eval_batch has: the whole
// window enters the history first, then every layer writes all its rows with a layer-major
// tap after each. The drafter reads a published row - the last prompt row first, then the
// window row the plan names.
template <class LayerT>
Spec<LayerT> toy_spec(const hyv::Geometry& g, int layers, const std::vector<int>& prompt, const Toy& toy,
                      int block, int64_t cap, const std::vector<int>& schedule, Mutate mutate,
                      bool wrong_is_eos) {
    if (prompt.empty()) throw std::runtime_error("toy: the first anchor needs the prompt's last row");
    if (cap <= 0 && toy.eos_at.empty()) throw std::runtime_error("toy: nothing would end the run");
    Spec<LayerT> r;
    r.model = toy_make<LayerT>(g, layers);
    for (int p : prompt) toy_eval(r.model, g, p);
    const auto publish = [&](int pos, int token) {
        Source s;
        s.selection.assign(size_t(layers), {});
        for (int i = 0; i < layers; ++i)
            if (!r.model.m.layers[size_t(i)].sliding)
                s.selection[size_t(i)] = Toy::selection(i, pos, token);
        Toy::hidden(pos, token, s.hidden.data());
        return s;
    };
    // The first anchor: the target's pick of the last prompt row, emitted, not evaluated.
    hyv::Pending cur{toy.pick(r.model.m.history), 1};
    r.out.push_back(cur.token);
    Source source = publish(int(prompt.size()) - 1, prompt.back());
    Oracle oracle{&toy, schedule, wrong_is_eos, {}};
    // A loop that stops making progress is a failure to report, not a hang.
    const size_t round_limit = size_t(prompt.size()) + size_t(cap > 0 ? cap : 4096) + 64;
    for (size_t round = 0;; ++round) {
        if (round >= round_limit) throw std::runtime_error("toy: the rounds do not converge");
        const hyv::RoundStart start = hyv::open_round(cur, block, toy.eos, cap);
        int n = start.drafts;
        if (n == 0 && mutate == Mutate::no_gate && start.halt == hyv::Stop::eos) {
            n = block - 1;   // the mutant proposes after the anchor turned out final
            ++r.illegal;
        }
        if (n == 0) {
            r.halt = start.halt;
            r.by_gate = true;
            break;
        }
        const int rows = n + 1, pos = int(r.model.m.history.size());
        int draft[8] = {}, window[9] = {}, choice[9] = {}, out[9] = {};
        if (mutate == Mutate::own_row_source) source = publish(pos, cur.token);  // the anchor's own row
        oracle.propose(cur.token, pos, source, n, r.model.m.history, draft);
        hyv::window_tokens(window, cur.token, draft, n);
        std::vector<Source> published(size_t(rows), Source{});
        {
            hyv::WindowRollback guard(r.model.m.layers.data(), layers, &r.model.m.history, g, pos, rows);
            r.model.m.history.insert(r.model.m.history.end(), window, window + rows);
            uint64_t context = context_of(std::vector<int>(r.model.m.history.begin(),
                                                           r.model.m.history.begin() + pos));
            for (int t = 0; t < rows; ++t) {   // each row under the context the window gives it
                toy_note(r.model, pos + t, window[t], context);
                context = fold(context, window[t]);
            }
            for (int i = 0; i < layers; ++i)
                for (int t = 0; t < rows; ++t) {
                    toy_row(r.model, g, i, pos + t, window[t]);
                    guard.tap_layer(i, t);
                }
            int matched = 0;
            for (int t = 0; t < rows; ++t) {
                published[size_t(t)] = publish(pos + t, window[t]);
                const std::vector<int> ctx(r.model.m.history.begin(),
                                           r.model.m.history.begin() + pos + t + 1);
                choice[t] = toy.pick(ctx);
                if (t > 0 && t - 1 == matched && draft[t - 1] == choice[t - 1]) ++matched;
            }
            const hyv::RoundPlan plan = hyv::plan_round(draft, n, choice, toy.eos, cur.emitted, cap);
            int keep = plan.keep;
            if (mutate == Mutate::keep_final_row && plan.final_row >= 0) keep = plan.final_row + 1;
            guard.commit(keep);
            for (int t = keep; t < rows; ++t) {   // evaluated, not counted
                if (mutate == Mutate::count_final_row && t == plan.final_row) continue;
                for (int i = 0; i < layers; ++i)
                    for (int slot = 0; slot < Toy::Top; ++slot)
                        --r.model.routes[size_t(i)][size_t(Toy::route(i, pos + t, window[t], slot))];
            }
            (void)hyv::emitted_tokens(plan, draft, out);
            for (int j = 0; j < plan.emitted_tokens; ++j) r.out.push_back(out[j]);
            r.plan.push_back(plan);
            r.before.push_back(int(cur.emitted));
            r.rows.push_back(rows);
            r.matched.push_back(matched);
            r.held.push_back(r.model.m.history.size());
            r.state.push_back(state_hash(r.model));
            r.routes.push_back(r.model.routes);
            if (plan.stop != hyv::Stop::none) {
                r.halt = plan.stop;
                break;
            }
            cur = hyv::advance(cur, plan);
        }
        if (mutate != Mutate::stale_source) source = published[size_t(r.plan.back().source_row)];
    }
    r.calls = oracle.calls;
    return r;
}

// Every draft read row P-1: the hidden and the selection of the row whose pick became its
// anchor, with the anchor itself, its position and the drafts open_round allowed.
template <class LayerT>
bool lineage(const Spec<LayerT>& r, const std::vector<int>& prompt, int block, int64_t cap) {
    if (r.calls.size() != r.plan.size()) return false;
    const auto at = [&](int p) {
        return p < int(prompt.size()) ? prompt[size_t(p)] : r.out[size_t(p - int(prompt.size()))];
    };
    int64_t emitted = 1;
    for (size_t q = 0; q < r.calls.size(); ++q) {
        const DraftCall& c = r.calls[q];
        const int pos = int(prompt.size()) + int(emitted) - 1;   // where the anchor belongs
        const int token = at(pos - 1);                           // the row whose pick became it
        int64_t want = block - 1;
        if (cap > 0) want = std::min(want, cap - emitted);
        float hidden[Toy::Hidden];
        Toy::hidden(pos - 1, token, hidden);
        bool ok = c.anchor == at(pos) && c.pos0 == pos && c.drafts == want &&
                  std::equal(hidden, hidden + Toy::Hidden, c.source.hidden.begin());
        for (size_t i = 0; ok && i < r.model.m.layers.size(); ++i)
            ok = r.model.m.layers[i].sliding ||
                 c.source.selection[i] == Toy::selection(int(i), pos - 1, token);
        if (!ok) return false;
        emitted += r.plan[q].emitted_tokens;
    }
    return true;
}

// What one run's checks say.
struct Audit {
    bool stream = false;   // the emitted ids are plain greedy decode's
    bool rounds = false;   // one proposal per round, none once the anchor was final
    bool plans = false;    // each plan agrees with its window and with how the loop went
    bool held = false;     // after every round the history holds prompt + emitted - 1 rows
    bool state = false;    // ... and equals the serial state at that point
    bool routes = false;   // ... routes included: only rows serial decode evaluates count
    bool lineage = false;  // every draft read the row whose pick became its anchor
    bool once = false;     // every committed row was evaluated exactly once: nothing replayed
    bool end = false;      // the final state and routes equal serial's; eos or the budget ended it
};

bool all(const Audit& ok) {
    return ok.stream && ok.rounds && ok.plans && ok.held && ok.state && ok.routes && ok.lineage &&
           ok.once && ok.end;
}

std::string failed(const Audit& ok) {
    std::string what;
    const auto name = [&](bool good, const char* label) {
        if (!good) what += what.empty() ? label : " " + std::string(label);
    };
    name(ok.stream, "stream");
    name(ok.rounds, "rounds");
    name(ok.plans, "plans");
    name(ok.held, "held");
    name(ok.state, "state");
    name(ok.routes, "routes");
    name(ok.lineage, "lineage");
    name(ok.once, "once");
    name(ok.end, "end");
    return what.empty() ? "nothing" : what;
}

template <class LayerT>
Audit audit(const Spec<LayerT>& r, const Serial<LayerT>& s, const std::vector<int>& prompt, int block,
            int64_t cap) {
    Audit ok;
    ok.stream = r.out == s.out;
    ok.rounds = r.illegal == 0 && r.calls.size() == r.plan.size();
    ok.plans = true;
    for (size_t q = 0; ok.rounds && q < r.plan.size(); ++q) {
        const hyv::RoundPlan& p = r.plan[q];
        const bool last = q + 1 == r.plan.size();
        ok.plans &= p.source_row == p.correct && p.evaluated_rows == r.rows[q] &&
                    p.emitted_tokens == p.correct + (p.bonus >= 0) &&
                    p.keep == p.correct + (p.final_row < 0) &&
                    (p.final_row < 0 || p.final_row == p.correct) &&
                    r.rows[q] == r.calls[q].drafts + 1 && r.matched[q] >= p.correct &&
                    (cap <= 0 || r.before[q] + p.emitted_tokens <= cap) &&
                    ((p.stop == hyv::Stop::none) == (!last || r.by_gate));
    }
    ok.held = ok.stream;
    ok.state = ok.stream;
    ok.routes = ok.stream;
    for (size_t q = 0; q < r.plan.size(); ++q) {
        const size_t e = size_t(r.before[q] + r.plan[q].emitted_tokens);
        ok.held &= r.held[q] == size_t(prompt.size()) + e - 1;
        if (e == 0 || e > s.state.size()) {
            ok.held = ok.state = ok.routes = false;
            continue;
        }
        ok.state &= r.state[q] == s.state[e - 1];
        ok.routes &= r.routes[q] == s.routes[e - 1];
    }
    ok.lineage = lineage(r, prompt, block, cap);
    // Every committed row was evaluated exactly once, as the row it is: position, token
    // and context. Nothing accepted was evaluated a second time.
    ok.once = true;
    const size_t held = r.model.m.history.size();
    if (r.model.seen.size() < held) ok.once = false;
    uint64_t context = 1469598103934665603ull;
    for (size_t p = 0; p < held && ok.once; ++p) {
        int times = 0;
        for (const auto& row : r.model.seen[p]) times += row.first == r.model.m.history[p] && row.second == context;
        ok.once = times == 1;
        context = fold(context, r.model.m.history[p]);
    }
    ok.end = same_model(r.model.m, s.model.m) && r.model.routes == s.model.routes &&
             r.halt != hyv::Stop::none;
    return ok;
}

std::vector<int> toy_prompt(int len) {
    std::vector<int> prompt(size_t(len), 0);
    std::iota(prompt.begin(), prompt.end(), 500);
    return prompt;
}

// One configuration of a run. eos_at names the generated index whose pick is eos.
struct Setup {
    int prompt = 6, block = 4, layers = 6, eos_at = -1;
    int64_t cap = 24;
    std::vector<int> schedule{0};
    bool wrong_is_eos = false;
    Mutate mutate = Mutate::none;
};

template <class LayerT = VecLayer>
std::pair<Spec<LayerT>, Serial<LayerT>> both(const hyv::Geometry& g, const Setup& c) {
    const std::vector<int> prompt = toy_prompt(c.prompt);
    Toy toy;
    toy.prompt = size_t(c.prompt);
    if (c.eos_at >= 0) {
        toy.eos_at.assign(size_t(c.eos_at) + 1, 0);
        toy.eos_at[size_t(c.eos_at)] = 1;
    }
    return {toy_spec<LayerT>(g, c.layers, prompt, toy, c.block, c.cap, c.schedule, c.mutate,
                             c.wrong_is_eos),
            toy_serial<LayerT>(g, c.layers, prompt, toy, c.cap)};
}

// One round as figures: accepted drafts, rows kept, bonus kept, final row, stop, window rows.
using RoundFigures = std::tuple<int, int, int, int, int, int>;

template <class LayerT>
RoundFigures figures(const Spec<LayerT>& r, size_t q) {
    const hyv::RoundPlan& p = r.plan[q];
    return std::make_tuple(p.correct, p.keep, int(p.bonus >= 0), p.final_row, int(p.stop), r.rows[q]);
}

// A planner value as figures: correct, keep, bonus, source row, evaluated, emitted, final
// row, stop.
using PlanFigures = std::tuple<int, int, int, int, int, int, int, int>;

PlanFigures figures(const hyv::RoundPlan& p) {
    return std::make_tuple(p.correct, p.keep, p.bonus, p.source_row, p.evaluated_rows,
                           p.emitted_tokens, p.final_row, int(p.stop));
}

constexpr int kNoStop = int(hyv::Stop::none), kStopEos = int(hyv::Stop::eos),
              kStopBudget = int(hyv::Stop::budget);

bool same_hidden(const Source& source, int pos, int token) {
    float hidden[Toy::Hidden];
    Toy::hidden(pos, token, hidden);
    return std::equal(hidden, hidden + Toy::Hidden, source.hidden.begin());
}

// The tokens of every row the target evaluated at a position, whatever their context.
template <class LayerT>
std::vector<int> evaluated_at(const Spec<LayerT>& r, size_t pos) {
    std::vector<int> tokens;
    if (pos < r.model.seen.size())
        for (const auto& row : r.model.seen[pos]) tokens.push_back(row.first);
    return tokens;
}

}  // namespace

int main() {
    std::printf("hy4_verify_test\n");

    std::printf("  group math\n");
    check(hyv::groups_completed(0, 8, 4) == 2 && hyv::groups_completed(0, 7, 4) == 1,
          "groups completed from a group boundary: floor(n/Group)");
    check(hyv::groups_completed(2, 4, 4) == 1 && hyv::groups_completed(1, 4, 4) == 1 &&
              hyv::groups_completed(4, 6, 4) == 0 && hyv::groups_completed(3, 3, 4) == 0,
          "groups completed mid-group counts only fully covered groups");
    check(hyv::groups_completed(2046, 2049, 4) == 1,
          "the sparse boundary window (2046..2048) completes group 511 only");

    std::printf("  argmax\n");
    const float row[] = {-1.f, 3.f, 3.f, 0.f};
    check(hyv::argmax(row, 4) == 1, "argmax takes the first index on ties");

    std::printf("  greedy acceptance\n");
    {
        const int draft[] = {5, 6, 7}, choice[] = {5, 6, 9, 2}; // mismatch at the last draft
        const auto p = hyv::greedy(draft, 3, choice, -1, 0, 0);
        check(p.kept == 2 && p.bonus == 9 && !p.eos && p.row == 1,
              "mismatch: kept prefix, correction bonus, tap row kept-1");
    }
    {
        const int draft[] = {5, 6, 7}, choice[] = {5, 6, 7, 2}; // everything accepted
        const auto p = hyv::greedy(draft, 3, choice, -1, 0, 0);
        check(p.kept == 3 && p.bonus == 2 && !p.eos && p.row == 2,
              "full acceptance: continuation bonus from the last row");
    }
    {
        const int draft[] = {9}, choice[] = {4}; // first draft already wrong
        const auto p = hyv::greedy(draft, 1, choice, -1, 0, 0);
        check(p.kept == 0 && p.bonus == 4 && p.row == -1,
              "empty acceptance: correction from the pre-window logits");
    }
    {
        const int draft[] = {5, 6}, choice[] = {5, 6, 8};
        const auto p = hyv::greedy(draft, 2, choice, -1, 0, 0); // k = 0 drafts
        check(p.kept == 2 && p.bonus == 8, "no-cap greedy leaves a two-token window alone");
    }
    {
        const int draft[] = {5, 6}, choice[] = {5, 6, 8};
        const auto p0 = hyv::greedy(draft, 2, choice, -1, 0, 0);
        check(p0.kept == 2 && p0.bonus == 8, "cap <= 0 means no output cap");
        const auto p = hyv::greedy(draft, 2, choice, -1, 4, 6);
        check(p.kept == 2 && p.bonus == -1 && p.row == -1 && !p.eos,
              "cap with no room left drops the bonus but keeps the accepted prefix");
        const auto q = hyv::greedy(draft, 2, choice, -1, 3, 5);
        check(q.kept == 2 && q.bonus == -1, "cap reached exactly by the prefix: bonus dropped");
        const auto r = hyv::greedy(draft, 2, choice, -1, 2, 4);
        check(r.kept == 2 && r.bonus == -1, "prefix fits the cap, bonus does not");
        const auto s = hyv::greedy(draft, 2, choice, -1, 1, 2);
        check(s.kept == 1 && s.bonus == -1 && s.row == -1,
              "cap clamps a lucky window's prefix to the budget (no room for a bonus)");
    }
    {
        const int draft[] = {5, 6}, choice[] = {5, 6, 8};
        const auto p = hyv::greedy(draft, 2, choice, 8, 0, 0);
        check(p.kept == 2 && p.bonus == 8 && p.eos && p.row == 1,
              "bonus equal to eos is flagged and still tapped");
    }
    {
        const int draft[] = {5, 6}, choice[] = {5, 6, 8}; // draft[1] == eos == choice[1]
        const auto p = hyv::greedy(draft, 2, choice, 6, 0, 0);
        check(p.kept == 2 && p.bonus == -1 && p.eos && p.row == -1,
              "an accepted eos keeps its prefix, ends generation and drops the bonus");
    }
    {
        const int draft[] = {5, 6, 7, 8}, choice[] = {5, 6, 7, 8, 9}; // eos accepted at index 1
        const auto p = hyv::greedy(draft, 4, choice, 6, 0, 0);
        check(p.kept == 2 && p.eos && p.bonus == -1 && p.row == -1,
              "an accepted eos truncates kept: the matching tail behind it is not committed");
    }
    {
        const int draft[] = {6, 7, 8}, choice[] = {6, 7, 8, 9}; // eos accepted first
        const auto p = hyv::greedy(draft, 3, choice, 6, 0, 0);
        check(p.kept == 1 && p.eos && p.bonus == -1,
              "an accepted eos at window position 0 truncates kept to one");
    }
    {
        const int draft[] = {5, 6}, choice[] = {5, 6, 7}; // eos accepted, then cap clamps below it
        const auto p = hyv::greedy(draft, 2, choice, 6, 4, 5);
        check(p.kept == 1 && p.eos && p.bonus == -1 && p.row == -1,
              "cap clamps below an accepted eos; the bonus eos still ends generation");
    }
    {
        const int draft[] = {5}, choice[] = {5, 6};
        const auto p = hyv::greedy(draft, 1, choice, 6, 4, 5);
        check(p.kept == 1 && p.eos && p.bonus == -1 && p.row == -1,
              "cap removes a bonus eos: nothing to tap, generation still ends");
    }
    {
        const int draft[] = {5, 6}, choice[] = {5, 6, 8};
        const auto p = hyv::greedy(draft, 2, choice, -1, 4, 8);
        check(p.kept == 2 && p.bonus == 8, "room for prefix and bonus inside the cap");
    }
    throws("greedy: null choice row rejected", [] { hyv::greedy(nullptr, 0, nullptr, -1, 0, 0); });
    throws("greedy: null draft with k > 0 rejected",
           [] { const int c[] = {1}; hyv::greedy(nullptr, 1, c, -1, 0, 0); });

    std::printf("  windows, tiny geometry (Window 8 ring, Group 4, I 6)\n");
    const hyv::Geometry tiny{16, 8, 6, 4};
    window_case("forced rejection across the ring wrap: live rows 0..2 restored",
                tiny, 6, 6, 5, 5, 2);
    window_case("everything accepted across the ring wrap and a group boundary",
                tiny, 6, 6, 5, 5, 5);
    window_case("nothing accepted: full rollback of ring, appends and history",
                tiny, 6, 3, 4, 4, 0);
    window_case("partial k-pool state: accepted slots a rejected rewrite clobbered",
                tiny, 6, 8, 8, 8, 2);
    window_case("partial k-pool state across two groups", tiny, 6, 8, 8, 8, 6);
    window_case("acceptance ending exactly on a group boundary", tiny, 6, 9, 4, 4, 3);
    window_case("early exit: three of eight tokens evaluated, two accepted",
                tiny, 6, 8, 8, 3, 2);
    window_case("window entirely inside the ring (no wrap), partial accept",
                tiny, 6, 1, 4, 4, 1);

    std::printf("  windows, hy4 geometry (Window 512 ring, Group 4, I 128)\n");
    const hyv::Geometry real = hyv::kModel;
    window_case("SWA wrap at 512: rejection restores the oldest live rows",
                real, 4, 510, 5, 5, 2);
    window_case("SWA wrap with everything accepted", real, 4, 509, 6, 6, 6);
    window_case("sparse selection boundary 2048: rejected tail trims pooled and appended rows",
                real, 4, 2046, 6, 6, 3);
    window_case("sparse boundary with everything accepted", real, 4, 2044, 8, 8, 8);
    window_case("sparse boundary with nothing accepted", real, 4, 2045, 4, 4, 0);
    window_case("hy4.cpp's exact layer member shapes (std::array index state)",
                real, 4, 510, 5, 5, 2);

    std::printf("  batched windows, eval_batch's layer-major shape\n");
    batch_case("batch: forced rejection across the 512 ring wrap", tiny, 6, 6, 5, 2);
    batch_case("batch: partial k-pool state with clobbered accepted slots", tiny, 6, 8, 8, 2);
    batch_case("batch: everything accepted across a group boundary", tiny, 6, 6, 5, 5);
    batch_case("batch: nothing accepted", tiny, 6, 3, 4, 0);
    batch_case("batch: forced rejection across the 512 ring wrap (hy4 geometry)",
               real, 4, 510, 5, 2);
    batch_case("batch: forced rejection at the sparse boundary 2048", real, 4, 2046, 6, 3);
    batch_case("batch: everything accepted across the sparse boundary 2048", real, 4, 2044, 8, 8);
    batch_case("batch: hy4.cpp's exact layer member shapes (std::array index state)",
               real, 4, 510, 5, 2);

    std::printf("  the comparison can fail\n");
    no_guard_case("no guard: the wrap window diverges and is caught", tiny, 6, 6, 5, 2);
    no_guard_case("no guard: the k-pool window diverges and is caught", tiny, 6, 8, 8, 2);

    std::printf("  misuse\n");
    {
        auto m = make_model<VecLayer>(tiny, 4);
        for (int p = 0; p < 6; ++p) eval_token(m, tiny, p, 500 + p);
        hyv::WindowRollback guard(m.layers.data(), int(m.layers.size()), &m.history, tiny, 6, 3);
        eval_token(m, tiny, 6, 900);
        guard.tap(0);
        guard.commit(1);
        throws("commit twice rejected", [&] { guard.commit(1); });
        throws("tap after commit rejected", [&] { guard.tap(1); });
    }
    {
        auto m = make_model<VecLayer>(tiny, 2);
        for (int p = 0; p < 3; ++p) eval_token(m, tiny, p, 500 + p);
        hyv::WindowRollback guard(m.layers.data(), int(m.layers.size()), &m.history, tiny, 3, 4);
        throws("kept past the evaluated count rejected", [&] { guard.commit(2); });
    }
    {
        auto m = make_model<VecLayer>(tiny, 2);
        for (int p = 0; p < 3; ++p) eval_token(m, tiny, p, 500 + p);
        hyv::WindowRollback guard(m.layers.data(), int(m.layers.size()), &m.history, tiny, 3, 4);
        eval_token(m, tiny, 3, 900);
        throws("out-of-order tap rejected", [&] { guard.tap(1); });
    }
    {
        auto m = make_model<VecLayer>(tiny, 2);
        for (int p = 0; p < 3; ++p) eval_token(m, tiny, p, 500 + p);
        hyv::WindowRollback guard(m.layers.data(), int(m.layers.size()), &m.history, tiny, 3, 2);
        eval_token(m, tiny, 3, 900);
        guard.tap(0);
        eval_token(m, tiny, 4, 901);
        guard.tap(1);
        throws("tap past the planned window rejected", [&] { guard.tap(2); });
        guard.commit(0);
    }
    throws("window longer than the sliding ring rejected", [&tiny] {
        auto m = make_model<VecLayer>(tiny, 2);
        hyv::WindowRollback guard(m.layers.data(), int(m.layers.size()), &m.history, tiny, 0,
                                  tiny.window + 1);
    });
    throws("history not matching the window position rejected", [&tiny] {
        auto m = make_model<VecLayer>(tiny, 2);
        hyv::WindowRollback guard(m.layers.data(), int(m.layers.size()), &m.history, tiny, 3, 2);
    });
    throws("sliding KV ring of the wrong size rejected", [&tiny] {
        auto m = make_model<VecLayer>(tiny, 2);
        m.layers[0].kv.pop_back();
        hyv::WindowRollback guard(m.layers.data(), int(m.layers.size()), &m.history, tiny, 0, 2);
    });

    std::printf("  commit atomicity and layer-major bounds\n");
    {
        // layer 0 sparse with a rejected tail to trim, layer 1 never journaled: commit(1) must
        // refuse before layer 0's trim touches anything (a partial commit would show here)
        auto m = make_model<VecLayer>(tiny, 2);
        std::swap(m.layers[0].sliding, m.layers[1].sliding); // sparse first: its commit mutates
        m.layers[0].kv.clear();                 // the sparse layer appends from empty
        m.layers[1].kv.assign(size_t(tiny.window) * tiny.kv_row, 0.f); // the ring, fully sized
        for (int p = 0; p < 6; ++p) eval_token(m, tiny, p, 500 + p);
        hyv::WindowRollback guard(m.layers.data(), int(m.layers.size()), &m.history, tiny, 6, 3);
        eval_token(m, tiny, 6, 900);
        guard.tap_layer(0, 0);
        const auto after_first = m; // the state a correct kept = 1 commit must produce
        eval_token(m, tiny, 7, 901);
        guard.tap_layer(0, 1);
        const auto before_commit = m; // both tentative tokens applied, nothing rolled back
        check(guard.tapped() == 0 && guard.tapped(0) == 2 && guard.tapped(1) == 0,
              "tapped() is the every-layer count; tapped(l) is per layer");
        throws("commit refuses when a layer has not journaled the accepted prefix",
               [&] { guard.commit(1); });
        check(same_model(before_commit, m), "the refused commit mutated nothing");
        guard.tap_layer(1, 0); // the late journal of layer 1's already-written rows
        guard.tap_layer(1, 1);
        guard.commit(1);
        check(same_model(after_first, m) && m.history.size() == 7,
              "after the late journals the guard commits, keeping only the accepted token");
    }
    {
        // a negative kept is refused without mutating
        auto m = make_model<VecLayer>(tiny, 2);
        for (int p = 0; p < 3; ++p) eval_token(m, tiny, p, 500 + p);
        hyv::WindowRollback guard(m.layers.data(), int(m.layers.size()), &m.history, tiny, 3, 2);
        eval_token(m, tiny, 3, 900);
        guard.tap(0);
        const auto before = m;
        throws("negative accepted length rejected", [&] { guard.commit(-1); });
        check(same_model(before, m), "the negative-kept commit mutated nothing");
    }
    {
        // double journaling one token for a layer (tap then tap_layer) is refused
        auto m = make_model<VecLayer>(tiny, 2);
        for (int p = 0; p < 3; ++p) eval_token(m, tiny, p, 500 + p);
        hyv::WindowRollback guard(m.layers.data(), int(m.layers.size()), &m.history, tiny, 3, 2);
        eval_token(m, tiny, 3, 900);
        guard.tap(0);
        throws("tap and tap_layer cannot double-journal a token", [&] { guard.tap_layer(0, 0); });
    }
    {
        auto m = make_model<VecLayer>(tiny, 2);
        hyv::WindowRollback guard(m.layers.data(), int(m.layers.size()), &m.history, tiny, 0, 2);
        eval_token(m, tiny, 0, 900);
        throws("tap_layer below the layer range rejected", [&] { guard.tap_layer(-1, 0); });
        throws("tap_layer above the layer range rejected", [&] { guard.tap_layer(2, 0); });
        throws("tapped(l) outside the layer range rejected", [&] { (void)guard.tapped(2); });
        throws("tap_layer outside the planned window rejected", [&] { guard.tap_layer(0, 2); });
        guard.tap_layer(0, 0);
        guard.tap_layer(1, 0);
        guard.commit(1);
    }

    std::printf("  anchor-inclusive rounds: the planner's own values\n");
    {
        const hyv::RoundStart s = hyv::open_round({5, 3}, 4, 7, 10);
        check(s.drafts == 3 && s.rows == 4 && s.halt == hyv::Stop::none,
              "open_round: block 4 with seven ids of budget left proposes three drafts");
        check(hyv::open_round({5, 8}, 4, 7, 10).drafts == 2 && hyv::open_round({5, 9}, 4, 7, 10).drafts == 1,
              "open_round: the drafts shrink with the budget");
        const hyv::RoundStart full = hyv::open_round({5, 10}, 4, 7, 10);
        check(full.drafts == 0 && full.rows == 0 && full.halt == hyv::Stop::budget,
              "open_round: a full budget proposes nothing");
        const hyv::RoundStart eos = hyv::open_round({7, 3}, 4, 7, 10);
        check(eos.drafts == 0 && eos.rows == 0 && eos.halt == hyv::Stop::eos,
              "open_round: an eos anchor proposes nothing");
        const hyv::RoundStart free = hyv::open_round({5, 500}, 8, 7, 0);
        check(free.drafts == 7 && free.rows == 8 && free.halt == hyv::Stop::none,
              "open_round: without a cap the block is whole at any length");
        throws("open_round: a block without a draft rejected", [] { hyv::open_round({5, 3}, 1, 7, 10); });
        throws("open_round: an anchor that was not emitted rejected",
               [] { hyv::open_round({5, 0}, 4, 7, 10); });
    }
    {
        const int d3[] = {5, 6, 7}, c3[] = {5, 6, 9, 2}, all[] = {5, 6, 7, 2};
        check(figures(hyv::plan_round(d3, 3, c3, -1, 1, 0)) == PlanFigures{2, 3, 9, 2, 4, 3, -1, kNoStop},
              "plan_round: two of three accepted keep three rows; the bonus is the next anchor");
        check(figures(hyv::plan_round(all, 3, all, -1, 1, 0)) == PlanFigures{3, 4, 2, 3, 4, 4, -1, kNoStop},
              "plan_round: all accepted keep four rows, the anchor included, and emit four ids");
        check(figures(hyv::plan_round(d3, 3, all, -1, 5, 8)) == PlanFigures{3, 3, -1, 3, 4, 3, 3, kStopBudget},
              "plan_round: a full-cap win emits its last draft, whose row is not kept");
        check(figures(hyv::plan_round(d3, 3, all, 6, 1, 0)) == PlanFigures{2, 2, -1, 2, 4, 2, 2, kStopEos},
              "plan_round: an accepted eos draft is final and its row is not kept");
        const int d4[] = {5, 6, 7, 8}, c4[] = {5, 6, 7, 8, 9}, first[] = {6, 7, 8}, one[] = {5}, eos[] = {5, 6};
        check(figures(hyv::plan_round(d4, 4, c4, 6, 1, 0)) == PlanFigures{2, 2, -1, 2, 5, 2, 2, kStopEos},
              "plan_round: a matching tail behind an accepted eos is neither kept nor emitted");
        check(figures(hyv::plan_round(first, 3, first, 6, 1, 0)) == PlanFigures{1, 1, -1, 1, 4, 1, 1, kStopEos},
              "plan_round: an eos accepted at the first draft keeps the anchor alone");
        check(figures(hyv::plan_round(one, 1, eos, 6, 1, 0)) == PlanFigures{1, 2, 6, 1, 2, 2, -1, kStopEos},
              "plan_round: an eos bonus is emitted, final, and needs no row of its own");
        check(figures(hyv::plan_round(one, 1, eos, 6, 4, 5)) == PlanFigures{1, 1, -1, 1, 2, 1, 1, kStopEos},
              "plan_round: a budget that removes an eos bonus still ends on eos");
        check(figures(hyv::plan_round(d3, 3, all, 6, 4, 5)) == PlanFigures{1, 1, -1, 1, 4, 1, 1, kStopEos},
              "plan_round: a budget clamping below an accepted eos still ends on eos");
        check(figures(hyv::plan_round(d3, 3, all, -1, 5, 7)) == PlanFigures{2, 2, -1, 2, 4, 2, 2, kStopBudget},
              "plan_round: a budget too small for a lucky window keeps what fits, then stops");
        const int none[] = {9, 1, 2}, pick[] = {4, 1, 2, 3}, refused[] = {6, 7}, other[] = {4, 7, 8};
        check(figures(hyv::plan_round(none, 3, pick, -1, 1, 0)) == PlanFigures{0, 1, 4, 0, 4, 1, -1, kNoStop},
              "plan_round: nothing accepted keeps the anchor and emits its pick");
        check(figures(hyv::plan_round(refused, 2, other, 6, 1, 0)) == PlanFigures{0, 1, 4, 0, 3, 1, -1, kNoStop},
              "plan_round: an eos draft the target refuses ends nothing");
        check(figures(hyv::plan_round(nullptr, 0, pick, -1, 1, 0)) == PlanFigures{0, 1, 4, 0, 1, 1, -1, kNoStop} &&
                  figures(hyv::plan_round(nullptr, 0, eos + 1, 6, 1, 0)) == PlanFigures{0, 1, 6, 0, 1, 1, -1, kStopEos},
              "plan_round: a window of the anchor alone is a plain step");
        throws("plan_round: no budget beyond the anchor rejected",
               [] { const int d[] = {5}, c[] = {5, 6}; hyv::plan_round(d, 1, c, -1, 8, 8); });
        throws("plan_round: a negative draft count rejected",
               [] { hyv::plan_round(nullptr, -1, nullptr, -1, 1, 0); });
        const hyv::RoundPlan two = hyv::plan_round(d3, 3, c3, -1, 3, 10);
        const hyv::Pending next = hyv::advance({5, 3}, two);
        check(next.token == 9 && next.emitted == 6, "advance: the bonus is the next anchor, the ids add up");
        throws("advance: a round without a bonus has no next round",
               [&] { hyv::advance({5, 5}, hyv::plan_round(d3, 3, all, -1, 5, 8)); });
        const hyv::RoundPlan spinning = [] {   // a verdict that neither stops nor emits
            hyv::RoundPlan p;
            p.bonus = 4;
            p.emitted_tokens = 0;
            return p;
        }();
        throws("advance: a round that emitted nothing has no next round", [&] { hyv::advance({5, 3}, spinning); });
        int window[9] = {}, out[9] = {};
        const int stacked[] = {5, 5, 6, 7};
        hyv::window_tokens(window, 5, d3, 3);
        const int emitted = hyv::emitted_tokens(two, d3, out);
        check(std::equal(window, window + 4, stacked) && emitted == 3 && out[0] == 5 && out[1] == 6 &&
                  out[2] == 9,
              "window_tokens and emitted_tokens: [anchor, drafts] in, [accepted, bonus] out");
        throws("window_tokens: a null draft row rejected", [] { int w[2]; hyv::window_tokens(w, 5, nullptr, 1); });
    }

    std::printf("  anchor-inclusive rounds: a mock target and a drafter that knows it\n");
    {
        Setup c;   // six prompt tokens, block 4, six layers; nothing is ever accepted
        c.schedule = {0};
        c.cap = 12;
        const auto run = both(tiny, c);
        const auto& spec = run.first;
        const Audit ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok), "nothing accepted, eleven rounds in a row: ids, state, routes and lineage equal serial");
        bool rounds = spec.plan.size() == 11 && spec.calls.size() == 11 && spec.halt == hyv::Stop::budget &&
                      spec.by_gate && spec.out.size() == 12;
        const auto window_rows = [&](size_t q) { return std::min(4, 12 - int(q)); };   // the budget runs out
        for (size_t q = 0; q < spec.plan.size(); ++q)
            rounds &= figures(spec, q) == RoundFigures{0, 1, 1, -1, kNoStop, window_rows(q)} && spec.matched[q] == 0;
        check(rounds, "nothing accepted: one id a round, eleven rounds for twelve tokens, the budget gate ends it");
        const DraftCall& first = spec.calls[0];
        check(first.anchor == spec.out[0] && first.pos0 == c.prompt && first.drafts == 3 &&
                  same_hidden(first.source, c.prompt - 1, 505) &&
                  first.source.selection[1] == Toy::selection(1, c.prompt - 1, 505) &&
                  first.source.selection[5] == Toy::selection(5, c.prompt - 1, 505),
              "first round: the block reads the last prompt row, whose pick was the first anchor");
        bool lineage_ok = true;
        for (size_t q = 1; q < spec.calls.size(); ++q) {   // every later round follows a zero round
            const DraftCall& call = spec.calls[q];
            const int pos = c.prompt + int(q);   // where this round's anchor belongs
            lineage_ok &= call.anchor == spec.out[q] && call.pos0 == pos && call.drafts == window_rows(q) - 1 &&
                          same_hidden(call.source, pos - 1, spec.out[q - 1]) &&
                          call.source.selection[3] == Toy::selection(3, pos - 1, spec.out[q - 1]);
        }
        check(lineage_ok,
              "consecutive zero rounds: each block reads the previous round's anchor row, not its own");
    }
    {
        Setup c;
        c.schedule = {0, 1, 2, 0, 3, 1, 0, 0, 2};
        c.cap = 30;
        const auto run = both(tiny, c);
        const auto& spec = run.first;
        const Audit ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok), "mixed verdicts: ids, state, routes and lineage equal serial after every round");
        check(figures(spec, 0) == RoundFigures{0, 1, 1, -1, kNoStop, 4} &&
                  figures(spec, 2) == RoundFigures{2, 3, 1, -1, kNoStop, 4} &&
                  figures(spec, 4) == RoundFigures{3, 4, 1, -1, kNoStop, 4},
              "mixed verdicts: 0, 2 and 3 accepted keep 1, 3 and 4 rows and emit one id more");
        check(spec.plan.size() == 14 && spec.out.size() == 30 && spec.halt == hyv::Stop::budget && spec.by_gate &&
                  figures(spec, 13) == RoundFigures{3, 4, 1, -1, kNoStop, 4},
              "mixed verdicts: a bonus that fills the budget ends the loop at the next open_round");
    }
    {
        Setup c;   // every draft accepted
        c.schedule = {3};
        c.cap = 20;
        auto run = both(tiny, c);
        auto spec = run.first;
        Audit ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok), "all accepted: twenty ids in five rounds equal serial, the fifth a full-cap win");
        check(spec.plan.size() == 5 && spec.out.size() == 20 && spec.halt == hyv::Stop::budget && !spec.by_gate &&
                  figures(spec, 0) == RoundFigures{3, 4, 1, -1, kNoStop, 4} &&
                  figures(spec, 4) == RoundFigures{3, 3, 0, 3, kStopBudget, 4} &&
                  spec.model.m.history.size() == 6 + 20 - 1,
              "full-cap win: the last round emits three drafts, keeps two of their rows and the anchor's, and stops");
        check(evaluated_at(spec, 25) == std::vector<int>{spec.out[19]},
              "full-cap win: the final id's row was evaluated once, rolled back, never replayed");
        c.cap = 21;   // the bonus is the last id
        run = both(tiny, c);
        spec = run.first;
        ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok) && spec.plan.size() == 5 && figures(spec, 4) == RoundFigures{3, 4, 1, -1, kNoStop, 4} &&
                  spec.by_gate && spec.halt == hyv::Stop::budget && spec.model.m.history.size() == 6 + 21 - 1,
              "budget met by a bonus: the round keeps four rows; the gate, not the round, ends the loop");
        c.cap = 19;   // two drafts fit
        run = both(tiny, c);
        spec = run.first;
        ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok) && figures(spec, 4) == RoundFigures{2, 2, 0, 2, kStopBudget, 3} && spec.out.size() == 19,
              "budget with room for two drafts: a three-row window, both accepted, no bonus");
        c.cap = 18;   // one draft fits
        run = both(tiny, c);
        spec = run.first;
        ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok) && figures(spec, 4) == RoundFigures{1, 1, 0, 1, kStopBudget, 2} && spec.out.size() == 18,
              "budget with room for one draft: a two-row window; only the anchor's row stays");
    }
    {
        Setup c;   // the first id is eos
        c.eos_at = 0;
        const auto run = both(tiny, c);
        const auto& spec = run.first;
        const Audit ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok) && spec.plan.empty() && spec.calls.empty() && spec.out == std::vector<int>{7} &&
                  spec.halt == hyv::Stop::eos && spec.model.m.history.size() == 6,
              "eos before any proposal: the first id is final, no window runs, the prompt's state stands");
    }
    {
        Setup c;   // seven drafts, all the target's own picks, the third of them eos
        c.block = 8;
        c.schedule = {7};
        c.eos_at = 3;
        c.cap = 40;
        const auto run = both(tiny, c);
        const auto& spec = run.first;
        const Audit ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok) && spec.plan.size() == 1 && spec.matched[0] == 7 && spec.out.size() == 4 && spec.out.back() == 7 &&
                  figures(spec, 0) == RoundFigures{3, 3, 0, 3, kStopEos, 8},
              "accepted eos draft: seven drafts matched, three ids are committed; the tail behind eos is not");
        check(spec.model.m.history.size() == 6 + 3 && evaluated_at(spec, 9) == std::vector<int>{7},
              "accepted eos draft: its row was evaluated once and rolled back, as plain decode never evaluates it");
    }
    {
        Setup c;   // eos as the bonus of a round that accepted nothing
        c.eos_at = 2;
        c.schedule = {0};
        const auto run = both(tiny, c);
        const auto& spec = run.first;
        const Audit ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok) && spec.plan.size() == 2 && spec.out.size() == 3 && spec.out.back() == 7 && !spec.by_gate &&
                  figures(spec, 0) == RoundFigures{0, 1, 1, -1, kNoStop, 4} &&
                  figures(spec, 1) == RoundFigures{0, 1, 1, -1, kStopEos, 4},
              "eos bonus after a zero round: the anchor's row stays, the eos is emitted and never evaluated");
    }
    {
        Setup c;   // eos drafted where the target picks something else
        c.schedule = {1};
        c.wrong_is_eos = true;
        c.cap = 9;
        const auto run = both(tiny, c);
        const auto& spec = run.first;
        const Audit ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        bool rounds = spec.plan.size() == 4 && spec.out.size() == 9 && spec.halt == hyv::Stop::budget && spec.by_gate;
        for (size_t q = 0; q < 3; ++q) rounds &= figures(spec, q) == RoundFigures{1, 2, 1, -1, kNoStop, 4};
        check(all(ok) && rounds && figures(spec, 3) == RoundFigures{1, 2, 1, -1, kNoStop, 3} &&
                  std::find(spec.out.begin(), spec.out.end(), 7) == spec.out.end(),
              "refused eos drafts: each is corrected by the bonus and generation goes on");
    }
    {
        Setup c;   // the budget removes what would have been an eos bonus
        c.schedule = {3};
        c.eos_at = 4;
        c.cap = 4;
        auto run = both(tiny, c);
        auto spec = run.first;
        Audit ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok) && figures(spec, 0) == RoundFigures{3, 3, 0, 3, kStopEos, 4} && spec.out.size() == 4,
              "budget removes an eos bonus: three drafts fill it; the target's choice to stop is kept");
        c.eos_at = 3;
        run = both(tiny, c);
        spec = run.first;
        ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok) && figures(spec, 0) == RoundFigures{3, 3, 0, 3, kStopEos, 4} && spec.out.back() == 7,
              "accepted eos draft fills the budget: same figures, eos emitted");
        c.cap = 3;
        run = both(tiny, c);
        spec = run.first;
        ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok) && figures(spec, 0) == RoundFigures{2, 2, 0, 2, kStopEos, 3} && spec.out.size() == 3,
              "budget of three: two drafts, the eos bonus removed");
        c.eos_at = 2;
        c.cap = 2;
        run = both(tiny, c);
        spec = run.first;
        ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok) && figures(spec, 0) == RoundFigures{1, 1, 0, 1, kStopEos, 2},
              "budget of two: one draft is final, the anchor's row alone stays");
        c.eos_at = 1;
        c.cap = 3;
        run = both(tiny, c);
        spec = run.first;
        ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok) && figures(spec, 0) == RoundFigures{1, 1, 0, 1, kStopEos, 3} && spec.out.size() == 2 &&
                  spec.out.back() == 7,
              "eos at the first draft: one id, the anchor's row alone, a three-row window evaluated");
    }
    {
        Setup c;   // one id of budget with a draft that fits it
        c.schedule = {3};
        c.cap = 2;
        const auto run = both(tiny, c);
        const auto& spec = run.first;
        const Audit ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok) && spec.plan.size() == 1 && figures(spec, 0) == RoundFigures{1, 1, 0, 1, kStopBudget, 2} &&
                  spec.model.m.history.size() == 7,
              "one id of budget, draft accepted: a two-row window, the anchor's row the only one kept");
        c.schedule = {0};
        const auto refused = both(tiny, c);
        const auto& other = refused.first;
        const Audit fine = audit(other, refused.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(fine) && figures(other, 0) == RoundFigures{0, 1, 1, -1, kNoStop, 2} && other.by_gate &&
                  other.halt == hyv::Stop::budget && other.model.m.history.size() == 7,
              "one id of budget, draft refused: the bonus is final and the gate ends the loop");
        c.cap = 1;
        const auto single = both(tiny, c);
        const auto& anchor = single.first;
        const Audit none = audit(anchor, single.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(none) && anchor.plan.empty() && anchor.calls.empty() && anchor.out.size() == 1 &&
                  anchor.model.m.history.size() == 6,
              "the anchor alone fills the budget: no proposal, no window, the prompt's state stands");
    }
    {
        Setup c;   // no budget at all: only eos ends it, here as an accepted draft
        c.cap = 0;
        c.eos_at = 9;
        c.schedule = {0, 3, 1, 0, 2};
        const auto run = both(tiny, c);
        const auto& spec = run.first;
        const Audit ok = audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap);
        check(all(ok) && spec.out.size() == 10 && spec.out.back() == 7 && spec.halt == hyv::Stop::eos &&
                  figures(spec, 4) == RoundFigures{1, 1, 0, 1, kStopEos, 4},
              "no budget: ten ids, the last an accepted eos draft; every window is a whole block");
    }
    {
        bool ok = true;
        for (int block : {2, 3, 5, 8}) {
            Setup c;
            c.block = block;
            c.schedule = {block - 1};
            c.cap = 4 * block + 2;
            const auto run = both(tiny, c);
            const auto& spec = run.first;
            ok &= all(audit(spec, run.second, toy_prompt(c.prompt), c.block, c.cap));
            ok &= spec.plan.size() == 5 && int64_t(spec.out.size()) == c.cap && spec.halt == hyv::Stop::budget;
            for (size_t q = 0; q < 4; ++q)
                ok &= figures(spec, q) == RoundFigures{block - 1, block, 1, -1, kNoStop, block};
            ok &= figures(spec, 4) == RoundFigures{1, 1, 0, 1, kStopBudget, 2};
        }
        check(ok, "block widths 2, 3, 5 and 8: the window is the whole block, four rounds then a two-row one");
    }

    std::printf("  anchor-inclusive rounds: every configuration, both geometries\n");
    {
        const std::vector<std::vector<int>> scripts = {{0},
                                                       {1},
                                                       {7},
                                                       {0, 0, 3, 0, 2, 0, 1, 0, 0},
                                                       {2, 0, 0, 1, 0},
                                                       {0, 3, 3, 0}};
        // 33 prompt lengths: the 8-row ring wraps four times over and the 4-token pool sits
        // in every phase; 4 block widths; 4 budgets; 6 scripts; eos at index 5 or never.
        size_t runs = 0, bad = 0;
        std::string first;
        for (int prompt = 1; prompt <= 33; ++prompt)
            for (int block : {2, 3, 4, 8})
                for (int64_t cap : {1, 2, 7, 23})
                    for (const auto& script : scripts)
                        for (int eos_at : {-1, 5}) {
                            Setup c;
                            c.prompt = prompt;
                            c.block = block;
                            c.cap = cap;
                            c.schedule = script;
                            c.eos_at = eos_at;
                            const auto run = both(tiny, c);
                            const Audit ok = audit(run.first, run.second, toy_prompt(prompt), block, cap);
                            ++runs;
                            if (all(ok)) continue;
                            ++bad;
                            if (first.empty())
                                first = "prompt " + std::to_string(prompt) + ", block " + std::to_string(block) +
                                        ", budget " + std::to_string(cap) + ", eos at " + std::to_string(eos_at) +
                                        ": " + failed(ok);
                        }
        check(bad == 0, "tiny geometry: 6336 runs agree with plain decode in ids, state, routes and lineage");
        std::printf("  %-78s %zu runs, %zu failed\n", "", runs, bad);
        if (!first.empty()) std::printf("    first failure: %s\n", first.c_str());
    }
    {
        // hy4's geometry: the 512-row ring and the 4-token pool, with windows that open on
        // the wrap and on each pool phase, on both layer shapes.
        const std::vector<std::vector<int>> scripts = {{0}, {0, 0, 3, 0, 2, 0, 1, 0, 0}};
        size_t runs = 0, bad = 0;
        std::string first;
        for (const bool exact : {false, true})
            for (int prompt : {509, 510, 511, 512})
                for (int block : {4, 8})
                    for (const auto& script : scripts)
                        for (int eos_at : {-1, 4}) {
                            Setup c;
                            c.layers = 4;
                            c.prompt = prompt;
                            c.block = block;
                            c.cap = 9;
                            c.schedule = script;
                            c.eos_at = eos_at;
                            const Audit ok = [&] {
                                if (exact) {
                                    const auto run = both<ArrayLayer>(real, c);
                                    return audit(run.first, run.second, toy_prompt(prompt), block, c.cap);
                                }
                                const auto run = both<VecLayer>(real, c);
                                return audit(run.first, run.second, toy_prompt(prompt), block, c.cap);
                            }();
                            ++runs;
                            if (all(ok)) continue;
                            ++bad;
                            if (first.empty()) first = failed(ok);
                        }
        check(bad == 0, "hy4 geometry: 64 runs across the 512 ring wrap and every pool phase agree");
        std::printf("  %-78s %zu runs, %zu failed\n", "", runs, bad);
        if (!first.empty()) std::printf("    first failure: %s\n", first.c_str());
    }

    std::printf("  anchor-inclusive rounds: the checks can fail\n");
    {
        Setup win;   // ends in a full-cap win
        win.schedule = {3};
        win.cap = 20;
        Setup eos;   // accepts an eos draft
        eos.schedule = {7};
        eos.block = 8;
        eos.eos_at = 3;
        eos.cap = 40;
        bool caught = true;
        for (const Setup* base : {&win, &eos}) {
            Setup kept = *base;
            kept.mutate = Mutate::keep_final_row;
            const auto a = both(tiny, kept);
            const Audit keep = audit(a.first, a.second, toy_prompt(kept.prompt), kept.block, kept.cap);
            caught &= !keep.held && !keep.state && !keep.routes && !keep.end && keep.stream && keep.lineage;
            Setup counted = *base;
            counted.mutate = Mutate::count_final_row;
            const auto b = both(tiny, counted);
            const Audit count = audit(b.first, b.second, toy_prompt(counted.prompt), counted.block, counted.cap);
            caught &= !count.routes && !count.end && count.held && count.state && count.stream && count.lineage;
        }
        check(caught, "keeping the final id's row, or counting its routes: the state and route checks see it");
        {
            Setup c;   // two rounds, so the second block has a row to read
            c.schedule = {0};
            c.cap = 9;
            const Audit right = audit(both(tiny, c).first, both(tiny, c).second, toy_prompt(c.prompt), c.block, c.cap);
            c.mutate = Mutate::own_row_source;
            const auto own = both(tiny, c);
            const Audit mine = audit(own.first, own.second, toy_prompt(c.prompt), c.block, c.cap);
            c.mutate = Mutate::stale_source;
            const auto stale = both(tiny, c);
            const Audit old = audit(stale.first, stale.second, toy_prompt(c.prompt), c.block, c.cap);
            check(all(right) && !mine.lineage && failed(mine) == "lineage" && !old.lineage && failed(old) == "lineage",
                  "a block that reads the anchor's own row, or the round-before's: only the lineage check sees it");
        }
        {
            Setup c;   // the first id is eos
            c.eos_at = 0;
            const Audit right = audit(both(tiny, c).first, both(tiny, c).second, toy_prompt(c.prompt), c.block, c.cap);
            c.mutate = Mutate::no_gate;
            const auto run = both(tiny, c);
            const Audit wrong = audit(run.first, run.second, toy_prompt(c.prompt), c.block, c.cap);
            check(all(right) && !wrong.rounds && !wrong.stream && !wrong.end && !run.first.calls.empty() &&
                      int64_t(run.first.out.size()) == c.cap,
                  "a proposal after an eos anchor: ids past eos and a state plain decode never had");
        }
    }

    std::printf("%s\n", g_fail ? "FAILED" : "passed");
    return g_fail ? 1 : 0;
}
