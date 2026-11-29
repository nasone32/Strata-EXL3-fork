// src/program/hy4_verify.hpp - rollback and greedy-acceptance primitives for a speculative
// verification window over the Hy4 Flash runner's mutable decode state (hy4.cpp).
//
// What a tentative window mutates, and what this header does about it:
//
//   * sliding layers keep a fixed Window-row KV ring: position i lives in row i % Window. A window
//     that runs past a ring multiple overwrites rows that still hold live tokens: the ring row a
//     future position f writes is the row of the live position f - Window, which attention keeps
//     reading until generation actually reaches f. capture() copies only the rows the window will
//     overwrite (n rows, never the whole ring) and commit() writes back the rows of the rejected
//     tail. The rows the accepted prefix wrote were computed by the target itself and stay.
//   * sparse (indexer) layers append one KV latent row per token: commit() trims the cache back to
//     its captured row count plus kept. Nothing is copied.
//   * sparse layers append one pooled row of I floats per completed group of Group tokens:
//     commit() trims to the groups the accepted prefix completed,
//     floor((pos+kept)/Group) - floor(pos/Group), which is floor(kept/Group) when pos % Group == 0.
//     Rejected group rows cannot stay: pooled rows are group-indexed, and one stale row shifts
//     every later group's index.
//   * sparse layers also keep the partial group's per-token index_v/index_g slots. A window longer
//     than Group rewrites slots the accepted prefix filled (positions p and p + Group share a
//     slot), so the accepted values must be captured as they are written: tap(t) journals the slot
//     the t-th token just wrote, and commit() restores the pre-window snapshot and replays the
//     accepted slots over it. The snapshot is both arrays whole - Group*I floats each, that small.
//   * token history: commit() truncates to pos + kept tokens.
//
// Nothing else is touched. The Engram table and all weights are read-only, and eval() rebuilds its
// hidden state from the token id, so there is no hidden-state carry to roll back. The route
// counters (counts, routed in hy4.cpp) advance for rejected tokens too; subtract from them
// separately if an exact route profile matters.
//
// Integration (from hy4.cpp, or a driver with access to Model::layer and Model::history):
//
//   hy4v::WindowRollback guard(model.layer.data(), int(model.layer.size()), &model.history,
//                              hy4v::kModel, pos, n);               // before the tentative pass
//   for (int t = 0; t < evaluated; ++t) {                           // serial verify, one at a time
//       const auto logits = model.eval(draft[t], true);
//       choice[t + 1] = hy4v::argmax(logits.data(), int(logits.size()));
//       guard.tap(t);
//   }
//   choice[0] = <argmax of the logits the window started from>;
//   const hy4v::GreedyPlan plan = hy4v::greedy(draft, k, choice, model.eos_id, emitted, cap);
//   guard.commit(plan.kept);
//
// A single eval_batch is the throughput path and needs no serial replay of the accepted prefix:
// inside its per-layer token loop (attention_batch -> attend -> select), after layer l wrote the
// row for window token t, call guard.tap_layer(l, t). The journal then holds each slot value while
// it is still that token's value. eval_batch appends the whole window to history before any layer
// runs - that is fine, commit() only truncates.
//
// Requirements the integration must keep:
//
//   1. Every sparse layer's journal needs each accepted slot value while it is still that token's
//      value, before a later window token rewrites the same slot (positions p and p + Group share
//      one). Feed it with per-token taps after serial evals, or with tap_layer hooks inside the
//      batched per-layer loop; do not re-evaluate the accepted prefix.
//   2. choice has k + 1 entries: choice[i] is the target's greedy token conditioned on the context
//      plus draft[0..i). choice[0] comes from the logits the window started from; choice[i > 0]
//      from verify row i - 1. plan.row names that row for the bonus (kept - 1; -1 means the
//      pre-window logits, or no bonus to tap). Output and hidden taps are selected by that row.
//   3. Clamp n to the remaining output budget before the window; greedy() then also keeps the
//      committed prefix inside the cap and drops the bonus when it does not fit. An accepted token
//      or a bonus equal to eos ends generation (the accepted prefix stops at the first accepted
//      eos; the bonus is dropped in the accepted case and when the cap leaves no room).
//   4. After commit() every layer equals a serial replay of the accepted prefix, and the next
//      window starts at pos + kept with history.size() == pos + kept.
//
// Window seal and commit checks: capture() fixes pos, n and every layer's snapshot, cannot run
// twice, and must see exactly pos history tokens. The first tap seals the window: each layer's
// taps must advance token by token with no repeats or gaps, and tap() and tap_layer() share one
// per-layer count, so the two orders cannot double-journal a token. commit(kept) requires every
// layer to have journaled at least kept tokens, and checks every layer plus the history length
// BEFORE touching any state - a refused commit mutates nothing and leaves the guard usable - then
// applies the rollback exactly once.
//
// Anchor-inclusive rounds. The integration above anchors a window on drafts only and takes
// choice[0] from logits computed before it. The official DFly serving procedure (SGLang
// hy4_flash_squash, dfly_worker_v2.py) puts the pending anchor into the window as row 0:
// [anchor, draft[0..n)] at positions pos..pos+n, with choice[0] from the anchor's own row. The
// sections at the end of this file (Pending, open_round, plan_round) name that round: the next
// draft always reads window row `correct` (the row whose pick became the bonus), the anchor is
// never evaluated in a pass of its own, and what gets committed is what serial decode leaves.
// Both integrations share the guard.
//
// Compatibility: header-only, C++17, no HIP, OpenMP, AVX or POSIX dependency. LayerT duck-types
// hy4.cpp's Layer members (sliding, kv, pooled, index_v, index_g) - std::vector<float> kv/pooled
// and std::array<float, Group*I> index_v/index_g, both of which the synthetic tests exercise.
// hy4.cpp includes this file from its own directory (#include "hy4_verify.hpp"); no other file
// needs to change for the primitives themselves.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::hy4v {

// hy_v4_flash geometry the guard rolls back. Every field can be overridden (the synthetic tests
// run small geometries); the defaults are the compiled constants of hy4.cpp: a KV latent row is
// Kr+R floats, the sliding window is a Window-row ring, the indexer pools Group tokens into rows
// of I floats.
struct Geometry {
    int kv_row = 576;    // floats per cached KV latent row (Kr + R)
    int window = 512;    // sliding-window ring rows (Window)
    int index_len = 128; // floats per indexer slot value (I)
    int group = 4;       // tokens per pooled indexer group (k-pool)
};

inline constexpr Geometry kModel{};

namespace detail {
inline void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("Hy4 verify: ") + what);
}
}  // namespace detail

// k-pool groups completed by positions [first, last). With first % group == 0 this is
// floor((last - first) / group); the difference form stays exact when the window starts
// mid-group.
inline int64_t groups_completed(int64_t first, int64_t last, int group) {
    detail::need(group > 0 && first >= 0 && last >= first, "invalid group-completion range");
    return last / group - first / group;
}

// The target's greedy pick from one logits row. First index on ties, like hy4.cpp's decode loop.
inline int argmax(const float* logits, int n) {
    detail::need(logits != nullptr && n > 0, "argmax over an empty logits row");
    return int(std::max_element(logits, logits + n) - logits);
}

// One layer's window state: capture() before the tentative pass, tap() after each evaluated
// window token, commit() once with the accepted prefix length. Single use.
class LayerRollback {
public:
    template <class LayerT>
    void capture(const LayerT& l, const Geometry& g, int pos, int n) {
        detail::need(!captured_, "layer capture called twice");
        detail::need(pos >= 0 && n >= 1, "window position or token count out of range");
        detail::need(g.kv_row > 0 && g.window > 0 && g.index_len > 0 && g.group > 0,
                     "invalid geometry");
        if (l.sliding) {
            detail::need(n <= g.window, "window longer than the sliding ring");
            detail::need(l.kv.size() == size_t(g.window) * size_t(g.kv_row),
                         "sliding KV ring has an unexpected size");
        } else {
            detail::need(l.kv.size() % size_t(g.kv_row) == 0, "sparse KV cache is not whole rows");
            detail::need(l.pooled.size() % size_t(g.index_len) == 0,
                         "pooled indexer cache is not whole rows");
            detail::need(l.index_v.size() == size_t(g.group) * size_t(g.index_len) &&
                             l.index_g.size() == size_t(g.group) * size_t(g.index_len),
                         "indexer partial-group state has an unexpected size");
        }
        geo_ = g;
        pos_ = pos;
        planned_ = n;
        sliding_ = l.sliding;
        if (sliding_) {
            ring_.resize(size_t(n) * size_t(g.kv_row));
            for (int t = 0; t < n; ++t)
                std::copy_n(l.kv.begin() + size_t((pos + t) % g.window) * size_t(g.kv_row),
                            size_t(g.kv_row), ring_.begin() + size_t(t) * size_t(g.kv_row));
        } else {
            kv_rows_ = l.kv.size() / size_t(g.kv_row);
            pooled_rows_ = l.pooled.size() / size_t(g.index_len);
            index_v_.assign(l.index_v.begin(), l.index_v.end());
            index_g_.assign(l.index_g.begin(), l.index_g.end());
            journal_v_.reserve(size_t(n) * size_t(g.index_len));
            journal_g_.reserve(size_t(n) * size_t(g.index_len));
        }
        captured_ = true;
    }

    // After the t-th window token (0-based) was evaluated; tokens are tapped in order. Sparse
    // layers journal the partial-group slot that token just wrote; sliding layers only count.
    template <class LayerT>
    void tap(const LayerT& l, int t) {
        detail::need(captured_ && !spent_, "tap outside a live window");
        detail::need(t >= 0 && t < planned_, "tap outside the planned window");
        detail::need(t == tapped_, "window tokens must be tapped in order");
        if (!sliding_) {
            const size_t slot = size_t((pos_ + t) % geo_.group), len = size_t(geo_.index_len);
            journal_v_.insert(journal_v_.end(), l.index_v.begin() + slot * len,
                              l.index_v.begin() + (slot + 1) * len);
            journal_g_.insert(journal_g_.end(), l.index_g.begin() + slot * len,
                              l.index_g.begin() + (slot + 1) * len);
        }
        ++tapped_;
    }

    // Everything commit(kept) verifies, without mutating anything: WindowRollback checks every
    // layer first, so a refused commit leaves the whole model untouched.
    void check(int kept) const {
        detail::need(captured_ && !spent_, "commit outside a live window");
        detail::need(kept >= 0 && kept <= tapped_,
                     "accepted prefix longer than the evaluated window");
    }

    // Keep positions [pos, pos + kept): undo the rejected tail of the tokens actually evaluated.
    // The accepted prefix's own writes were made by the target and are left in place (replayed
    // from the journal where later window tokens overwrote them).
    template <class LayerT>
    void commit(LayerT& l, int kept) {
        check(kept);
        spent_ = true;
        if (sliding_) {
            for (int t = kept; t < tapped_; ++t)
                std::copy_n(ring_.begin() + size_t(t) * size_t(geo_.kv_row), size_t(geo_.kv_row),
                            l.kv.begin() + size_t((pos_ + t) % geo_.window) * size_t(geo_.kv_row));
        } else {
            l.kv.resize((kv_rows_ + size_t(kept)) * size_t(geo_.kv_row));
            l.pooled.resize((pooled_rows_ + size_t(groups_completed(pos_, pos_ + kept, geo_.group))) *
                            size_t(geo_.index_len));
            std::copy(index_v_.begin(), index_v_.end(), l.index_v.begin());
            std::copy(index_g_.begin(), index_g_.end(), l.index_g.begin());
            for (int t = 0; t < kept; ++t) {
                const size_t slot = size_t((pos_ + t) % geo_.group), len = size_t(geo_.index_len),
                             src = size_t(t) * len;
                std::copy_n(journal_v_.begin() + src, len, l.index_v.begin() + slot * len);
                std::copy_n(journal_g_.begin() + src, len, l.index_g.begin() + slot * len);
            }
        }
    }

    bool sliding() const { return sliding_; }
    int pos() const { return pos_; }
    int planned() const { return planned_; }
    int tapped() const { return tapped_; }

private:
    Geometry geo_{};
    int pos_ = 0, planned_ = 0, tapped_ = 0;
    bool sliding_ = false, captured_ = false, spent_ = false;
    size_t kv_rows_ = 0, pooled_rows_ = 0;
    std::vector<float> ring_, index_v_, index_g_, journal_v_, journal_g_;
};

// Every layer of one model plus the token history: one capture before the tentative pass, one
// tap per (layer, evaluated token), one commit. Taps come in either order - token-major tap(t)
// for serial per-token passes, or layer-major tap_layer(l, t) for a single eval_batch whose
// per-layer token loop writes layer l's rows token by token. The layer range must stay put while
// the guard lives (std::array<Layer, N>::data() is stable) and history must hold exactly pos
// tokens at capture; after that, history may be appended wholesale (eval_batch inserts the whole
// window before any layer runs) because commit() only truncates.
template <class LayerT>
class WindowRollback {
public:
    WindowRollback(LayerT* layers, int count, std::vector<int>* history, const Geometry& g, int pos,
                   int n)
        : layers_(layers), count_(count), pos_(pos), history_(history) {
        detail::need(count >= 0 && (count == 0 || layers != nullptr), "invalid layer range");
        detail::need(history_ == nullptr || int(history_->size()) == pos,
                     "token history length does not match the window position");
        per_.resize(size_t(count));
        for (int i = 0; i < count; ++i) per_[size_t(i)].capture(layers[i], g, pos, n);
    }

    // Token-major tap: journal every layer for window token t, right after a serial eval of that
    // token. t must be every layer's next token in order.
    void tap(int t) {
        detail::need(!per_.empty(), "tap on a window without layers");
        for (int i = 0; i < count_; ++i) per_[size_t(i)].tap(layers_[i], t);
    }

    // Layer-major tap: journal one layer's slot for window token t. The eval_batch integration
    // calls this inside its per-layer token loop, immediately after that layer's select() wrote
    // the token's row and before the loop's next token can reuse the slot. t must be that
    // layer's next token in order.
    void tap_layer(int layer_index, int t) {
        detail::need(layer_index >= 0 && layer_index < count_, "tap_layer layer index out of range");
        per_[size_t(layer_index)].tap(layers_[layer_index], t);
    }

    // Window tokens journaled by every layer: the acceptance length commit() can currently take.
    int tapped() const {
        if (per_.empty()) return 0;
        int n = per_[0].tapped();
        for (size_t i = 1; i < per_.size(); ++i) n = std::min(n, per_[i].tapped());
        return n;
    }
    int tapped(int layer_index) const {
        detail::need(layer_index >= 0 && layer_index < count_, "tapped layer index out of range");
        return per_[size_t(layer_index)].tapped();
    }

    // Keep positions [pos, pos + kept) across every layer and the token history. Every layer and
    // the history are checked BEFORE any state is touched: a refused commit (a layer that has
    // not journaled kept tokens, a short history, a spent guard) mutates nothing and leaves the
    // guard usable. A successful commit consumes the guard.
    void commit(int kept) {
        detail::need(kept >= 0, "negative accepted length");
        for (const auto& p : per_) p.check(kept);
        if (history_)
            detail::need(history_->size() >= size_t(pos_) + size_t(kept),
                         "token history is shorter than the accepted prefix");
        for (int i = 0; i < count_; ++i) per_[size_t(i)].commit(layers_[i], kept);
        if (history_) history_->resize(size_t(pos_) + size_t(kept));
    }

    int pos() const { return pos_; }
    int planned() const { return count_ ? per_[0].planned() : 0; }

private:
    LayerT* layers_ = nullptr;
    int count_ = 0, pos_ = 0;
    std::vector<int>* history_ = nullptr;
    std::vector<LayerRollback> per_;
};

// The target's greedy verdict over one draft window.
struct GreedyPlan {
    int kept = 0;   // accepted draft tokens: exactly the first `kept` window positions stay,
                    // truncated at the first accepted eos (a matching tail behind an accepted eos
                    // is never committed)
    int bonus = -1; // the target's own next token: the first mismatch's correction, or the
                    // continuation after a fully accepted window. -1 when dropped (an accepted
                    // token or the bonus is eos, or the output cap leaves no room).
    bool eos = false; // generation ends: an accepted token or the bonus is eos. Still true when
                      // the cap drops a bonus eos - the target's choice was to stop.
    int row = -1;     // output tap, meaningful only when bonus >= 0: the verify row whose logits
                      // chose it (kept - 1). -1: the choice predates the window.
};

// draft[0..k): the drafter's proposal. choice[0..k]: choice[i] is the target's greedy pick
// conditioned on the context plus draft[0..i), so draft[i] is accepted iff choice[i] == draft[i].
// eos is the end-of-sequence token id (-1: none), emitted the output length so far, and cap the
// total allowed output length (<= 0: no cap).
inline GreedyPlan greedy(const int* draft, int k, const int* choice, int eos, int64_t emitted,
                         int64_t cap) {
    detail::need(k >= 0, "negative draft length");
    detail::need(choice != nullptr, "null choice row");
    detail::need(k == 0 || draft != nullptr, "null draft row");
    GreedyPlan plan;
    while (plan.kept < k && draft[plan.kept] == choice[plan.kept]) ++plan.kept;
    if (cap > 0) // the committed prefix must fit the output cap even on a lucky window
        while (plan.kept > 0 && emitted + plan.kept > cap) --plan.kept;
    for (int i = 0; i < plan.kept; ++i)
        if (draft[i] == eos) { // nothing is committed past an accepted eos, matched or not
            plan.kept = i + 1;
            plan.eos = true;
            break;
        }
    if (!plan.eos) {
        plan.bonus = choice[plan.kept];
        plan.row = plan.kept - 1;
        if (plan.bonus == eos) plan.eos = true;
        if (cap > 0 && emitted + plan.kept + 1 > cap) {
            plan.bonus = -1;
            plan.row = -1;
        }
    }
    return plan;
}

// ======================================================================
// Anchor-inclusive rounds: plain values that say what a round starts from,
// what it may propose, and what its verdict means. The model is touched only
// through WindowRollback above. This is the shape of the official DFly serving
// procedure (SGLang hy4_flash_squash: dfly_worker_v2.py, hunyuan_v4_flash_dfly.py).
//
//   window row   0         1 .. n              positions P .. P+n
//   token        anchor    draft[0] .. draft[n-1]
//   choice[j]    the target's greedy pick of row j, for position P+j+1
//   accepted     draft[j] == choice[j], for a leading run of `correct` drafts
//
// A round's bonus token is emitted, not evaluated: it is the anchor of the
// next round.
//   before   history holds P evaluated rows. Pending names the anchor, which
//            belongs at position P and is already emitted (`emitted` counts it).
//            The drafter reads row P-1: the final-normed hidden and the sparse
//            selection of the row whose pick became the anchor.
//   open     open_round(): no round when the anchor is the final token (eos, or
//            the output budget is full). Nothing is proposed or evaluated then.
//   verify   one window of start.rows rows (eval_batch with the layer-major taps
//            of WindowRollback), then choice[0..start.drafts].
//   plan     plan_round(): the verdict. guard.commit(plan.keep) keeps window rows
//            0..keep-1. Rows keep..n were evaluated and do not count: subtract
//            their routes (the layer-major journal holds start.rows entries per
//            MoE layer, row 0 first).
//   next     the anchor is plan.bonus and the drafter reads window row
//            plan.source_row (== plan.correct): the hidden and the sparse
//            selection of the row whose pick became the bonus. That is row 0
//            after a round that accepted nothing, and the last prompt row before
//            the first round - no round is a special case.
//
// A committed history is serial-equivalent when it holds prompt + emitted - 1
// rows: plain decode never evaluates its final token. The bonus needs no rule,
// no window holds it. Two rounds emit their final token inside the window: a
// full-cap win (every draft fits the budget and is accepted, so there is no
// bonus) and an accepted eos draft. There the last accepted draft is final:
// plan.final_row names its row, plan.keep stops short of it and its routes are
// not counted. It was evaluated once and is not replayed.
//
//   hyv::Pending cur{hyv::argmax(prefill_logits, n), 1};                // emitted
//   for (;;) {
//       const hyv::RoundStart start = hyv::open_round(cur, block, eos_id, cap);
//       if (!start.drafts) break;                                        // start.halt: why
//       int drafts[8], window[9], choice[9], out[9];
//       ... drafts[0..start.drafts) from the drafter ...
//       hyv::window_tokens(window, cur.token, drafts, start.drafts);
//       hyv::WindowRollback guard(layers, count, &history, hyv::kModel, int(history.size()),
//                                 start.rows);
//       ... eval_batch(window, start.rows, true, choice), tap_layer after every row ...
//       const hyv::RoundPlan plan = hyv::plan_round(drafts, start.drafts, choice, eos_id,
//                                                   cur.emitted, cap);
//       guard.commit(plan.keep);
//       for (int row = plan.keep; row <= start.drafts; ++row) ... uncount that row's routes ...;
//       (void)hyv::emitted_tokens(plan, drafts, out);
//       if (plan.stop != hyv::Stop::none) break;
//       cur = hyv::advance(cur, plan);
//   }
//
// A drafter that always fills its block has its drafts past start.drafts ignored.

// Why generation ends: an eos token, or the output budget.
enum class Stop : std::uint8_t { none, eos, budget };

// What a round starts from. The anchor is row 0 of the round's window: emitted,
// not evaluated.
struct Pending {
    int token = -1;         // the anchor
    int64_t emitted = 0;    // tokens emitted so far, the anchor included
};

// What a round may do. drafts is how many tokens to propose and the window holds
// rows of them; both are 0 when the anchor is the final token, and halt says why.
struct RoundStart {
    int drafts = 0;
    int rows = 0;           // drafts + 1 while a round may run
    Stop halt = Stop::none;
};

// Whether a round may run from `pending` with a block of `block` tokens (the
// anchor included), eos the end-of-sequence id (-1: none) and cap the output
// budget (<= 0: none). The anchor is the final token when it is eos or the
// budget is full: no proposal, and no evaluation, as in plain decode.
inline RoundStart open_round(const Pending& pending, int block, int eos, int64_t cap) {
    detail::need(block >= 2, "a draft block holds the anchor and at least one draft");
    detail::need(pending.emitted >= 1, "the pending anchor counts as an emitted token");
    RoundStart start;
    if (eos >= 0 && pending.token == eos) {
        start.halt = Stop::eos;
        return start;
    }
    if (cap > 0 && pending.emitted >= cap) {
        start.halt = Stop::budget;
        return start;
    }
    int64_t drafts = block - 1;
    if (cap > 0) drafts = std::min(drafts, cap - pending.emitted);
    detail::need(drafts >= 1, "a round needs output budget for a draft");
    start.drafts = int(drafts);
    start.rows = start.drafts + 1;
    return start;
}

// One round's verdict over an anchor-inclusive window. Rows are window rows,
// tokens are emitted ids; they are not the same count.
struct RoundPlan {
    int correct = 0;         // accepted drafts: window rows 1..correct matched the target
    int keep = 0;            // rows to commit, the anchor included: the history grows by keep
    int bonus = -1;          // the target's pick of row `correct`: the next anchor. -1 when the
                             // drafts end the output and no token follows them
    int source_row = 0;      // == correct: the window row whose hidden and sparse selection the
                             // next block drafts from
    int evaluated_rows = 0;  // rows the target evaluated: the whole window, drafts + 1
    int emitted_tokens = 0;  // ids the round emits: the accepted drafts, then the bonus if kept
    int final_row = -1;      // window row holding the final emitted token when it is one (a
                             // full-cap win, an accepted eos draft); else -1. keep stops here.
    Stop stop = Stop::none;
};

// draft[0..n): the proposal, choice[0..n]: the target's pick of window row j (row 0
// is the anchor). eos, emitted and cap are as in greedy(); emitted counts the anchor
// and at least one token of budget must remain, which open_round() guarantees. n may be
// 0: a window of the anchor alone is a plain step through the window path.
inline RoundPlan plan_round(const int* draft, int n, const int* choice, int eos, int64_t emitted,
                            int64_t cap) {
    detail::need(n >= 0, "negative draft length");
    detail::need(cap <= 0 || emitted < cap, "a round needs output budget beyond its anchor");
    const GreedyPlan g = greedy(draft, n, choice, eos, emitted, cap);
    RoundPlan plan;
    plan.correct = g.kept;
    plan.bonus = g.bonus;
    plan.source_row = g.kept;
    plan.evaluated_rows = n + 1;
    plan.emitted_tokens = g.kept + (g.bonus >= 0 ? 1 : 0);
    plan.keep = g.kept + 1;   // the anchor's row stays: another token was emitted after it
    if (g.bonus < 0) {        // the drafts end the output: the last accepted one is final
        plan.final_row = g.kept;
        plan.keep = g.kept;
        plan.stop = g.eos ? Stop::eos : Stop::budget;
    } else if (g.eos) {
        plan.stop = Stop::eos;
    }
    return plan;
}

// The next round's start: the bonus is its anchor. A round that did not stop must have
// emitted something, or a loop over rounds would never end.
inline Pending advance(const Pending& pending, const RoundPlan& plan) {
    detail::need(plan.bonus >= 0, "a round that kept no bonus has no next round");
    detail::need(plan.emitted_tokens >= 1, "a round that did not stop emitted nothing");
    return {plan.bonus, pending.emitted + plan.emitted_tokens};
}

// out[0] = anchor, out[1+i] = draft[i].
inline void window_tokens(int* out, int anchor, const int* draft, int n) {
    detail::need(out != nullptr && n >= 0, "null window or negative draft length");
    detail::need(n == 0 || draft != nullptr, "null draft row");
    out[0] = anchor;
    for (int i = 0; i < n; ++i) out[i + 1] = draft[i];
}

// out[0..returned): the ids a round emits, the accepted drafts then the bonus.
inline int emitted_tokens(const RoundPlan& plan, const int* draft, int* out) {
    detail::need(out != nullptr && plan.correct >= 0, "null output or negative accepted length");
    detail::need(plan.correct == 0 || draft != nullptr, "null draft row");
    for (int i = 0; i < plan.correct; ++i) out[i] = draft[i];
    if (plan.bonus >= 0) out[plan.correct] = plan.bonus;
    return plan.emitted_tokens;
}

}  // namespace strata::hy4v
