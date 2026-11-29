// src/program/hy4_adapt.hpp - the routed rows of a speculative verify window, and which of them the
// runtime expert placement of hy4.cpp (--expert-adapt) is allowed to see.
//
// A verify window (hy4_verify.hpp) evaluates [anchor, draft[0..n)] in one eval_batch: `rows` window
// rows, every MoE layer once for all of them.  Serial decode evaluates only the rows that stay - the
// anchor and the accepted drafts - and the placement (its usage counters, its admissions, which
// device holds which expert) has to count exactly those: a rejected draft's routes never happened.
// The placement must not move inside the window either.  The rows of one window are verified
// against one target, so every row has to see the same residency: a CPU-tier row and a device row of
// one expert differ by about 2%, and an expert that moved between two rows of a window would make
// them disagree about the target they are verified against.
//
// The rule the runner follows:
//
//   * inside the window nothing is published and nothing moves; rank() journals every routed row with
//     the tier that served it (hy4.cpp's RouteEntry: layer, experts, tiers), layer-major, row 0 first;
//   * after the rollback (guard.commit(plan.keep)) the committed rows - 0..keep-1, the anchor
//     included - are fed to the placement as the layer calls they stand for: row by row, each row's
//     MoE layers in decoder order, every call doing what a serial layer call does (publish what
//     landed, count the row's routes under the tiers that served them, take its decisions), with no
//     chain and no CPU-tier job of the window in flight;
//   * rows keep..rows-1 are never fed: the rejected drafts, and the final row of a full-cap win or of
//     an accepted eos draft, which was evaluated once and is not kept.
//
// What this does not give is the placement adaptive serial decode passes through.  The rows of a
// window are computed under the placement at the window's start, where serial decode would already
// have withdrawn experts after the anchor row's calls; a later row of the window may then compute an
// expert on a device that serial decode had just moved to the CPU tier.  So the two agree only when
// every round commits its anchor alone (the forced-rejection path).  Even then a fill that is still
// in flight when a round starts separates them: serial decode publishes it at whichever of its calls
// follows the landing, the window stayed frozen and served the route on the CPU tier, and from there
// the two arithmetics diverge.  When every fill has landed before the round starts, the two see the
// same placement at every call - which is what the real runs compare on (docs/HY4_FLASH_EXL3.md).
//
// This header holds the three pieces of that rule that are pure data: grouping the journal by layer
// (layer_rows), the order of the replay (replay_committed) and what one routed row adds up to
// (observe_route, observe_row).  Header-only, C++17, no HIP, OpenMP or model dependency; Entry
// duck-types RouteEntry (layer, experts, tiers).  tests/core/hy4_adapt_test.cpp exercises them on
// synthetic journals with a stand-in placement.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::hy4a {

namespace detail {
inline void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("Hy4 Flash: ") + what);
}
}  // namespace detail

// One MoE layer's rows of a window journal: `rows` entries, window row 0 (the anchor) first.
template <class Entry>
struct LayerRows {
    int layer = 0;             // the decoder layer
    const Entry* first = nullptr;
};

// A verify window's journal, as rank() wrote it (layer-major: a layer's rows back to back, row 0
// first), as one LayerRows per layer in journal order.  Every layer must hold exactly `rows`
// entries: a short or a long group means a row of the window was not journaled, or journaled twice,
// which neither the rollback's route uncounting nor the placement's replay can survive.  Throws
// before any group is returned.
template <class Entry>
std::vector<LayerRows<Entry>> layer_rows(const std::vector<Entry>& log, int rows) {
    detail::need(rows >= 1, "a verify window has no rows");
    std::vector<LayerRows<Entry>> groups;
    for (size_t b = 0; b < log.size();) {
        size_t e = b;
        while (e < log.size() && log[e].layer == log[b].layer) ++e;
        detail::need(e - b == size_t(rows), "the route journal of a verify window is not one entry per row");
        groups.push_back({log[b].layer, log.data() + b});
        b = e;
    }
    return groups;
}

// call(row, entry) for every layer call the committed rows of a verify window stand for: row 0 (the
// anchor) to row keep - 1, each row's layers in decoder order (the lower layer first; journal order
// among equals), the order serial decode makes those calls in.  Rows keep..rows-1 are never passed.
// Nothing is called for keep = 0 or for a journal without layers.
template <class Entry, class Call>
void replay_committed(std::vector<LayerRows<Entry>> journal, int rows, int keep, Call&& call) {
    detail::need(rows >= 1 && keep >= 0 && keep <= rows, "the committed rows of a verify window are out of range");
    std::stable_sort(journal.begin(), journal.end(),
                     [](const LayerRows<Entry>& a, const LayerRows<Entry>& b) { return a.layer < b.layer; });
    for (int row = 0; row < keep; ++row)
        for (const LayerRows<Entry>& layer : journal) call(row, layer.first[row]);
}

// One route as a layer call's observation: counted under `tier` - 0 the CPU tier, 1 the main GPU,
// 2 the peer; the tier that SERVED the route - and a miss when the CPU tier served it, unless this
// row already missed the expert.  `seen` is `experts` bytes, all zero for the row.
template <class Count, class Miss>
void observe_route(int expert, uint8_t tier, uint8_t* seen, Count&& count, Miss&& miss) {
    count(tier, expert);
    if (tier == 0 && !seen[size_t(expert)]) {
        seen[size_t(expert)] = 1;
        miss(expert);
    }
}

// One journaled row: its `top` routes in rank order.
template <class Entry, class Count, class Miss>
void observe_row(const Entry& entry, int top, uint8_t* seen, Count&& count, Miss&& miss) {
    for (int i = 0; i < top; ++i)
        observe_route(entry.experts[size_t(i)], entry.tiers[size_t(i)], seen, count, miss);
}

}  // namespace strata::hy4a
