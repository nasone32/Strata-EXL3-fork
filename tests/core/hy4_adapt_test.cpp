// tests/core/hy4_adapt_test.cpp - src/program/hy4_adapt.hpp: which routed rows of a speculative verify
// window reach the runtime expert placement, in which order, and what each of them adds up to.
//
// The header is pure data over a window's journal, so the test needs no model and no GPU.
//   * layer_rows: a journal groups into one span per MoE layer holding exactly the window's rows; a
//     short, a long or a split layer is refused before anything is returned; the journal's own layer
//     order is kept.
//   * replay_committed: exactly rows 0..keep-1 are fed, once each, row after row, every row's layers
//     in decoder order whatever the journal's order; a keep past the window is refused; through the
//     real plan_round() of hy4_verify.hpp the rows fed are the committed ones in every verdict -
//     nothing accepted, a partial window, a fully accepted one with its bonus, a full-cap win, an
//     accepted eos draft and a bonus that is eos - and the final row of a full-cap win or of an
//     accepted eos draft, evaluated once and not kept, is never fed.
//   * observe_row: every route counts once under the tier that served it, and a row's misses are the
//     experts the CPU tier served, first seen first.
//   * a stand-in placement fed two ways over one committed token stream - the serial layer calls, and
//     rounds run as the runner runs them: what landed is published at the round's start, the window
//     journals all of its rows under that one placement, and the committed rows are replayed through
//     the header - with fills that land on a fixed schedule.  With every round committing its anchor
//     alone (the forced-rejection shape) the two end in the same placement whatever the discarded rows
//     routed through: usage, every layer's call count, what each device holds, the fill counters and
//     every decision.  The routes per tier agree as well when no fill is in flight when a round
//     starts; with one still on its way the window served a route on the CPU tier that serial's later
//     call had on a device, and the journal's tier is the one counted.  With longer commits the usage
//     and the call counts still equal serial's, and two speculative runs whose discarded rows route to
//     different experts end in identical states.  Two mutants show the checks have teeth: a driver
//     that feeds the discarded rows ends elsewhere, and so does one that feeds committed rows layer
//     by layer instead of row by row.
//
// The stand-in follows the runner's rule in miniature (hy4.cpp's adapt_step and plan_swaps: a miss
// with min_usage counts takes a free slot, the main device's first; every `every` calls the hottest
// non-residents replace the coldest residents by `margin` and the usage ages).  It is not that code,
// and nothing here says the runner's placement is right.  What the test covers of the runner is the
// header, which is what decides what reaches the placement, and that the freeze itself leaves alone:
// that a window sees one placement is hy4.cpp's (the window_ flag and its journal-tier check).
#include "../../src/program/hy4_adapt.hpp"
#include "../../src/program/hy4_verify.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hya = strata::hy4a;
namespace hyv = strata::hy4v;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %-88s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// True when `fn` throws an exception whose message holds `message`.
template <class Fn>
bool refuses(Fn&& fn, const char* message) {
    try {
        fn();
    } catch (const std::exception& e) {
        return std::strstr(e.what(), message) != nullptr;
    }
    return false;
}

constexpr int kTop = 4;         // routes a row (hy4.cpp: Top = 16)
constexpr int kExperts = 24;    // experts a layer (512)
constexpr int kEos = 7;         // the end-of-sequence token id of the toy
constexpr int kMaxRows = 8;     // window rows: the anchor and up to seven drafts

// The MoE layers by decoder index, as the journal names them.  Layer 0 is dense in hy4.cpp and so
// are a few more here, so a layer's index among the MoE layers is not its decoder index.
constexpr int kMoE[] = {1, 3, 4, 7, 9, 10};
constexpr int kLayers = int(std::size(kMoE));

// A journal entry with hy4.cpp's RouteEntry members: the picks of one rank() call and the tier that
// served each (0 the CPU tier, 1 the main GPU, 2 the peer).
struct Entry {
    int layer = 0;
    std::array<int, kTop> experts{};
    std::array<uint8_t, kTop> tiers{};
};

// A journal of `rows` rows over every MoE layer, written layer-major as rank() writes it; the
// layers come in `order` (indices into kMoE) and entry.experts[0] is the row's tag.
std::vector<Entry> journal(int rows, const int* order, int tag_base) {
    std::vector<Entry> log;
    for (int g = 0; g < kLayers; ++g)
        for (int row = 0; row < rows; ++row) {
            Entry e;
            e.layer = kMoE[order[g]];
            e.experts[size_t(row % kTop)] = tag_base * 100 + row;   // a tag the test can read back
            log.push_back(e);
        }
    return log;
}

int tag_of(const Entry& e) {
    for (int i = 0; i < kTop; ++i)
        if (e.experts[size_t(i)] >= 100) return e.experts[size_t(i)];
    return -1;
}

void test_layer_rows() {
    std::printf("layer_rows: the journal as rank() writes it\n");
    const int ascending[kLayers] = {0, 1, 2, 3, 4, 5};
    const auto log = journal(5, ascending, 1);
    const auto groups = hya::layer_rows(log, 5);
    bool same = groups.size() == size_t(kLayers);
    for (size_t g = 0; same && g < groups.size(); ++g) {
        same = groups[g].layer == kMoE[g] && groups[g].first == log.data() + 5 * g;
        for (int row = 0; same && row < 5; ++row) same = tag_of(groups[g].first[row]) == 100 + row;
    }
    check(same, "one span per MoE layer, in journal order, each its layer's rows from row 0");
    check(hya::layer_rows(std::vector<Entry>{}, 3).empty(), "an empty journal has no layer");

    std::vector<Entry> short_log = log;
    short_log.pop_back();
    check(refuses([&] { (void)hya::layer_rows(short_log, 5); }, "the route journal of a verify window is not one entry per row"),
          "a layer one row short is refused, naming the journal");
    std::vector<Entry> long_log = log;
    long_log.push_back(log.back());
    check(refuses([&] { (void)hya::layer_rows(long_log, 5); }, "not one entry per row"), "a layer one row long is refused");
    std::vector<Entry> split_log = log;
    std::rotate(split_log.begin(), split_log.begin() + 2, split_log.end());   // layer 10's rows now wrap around
    check(refuses([&] { (void)hya::layer_rows(split_log, 5); }, "not one entry per row"),
          "a layer's rows split over two groups are refused");
    check(refuses([&] { (void)hya::layer_rows(log, 0); }, "a verify window has no rows"), "a window without rows is refused");
    check(refuses([&] { (void)hya::layer_rows(log, 1); }, "not one entry per row"),
          "a row count that is not the journal's is refused");

    // The grouping keeps the journal's order: the decoder order is the replay's business.
    const int scrambled[kLayers] = {4, 0, 5, 2, 1, 3};
    const auto other_groups = hya::layer_rows(journal(2, scrambled, 1), 2);
    bool order = other_groups.size() == size_t(kLayers);
    for (size_t g = 0; order && g < other_groups.size(); ++g) order = other_groups[g].layer == kMoE[scrambled[g]];
    check(order, "a journal whose layers are not in decoder order groups in its own order");
}

void test_replay_order() {
    std::printf("replay_committed: which rows, in which order\n");
    const int scrambled[kLayers] = {4, 0, 5, 2, 1, 3};
    bool same = true, row_index = true;
    for (int rows = 1; rows <= kMaxRows; ++rows)
        for (int keep = 0; keep <= rows; ++keep) {
            const auto log = journal(rows, scrambled, 1);
            const auto groups = hya::layer_rows(log, rows);
            std::vector<int> visits(size_t(kLayers) * rows, 0);
            std::vector<std::pair<int, int>> fed;   // (the layer's index among the MoE layers, the row)
            const auto call = [&](int row, const Entry& e) {
                const int moi = int(std::find(kMoE, kMoE + kLayers, e.layer) - kMoE);
                fed.emplace_back(moi, tag_of(e) - 100);
                row_index &= row == tag_of(e) - 100;
                ++visits[size_t(moi) * rows + row];
            };
            hya::replay_committed(groups, rows, keep, call);
            std::vector<std::pair<int, int>> want;
            for (int row = 0; row < keep; ++row)
                for (int moi = 0; moi < kLayers; ++moi) want.emplace_back(moi, row);
            bool once = true;
            for (int moi = 0; moi < kLayers; ++moi)
                for (int row = 0; row < rows; ++row) once &= visits[size_t(moi) * rows + row] == (row < keep ? 1 : 0);
            same &= fed == want && once;
        }
    check(same && row_index,
          "rows 0..keep-1 are fed once each, row by row, a row's layers in decoder order (rows 1..8, keep 0..rows)");

    const auto groups = hya::layer_rows(journal(3, scrambled, 1), 3);
    auto counting = [n = 0](int, const Entry&) mutable { ++n; };
    check(refuses([&] { hya::replay_committed(groups, 3, 4, counting); }, "out of range"),
          "a keep past the window is refused");
    check(refuses([&] { hya::replay_committed(groups, 3, -1, counting); }, "out of range"), "a negative keep is refused");
    int called = 0;
    const auto tally = [&](int, const Entry&) { ++called; };
    hya::replay_committed(groups, 3, 0, tally);
    hya::replay_committed(std::vector<hya::LayerRows<Entry>>{}, 3, 3, tally);
    check(called == 0, "nothing is fed for keep 0 or for a journal without layers");
}

void test_verdicts() {
    std::printf("the rows of every verdict, through hy4v::plan_round\n");
    struct Shape {
        const char* name;
        int drafts, accepted, keep;     // accepted before the terminal rules; keep: the rows committed
        bool cap_win = false, eos_draft = false, bonus_eos = false;
    };
    const Shape shapes[] = {
        {"nothing accepted: the anchor alone", 3, 0, 1},
        {"a partial window", 5, 2, 3},
        {"one of one accepted, the bonus kept", 1, 1, 2},
        {"all accepted, the bonus kept", 7, 7, 8},
        {"a full-cap win: the last accepted row is final", 3, 3, 3, true},
        {"an accepted eos draft: its row is final", 4, 2, 2, false, true},
        {"a bonus that is eos is kept in the history", 4, 2, 3, false, false, true},
    };
    bool all = true;
    for (const Shape& s : shapes) {
        const int rows = s.drafts + 1;
        int draft[kMaxRows + 1] = {}, choice[kMaxRows + 1] = {};
        for (int i = 0; i < s.drafts; ++i) {
            draft[i] = 20 + i;
            choice[i] = 999;                       // the target's pick differs: a mismatch
        }
        for (int i = 0; i < s.accepted; ++i) choice[i] = draft[i];
        if (s.eos_draft) draft[s.accepted - 1] = choice[s.accepted - 1] = kEos;
        if (s.bonus_eos) choice[s.accepted] = kEos;
        // emitted counts the anchor; a cap of 1 + drafts leaves no room for a bonus after every draft.
        const int64_t cap = s.cap_win ? 1 + s.drafts : 0;
        const hyv::RoundPlan plan = hyv::plan_round(draft, s.drafts, choice, kEos, 1, cap);
        std::vector<int> fed;
        const auto feed = [&](int row, const Entry&) { fed.push_back(row); };
        hya::replay_committed(hya::layer_rows(journal(rows, kMoE, 1), rows), rows, plan.keep, feed);
        std::vector<int> want;
        for (int row = 0; row < s.keep; ++row)
            for (int g = 0; g < kLayers; ++g) want.push_back(row);
        const bool ok = plan.keep == s.keep && plan.keep <= rows && fed == want;
        std::printf("  %-62s keep %d of %d rows, %zu layer calls\n", s.name, plan.keep, rows, fed.size());
        all &= ok;
    }
    check(all, "every verdict feeds exactly its committed rows, the anchor included, a final unretained row not");
}

void test_observe() {
    std::printf("observe_row: what one journaled row adds up to\n");
    Entry e;
    e.experts = {3, 5, 3, 9};
    e.tiers = {0, 1, 0, 0};                        // a CPU-tier route repeated, a device route between
    uint8_t seen[kExperts] = {};
    std::vector<std::pair<int, int>> counted;
    std::vector<int> misses;
    const auto count = [&](uint8_t tier, int expert) { counted.emplace_back(tier, expert); };
    const auto miss = [&](int expert) { misses.push_back(expert); };
    hya::observe_row(e, kTop, seen, count, miss);
    const std::vector<std::pair<int, int>> want_counted{{0, 3}, {1, 5}, {0, 3}, {0, 9}};
    check(counted == want_counted, "every route counts once under the tier that served it, in rank order");
    check(misses == std::vector<int>({3, 9}), "the misses are the CPU tier's experts, first seen first, once each");
    bool marks = true;
    for (int x = 0; x < kExperts; ++x) marks &= seen[size_t(x)] == (x == 3 || x == 9 ? 1 : 0);
    check(marks, "`seen` marks exactly the experts the row missed");
    misses.clear();
    hya::observe_row(e, kTop, seen, count, miss);
    check(misses.empty(), "through the same `seen` again nothing is a miss: it is one row's scratch");

    Entry resident;
    resident.experts = {3, 5, 3, 9};
    resident.tiers = {1, 2, 1, 2};
    uint8_t fresh[kExperts] = {};
    misses.clear();
    hya::observe_row(resident, kTop, fresh, count, miss);
    bool none = misses.empty();
    for (uint8_t m : fresh) none &= m == 0;
    check(none, "a row the devices served has no miss and marks nothing");

    uint8_t live[kExperts] = {};
    int routes = 0;
    misses.clear();
    for (int i = 0; i < kTop; ++i)
        hya::observe_route(e.experts[size_t(i)], e.tiers[size_t(i)], live, [&](uint8_t, int) { ++routes; }, miss);
    check(routes == kTop && misses == std::vector<int>({3, 9}),
          "observe_route, one route at a time as a live call uses it, adds up to the same");
}

// ---- a stand-in for the runtime placement ----

struct Rng {
    uint64_t s = 0;
    uint64_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return s >> 24;
    }
    int below(int n) { return int(next() % uint64_t(n)); }
};

// The toy target's routes: a function of the layer, the position and the token only, skewed so that
// some experts are hot.  (In the runner a row's routes also depend on the placement, through the two
// tiers' arithmetic.  Here they do not, which is what lets one committed token stream feed both ways.)
void routes(int moi, int pos, int token, int out[kTop]) {
    uint64_t h = (uint64_t(moi) + 1) * 0x9E3779B97F4A7C15ull ^ uint64_t(pos) * 0xBF58476D1CE4E5B9ull ^
                 uint64_t(token + 1) * 0x94D049BB133111EBull;
    for (int i = 0; i < kTop; ++i) {
        h = h * 6364136223846793005ull + 1442695040888963407ull;
        const int a = int((h >> 20) % kExperts), b = int((h >> 45) % kExperts);
        out[i] = std::min(a, b);                   // low ids are hot
    }
}

struct Toy {
    struct Params {
        int devices = 2, slots = 3, ring = 2, latency = 2, every = 4, max_swaps = 2;
        float min_usage = 2.f, margin = 1.5f, decay = 0.7f;
    };
    explicit Toy(const Params& p) : par(p) {
        usage.assign(size_t(kLayers) * kExperts, 0.f);
        incoming.assign(size_t(kLayers) * kExperts, 0);
        tier.assign(size_t(kLayers) * kExperts, 0);
        windows.assign(size_t(kLayers), 0);
        for (auto& d : held) d.assign(size_t(kLayers) * size_t(p.slots), -1);
    }
    const Params par;
    std::vector<float> usage;               // [MoE index][expert]
    std::vector<uint8_t> incoming, tier;    // [MoE index][expert]
    std::vector<uint64_t> windows;          // [MoE index]: the layer calls seen
    std::array<std::vector<int>, 2> held;   // [device][MoE index][slot]: the expert a slot holds or is receiving
    struct Fill { int device, moi, slot, expert, at; };
    std::vector<Fill> flight;               // in flight, the oldest first; lands at call `at`
    uint64_t calls = 0, compulsory = 0, swaps = 0, published = 0, rounds = 0;
    std::array<std::array<uint64_t, 3>, 2> counted{};
    std::vector<std::string> decisions;

    size_t at(int moi, int expert) const { return size_t(moi) * kExperts + size_t(expert); }
    int slot(int device, int moi, int s) const { return held[size_t(device)][size_t(moi) * size_t(par.slots) + size_t(s)]; }
    int& slot(int device, int moi, int s) { return held[size_t(device)][size_t(moi) * size_t(par.slots) + size_t(s)]; }
    int free_slot(int device, int moi) const {
        for (int s = 0; s < par.slots; ++s)
            if (slot(device, moi, s) < 0) return s;
        return -1;
    }
    int ring_use(int device) const {
        return int(std::count_if(flight.begin(), flight.end(), [&](const Fill& f) { return f.device == device; }));
    }

    // The fills whose copy landed are resident from here on: the safe point at a call's start.
    void publish_landed() {
        size_t k = 0;
        while (k < flight.size() && flight[k].at <= int(calls)) {
            const Fill f = flight[k];
            tier[at(f.moi, f.expert)] = uint8_t(f.device + 1);
            incoming[at(f.moi, f.expert)] = 0;
            ++published;
            ++k;
        }
        flight.erase(flight.begin(), flight.begin() + ptrdiff_t(k));
    }
    // The end of a run: everything lands.
    void land() {
        calls += uint64_t(par.latency + 1);
        publish_landed();
    }
    void submit(int device, int moi, int s, int expert) {
        flight.push_back({device, moi, s, expert, int(calls) + par.latency});
        incoming[at(moi, expert)] = 1;
        slot(device, moi, s) = expert;
    }
    void plan_swaps(int moi) {
        std::vector<std::pair<float, int>> candidates;
        for (int e = 0; e < kExperts; ++e)
            if (!tier[at(moi, e)] && !incoming[at(moi, e)] && usage[at(moi, e)] >= par.min_usage)
                candidates.emplace_back(usage[at(moi, e)], e);
        std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        struct Victim { float usage; int expert, slot; };
        std::array<std::vector<Victim>, 2> victims;
        for (int d = 0; d < par.devices; ++d)
            for (int e = 0; e < kExperts; ++e)
                if (tier[at(moi, e)] == d + 1)
                    for (int s = 0; s < par.slots; ++s)
                        if (slot(d, moi, s) == e) victims[size_t(d)].push_back({usage[at(moi, e)], e, s});
        for (auto& v : victims)
            std::sort(v.begin(), v.end(), [](const Victim& a, const Victim& b) {
                return a.usage != b.usage ? a.usage < b.usage : a.expert < b.expert;
            });
        std::array<size_t, 2> taken{};
        int did = 0;
        for (const auto& [heat, e] : candidates) {
            if (did >= par.max_swaps) break;
            int best = -1;
            for (int d = 0; d < par.devices; ++d) {
                if (taken[size_t(d)] >= victims[size_t(d)].size() || ring_use(d) == par.ring) continue;
                if (best < 0 || victims[size_t(d)][taken[size_t(d)]].usage < victims[size_t(best)][taken[size_t(best)]].usage)
                    best = d;
            }
            if (best < 0) break;
            const Victim& victim = victims[size_t(best)][taken[size_t(best)]];
            if (heat < victim.usage + par.margin) break;   // the hottest no longer beats the coldest: none does
            slot(best, moi, victim.slot) = -1;
            tier[at(moi, victim.expert)] = 0;
            submit(best, moi, victim.slot, e);
            ++taken[size_t(best)];
            ++did;
            ++swaps;
            decisions.push_back("replace " + std::to_string(moi) + " dev " + std::to_string(best) + " slot " +
                                std::to_string(victim.slot) + " expert " + std::to_string(e) + " for " +
                                std::to_string(victim.expert));
        }
        ++rounds;
    }
    void step(int moi, const std::vector<int>& misses) {
        for (const int e : misses) {
            // Resident now (a journaled miss whose fill landed since), on its way, or routed too little.
            if (tier[at(moi, e)] || incoming[at(moi, e)] || usage[at(moi, e)] < par.min_usage) continue;
            for (int d = 0; d < par.devices; ++d) {
                if (ring_use(d) == par.ring) continue;
                const int s = free_slot(d, moi);
                if (s < 0) continue;
                submit(d, moi, s, e);
                ++compulsory;
                decisions.push_back("fill " + std::to_string(moi) + " dev " + std::to_string(d) + " slot " +
                                    std::to_string(s) + " expert " + std::to_string(e));
                break;
            }
        }
        ++windows[size_t(moi)];
        if (windows[size_t(moi)] % uint64_t(par.every) == 0) {
            plan_swaps(moi);
            for (int e = 0; e < kExperts; ++e) usage[at(moi, e)] *= par.decay;
        }
    }
    // One layer call: what a serial call does outside a window and what a replayed committed row does.
    void call(int moi, const std::array<int, kTop>& experts, const std::array<uint8_t, kTop>& served) {
        publish_landed();
        Entry entry;
        entry.layer = kMoE[moi];
        entry.experts = experts;
        entry.tiers = served;
        uint8_t seen[kExperts] = {};
        std::vector<int> misses;
        hya::observe_row(entry, kTop, seen,
                         [&](uint8_t t, int e) { usage[at(moi, e)] += 1.f; ++counted[1][t]; },
                         [&](int e) { misses.push_back(e); });
        step(moi, misses);
        ++calls;
    }
    // A live row of a serial call: the tier is read at the call.
    void live(int moi, int pos, int token) {
        int out[kTop];
        routes(moi, pos, token, out);
        std::array<int, kTop> experts;
        std::array<uint8_t, kTop> served;
        for (int i = 0; i < kTop; ++i) {
            experts[size_t(i)] = out[i];
            served[size_t(i)] = tier[at(moi, out[i])];
        }
        call(moi, experts, served);
    }
    // An expert is held by at most one device, exactly when the tier table says so unless its fill is
    // still on its way, and every fill submitted is in flight or published.
    bool consistent() const {
        for (int moi = 0; moi < kLayers; ++moi)
            for (int e = 0; e < kExperts; ++e) {
                int owners = 0;
                for (int d = 0; d < par.devices; ++d)
                    for (int s = 0; s < par.slots; ++s) owners += slot(d, moi, s) == e;
                const int in_flight = int(std::count_if(flight.begin(), flight.end(),
                                                        [&](const Fill& f) { return f.moi == moi && f.expert == e; }));
                if (owners > 1 || in_flight > 1) return false;
                if (tier[at(moi, e)])
                    { if (owners != 1 || incoming[at(moi, e)] || in_flight) return false; }
                else if (owners != in_flight || incoming[at(moi, e)] != uint8_t(in_flight ? 1 : 0))
                    return false;
            }
        return published + uint64_t(flight.size()) == compulsory + swaps;
    }
};

// Everything but `counted`, the routes per tier: which tier served a route is the one thing a
// window and a serial call may honestly disagree on (a fill still in flight when a round starts).
bool same_placement(const Toy& a, const Toy& b) {
    return a.usage == b.usage && a.windows == b.windows && a.tier == b.tier && a.incoming == b.incoming &&
           a.held == b.held && a.calls == b.calls && a.compulsory == b.compulsory && a.swaps == b.swaps &&
           a.published == b.published && a.rounds == b.rounds && a.decisions == b.decisions;
}

bool same_state(const Toy& a, const Toy& b) { return same_placement(a, b) && a.counted == b.counted; }

// ---- one committed token stream, and the rounds it was committed in ----

struct Round {
    int pos0 = 0, rows = 0, keep = 0;   // keep: rows committed, the anchor's row 0 included
    std::vector<int> window;            // rows tokens: [0, keep) committed, the rest discarded drafts
};

// `count` rounds from position `pos0`.  A seed fixes the rounds' shapes and their committed tokens;
// `discarded` fixes only what the discarded rows route through.  With `anchor_alone` every round
// commits its anchor and nothing else, the forced-rejection shape; otherwise the verdicts mix nothing
// accepted, partial and full windows, full-cap wins, accepted eos drafts and a bonus that is eos.
std::vector<Round> make_stream(uint64_t seed, uint64_t discarded, int count, int pos0, bool anchor_alone) {
    Rng committed{seed * 7919 + 13}, shape{seed * 104729 + 7}, draft_tokens{discarded * 15485863 + 3};
    std::vector<Round> rounds;
    int pos = pos0;
    for (int r = 0; r < count; ++r) {
        const int drafts = 1 + shape.below(kMaxRows - 1);   // 1..7 drafts, so 2..8 rows
        int accepted = 0, kind = 0;
        int64_t cap = 0;
        if (!anchor_alone) {
            kind = shape.below(8);
            accepted = kind == 0 ? 0 : kind <= 3 ? 1 + shape.below(drafts) : drafts;
            if (kind == 5) cap = 1 + drafts;                 // every draft fits, a bonus does not
            if (kind == 6) accepted = 1 + shape.below(drafts);
            if (kind == 7) accepted = shape.below(drafts);
        }
        int draft[kMaxRows + 1] = {}, choice[kMaxRows + 1] = {};
        for (int i = 0; i < drafts; ++i) {
            draft[i] = 20 + i;
            choice[i] = 999;                                 // the target's pick differs: a mismatch
        }
        for (int i = 0; i < accepted; ++i) choice[i] = draft[i];
        if (kind == 6) draft[accepted - 1] = choice[accepted - 1] = kEos;
        if (kind == 7) choice[accepted] = kEos;
        const hyv::RoundPlan plan = hyv::plan_round(draft, drafts, choice, kEos, 1, cap);
        if (plan.keep < 1) continue;                         // cannot happen: a round that does not stop emits
        Round round;
        round.pos0 = pos;
        round.rows = drafts + 1;
        round.keep = plan.keep;
        for (int t = 0; t < round.rows; ++t)
            round.window.push_back(t < plan.keep ? int(committed.next() % 1000) : int(draft_tokens.next() % 1000));
        pos += plan.keep;
        rounds.push_back(round);
    }
    return rounds;
}

// Serial decode: every committed row's layer calls, row by row.
void serial(Toy& toy, const std::vector<Round>& stream) {
    for (const Round& r : stream)
        for (int t = 0; t < r.keep; ++t)
            for (int moi = 0; moi < kLayers; ++moi) toy.live(moi, r.pos0 + t, r.window[size_t(t)]);
}

// Speculative decode, as the runner runs a round: the fills that landed are published at the round's
// start, nothing is published inside the window, and every row is journaled with the tier it has
// under that one placement; the committed rows are then fed through the header, each call publishing
// what landed since.  `all_rows` is the mutant that feeds the discarded rows too, `layer_major` the
// one that feeds committed rows layer by layer.
void spec(Toy& toy, const std::vector<Round>& stream, bool all_rows = false, bool layer_major = false) {
    for (const Round& r : stream) {
        toy.publish_landed();   // the round's safe point, before the window
        std::vector<Entry> log;
        for (int moi = 0; moi < kLayers; ++moi)
            for (int t = 0; t < r.rows; ++t) {
                int out[kTop];
                routes(moi, r.pos0 + t, r.window[size_t(t)], out);
                Entry e;
                e.layer = kMoE[moi];
                for (int i = 0; i < kTop; ++i) {
                    e.experts[size_t(i)] = out[i];
                    e.tiers[size_t(i)] = toy.tier[toy.at(moi, out[i])];
                }
                log.push_back(e);
            }
        const auto groups = hya::layer_rows(log, r.rows);
        const int keep = all_rows ? r.rows : r.keep;
        const auto feed = [&](const Entry& e) {
            toy.call(int(std::find(kMoE, kMoE + kLayers, e.layer) - kMoE), e.experts, e.tiers);
        };
        if (layer_major)
            for (const auto& g : groups)
                for (int t = 0; t < keep; ++t) feed(g.first[t]);
        else
            hya::replay_committed(groups, r.rows, keep, [&](int, const Entry& e) { feed(e); });
    }
}

void test_placement() {
    std::printf("the stand-in placement: serial layer calls against journaled windows\n");
    // Every round commits its anchor alone (the forced-rejection shape): the committed rows are
    // serial's rows.  Whatever the discarded rows routed through, and whatever the landing schedule,
    // the placement the two feedings end in is the same - usage, call counts, residency, the fill
    // counters and every decision.
    bool placement_same = true, consistent = true, churn = true, served_differs = false;
    int runs = 0, quick_runs = 0;   // every run, and those with no fill in flight at a round's start
    bool quick = true;
    for (uint64_t seed = 0; seed < 12; ++seed)
        for (int latency : {1, 2, 5})
            for (int devices : {1, 2}) {
                ++runs;
                Toy::Params p;
                p.latency = latency;
                p.devices = devices;
                Toy a(p), b(p);
                const auto stream = make_stream(seed, seed + 100, 30, 40, true);
                serial(a, stream);
                spec(b, stream);
                a.land();
                b.land();
                placement_same &= same_placement(a, b);
                consistent &= a.consistent() && b.consistent();
                churn &= a.compulsory == uint64_t(kLayers * p.slots * devices) && a.swaps >= 10;
                // latency 1: every fill has landed before a round starts, so the window served every
                // route the way serial's call did, and the routes per tier agree too.
                if (latency == 1) {
                    quick &= same_state(a, b);
                    ++quick_runs;
                } else {
                    served_differs |= !same_state(a, b);
                }
            }
    char line[200];
    std::snprintf(line, sizeof line,
                  "%d runs, 12 seeds x 3 landing latencies x 1 and 2 devices: usage, call counts, residency, fill "
                  "counters and every decision are serial's", runs);
    check(placement_same, line);
    std::snprintf(line, sizeof line,
                  "in the %d of them where no fill is in flight when a round starts, the routes per tier agree too",
                  quick_runs);
    check(runs == 72 && quick_runs == 24 && quick, line);
    check(served_differs,
          "the limit, seen: a fill still in flight at a round's start leaves a route to the CPU tier in the "
          "window that serial's call had on a device, and the journal's tier is the one counted");
    check(churn, "every one of those runs filled all its slots and replaced at least ten experts");
    check(consistent, "in every run each expert had at most one owner, the tier table agreed, the fills add up");

    // Longer commits: the usage and the call counts depend on the committed rows alone, and nothing
    // else depends on what the discarded rows routed through.
    bool usage_same = true, independent = true, shapes = false;
    runs = 0;
    for (uint64_t seed = 0; seed < 12; ++seed)
        for (int latency : {1, 3}) {
            Toy::Params p;
            p.latency = latency;
            Toy a(p), b(p), c(p);
            const auto stream = make_stream(seed, 1000 + seed, 30, 40, false);
            serial(a, stream);
            spec(b, stream);
            spec(c, make_stream(seed, 5000 + seed, 30, 40, false));   // the same shapes and committed rows
            a.land();
            b.land();
            c.land();
            usage_same &= a.usage == b.usage && a.windows == b.windows;
            independent &= same_state(b, c);
            consistent &= a.consistent() && b.consistent() && c.consistent();
            for (const Round& r : stream) shapes |= r.keep > 1 && r.keep < r.rows;
            ++runs;
        }
    std::snprintf(line, sizeof line,
                  "%d runs with windows of 2..8 rows: usage and call counts equal serial's wherever the committed "
                  "rows agree", runs);
    check(usage_same, line);
    check(shapes, "those runs did commit several rows of a window and discard others");
    std::snprintf(line, sizeof line,
                  "%d pairs of speculative runs whose discarded rows route to other experts: the whole state is the same",
                  runs);
    check(independent, line);
    check(consistent, "in every one of those runs ownership and the fill counts were consistent");

    // Teeth: the two ways of getting this wrong are seen.
    bool fed_discarded = false;
    int order_seen = 0;
    runs = 0;
    for (uint64_t seed = 0; seed < 12; ++seed)
        for (int latency : {2, 3}) {
            Toy::Params p;
            p.latency = latency;
            Toy b(p), wrong(p), by_layer(p);
            const auto stream = make_stream(seed, 1000 + seed, 30, 40, false);
            spec(b, stream);
            spec(wrong, stream, true);
            spec(by_layer, stream, false, true);
            b.land();
            wrong.land();
            by_layer.land();
            fed_discarded |= !same_state(b, wrong);
            order_seen += !same_state(b, by_layer);
            ++runs;
        }
    check(fed_discarded, "teeth: a driver that feeds the discarded rows ends in another state");
    std::snprintf(line, sizeof line,
                  "teeth: feeding committed rows layer by layer is another placement in %d of %d runs", order_seen, runs);
    check(order_seen > 0, line);
}

}  // namespace

int main() {
    test_layer_rows();
    test_replay_order();
    test_verdicts();
    test_observe();
    test_placement();
    std::printf(g_fail ? "hy4_adapt_test: %d FAILED\n" : "hy4_adapt_test: all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
