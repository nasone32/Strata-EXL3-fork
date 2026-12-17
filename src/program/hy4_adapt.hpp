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
}

template <class Entry>
struct LayerRows {
    int layer = 0;
    const Entry* first = nullptr;
};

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

template <class Entry, class Call>
void replay_committed(std::vector<LayerRows<Entry>> journal, int rows, int keep, Call&& call) {
    detail::need(rows >= 1 && keep >= 0 && keep <= rows, "the committed rows of a verify window are out of range");
    std::stable_sort(journal.begin(), journal.end(),
                     [](const LayerRows<Entry>& a, const LayerRows<Entry>& b) { return a.layer < b.layer; });
    for (int row = 0; row < keep; ++row)
        for (const LayerRows<Entry>& layer : journal) call(row, layer.first[row]);
}

template <class Count, class Miss>
void observe_route(int expert, uint8_t tier, uint8_t* seen, Count&& count, Miss&& miss) {
    count(tier, expert);
    if (tier == 0 && !seen[size_t(expert)]) {
        seen[size_t(expert)] = 1;
        miss(expert);
    }
}

template <class Entry, class Count, class Miss>
void observe_row(const Entry& entry, int top, uint8_t* seen, Count&& count, Miss&& miss) {
    for (int i = 0; i < top; ++i)
        observe_route(entry.experts[size_t(i)], entry.tiers[size_t(i)], seen, count, miss);
}

}
