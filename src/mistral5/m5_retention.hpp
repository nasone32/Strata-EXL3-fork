#pragma once

#include <algorithm>

namespace strata::mistral5 {
template<class Entry, class Checkpoint>
bool holds_checkpoint(const Entry& entry, const Checkpoint& c) {
    return std::any_of(entry.checks.begin(), entry.checks.end(), [&](const auto& k) {
        return k.ids == c.ids && k.imgs == c.imgs && (!c.mtp_valid || k.mtp_valid) &&
               (!c.pinned || k.pinned);
    });
}

template<class Entry>
bool supersedes_snapshot(const Entry& next, const Entry& old) {

    auto deepest = old.checks.end();
    for (auto it = old.checks.begin(); it != old.checks.end(); ++it) {
        if (it->pinned && !holds_checkpoint(next, *it)) return false;
        if (it->ids.empty() || it->ids.size() >= old.ids.size()) continue;
        if (deepest == old.checks.end() || it->ids.size() > deepest->ids.size()) deepest = it;
    }
    return deepest != old.checks.end() && holds_checkpoint(next, *deepest);
}
}
