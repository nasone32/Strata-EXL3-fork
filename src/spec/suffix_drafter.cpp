// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)),
      sam_cap_(std::max<size_t>(capacity_tokens * 2 + 16, 2048)) {
    size_t cap = 1;
    while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    hist_.reserve(capacity_tokens);
    sam_.reserve(std::min<size_t>(sam_cap_, 65536));
    sam_.push_back(SamState{0, -1, 0, {}});
    sam_last_ = 0;
}

void SuffixDrafter::reset() {
    hist_.clear();
    std::fill(table_.begin(), table_.end(), Slot{});
    sam_.clear();
    sam_.push_back(SamState{0, -1, 0, {}});
    sam_last_ = 0;
    last_match_ = 0;
}

void SuffixDrafter::sam_extend(int32_t tok, uint32_t pos) {
    if (sam_.size() + 2 > sam_cap_) return;
    const int cur = static_cast<int>(sam_.size());
    sam_.push_back(SamState{sam_[sam_last_].len + 1, 0, pos, {}});
    int p = sam_last_;
    while (p != -1 && sam_[p].find_next(tok) == -1) {
        sam_[p].set_next(tok, cur);
        p = sam_[p].link;
    }
    if (p == -1) {
        sam_[cur].link = 0;
    } else {
        const int q = sam_[p].find_next(tok);
        if (sam_[p].len + 1 == sam_[q].len) {
            sam_[cur].link = q;
        } else {
            const int clone = static_cast<int>(sam_.size());
            SamState cl = sam_[q];
            cl.len = sam_[p].len + 1;
            sam_.push_back(std::move(cl));
            while (p != -1 && sam_[p].find_next(tok) == q) {
                sam_[p].set_next(tok, clone);
                p = sam_[p].link;
            }
            sam_[q].link = sam_[cur].link = clone;
        }
    }
    sam_last_ = cur;
}

bool SuffixDrafter::sam_best_match(size_t cur, int& out_len, size_t& out_end) const {
    // Walk backward from `cur` up to `max_match_` tokens using the SAM built over hist_[0..cur-1]
    // (or the full SAM when cur == hist_.size()-1 and sam_last_ is at cur, where the link of
    // sam_last_ is guaranteed to have end_pos < cur!).
    if (sam_.size() <= 1 || cur < (size_t) min_match_) return false;
    // Direct O(1) check when matching the live history suffix (sam_last_ was just extended at cur):
    if (cur + 1 == hist_.size() && sam_[sam_last_].end_pos == (uint32_t) cur) {
        int st = sam_[sam_last_].link;
        if (st > 0 && sam_[st].end_pos < (uint32_t) cur) {
            const int len = std::min(max_match_, sam_[st].len);
            if (len >= min_match_) {
                out_len = len;
                out_end = sam_[st].end_pos;
                return true;
            }
        }
        return false;
    }
    // General fallback (e.g. propose_after with extra tokens, or after sam_cap_ reached):
    // walk forward from the earliest window start [cur - max_match_ + 1 .. cur] through the SAM.
    const size_t start = (cur + 1 > (size_t) max_match_) ? (cur + 1 - (size_t) max_match_) : 0;
    int st = 0, len = 0;
    for (size_t i = start; i <= cur; ++i) {
        const int32_t tok = hist_[i];
        while (st != -1 && sam_[st].find_next(tok) == -1) {
            st = sam_[st].link;
            if (st != -1) len = sam_[st].len;
        }
        if (st == -1) {
            st = 0;
            len = 0;
        } else {
            st = sam_[st].find_next(tok);
            ++len;
        }
    }
    while (st > 0 && sam_[st].end_pos >= (uint32_t) cur) {
        st = sam_[st].link;
        if (st > 0) len = std::min(len, sam_[st].len);
    }
    if (st > 0 && sam_[st].end_pos < (uint32_t) cur) {
        const int mlen = std::min(max_match_, len);
        if (mlen >= min_match_) {
            out_len = mlen;
            out_end = sam_[st].end_pos;
            return true;
        }
    }
    return false;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        sam_extend(tokens[i], (uint32_t) end);
        if (end < 2) continue;
        Slot* s = find_slot(key_at(end), true);
        if (s == nullptr) continue;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t) end;
        if (s->n < WAYS) ++s->n;
    }
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    size_t best_end = 0;
    int best_len = 0;
    const Slot* s = find_slot(key_at(cur), false);
    if (s != nullptr) {
        for (int w = 0; w < s->n; ++w) {
            const size_t p = s->pos[w];
            if (p >= cur) continue;                             // the current suffix itself
            int len = 0;
            while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
            if (len > best_len) { best_len = len; best_end = p; }   // most recent first, so ties keep the newer
        }
    }
    // Exact Suffix Automaton check: recovers longer matches when common trigrams overflow the
    // 4-way bucket in long (up to 1M-token) contexts; trigram table keeps recency on ties.
    int sam_len = 0;
    size_t sam_end = 0;
    if (sam_best_match(cur, sam_len, sam_end) && sam_len > best_len) {
        best_len = sam_len;
        best_end = sam_end;
    }
    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    // the index holds the history's trigrams only: appended without indexing, the extra tokens just form the suffix
    const size_t n0 = hist_.size();
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose(max_k, out);
    hist_.resize(n0);
    return k;
}

}  // namespace strata::spec
