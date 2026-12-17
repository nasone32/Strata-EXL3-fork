#pragma once

#include "strata/spec/suffix_drafter.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace strata::spec {

class DraftSource {
public:
    virtual ~DraftSource() = default;
    virtual const char* name() const = 0;
    virtual void reset() {}
    virtual void append(const int32_t* tokens, size_t n) { (void) tokens; (void) n; }
    virtual int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) = 0;
};

class PromptLookupSource final : public DraftSource {
public:
    explicit PromptLookupSource(SuffixDrafter& d) : d_(d) {}
    const char* name() const override { return "prompt-lookup"; }
    void reset() override { d_.reset(); }
    void append(const int32_t* tokens, size_t n) override { d_.append(tokens, n); }
    int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) override {
        n_pending = n_pending < n_tail ? n_pending : n_tail;
        const int k = d_.propose_after(tail + (n_tail - n_pending), n_pending, max_k, out);
        *match = k > 0 ? d_.last_match() : 0;
        return k;
    }

private:
    SuffixDrafter& d_;
};

std::vector<std::unique_ptr<DraftSource>>& extra_draft_sources();

int propose_from_sources(DraftSource& own, const int32_t* tail, int n_tail, int n_pending, int max_k, int min_match,
                         int32_t* out, int* match, int* source);

}
