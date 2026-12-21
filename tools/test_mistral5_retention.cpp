#include "../src/mistral5/m5_retention.hpp"
#include <cassert>
#include <string>
#include <vector>

struct Checkpoint {
    std::string ids, imgs;
    bool pinned = false, mtp_valid = false;
};
struct Entry {
    std::string ids;
    std::vector<Checkpoint> checks;
};

int main() {
    using strata::mistral5::supersedes_snapshot;
    Entry old{"abc", {{"abc","x"}, {"a","",true}, {"ab","x",false,true}}};
    Entry next{"abd", {{"abd","x"}, {"a","",true}}};
    assert(!supersedes_snapshot(next,old));
    next.checks.push_back({"ab","y",false,true});
    assert(!supersedes_snapshot(next,old));
    next.checks.back().imgs = "x";
    assert(supersedes_snapshot(next,old));
    next.checks.back().mtp_valid = false;
    assert(!supersedes_snapshot(next,old));
    next.checks.back().mtp_valid = true;
    next.checks[1].pinned = false;
    assert(!supersedes_snapshot(next,old));
    old.checks.resize(1);
    assert(!supersedes_snapshot(next,old));
}
