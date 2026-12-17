#include "strata/core/peer_experts.hpp"

#include <atomic>

namespace strata::core {

namespace {
std::atomic<bool> g_portable{false};
}

void set_peer_portable(bool on) { g_portable.store(on); }
bool peer_portable() { return g_portable.load(); }

PeerExperts::~PeerExperts() { close(); }

bool PeerExperts::open(int, const std::vector<std::pair<int32_t, int32_t>>&, const ExpertCache&, ExpertSource&, int64_t,
                       int64_t, int, int64_t, std::string& err) {
    err = "--peer-device: the second-GPU expert tier is not ported to SYCL yet";
    return false;
}

void PeerExperts::close() { device_ = -1; }

bool PeerExperts::launch(int64_t, const float*, const int32_t*, int64_t, int64_t, const int32_t*, std::string& err,
                         float*) {
    err = "--peer-device: not available in the SYCL build";
    return false;
}

bool PeerExperts::finish(float*, std::string& err) {
    err = "--peer-device: not available in the SYCL build";
    return false;
}

bool PeerExperts::adapt(const float*, const int32_t*, int, std::string&) { return true; }
void PeerExperts::apply_pending(bool) {}

}
