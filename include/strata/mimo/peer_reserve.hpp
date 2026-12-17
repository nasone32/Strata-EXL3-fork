#pragma once

#include <cerrno>
#include <cstdlib>
#include <string>

namespace strata::mimo {

inline bool parse_peer_reserve_mib(const char* v, long long& out, std::string& err) {
    if (v == nullptr || *v == '\0') {
        err = "STRATA_MIMO_PEER_RESERVE_MIB is empty";
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long long r = std::strtoll(v, &end, 10);
    if (errno == ERANGE || end == v || *end != '\0') {
        err = "STRATA_MIMO_PEER_RESERVE_MIB must be one plain integer (MiB)";
        return false;
    }
    if (r < 1024 || r > 16384) {
        err = "STRATA_MIMO_PEER_RESERVE_MIB must be 1024..16384 MiB";
        return false;
    }
    out = r;
    return true;
}

}
