#pragma once

#include <string>
#include <utility>
#include <vector>

namespace strata::core {

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch);

std::vector<std::string> apply_arch_defaults(const char* gcn_arch);

}
