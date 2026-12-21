#pragma once

#include <string>

namespace strata::mistral5 {

bool detect_config(const std::string& config_json_path);

int run(int argc, char** argv);

}
