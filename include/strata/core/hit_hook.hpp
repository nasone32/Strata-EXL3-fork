#pragma once

#include <cstdint>

namespace strata::core {

enum class HitPhase { Launch, Combine };

using HitFn = void (*)(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k);

}
