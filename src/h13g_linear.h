#pragma once
#include <cstdint>
#include <array>

namespace h13g {
// Internal: pitches are padded, validated FP16 channel counts.
using Program = std::array<uint8_t, 2304>;
Program linear(uint32_t n, uint32_t k);
}
