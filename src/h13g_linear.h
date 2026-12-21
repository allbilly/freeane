#pragma once
#include <cstdint>
#include <array>
#include <vector>

namespace h13g {
// Internal: pitches are padded, validated FP16 channel counts.
using Program = std::array<uint8_t, 2304>;
Program linear(uint32_t n, uint32_t k);
// Several linked passes in one command stream. Each pass repeats the same
// geometry; only the simulator consumes this today.
std::vector<uint8_t> chain(uint32_t n, uint32_t k, int passes);
}
