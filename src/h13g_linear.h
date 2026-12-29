#pragma once
#include <cstdint>
#include <array>
#include <vector>

namespace h13g {
// Internal: pitches are padded, validated FP16 channel counts.
using Program = std::array<uint8_t, 2304>;
Program linear(uint32_t n, uint32_t k);
// Optional single-field overrides for hardware mutation experiments.
// patch_exponents replaces Common 0x002c (word 11) on the input/output
// stages only; l2_stride_4824 replaces L2 0x4824 (word 9) on the output
// stage only. All other words are unchanged. Candidate semantics only:
// see docs/h13g-linear.md. Default linear(n, k) is byte-identical.
struct LinearOverrides {
    bool patch_exponents = false;
    uint32_t patch_exponents_value = 0;
    bool l2_stride_4824 = false;
    uint32_t l2_stride_4824_value = 0;
};
Program linear(uint32_t n, uint32_t k, const LinearOverrides &overrides);
// Several linked passes in one command stream. Each pass repeats the same
// geometry; only the simulator consumes this today.
std::vector<uint8_t> chain(uint32_t n, uint32_t k, int passes);
// Single-task 16-engine KernelDMA descriptor (weights on BAR 3).
// Multi-row callers (width > 1) must keep slice_n*k*2/16 <= 40 KiB/engine
// and (k + slice_n)*l2_stride <= 2 MiB to avoid hardware timeouts.
using KernelTask = std::array<uint32_t, 157>;
KernelTask kernel(uint32_t slice_n, uint32_t k, uint32_t width,
                  uint32_t total_e_ch, uint32_t blk_off, uint32_t dst_off = 0);
}
