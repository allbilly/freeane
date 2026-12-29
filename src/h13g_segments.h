#pragma once
#include <cstdint>
#include <vector>

// Fixed-shape H13G register program generators (T8103 Whisper segments).
// C++ port of the Python geometry generators (scripts/h13g_ffn.py,
// scripts/h13g_head.py, scripts/h13g_segments.py). The committed
// src/h13g_programs.inc is verified byte-identical to this generator by
// tests/h13g_segments.cpp; regenerate only when geometry changes.
namespace h13g {
using Word = uint32_t;

// One command stream plus its coefficient/table payload (BAR 0 + BAR 1/3).
struct SegmentProgram {
    std::vector<uint8_t> command;
    std::vector<uint8_t> data;
};

// 33 fitted GELU knots on [-4, 4], as FP16 bit patterns.
std::vector<uint16_t> fitted_knots();
// GELU LUT record (128 bytes) for 33 FP16 knots.
std::vector<uint8_t> gelu_table(const std::vector<uint16_t> &knots);
// Softmax exp/reciprocal LUT records (2 * 128 + 15 * 128 bytes).
std::vector<uint8_t> softmax_tables();

// QKV program for a model width d (384 or 512). `matrices` are the three
// (weight, bias) pairs in value, key, query order; a null bias pointer means
// no bias (key). Returns the command stream and coefficient payload.
SegmentProgram qkv_program(int d,
                           const std::vector<std::vector<uint16_t>> &weights,
                           const std::vector<std::vector<uint16_t> *> &biases);
// FFN program for a model width d. `up` is (4d, d), `bias` is (4d),
// `down` is (d, 4d), and `knots` are the 33 GELU knots for the LUT.
SegmentProgram ffn_program(int d, const std::vector<uint16_t> &up,
                           const std::vector<uint16_t> &bias,
                           const std::vector<uint16_t> &down,
                           const std::vector<uint16_t> &knots);
// Attention head program (500 queries, 1500 keys, 64 channels).
constexpr int head_tasks = 23, head_tiles = 3, head_tile_bytes = 64 * 1024;
// Experimental: concatenate three tiles with separate query and output ranges.
SegmentProgram head_program(bool chain_tiles = false);
}
