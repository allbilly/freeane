#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace h13g {
// One task of an H13 task chain, with its register writes decoded.
struct Task {
    uint32_t offset = 0;  // byte offset in the command stream
    uint32_t words = 0;   // words consumed by header and packets
    int stage = 0;       // input, matrix, bias, output (header low bits)
    bool end_of_network = false;
    uint32_t next_offset = 0;
    uint32_t declared_next_words = 0;
    int dependency = -1;  // matrix DTID: index of the input task, if in range
    std::map<uint32_t, uint32_t> reg;  // register address -> value
};

// One input -> matrix -> bias -> output group. A command may hold several.
struct Pass {
    std::vector<Task> tasks;
    int rows = 0, n = 0, k = 0;
};

struct Decoded {
    std::vector<Pass> passes;
    std::string error;
    bool ok() const { return error.empty(); }
};

// Walks a linked H13 task chain and checks packet structure, links, the
// stage order and the geometry shared between the four stages of each pass.
Decoded decode(const void *command, size_t bytes);
} // namespace h13g
