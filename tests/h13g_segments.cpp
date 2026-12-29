// Byte-identity check: the C++ generators must reproduce the committed
// src/h13g_programs.inc exactly (commands and data sizes), including the
// fitted GELU knots. This is the regeneration guard for geometry changes.
#include "h13g_segments.h"
#include <cstdlib>
#include <cstdio>
#include <cstring>

namespace programs {
#include "h13g_programs.inc"
}

namespace {
void check_bytes(const char *name, const unsigned char *expected, size_t expected_size,
                 const std::vector<uint8_t> &got) {
    if (got.size() != expected_size || std::memcmp(expected, got.data(), expected_size) != 0) {
        std::fprintf(stderr, "%s differs from committed header\n", name);
        std::abort();
    }
}

std::vector<uint16_t> zeros(size_t n) { return std::vector<uint16_t>(n, 0); }
} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && !std::strcmp(argv[1], "chain")) {
        auto chain = h13g::head_program(true);
        check_bytes("chain softmax", programs::softmax, sizeof(programs::softmax), chain.data);
        return std::fwrite(chain.command.data(), 1, chain.command.size(), stdout) != chain.command.size();
    }
    // GELU: fitted knots must reproduce the committed LUT.
    check_bytes("gelu", programs::gelu, sizeof(programs::gelu),
                h13g::gelu_table(h13g::fitted_knots()));
    // Softmax tables.
    check_bytes("softmax", programs::softmax, sizeof(programs::softmax),
                h13g::softmax_tables());

    for (int d : {384, 512}) {
        auto weight = zeros(static_cast<size_t>(d * d));
        auto bias = zeros(static_cast<size_t>(d));
        std::vector<std::vector<uint16_t>> weights{weight, weight, weight};
        std::vector<std::vector<uint16_t> *> biases{&bias, nullptr, &bias};
        auto qkv = h13g::qkv_program(d, weights, biases);
        const unsigned char *expected = d == 384 ? programs::qkv384 : programs::qkv512;
        size_t expected_bytes = d == 384 ? programs::qkv384_bytes : programs::qkv512_bytes;
        check_bytes(d == 384 ? "qkv384" : "qkv512", expected,
            d == 384 ? sizeof(programs::qkv384) : sizeof(programs::qkv512), qkv.command);
        if (qkv.data.size() != expected_bytes) return 1;

        auto up = zeros(static_cast<size_t>(4 * d * d));
        auto ffn_bias = zeros(static_cast<size_t>(4 * d));
        auto down = zeros(static_cast<size_t>(d * 4 * d));
        auto ffn = h13g::ffn_program(d, up, ffn_bias, down, zeros(33));
        const unsigned char *expected_ffn = d == 384 ? programs::ffn384 : programs::ffn512;
        size_t expected_ffn_bytes = d == 384 ? programs::ffn384_bytes : programs::ffn512_bytes;
        check_bytes(d == 384 ? "ffn384" : "ffn512", expected_ffn,
            d == 384 ? sizeof(programs::ffn384) : sizeof(programs::ffn512), ffn.command);
        if (ffn.data.size() != expected_ffn_bytes) return 1;
    }
    auto head = h13g::head_program();
    check_bytes("head", programs::head, sizeof(programs::head), head.command);
    check_bytes("head softmax", programs::softmax, programs::head_bytes, head.data);
    std::puts("h13g segments: C++ generator byte-identical to committed header");
    return 0;
}
