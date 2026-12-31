#include "../src/h13g_linear.h"
#include <cstdio>
#include <cstring>

int main(int argc, char **argv) {
    if (argc == 2 && !std::strcmp(argv[1], "exact-dot")) {
        const auto program = h13g::linear(576, 576);
        return std::fwrite(program.data(), 1, program.size(), stdout) != program.size();
    }
    if (argc == 2) {
        const auto k = h13g::kernel(384, 384, 32, 24, 0);
        return std::fwrite(k.data(), sizeof(k[0]), k.size(), stdout) != k.size();
    }
    if (argc == 3) {
        const auto chain = h13g::chain(384, 384, 2);
        return std::fwrite(chain.data(), 1, chain.size(), stdout) != chain.size();
    }
    // FNV-1a over each legacy command including alignment padding.
    const struct { uint32_t n, k; uint64_t hash; } cases[] = {
        {768, 768, 0x07106c5860bb6ae3ULL},
        {3072, 768, 0x1057d77a3dd5254fULL},
        {768, 3072, 0x177b6a6ce96ab0f1ULL},
        {832, 800, 0x1b7e17e4a29f3a41ULL},
        {1536, 1024, 0x58f5bdf96706075eULL},
        {16384, 4096, 0xbd106a2343dbd76bULL},
    };
    for (auto c : cases) {
        uint64_t hash = 14695981039346656037ULL;
        for (auto byte : h13g::linear(c.n, c.k))
            hash = (hash ^ byte) * 1099511628211ULL;
        if (hash != c.hash) {
            std::fprintf(stderr, "command mismatch N=%u K=%u\n", c.n, c.k);
            return 1;
        }
    }
    // Overrides change exactly the documented words: Common 0x002c on
    // input/output (2 words) and L2 0x4824 on output (1 word).
    h13g::LinearOverrides overrides;
    overrides.patch_exponents = true;
    overrides.patch_exponents_value = 0x44;
    overrides.l2_stride_4824 = true;
    overrides.l2_stride_4824_value = 0x120;
    const auto plain = h13g::linear(576, 576);
    const auto tuned = h13g::linear(576, 576, overrides);
    int changed = 0;
    for (size_t i = 0; i < plain.size(); i += 4) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, plain.data() + i, 4);
        std::memcpy(&b, tuned.data() + i, 4);
        if (a != b) ++changed;
    }
    if (changed != 3) {
        std::fprintf(stderr, "override changed %d words, expected 3\n", changed);
        return 1;
    }
    return 0;
}
