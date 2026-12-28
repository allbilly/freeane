#include "../src/h13g_linear.h"
#include <cstdio>

int main(int argc, char **) {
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
}
