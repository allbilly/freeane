// Host-only comparison of the H13G encoder for SmolLM2 prefill projections.
#include "h13g_linear.h"
#include "h13g_model.h"
#include <array>
#include <cstdio>

int main() {
    const int n[] = {576, 384, 3072, 576, 16384, 192, 1536};
    const int k[] = {576, 576, 576, 1536, 576, 576, 576};
    std::array<h13g::Decoded, 7> programs;
    for (size_t i = 0; i < programs.size(); ++i) {
        const auto bytes = h13g::linear(n[i], k[i]);
        auto & p = programs[i];
        p = h13g::decode(bytes.data(), bytes.size());
        if (!p.ok() || p.passes.size() != 1) return 1;
        const auto & pass = p.passes.front();
        if (pass.rows != 32 || pass.n != n[i] || pass.k != k[i] || pass.tasks.size() != 4) return 1;
    }
    std::printf("task,offset_bytes,words,register");
    for (size_t i = 0; i < programs.size(); ++i) std::printf(",n%d_k%d", n[i], k[i]);
    std::puts("");
    for (int index = 0; index < 4; ++index) {
        const auto & task = programs[0].passes[0].tasks[index];
        for (const auto & entry : task.reg) {
            std::printf("%d,%u,%u,0x%05x", index, task.offset, task.words, entry.first);
            for (const auto & p : programs) {
                const auto & t = p.passes[0].tasks[index];
                if (t.offset != task.offset || t.words != task.words || t.reg.size() != task.reg.size()) return 1;
                std::printf(",0x%08x", t.reg.at(entry.first));
            }
            std::puts("");
        }
    }
}
