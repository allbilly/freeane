#include "../src/h13g_linear.h"
#include "../src/h13g_model.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
int failures = 0;

void check(bool ok, const char *what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

uint32_t get(const std::vector<uint8_t> &c, size_t off) {
    uint32_t v;
    std::memcpy(&v, c.data()+off, 4);
    return v;
}

void put(std::vector<uint8_t> &c, size_t off, uint32_t v) {
    std::memcpy(c.data()+off, &v, 4);
}

// Patch one register inside a task, walking its packet stream.
bool patch(std::vector<uint8_t> &cmd, size_t task, size_t limit, uint32_t addr, uint32_t value) {
    size_t pos = task + 40;
    if ((get(cmd, task) & 3) == 1) pos += 4;  // matrix dependency word
    while (pos < limit) {
        const uint32_t w = get(cmd, pos);
        if (!w) break;
        const uint32_t count = ((w >> 26) & 0x3f) + 1, base = w & 0x3ffffff;
        if (addr >= base && addr < base + 4*count) {
            put(cmd, pos + 4 + (addr - base), value);
            return true;
        }
        pos += 4*(1 + count);
    }
    return false;
}

std::vector<uint8_t> chained(const h13g::Program &a, const h13g::Program &b) {
    std::vector<uint8_t> cmd(a.begin(), a.end());
    cmd.insert(cmd.end(), b.begin(), b.end());
    // Relocate the second program's internal links, then link the first
    // program's output task to it.
    for (size_t task : {2304u, 2816u, 3584u})
        put(cmd, task + 28, get(cmd, task + 28) + 2304);
    const size_t last = 1792;
    put(cmd, last, get(cmd, last) & ~(1u<<25));          // clear end of network
    put(cmd, last + 4, get(cmd, last + 4) | (125u<<16)); // next task words - 1
    put(cmd, last + 28, 2304);                           // next task offset
    // Task IDs continue across the command, and the matrix task depends on
    // its own pass's input task.
    for (size_t i = 0; i < 4; ++i) {
        const size_t task = 2304 + (i == 2 ? 1280 : i == 3 ? 1792 : 512*i);
        put(cmd, task, (get(cmd, task) & ~0xffffu) | (4 + i));
    }
    put(cmd, 2816 + 40, 4);
    return cmd;
}
} // namespace

int main() {
    const auto program = h13g::linear(768, 768);
    std::vector<uint8_t> cmd(program.begin(), program.end());

    auto single = h13g::decode(cmd.data(), cmd.size());
    check(single.ok(), single.error.c_str());
    check(single.passes.size() == 1, "single program is one pass");
    if (single.ok() && single.passes.size() == 1) {
        const auto &p = single.passes[0];
        check(p.rows == 32 && p.n == 768 && p.k == 768, "single pass geometry");
        check(p.tasks.size() == 4, "single pass tasks");
        check(p.tasks[1].dependency == 0, "matrix depends on input");
        check(p.tasks[3].end_of_network, "last task ends the network");
    }

    // Widest pitches still fit the 15-bit geometry fields.
    const auto wide = h13g::linear(16384, 4096);
    auto wide_cmd = h13g::decode(wide.data(), wide.size());
    check(wide_cmd.ok(), wide_cmd.error.c_str());
    check(wide_cmd.passes.size() == 1 && wide_cmd.passes[0].n == 16384 &&
          wide_cmd.passes[0].k == 4096, "maximum geometry");

    // Two passes in one command stream.
    auto mixed = chained(program, h13g::linear(1024, 512));
    auto two = h13g::decode(mixed.data(), mixed.size());
    check(two.ok(), two.error.c_str());
    check(two.passes.size() == 2, "chain decodes as two passes");
    if (two.ok() && two.passes.size() == 2) {
        check(two.passes[0].n == 768 && two.passes[0].k == 768, "first chain geometry");
        check(two.passes[1].n == 1024 && two.passes[1].k == 512, "second chain geometry");
        check(two.passes[0].tasks[3].next_offset == 2304, "first pass links onward");
        check(!two.passes[0].tasks[3].end_of_network, "first pass does not end");
        check(two.passes[1].tasks[3].end_of_network, "chain ends once");
        check(two.passes[1].tasks[1].dependency == 4, "second pass depends on its input");
    }

    // The encoder's own chain helper. Eight passes is the largest probe plan.
    for (int passes : {2, 3, 8}) {
        auto repeated = h13g::chain(768, 768, passes);
        auto decoded = h13g::decode(repeated.data(), repeated.size());
        check(decoded.ok(), decoded.error.c_str());
        check(int(decoded.passes.size()) == passes, "repeated chain pass count");
        for (int i = 0; decoded.ok() && i < passes; ++i) {
            check(decoded.passes[i].rows == 32 && decoded.passes[i].n == 768 &&
                  decoded.passes[i].k == 768, "repeated chain geometry");
            check(decoded.passes[i].tasks[3].end_of_network == (i + 1 == passes),
                  "repeated chain end flag");
        }
    }

    // Broken link.
    auto bad_link = cmd;
    put(bad_link, 1792 + 28, 2300);
    auto link = h13g::decode(bad_link.data(), bad_link.size());
    check(!link.ok(), "unaligned link rejected");

    // A chained program whose internal links were not relocated.
    auto stale = mixed;
    put(stale, 2304 + 28, get(stale, 2304 + 28) - 2304);
    auto back = h13g::decode(stale.data(), stale.size());
    check(!back.ok(), "backwards link rejected");

    // A second pass that reuses the first pass's task IDs.
    auto dup = mixed;
    put(dup, 2304, (get(dup, 2304) & ~0xffffu) | 0);
    auto ids = h13g::decode(dup.data(), dup.size());
    check(!ids.ok(), "duplicate task ID rejected");

    // A dependency that still names task 0 instead of the pass input.
    auto dep = mixed;
    put(dep, 2816 + 40, 0);
    auto wrong_dep = h13g::decode(dep.data(), dep.size());
    check(!wrong_dep.ok(), "cross-pass dependency rejected");

    // An end-of-network marker on a linked task.
    auto early = mixed;
    put(early, 1792, get(early, 1792) | (1u<<25));
    auto marker = h13g::decode(early.data(), early.size());
    check(!marker.ok(), "early end-of-network rejected");

    // Geometry that disagrees between stages (matrix Cin).
    auto bad_k = cmd;
    check(patch(bad_k, 512, 1280, 0x0c, 800), "patched matrix Cin");
    auto k = h13g::decode(bad_k.data(), bad_k.size());
    check(!k.ok(), "mismatched K rejected");

    // Coefficient slice inconsistent with the activation bytes.
    auto bad_slice = cmd;
    check(patch(bad_slice, 512, 1280, 0x1f888, 32), "patched coefficient size");
    auto slice = h13g::decode(bad_slice.data(), bad_slice.size());
    check(!slice.ok(), "bad coefficient split rejected");

    // Truncated stream.
    auto cut = h13g::decode(cmd.data(), 2048);
    check(!cut.ok(), "truncated command rejected");

    // Missing end of network.
    auto open = cmd;
    put(open, 1792, get(open, 1792) & ~(1u<<25));
    auto no_end = h13g::decode(open.data(), open.size());
    check(!no_end.ok(), "unterminated network rejected");

    if (failures) return 1;
    std::printf("h13g model: all command-stream checks passed\n");
}
