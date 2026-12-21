#include "h13g_model.h"
#include <cstring>
#include <string>

namespace h13g {
namespace {
enum Stage { input, matrix, bias, output };
struct Block { uint32_t base, words; };
// Register blocks written by the encoder (docs/h13g-linear.md).
constexpr Block blocks[] = {
    {0x00000, 16}, {0x04800, 18}, {0x08800, 4}, {0x0c800, 5},
    {0x13800, 28}, {0x17800, 7}, {0x1f800, 62},
};
constexpr uint32_t common = 0x00000, coeff = 0x1f800;
constexpr size_t header_words = 10;

bool fail(Decoded &d, size_t task, const std::string &what) {
    d.error = "task " + std::to_string(task) + ": " + what;
    return false;
}

uint32_t field(uint32_t value, int low, int high) {
    return (value >> low) & ((1u << (high - low + 1)) - 1);
}

// Checks the shared geometry of one input/matrix/bias/output group.
bool check_pass(Decoded &d, Pass &p, size_t first) {
    const Task &in = p.tasks[0], &mat = p.tasks[1], &bia = p.tasks[2], &out = p.tasks[3];
    for (int s : {0, 1, 2, 3})
        if (!p.tasks[s].reg.count(common) || !p.tasks[s].reg.count(common+0x0c) ||
            !p.tasks[s].reg.count(common+0x10) || !p.tasks[s].reg.count(common+0x14) ||
            !p.tasks[s].reg.count(common+0x28))
            return fail(d, first+s, "missing common geometry");
    const uint32_t in_dim = in.reg.at(common), out_dim = in.reg.at(common+0x14);
    const uint32_t m_dim = mat.reg.at(common), m_out = mat.reg.at(common+0x14);
    const uint32_t o_dim = out.reg.at(common), o_out = out.reg.at(common+0x14);
    const uint32_t b_dim = bia.reg.at(common);
    const int rows = int(mat.reg.at(common+0x10));
    const int k = int(mat.reg.at(common+0x0c));
    const int n = int(field(m_dim, 0, 14));
    if (rows < 1 || k < 1 || n < 1)
        return fail(d, first, "empty geometry");
    if (int(in.reg.at(common+0x0c)) != rows || int(in.reg.at(common+0x10)) != rows ||
        field(o_dim, 0, 14) != uint32_t(n) || field(o_out, 16, 30) != uint32_t(rows) ||
        field(out.reg.at(common+0x28), 0, 15) != uint32_t(rows))
        return fail(d, first, "row count differs between stages");
    if (field(in_dim, 0, 14) != uint32_t(k) || field(out_dim, 0, 14) != uint32_t(k) ||
        field(m_out, 0, 14) != uint32_t(n) || field(b_dim, 0, 14) != uint32_t(n) ||
        field(in_dim, 16, 30) != 1 || field(m_dim, 16, 30) != 1 ||
        field(m_out, 16, 30) != 1)
        return fail(d, first, "N or K differs between stages");
    if (int(bia.reg.at(common+0x0c)) != 1 || int(bia.reg.at(common+0x10)) != 1 ||
        int(out.reg.at(common+0x0c)) != 1 || int(out.reg.at(common+0x10)) != 1)
        return fail(d, first+2, "bias or output is not a single channel");

    // Coefficient DMA covers exactly the activation bytes, eight rows per
    // engine in the validated split.
    const uint32_t min_buffer = mat.reg.count(coeff) ? mat.reg.at(coeff) : 0;
    if (min_buffer != 64) return fail(d, first+1, "coefficient minimum buffer");
    uint32_t total = 0, slice = 0, enabled = 0;
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t cfg = mat.reg.count(coeff+8+4*i) ? mat.reg.at(coeff+8+4*i) : 0;
        const uint32_t base = mat.reg.count(coeff+0x48+4*i) ? mat.reg.at(coeff+0x48+4*i) : 0;
        const uint32_t size = mat.reg.count(coeff+0x88+4*i) ? mat.reg.at(coeff+0x88+4*i) : 0;
        if (!(cfg & 1)) {
            if (base || size != 64) return fail(d, first+1, "idle coefficient engine");
            continue;
        }
        if (!slice) slice = size;
        if (size != slice || base != i*slice || !size || size % 64)
            return fail(d, first+1, "coefficient slice layout");
        total += size;
        ++enabled;
    }
    if (!enabled || total != uint32_t(rows)*2*uint32_t(k))
        return fail(d, first+1, "coefficient slices do not cover the activations");
    p.rows = rows;
    p.n = n;
    p.k = k;
    return true;
}
} // namespace

Decoded decode(const void *command, size_t bytes) {
    Decoded out;
    if (!command || bytes < 4*header_words || bytes % 4) {
        out.error = "command must be a whole number of words";
        return out;
    }
    std::vector<uint32_t> words(bytes/4);
    std::memcpy(words.data(), command, bytes);
    size_t cursor = 0, index = 0, pass_start = 0;
    int expected_stage = input;
    uint32_t pending_words = 0;
    bool pending = false;
    out.passes.emplace_back();
    while (cursor < words.size()) {
        const size_t base = cursor;
        if (words.size() - base < header_words) {
            fail(out, index, "truncated header");
            return out;
        }
        const uint32_t *h = words.data() + base;
        Task task;
        task.offset = uint32_t(base*4);
        task.stage = int(h[0] & 3);
        task.end_of_network = h[0] & (1u<<25);
        task.next_offset = h[7];
        if (field(h[0], 0, 15) != index)
            { fail(out, index, "task ID is not sequential"); return out; }
        if (bool(task.end_of_network) != (task.next_offset == 0))
            { fail(out, index, "end-of-network marker does not match the link"); return out; }
        size_t limit = words.size() - base;
        if (task.next_offset) {
            if (task.next_offset % 4 || task.next_offset <= base*4 || task.next_offset > bytes) {
                fail(out, index, "link outside the command");
                return out;
            }
            limit = task.next_offset/4 - base;
        }
        size_t pos = header_words;
        if (task.stage == matrix) {
            if (pos >= limit) { fail(out, index, "missing dependency word"); return out; }
            task.dependency = int(h[pos++]);
            if (task.dependency != int(pass_start))
                { fail(out, index, "dependency does not name the pass input"); return out; }
        }
        while (pos < limit) {
            if (!h[pos]) {
                for (size_t i = pos; i < limit; ++i)
                    if (h[i]) { fail(out, index, "nonzero padding"); return out; }
                break;
            }
            const uint32_t count = ((h[pos] >> 26) & 0x3f) + 1;
            const uint32_t addr = h[pos] & 0x3ffffff;
            if (pos + 1 + count > limit) { fail(out, index, "packet crosses task end"); return out; }
            bool known = false;
            for (auto b : blocks)
                if (addr >= b.base && addr + 4*count <= b.base + 4*b.words) known = true;
            if (!known) { fail(out, index, "packet outside a register block"); return out; }
            for (uint32_t i = 0; i < count; ++i) {
                if (task.reg.count(addr + 4*i)) { fail(out, index, "duplicate register"); return out; }
                task.reg[addr + 4*i] = h[pos + 1 + i];
            }
            pos += 1 + count;
        }
        task.words = uint32_t(pos);
        if (pending && task.words != pending_words) {
            fail(out, index, "declared next size differs from task size");
            return out;
        }
        pending = false;
        if (task.next_offset) {
            const uint32_t end = uint32_t(((base + task.words)*4 + 255)/256*256);
            if (end != task.next_offset) { fail(out, index, "link does not follow the task"); return out; }
            pending_words = ((h[1] >> 16) & 0x1ff) + 1;
            pending = true;
        }
        if (task.stage == input && !out.passes.back().tasks.empty()) {
            if (out.passes.back().tasks.size() != 4) {
                fail(out, index, "incomplete pass");
                return out;
            }
            if (!check_pass(out, out.passes.back(), pass_start)) return out;
            out.passes.emplace_back();
            pass_start = index;
        }
        if (task.stage != expected_stage) {
            fail(out, index, "unexpected stage order");
            return out;
        }
        out.passes.back().tasks.push_back(task);
        expected_stage = (task.stage + 1) % 4;
        cursor = task.next_offset ? task.next_offset/4 : words.size();
        ++index;
    }
    if (out.passes.back().tasks.size() != 4) {
        fail(out, index, "unterminated pass");
        return out;
    }
    if (!check_pass(out, out.passes.back(), pass_start)) return out;
    if (!out.passes.back().tasks[3].end_of_network) {
        fail(out, pass_start+3, "last task does not end the network");
        return out;
    }
    return out;
}
} // namespace h13g
