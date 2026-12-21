// Independent fixed-schedule encoder. See docs/h13g-linear.md for field
// provenance and the limits of the observed mode values.
#include "h13g_linear.h"
#include <cassert>
#include <cstddef>
#include <cstring>

namespace h13g {
namespace {
using word = uint32_t;
constexpr word rows = 32, engines = 4;
struct Layout {
    const word n, k;
    const word inputRow = 2*k, outputRow = 2*n;
    const word inputBytes = rows*inputRow, outputBytes = rows*outputRow;
    const word slice = inputBytes/engines;
    Layout(word n, word k) : n(n), k(k) {}
};
constexpr word common = 0, l2 = 0x4800, planar = 0x8800, neural = 0xc800;
constexpr word srcDMA = 0x13800, dstDMA = 0x17800, coeffDMA = 0x1f800;
enum Stage : word { input, matrix, bias, output };
struct Encoded { Program bytes; word sizes[4] = {}; };

struct Task {
    word words[158] = {}; // largest task: matrix with DTID and full coefficient packet
    word size = 10;

    word *packet(word address, word count) {
        assert(count && count <= 64 && size + 1 + count <= 158);
        words[size++] = ((count-1) << 26) | address;
        word *base = words + size;
        size += count;
        return base;
    }
};

void header(Task &task, Stage s) {
    constexpr word lnid = 1u<<24, eon = 1u<<25, tde = 1u<<24;
    constexpr word srcLoc = 1u<<28, dstLoc = 1u<<29;
    constexpr word tse = 1u<<15, tsr = 1u<<12, spl = 1u<<11;
    constexpr word enable = 1u<<5;
    auto &h = task.words;
    h[0] = s | (s == input ? 0 : lnid) | (s == output ? eon : 0);
    h[1] = s == input ? 1 : s == matrix ? 19 : 0; // ExeCycles
    h[2] = s == input ? 0x408 : s == output ? 0x422 : 0x400;
    h[4] = s == input ? 0xfff868 : s == matrix ? 0xfff800 : s == output ? 0xfff86a : 0;
    switch (s) {
    case input:
        h[6] = srcLoc | dstLoc | tse | tsr | spl;
        h[8] = (enable|4) | ((enable|3)<<12) | (enable<<18);
        break;
    case matrix:
        h[6] = srcLoc | tde | spl;
        h[8] = (enable|5) | (enable<<18) | (3u<<24);
        h[9] = enable|3; // scratch from task 0 supplies coefficients
        h[task.size++] = input; // DTID
        break;
    case bias:
        h[6] = srcLoc;
        h[8] = (enable|6) | (enable<<18) | (1u<<24);
        break;
    case output:
        h[6] = dstLoc | tse | tsr;
        h[8] = (enable|7)<<12;
        break;
    }
}

void coefficients(Task &task, Stage s, const Layout &layout) {
    const bool active = s == matrix;
    auto c = task.packet(coeffDMA, active ? 62 : 18);
    constexpr word cacheHint = 2u<<6, minBuffer = 64;
    for (word i = 0; i < 16; ++i) {
        const bool enabled = active && i < engines;
        c[2+i] = cacheHint | word(enabled);
        if (active) {
            c[18+i] = enabled ? layout.slice*i : 0;
            c[34+i] = enabled ? layout.slice : minBuffer;
        }
    }
    if (active) c[0] = minBuffer;
    auto tail = active ? c+50 : task.packet(coeffDMA + 50*4, 12);
    for (word i = 0; i < 4; ++i) {
        tail[i] = cacheHint;
        tail[8+i] = minBuffer;
    }
}
void geometry(Task &task, Stage s, const Layout &layout) {
    auto r = task.packet(common, 16);
    const word height = s == output ? rows : 1;
    r[0] = r[5] = (s == input ? layout.k : layout.n) | (height<<16);
    r[1] = r[6] = 1;
    r[2] = 2 | (2<<4) | (s == output ? 8 : 0);
    r[3] = s == input ? rows : s == matrix ? layout.k : 1;
    r[4] = s == input || s == matrix ? rows : 1;
    // 1x1 convolution, unit strides and offsets; OCGSize code 3 for matrix.
    r[7] = 1 | (1<<5) | (s == matrix ? 3<<10 : 0) |
           (1<<13) | (1<<15) | (1<<28) | (1<<30);
    r[8] = 0x2041;
    r[9] = 1 | (s == bias ? 1<<14 : 0) | (1<<16);
    r[10] = height;
    r[11] = s == input || s == output ? 9 : 0;
    r[12] = s == output ? rows : 0;
    r[13] = 1 | (s == matrix ? 2<<19 : s == input ? 0x20 : s == output ? 0x30 : 0);
    r[14] = s == matrix || s == bias ? 1<<20 : 0;
}

void memory(Task &task, Stage s, const Layout &layout) {
    constexpr word fp16Format = (2<<12) | 0x31;
    auto src = task.packet(srcDMA, 28);
    src[0] = s == output ? 0x8880 : (3<<16) | 0x3880 | 1;
    src[1] = 0x8880;
    src[14] = (1<<24) | (s == output ? 0 : fp16Format);
    src[16] = 1<<8;
    if (s != output) {
        src[4] = s == input ? layout.inputRow : layout.outputRow;
        src[3] = src[5] = src[6] = s == input ? layout.inputBytes : s == matrix ? layout.k*layout.outputRow : layout.outputRow;
    }

    // Fixed L2 schedule. Result starts after the bias row; workspace follows.
    const word workspace = layout.outputRow + layout.outputBytes;
    auto l = task.packet(l2, 18);
    switch (s) {
    case input:
        l[1] = 0x500172;
        l[3] = 1024;
        l[4] = l[5] = l[6] = rows*l[3];
        l[12] = 0x50087a;
        l[13] = l[4];
        break;
    case matrix:
    case bias:
        l[1] = s == matrix ? 0x172 : 0x142;
        l[2] = workspace;
        l[3] = 256;
        l[4] = l[5] = l[6] = l[3]*(s == matrix ? layout.k : 1);
        l[12] = s == matrix ? 0x400170 : 0x140;
        l[13] = s == matrix ? layout.outputRow : 0;
        l[14] = layout.outputRow;
        l[15] = l[16] = s == matrix ? layout.outputBytes : layout.outputRow;
        break;
    case output:
        l[1] = 0x120;
        l[2] = l[4] = l[8] = l[9] = l[10] = layout.outputRow;
        l[3] = l[5] = layout.outputBytes;
        l[12] = 0x14a;
        l[13] = workspace;
        break;
    }
}

void computeAndStore(Task &task, Stage s, const Layout &layout) {
    constexpr word halfOne = 0x3c00, floatOne = 0x3f800000;
    const bool store = s == input || s == output;
    auto pe = task.packet(planar, 4);
    if (store) {
        pe[0] = s == output ? 2<<18 : 0;
        pe[1] = pe[2] = halfOne<<16;
        pe[3] = floatOne;
    }
    auto ne = task.packet(neural, 5);
    ne[0] = 0x80 | (store ? 0 : 2) | (s == matrix ? 1<<16 : 0);
    ne[1] = (1<<20) | (store ? 0 : 14<<9) | (s == bias ? 12 : 0);
    ne[4] = store ? 0 : halfOne;

    auto dst = task.packet(dstDMA, 7);
    dst[0] = 0xc0 | (store ? (1<<26) | 1 : 0) | (s == input ? 3<<8 : 0);
    dst[6] = (s == input ? 8 : 1)<<24;
    if (store) {
        dst[2] = s == input ? layout.slice : layout.outputRow;
        dst[3] = s == input ? layout.slice : layout.outputBytes;
        dst[4] = dst[5] = s == input ? layout.inputBytes : layout.outputBytes;
        dst[6] |= (3<<20) | (2<<12) | 0x31;
    }
}
} // namespace

static Encoded encode(word n, word k) {
    const Layout layout(n, k);
    Task tasks[4];
    for (Stage s : {input, matrix, bias, output}) {
        header(tasks[s], s);
        coefficients(tasks[s], s, layout);
        geometry(tasks[s], s, layout);
        memory(tasks[s], s, layout);
        computeAndStore(tasks[s], s, layout);
    }
    Encoded out = {};
    std::size_t cursor = 0;
    for (word i = 0; i < 4; ++i) {
        Task &task = tasks[i];
        const auto end = (cursor + 4*task.size + 255) / 256 * 256;
        assert(end <= out.bytes.size());
        out.sizes[i] = task.size;
        if (i < 3) {
            task.words[1] |= (tasks[i+1].size-1)<<16;
            task.words[7] = word(end);
        }
        for (word j = 0; j < task.size; ++j)
            for (unsigned shift = 0; shift < 32; shift += 8)
                out.bytes[cursor++] = uint8_t(task.words[j]>>shift);
        cursor = end;
    }
    assert(cursor == out.bytes.size());
    return out;
}

Program linear(word n, word k) {
    return encode(n, k).bytes;
}

std::vector<uint8_t> chain(word n, word k, int passes) {
    std::vector<uint8_t> out;
    if (passes < 1) return out;
    const auto one = encode(n, k);
    for (int p = 0; p < passes; ++p)
        out.insert(out.end(), one.bytes.begin(), one.bytes.end());
    auto at = [&](size_t byte) {
        word value;
        std::memcpy(&value, out.data() + byte, 4);
        return value;
    };
    auto set = [&](size_t byte, word value) {
        std::memcpy(out.data() + byte, &value, 4);
    };
    // Later programs carry links relative to their own start; rebase them.
    for (int p = 1; p < passes; ++p) {
        const size_t base = size_t(p) * one.bytes.size();
        for (size_t task = 0;;) {
            const word next = at(base + task + 28);
            if (!next) break;
            set(base + task + 28, next + word(base));
            task = next;
        }
    }
    // Link each program's output task to the next program and clear its
    // end-of-network bit; the final task keeps it.
    for (int p = 0; p + 1 < passes; ++p) {
        const size_t base = size_t(p) * one.bytes.size();
        size_t last = 0;
        while (const word next = at(base + last + 28)) last = next - word(base);
        set(base + last, at(base + last) & ~(1u << 25));
        set(base + last + 4, (at(base + last + 4) & ~(0x1ffu << 16)) |
            ((one.sizes[input] - 1) << 16));
        set(base + last + 28, word(base + one.bytes.size()));
    }
    // Task IDs are sequential over the whole command, and each matrix task
    // depends on its own pass's input task (see the reference encoder in
    // docs/h13g-linear.md). Repeats would otherwise reuse IDs 0-3.
    for (int p = 0; p < passes; ++p) {
        size_t task = size_t(p) * one.bytes.size();
        for (int s = 0; s < 4; ++s) {
            set(task, (at(task) & ~0xffffu) | word(4*p + s));
            if (s == matrix) set(task + 40, word(4*p));
            task = at(task + 28);
        }
    }
    return out;
}

KernelTask kernel(word slice_n, word k, word width, word total_e_ch, word blk_off, word dst_off) {
    constexpr word kEngines = 16;
    const word dram_stride = (width * 2 + 63u) & ~63u;
    const word l2_stride = (width * 2 + 15u) & ~15u;
    const word slice_bytes = (slice_n / kEngines) * k * 2;
    const word eng_stride = total_e_ch * k * 2;
    const word blk_bytes = blk_off * k * 2;
    KernelTask t{};
    t[0] = (1u << 25) | (0x40u << 16);
    t[2] = 0x422;
    t[4] = 0xfff86a;
    t[6] = 0x30009800;
    t[8] = (5u << 24) | (36u << 12) | 37;
    t[9] = 0x23; // BAR 3 = separate weights BO
    size_t cursor = 10;
    auto packet = [&](word address, word count) {
        assert(cursor + 1 + count <= t.size());
        t[cursor++] = ((count - 1) << 26) | address;
        word *base = t.data() + cursor;
        cursor += count;
        return base;
    };
    auto c = packet(coeffDMA, 62);
    c[0] = 64;
    for (word i = 0; i < kEngines; ++i) {
        c[2 + i] = 0x81;
        c[18 + i] = i * eng_stride + blk_bytes;
        c[34 + i] = slice_bytes;
    }
    for (int i = 0; i < 4; ++i) c[50 + i] = 0x80;

    auto r = packet(common, 16);
    r[0] = r[5] = (1u << 16) | width;
    r[1] = r[6] = 1;
    r[2] = 0x22;
    r[3] = k;
    r[4] = slice_n;
    r[7] = 0x5000b421;
    r[8] = 0x2041;
    r[9] = 0x10001;
    r[10] = 1;
    r[13] = 0x244405;
    r[14] = 1u << 20;

    auto src = packet(srcDMA, 28);
    src[0] = 0x33881;
    src[1] = 0x8880;
    src[3] = src[4] = dram_stride;
    src[5] = k * dram_stride;
    src[14] = 0x1002031;
    src[16] = 0x100;

    auto l = packet(l2, 18);
    l[1] = l[12] = 0x500172;
    l[3] = l[14] = l2_stride;
    l[4] = l[13] = k * l2_stride + 48;
    l[5] = l[6] = k * l2_stride;
    l[15] = slice_n * l2_stride + 32;
    l[16] = l[17] = slice_n * l2_stride;

    packet(planar, 4);
    auto ne = packet(neural, 5);
    ne[0] = 0x82;
    ne[1] = 0x101c00;
    ne[4] = 0x3c00;

    auto dst = packet(dstDMA, 7);
    dst[0] = 0xc1;
    dst[1] = dst_off;
    dst[2] = dst[3] = dram_stride;
    dst[4] = slice_n * dram_stride;
    dst[6] = 0x1302031;
    assert(cursor == t.size());
    return t;
}
} // namespace h13g
