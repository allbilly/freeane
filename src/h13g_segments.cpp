// Fixed-shape H13G register program generators. Candidate-decoded field
// values from observed H13G probes; hardware semantics are pending Asahi
// proof (docs/h13g-linear.md). Keep unwritten bits at 0. Named register
// constants follow scripts/h13g_regs.py / ~/ane/examples `reg` style.
#include "h13g_segments.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace h13g {
namespace {

// --- Block bases (packet addresses) ---
constexpr Word COMMON = 0x0000;
constexpr Word L2 = 0x4800;
constexpr Word PE = 0x8800;
constexpr Word NE = 0xC800;
constexpr Word SRC_DMA = 0x13800;
constexpr Word DST_DMA = 0x17800;
constexpr Word KDMA = 0x1F800;
constexpr Word KDMA_BIAS_TAIL = 0x1F8C8;
// --- Scalars ---
constexpr Word HALF_ONE = 0x3C00;        // float16(1.0)
constexpr Word FLOAT_ONE = 0x3F800000;   // float32(1.0)
constexpr Word COMMON_PAD2 = 0x2041;     // Common Conv3d observed value

void append_word(std::vector<uint8_t> &out, Word w) {
    uint8_t b[4];
    std::memcpy(b, &w, 4);
    out.insert(out.end(), b, b + 4);
}

std::vector<Word> packet(Word address, const std::vector<Word> &words) {
    std::vector<Word> out;
    out.push_back(static_cast<Word>((words.size() - 1) << 26) | address);
    out.insert(out.end(), words.begin(), words.end());
    return out;
}

std::vector<Word> packet(Word address, std::vector<Word> &&words) {
    return packet(address, words);
}

std::vector<Word> kernel_dma(Word offset, Word size, Word engines = 16) {
    const Word cache = 2 << 6, minimum = 64;
    std::vector<Word> tail = {cache, cache, cache, cache, 0, 0, 0, 0,
                              minimum, minimum, minimum, minimum};
    std::vector<Word> out;
    if (!size) {
        std::vector<Word> words{0, 0};
        words.insert(words.end(), 16, cache);
        auto first = packet(KDMA, words);
        out.insert(out.end(), first.begin(), first.end());
        auto second = packet(KDMA_BIAS_TAIL, tail);
        out.insert(out.end(), second.begin(), second.end());
        return out;
    }
    const Word stride = size / engines;
    std::vector<Word> bases(16, 0), config(16), sizes(16);
    for (Word i = 0; i < 16; ++i) {
        bases[i] = i < engines ? offset + i * stride : 0;
        config[i] = cache | static_cast<Word>(i < engines);
        sizes[i] = i < engines ? stride : minimum;
    }
    std::vector<Word> words = {minimum, 0};
    words.insert(words.end(), config.begin(), config.end());
    words.insert(words.end(), bases.begin(), bases.end());
    words.insert(words.end(), sizes.begin(), sizes.end());
    words.insert(words.end(), tail.begin(), tail.end());
    return packet(KDMA, words);
}

uint16_t double_to_half(double value) {
    if (std::isnan(value)) return 0x7e00;
    if (value == 0.0) return 0x0000;
    uint32_t sign = std::signbit(value) ? 0x8000 : 0;
    double a = std::abs(value);
    if (a >= 65504.0) return sign | 0x7c00;
    if (a < 2.9802322388e-8) return sign;
    // Round-to-nearest-even via scaling to the half precision grid.
    int exponent;
    std::frexp(a, &exponent); // a = f * 2^exponent, 0.5 <= f < 1
    if (exponent < -13) { // subnormal: quantum 2^-24
        uint32_t mantissa = static_cast<uint32_t>(std::lround(a * 16777216.0));
        return sign | static_cast<uint16_t>(mantissa);
    }
    int e = exponent - 1; // value in [2^e, 2^(e+1))
    double scaled = a * std::ldexp(1.0, 10 - e);
    uint32_t mantissa = static_cast<uint32_t>(std::lround(scaled));
    if (mantissa == 2048) { // rounded up into the next exponent
        ++e;
        mantissa = 1024;
    }
    return sign | static_cast<uint16_t>((e + 15) << 10) |
           static_cast<uint16_t>(mantissa - 1024);
}

std::vector<uint8_t> half_bytes(const std::vector<uint16_t> &values) {
    std::vector<uint8_t> out;
    out.reserve(values.size() * 2);
    for (uint16_t v : values) {
        uint8_t b[2];
        std::memcpy(b, &v, 2);
        out.insert(out.end(), b, b + 2);
    }
    return out;
}

void append_halves(std::vector<uint8_t> &out, const std::vector<uint16_t> &values) {
    std::vector<uint8_t> bytes = half_bytes(values);
    out.insert(out.end(), bytes.begin(), bytes.end());
}

} // namespace

std::vector<uint8_t> gelu_table(const std::vector<uint16_t> &knots) {
    if (knots.size() != 33) throw std::invalid_argument("expected 33 GELU knots");
    std::vector<uint8_t> out;
    append_halves(out, {0xc466, 0x7c00, 0x0000, 0x7c00});
    append_halves(out, knots);
    append_halves(out, {0x0000, 0x0000, HALF_ONE, 0x0000, 0x0002, 0x0001});
    out.resize(128, 0);
    return out;
}

std::vector<uint8_t> softmax_tables() {
    auto record = [](const std::array<uint16_t, 4> &bounds,
                     const std::vector<uint16_t> &values, uint16_t mode, uint16_t flags) {
        std::vector<uint8_t> out;
        append_halves(out, std::vector<uint16_t>(bounds.begin(), bounds.end()));
        append_halves(out, values);
        out.insert(out.end(), 8, 0);
        append_halves(out, {mode, flags});
        out.resize(128, 0);
        return out;
    };
    std::vector<uint16_t> exp_values, recip_values;
    for (int i = 0; i < 33; ++i) {
        double grid = i / 32.0;
        exp_values.push_back(double_to_half(std::pow(2.0, grid)));
        recip_values.push_back(double_to_half(2.0 / (1.0 + grid)));
    }
    std::vector<uint8_t> out = record({0xce40, 0x4c00, 0x0000, 0x7c00}, exp_values, 5, 10);
    out.insert(out.end(), 15 * 128, 0);
    auto reciprocal = record({0x0000, 0x7c00, 0x7c00, 0x0000}, recip_values, 6, 103);
    out.insert(out.end(), reciprocal.begin(), reciprocal.end());
    return out;
}

std::vector<uint16_t> fitted_knots() {
    // Least-squares fit of the piecewise-linear interpolant on a 33-point
    // grid over [-4, 4] (65537 samples), mirroring the Python generator.
    constexpr int K = 33;
    double ata[K][K] = {}, aty[K] = {};
    const double step = 8.0 / 65536.0;
    for (int i = 0; i <= 65536; ++i) {
        double x = -4.0 + i * step;
        // Grid index / fraction for the two neighbouring basis functions.
        double pos = (x + 4.0) * 4.0; // grid step 0.25
        int lo = static_cast<int>(std::floor(pos));
        if (lo >= K - 1) { lo = K - 2; }
        double t = pos - lo;
        double y = 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / 3.14159265358979323846) *
                                               x * (1.0 + 0.044715 * x * x)));
        double basis[2] = {1.0 - t, t};
        int idx[2] = {lo, lo + 1};
        for (int a = 0; a < 2; ++a) {
            aty[idx[a]] += basis[a] * y;
            for (int b = 0; b < 2; ++b) ata[idx[a]][idx[b]] += basis[a] * basis[b];
        }
    }
    // Gaussian elimination with partial pivoting on the normal equations.
    double a[K][K + 1];
    for (int r = 0; r < K; ++r) {
        for (int c = 0; c < K; ++c) a[r][c] = ata[r][c];
        a[r][K] = aty[r];
    }
    for (int col = 0; col < K; ++col) {
        int pivot = col;
        for (int r = col + 1; r < K; ++r)
            if (std::abs(a[r][col]) > std::abs(a[pivot][col])) pivot = r;
        if (pivot != col) for (int c = col; c <= K; ++c) std::swap(a[pivot][c], a[col][c]);
        for (int r = col + 1; r < K; ++r) {
            double factor = a[r][col] / a[col][col];
            for (int c = col; c <= K; ++c) a[r][c] -= factor * a[col][c];
        }
    }
    std::vector<double> solution(K);
    for (int r = K - 1; r >= 0; --r) {
        double sum = a[r][K];
        for (int c = r + 1; c < K; ++c) sum -= a[r][c] * solution[c];
        solution[r] = sum / a[r][r];
    }
    std::vector<uint16_t> out;
    for (double v : solution) out.push_back(double_to_half(v));
    return out;
}

namespace {
// Shape-aware coefficient packing: matrix is n x k row-major.
std::vector<uint8_t> pack_coefficients_nk(const std::vector<uint16_t> &matrix,
                                          int n, int k,
                                          const std::vector<uint16_t> *bias,
                                          const std::vector<uint8_t> &lut) {
    if (static_cast<int>(matrix.size()) != n * k) throw std::invalid_argument("matrix shape");
    if (bias && static_cast<int>(bias->size()) != n) throw std::invalid_argument("bias shape");
    std::vector<std::vector<uint8_t>> lanes(16);
    for (auto &lane : lanes) lane.insert(lane.end(), lut.begin(), lut.end());
    for (int start = 0; start < n; start += 256) {
        int chunk = std::min(256, n - start);
        int m = chunk / 16;
        for (int engine = 0; engine < 16; ++engine) {
            auto &lane = lanes[engine];
            if (bias) {
                for (int j = 0; j < m; ++j) {
                    uint16_t v = (*bias)[start + engine * m + j];
                    uint8_t b[2]; std::memcpy(b, &v, 2);
                    lane.insert(lane.end(), b, b + 2);
                }
            }
            for (int col = 0; col < k; ++col) {
                for (int j = 0; j < m; ++j) {
                    uint16_t v = matrix[(start + engine * m + j) * k + col];
                    uint8_t b[2]; std::memcpy(b, &v, 2);
                    lane.insert(lane.end(), b, b + 2);
                }
            }
        }
    }
    std::vector<uint8_t> out;
    for (auto &lane : lanes) {
        lane.resize((lane.size() + 63) / 64 * 64, 0);
        out.insert(out.end(), lane.begin(), lane.end());
    }
    return out;
}
} // namespace

namespace {
// Shared projections builder for QKV and FFN (mirrors h13g_ffn.py).
struct ProjectionStage {
    const char *stage;
    int start, n, cycles;
};

SegmentProgram build_projections(int d, bool ffn,
                                const std::vector<uint16_t> &up,
                                const std::vector<uint16_t> &bias,
                                const std::vector<uint16_t> &down,
                                const std::vector<uint8_t> &lut,
                                const std::vector<std::vector<uint16_t>> &qkv_weights,
                                const std::vector<std::vector<uint16_t> *> &qkv_biases) {
    constexpr int frames = 1500, pitch = 3008, l2_pitch = 3024;
    const int single = frames * d * 2;
    const int scratch = ffn ? single * 4 : 0;
    std::vector<int> slices;
    if (d == 384) slices = {256, 1280};
    else if (d == 512) slices = {512, 768, 768};
    else throw std::invalid_argument("expected tiny or base width");
    std::vector<ProjectionStage> stages;
    stages.push_back({"transpose", 0, frames, d == 384 ? 16 : 22});
    if (ffn) {
        const int hidden = 4 * d;
        int end = hidden;
        for (int n : slices) {
            end -= n;
            int cycles = n == 256 ? 25 : n == 512 ? 67 : n == 768 ? 100 : 125;
            stages.push_back({"up", end, n, cycles});
        }
        stages.push_back({"down", 0, 256, d == 384 ? 100 : 134});
        stages.push_back({"down", 256, d - 256, d == 384 ? 78 : 134});
    } else {
        for (int j : {2, 1, 0})
            stages.push_back({"qkv", j * d, d, d == 384 ? 37 : 67});
    }
    SegmentProgram program;
    std::vector<uint8_t> &commands = program.command;
    std::vector<uint8_t> &weights = program.data;
    for (int i = 0; i < static_cast<int>(stages.size()); ++i) {
        const auto &stage = stages[i];
        bool first = i == 0, last = i == static_cast<int>(stages.size()) - 1;
        bool expand = std::strcmp(stage.stage, "up") == 0 || std::strcmp(stage.stage, "qkv") == 0;
        int width = first ? d : frames;
        int cin = first ? frames : expand ? d : 4 * d;
        Word dims = (1 << 16) | width;
        int group_log = first ? 0 : stage.n == 128 ? 3 : 4;
        Word conv = 1 | (1 << 5) | (group_log << 10) | (1 << 13) | (1 << 15) |
                    (1 << 28) | (1 << 30);
        Word config = 1 | (4 << 19);
        if (!expand) config |= 1 << 28;
        if (stage.n == 128) config |= (1 << 8) | (1 << 16);
        std::vector<Word> common = {dims, 1, 0x22, static_cast<Word>(cin),
                                    static_cast<Word>(stage.n), dims, 1, conv,
                                    COMMON_PAD2,
                                    static_cast<Word>(1 | (1 << 16) | (first << 14)),
                                    1, 0, 0, config, 1 << 20, 0};
        std::vector<Word> src(28, 0);
        src[1] = 0x8880; src[16] = 1 << 8;
        std::vector<Word> l2(18, 0);
        Word scale = HALF_ONE;
        std::vector<Word> ne = {0x82, (1 << 20) | (14 << 9), 0, 0, scale};
        Word read = 3, write = 3;
        std::vector<uint8_t> data;
        std::vector<Word> dst;
        Word control = 0;
        if (first) {
            read = 4;
            src[0] = 0x33881; src[2] = 0; src[3] = single; src[4] = 2 * d;
            src[5] = single; src[6] = single;
            src[14] = 0x1002031;
            l2[1] = 0x500172; l2[2] = d * l2_pitch; l2[3] = 256;
            l2[4] = frames * 256; l2[5] = frames * 256; l2[6] = frames * 256;
            l2[12] = 0x500170; l2[13] = 0; l2[14] = l2_pitch;
            l2[15] = d * l2_pitch; l2[16] = d * l2_pitch;
            ne[1] |= 12;
            dst = {0xc0, static_cast<Word>(scratch), pitch, pitch,
                   static_cast<Word>(d * pitch), static_cast<Word>(d * pitch), 0x1302031};
            control = (1 << 28) | (0xd8 << 8);
        } else if (expand) {
            if (ffn) {
                const std::vector<uint16_t> up_slice(up.begin() + stage.start * d,
                                                     up.begin() + (stage.start + stage.n) * d);
                const std::vector<uint16_t> bias_slice(bias.begin() + stage.start,
                                                       bias.begin() + stage.start + stage.n);
                data = pack_coefficients_nk(up_slice, stage.n, d, &bias_slice, lut);
            } else {
                const auto &matrix = qkv_weights[stage.start / d];
                const auto *add = qkv_biases[stage.start / d];
                data = pack_coefficients_nk(matrix, d, d, add, {});
            }
            if (i == 1) {
                src[0] = 0x48880; src[2] = scratch; src[3] = pitch; src[4] = pitch;
                src[5] = d * pitch; src[6] = d * pitch;
                src[14] = 0x1002031;
            } else {
                read = 0;
                src[0] = 0x8880; src[14] = 1 << 24;
            }
            l2[1] = read ? 0x160 : 0x100; l2[2] = 0; l2[3] = l2_pitch;
            l2[4] = d * l2_pitch; l2[5] = d * l2_pitch;
            l2[12] = ffn ? 0x84a : 0x14a; l2[13] = d * l2_pitch;
            if (ffn) {
                ne[1] |= (2 << 16) | 16;
                dst = {0x40003c1, static_cast<Word>(stage.start * frames * 2),
                       static_cast<Word>(frames * 16), static_cast<Word>(frames * 16),
                       static_cast<Word>(scratch), static_cast<Word>(scratch), 0x8302031};
            } else {
                write = 5;
                ne[1] |= qkv_biases[stage.start / d] ? 16 : 0;
                dst = {0x40000c1, static_cast<Word>(stage.start * pitch), pitch, pitch,
                       static_cast<Word>(3 * d * pitch), static_cast<Word>(3 * d * pitch),
                       0x1302031};
            }
            control = (1 << 29) | ((read ? 0x28 : stage.start ? 0 : 0x90) << 8);
        } else {
            write = 5;
            const std::vector<uint16_t> down_slice(
                down.begin() + stage.start * (4 * d),
                down.begin() + (stage.start + stage.n) * (4 * d));
            data = pack_coefficients_nk(down_slice, stage.n, 4 * d, nullptr, {});
            src[0] = last ? 0x13901 : 0x7bb81; src[2] = 0; src[3] = frames * 16;
            src[4] = frames * 16; src[5] = scratch; src[6] = scratch;
            src[14] = 0x8002031;
            l2[1] = last ? 0x842 : 0x872; l2[2] = 0; l2[3] = 256;
            l2[4] = 4 * d * 256; l2[5] = 4 * d * 256; l2[6] = 4 * d * 256;
            l2[12] = last ? 0x14a : 0x17a; l2[13] = 4 * d * 256;
            dst = {0x40000c1, static_cast<Word>(stage.start * 2),
                   static_cast<Word>(single), static_cast<Word>(d * 2),
                   static_cast<Word>(single), static_cast<Word>(single), 0x1302031};
            control = (3 << 28) | ((last ? 0x90 : 8) << 8);
        }
        Word binding = ((read | 32) << 0) | ((write | 32) << 12) |
                      ((last ? 0 : 1) << 23) | (5 << 24);
        binding = (read ? (read | 32) : 0) | ((write | 32) << 12) |
                  ((last ? 0 : 1) << 23) | (5 << 24);
        std::vector<Word> header = {
            static_cast<Word>(i) | (first ? 0 : (1 << 24)) | (last ? (1 << 25) : 0),
            static_cast<Word>(stage.cycles) | (last ? 0 : (156 << 16)),
            static_cast<Word>(first ? 0x408 : last ? 0x422 : 0x400), 0,
            static_cast<Word>(first ? 0x68 : last ? 0xfff86a : 0xfff800), 0, control,
            last ? Word(0) : static_cast<Word>(commands.size() + (first ? 512 : 768)),
            binding, static_cast<Word>(data.empty() ? 0 : 33)};
        std::vector<Word> words = header;
        auto dma = kernel_dma(static_cast<Word>(weights.size()),
                             static_cast<Word>(data.size()));
        words.insert(words.end(), dma.begin(), dma.end());
        for (auto [address, block] : std::vector<std::pair<Word, std::vector<Word>>>{
                 {COMMON, common}, {SRC_DMA, src}, {L2, l2},
                 {PE, {0, 0, 0, 0}}, {NE, ne}, {DST_DMA, dst}}) {
            auto p = packet(address, block);
            words.insert(words.end(), p.begin(), p.end());
        }
        for (Word w : words) append_word(commands, w);
        if (!last) commands.resize((commands.size() + 255) / 256 * 256, 0);
        weights.insert(weights.end(), data.begin(), data.end());
    }
    return program;
}
} // namespace

SegmentProgram qkv_program(int d,
                           const std::vector<std::vector<uint16_t>> &weights,
                           const std::vector<std::vector<uint16_t> *> &biases) {
    if (weights.size() != 3 || biases.size() != 3) throw std::invalid_argument("qkv needs 3 matrices");
    return build_projections(d, false, {}, {}, {}, {}, weights, biases);
}

SegmentProgram ffn_program(int d, const std::vector<uint16_t> &up,
                           const std::vector<uint16_t> &bias,
                           const std::vector<uint16_t> &down,
                           const std::vector<uint16_t> &knots) {
    if (d != 384 && d != 512) throw std::invalid_argument("expected tiny or base width");
    if (up.size() != static_cast<size_t>(4 * d * d) || bias.size() != static_cast<size_t>(4 * d) ||
        down.size() != static_cast<size_t>(d * 4 * d))
        throw std::invalid_argument("expected FFN matrices");
    return build_projections(d, true, up, bias, down, gelu_table(knots), {}, {});
}

namespace {
// Attention-head emit helpers.
struct HeadSrc { Word mode, base, step, span, fmt; };
struct HeadPlanar { Word op, flags, mode, factor; };
struct HeadL2 { int pos; std::vector<Word> fields; };
struct HeadTask {
    std::vector<Word> header;
    std::vector<Word> body;
};

Word port_bank(Word bank) { return bank ? 32 | bank : 0; }
} // namespace

static void append_head_tile(std::vector<HeadTask> &tasks, int tile_index) {
    constexpr int frames = 1500, queries = 500, channels = 64, padded = 1504;
    constexpr int row = 1008, pitch = 3008, tile = 256;
    const int score = row * padded;
    const int values = frames * channels * 2;
    const int key_span = padded * 144;
    const int qbase = score + row;
    const int exp_span = frames * tile;
    const int first_task = static_cast<int>(tasks.size());
    const Word tile_offset = tile_index * head_tile_bytes;

    auto emit = [&](int width, int cin, int cout, Word config, const HeadSrc *src,
                    const std::vector<HeadL2> &l2, Word control, int cycles,
                    int engines = 0, int read = 0, int write = 0,
                    const std::vector<Word> *dst = nullptr, Word mac = 12,
                    Word scale = HALF_ONE, const HeadPlanar *planar = nullptr,
                    int unicast = 0, int kernel = 0, Word offset = 0, Word stride = 0,
                    int dependency = -1, int second = 0, Word category = 0,
                    Word event = 0xfff800) {
        int i = static_cast<int>(tasks.size());
        Word dim = (1 << 16) | width;
        Word conv = 0x5000a021 | (dependency >= 0 ? (3 << 10) : 0);
        Word groups = 1 | static_cast<Word>(unicast ? unicast : 1) << 16 |
                      (unicast ? (1 << 14) : 0);
        std::vector<Word> common = {dim, 1, 0x22, static_cast<Word>(cin),
                                    static_cast<Word>(cout), dim, 1, conv, COMMON_PAD2,
                                    groups, 1, 0, 0, config, 1 << 20, category};
        std::vector<Word> pe(4, 0);
        std::vector<Word> ne = {static_cast<Word>(0x82 | (dependency >= 0 ? (1 << 16) : 0)),
                                (1 << 20) | (14 << 9) | mac, 0, 0, scale};
        if (planar) {
            common[11] = planar->op; common[12] = planar->flags; common[14] = 0;
            if (planar->flags) common[2] |= 8;
            pe = {planar->mode, planar->factor << 16, HALF_ONE << 16, FLOAT_ONE};
            ne = {0x80, 1 << 20, 0, 0, 0};
        }
        std::vector<Word> source(28, 0);
        source[0] = 0x8880; source[1] = 0x8880; source[14] = 1 << 24; source[16] = 256;
        if (src) {
            source[0] = src->mode; source[14] = src->fmt;
            if (second) {
                source[1] = 0x13900; source[15] = 0x2030;
            }
            int j = second ? 7 : 2;
            source[j] = src->base + (read == 6 ? tile_offset : 0);
            source[j + 1] = src->step;
            source[j + 2] = src->step; source[j + 3] = src->span; source[j + 4] = src->span;
        }
        std::vector<Word> memory(18, 0);
        for (const auto &entry : l2)
            std::copy(entry.fields.begin(), entry.fields.end(),
                      memory.begin() + entry.pos);
        std::vector<Word> dest = dst ? *dst
            : std::vector<Word>{0xc0, 0, 0, 0, 0, 0, 1 << 24};
        if (write == 7) dest[1] += tile_offset;
        auto dma = kernel_dma(offset, static_cast<Word>(stride * engines), engines);
        if (kernel == 1 && engines > 1) {
            auto at = dma.begin() + 19;
            std::fill_n(at, 16, offset);
        }
        std::vector<Word> body;
        if (dependency >= 0) body.push_back(static_cast<Word>(first_task + dependency));
        body.insert(body.end(), dma.begin(), dma.end());
        for (auto [address, block] : std::vector<std::pair<Word, std::vector<Word>>>{
                 {COMMON, common}, {SRC_DMA, source}, {L2, memory},
                 {PE, pe}, {NE, ne}, {DST_DMA, dest}}) {
            auto p = packet(address, block);
            body.insert(body.end(), p.begin(), p.end());
        }
        int bl = 0;
        for (int v = engines; v; v >>= 1) ++bl;
        Word bindings = port_bank(read) | (port_bank(second) << 6) |
                       (port_bank(write) << 12) |
                       static_cast<Word>(bl) << 24;
        tasks.push_back({std::vector<Word>{
            static_cast<Word>(i) | (i ? (1 << 24) : 0), static_cast<Word>(cycles),
            0x400, 0, event, 0, control, 0, bindings, port_bank(kernel)}, body});
    };

    HeadPlanar identity{9, 0, 0, HALF_ONE};
    HeadPlanar identity_first{6, 0, 0, HALF_ONE};
    constexpr Word linear_fmt = 0x1002031;
    constexpr Word interleaved_fmt = 0x8302031;
    {
        HeadSrc src{0x33881, 0, 512, 512, 0x4002031};
        emit(64, 4, 4, 0x21, &src,
             {{1, {0x500472, static_cast<Word>(qbase + channels * row), 128, 512, 512, 512}},
              {12, {0x500170, static_cast<Word>(frames * 144), 144,
                     static_cast<Word>(key_span), static_cast<Word>(key_span)}}},
             0x10000800, 0, 0, 2, 0, nullptr, 12, HALF_ONE, &identity_first,
             0, 0, 0, 0, -1, 0, 0, 0xfff868);
    }
    HeadSrc matrix{0x33881, 0, pitch, static_cast<Word>(pitch * channels), linear_fmt};
    emit(frames, 64, 64, 0x10200001, &matrix,
         {{1, {0x142, static_cast<Word>(key_span), tile,
                static_cast<Word>(tile * 64), static_cast<Word>(tile * 64),
                static_cast<Word>(tile * 64)}},
          {12, {0x140, 0, 144, static_cast<Word>(key_span), static_cast<Word>(key_span)}}},
         1 << 28, 2, 16, 5, 0, nullptr, 12, HALF_ONE, nullptr,
         1, 0, 0, 0, -1, 0, 0, 0);
    {
        std::vector<Word> dst{0x40003c1, static_cast<Word>(values), 1024, 1024,
                              static_cast<Word>(pitch * 64), static_cast<Word>(pitch * 64),
                              interleaved_fmt};
        emit(64, padded, padded, 0x200001, nullptr,
             {{1, {0x400120, 0, 144, static_cast<Word>(key_span), static_cast<Word>(key_span)}},
              {12, {0x84a, static_cast<Word>(key_span)}}},
             0x20009000, 2, 16, 0, 3, &dst, 12, HALF_ONE, nullptr,
             1, 0, 0, 0, -1, 0, 0, 0);
    }
    {
        std::vector<Word> dst{0x40003c1, 0, static_cast<Word>(frames * 16),
                              static_cast<Word>(frames * 16), static_cast<Word>(values),
                              static_cast<Word>(values), interleaved_fmt};
        emit(frames, 64, 64, 0x21, &matrix,
             {{1, {0x172, 0, 1024, 65536, 65536, 65536}},
              {12, {0x87a, 65536}}},
             0x30000800, 5, 0, 4, 3, &dst, 12, HALF_ONE, &identity,
             0, 0, 0, 0, -1, 0, 0, 0xfff800);
    }
    int end = padded;
    for (int n : {32, 64, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128}) {
        bool first = end == padded;
        end -= n;
        int engines = n / 8;
        int bl = 0;
        for (int v = engines; v; v >>= 1) ++bl;
        HeadSrc first_src{0x33881, 0, 1024, 65536, linear_fmt};
        std::vector<HeadL2> l2;
        l2.push_back({1, {static_cast<Word>(first ? 0x141 : 0x100),
                           static_cast<Word>(qbase), static_cast<Word>(row)}});
        std::vector<Word> extra{static_cast<Word>(row * 64), static_cast<Word>(row * 64)};
        if (first) extra.push_back(static_cast<Word>(row * 64));
        l2[0].fields.insert(l2[0].fields.end(), extra.begin(), extra.end());
        l2.push_back({12, {0x140, static_cast<Word>(row * (end + 1)), static_cast<Word>(row),
                           static_cast<Word>(score), static_cast<Word>(score)}});
        emit(queries, channels, n, 1 | static_cast<Word>(bl - 1) << 19,
             first ? &first_src : nullptr, l2, (1 << 24) | (first ? (1 << 28) : 0),
             first ? 1 : 0, engines, first ? 6 : 0, 0, nullptr, 0, 0x3000, nullptr,
             0, 3, static_cast<Word>(values + end * 128), 1024, 2, 0, 0, 0xfff800);
    }
    std::vector<Word> scores = {0x120, static_cast<Word>(row), static_cast<Word>(row),
                                static_cast<Word>(score), static_cast<Word>(score)};
    std::vector<Word> reduction = {0x140, 0, static_cast<Word>(row), static_cast<Word>(row),
                                  static_cast<Word>(row)};
    emit(queries, frames, 1, 1, nullptr,
         {{0, {4, scores[0], scores[1], scores[2], scores[3], scores[4]}}, {12, reduction}},
         0, 8, 1, 0, 0, nullptr, 11, HALF_ONE, nullptr,
         frames, 0, 0, 0, -1, 0, 0, 0xfff800);
    HeadPlanar log2_planar{7, 128, 3 << 18, 0x3dc5};
    emit(queries, frames, frames, 0x31, nullptr,
         {{1, scores},
          {8, {static_cast<Word>(row), static_cast<Word>(row), static_cast<Word>(row)}},
          {12, {0x143, static_cast<Word>(qbase), static_cast<Word>(tile),
                 static_cast<Word>(exp_span), static_cast<Word>(exp_span),
                 static_cast<Word>(exp_span)}}},
         256, 21, 0, 0, 0, nullptr, 12, HALF_ONE, &log2_planar,
         0, 0, 0, 0, -1, 0, 0, 0xfff800);
    {
        std::vector<Word> dst{0x48803c1, static_cast<Word>(values), 8000, 8000,
                              1504000, 1504000, interleaved_fmt};
        emit(queries, frames, frames, 0x200001, nullptr,
             {{1, {0x103, static_cast<Word>(qbase), static_cast<Word>(tile),
                     static_cast<Word>(exp_span), static_cast<Word>(exp_span),
                     static_cast<Word>(exp_span)}},
              {12, {0x84a, static_cast<Word>(qbase + exp_span)}}},
             2 << 28, 0, 16, 0, 3, &dst, (2 << 16) | 12, HALF_ONE, nullptr,
             1, 1, 0, 128, -1, 0, 0, 0xfff800);
    }
    {
        HeadSrc src{0x7bb81, static_cast<Word>(values), 8000, 1504000, 0x8002031};
        emit(queries, frames, 1, 1, &src,
             {{1, {0x842, static_cast<Word>(row), static_cast<Word>(tile),
                     static_cast<Word>(exp_span), static_cast<Word>(exp_span),
                     static_cast<Word>(exp_span)}},
              {12, reduction}},
             1 << 28, 21, 1, 3, 0, nullptr, (2 << 16) | 8, HALF_ONE, nullptr,
             0, 1, 2048, 128, -1, 0, 1, 0xffd800);
    }
    const int probs = frames * row;
    HeadPlanar reciprocal_planar{7, 8, 2 << 18 | 4, HALF_ONE};
    {
        HeadSrc src{0x8881, static_cast<Word>(values), 8000, 1504000, 0x8000001};
        emit(queries, frames, frames, 0x32, &src,
             {{1, {0x1000870, 0, static_cast<Word>(row), static_cast<Word>(row),
                     static_cast<Word>(row)}},
              {7, {static_cast<Word>(probs + row), static_cast<Word>(tile),
                   static_cast<Word>(exp_span), static_cast<Word>(exp_span),
                   static_cast<Word>(exp_span)}},
              {12, {0x140, static_cast<Word>(row), static_cast<Word>(row),
                    static_cast<Word>(probs), static_cast<Word>(probs)}}},
             1 << 28, 21, 0, 0, 0, nullptr, 12, HALF_ONE, &reciprocal_planar,
             0, 0, 0, 0, -1, 3, 0, 0xfff800);
    }
    {
        std::vector<Word> dst{0x40000c1, 0, 1024, 1024, 65536, 65536, 0x1302031};
        emit(queries, frames, channels, 0x180001, nullptr,
             {{1, {0x108, static_cast<Word>(row), static_cast<Word>(row),
                     static_cast<Word>(probs), static_cast<Word>(probs)}},
              {12, {0x14a, static_cast<Word>(probs + row + exp_span)}}},
             0x21009000, 32, 8, 0, 7, &dst, 0, HALF_ONE, nullptr,
             0, 3, 0, static_cast<Word>(frames * 16), 3, 0, 0, 0xfff800);
    }
    if (tasks.size() != size_t(first_task + head_tasks))
        throw std::logic_error("unexpected H13G head task count");
}

SegmentProgram head_program(bool chain_tiles) {
    std::vector<HeadTask> tasks;
    for (int i = 0; i < (chain_tiles ? head_tiles : 1); ++i)
        append_head_tile(tasks, i);
    tasks[0].header[2] |= 8;
    auto &last = tasks.back();
    last.header[0] |= 1 << 25;
    last.header[2] = 0x422; last.header[3] = 0; last.header[4] = 0xfff86a;
    SegmentProgram program;
    for (size_t i = 0; i < tasks.size(); ++i) {
        auto &task = tasks[i];
        if (i + 1 < tasks.size()) {
            // Bind NextPointer to BAR 0 even on intermediate tile outputs.
            task.header[8] |= 1u << 23;
            task.header[1] |= static_cast<Word>(9 + tasks[i + 1].body.size()) << 16;
            task.header[7] = static_cast<Word>(program.command.size() +
                ((40 + 4 * task.body.size() + 255) / 256) * 256);
        }
        for (Word w : task.header) append_word(program.command, w);
        for (Word w : task.body) append_word(program.command, w);
        if (task.header[7]) program.command.resize((program.command.size() + 255) / 256 * 256, 0);
    }
    program.data = softmax_tables();
    return program;
}
}
