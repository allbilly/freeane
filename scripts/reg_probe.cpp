// reg_probe: single-word register mutation harness, offline first.
//
// Generates h13g::linear(n, k), applies at most one register-word override,
// re-decodes the mutated program and refuses any structural change (pass
// count, stage order, geometry, links, declared sizes, dependencies, or
// any other register). Only after that gate may --submit run, and only on
// an Asahi Linux hardware build with FREEANE_CHAIN_SUBMIT_CONFIRM=1.
// A changed value additionally requires FREEANE_REG_BASELINE_OK=1, which
// attests that `chain_probe 1 --submit` passed exactly (bad=0) first.
//
// Usage:
//   reg_probe [--n N] [--k K]
//   reg_probe [--n N] [--k K] --task <input|matrix|bias|output|0..3>
//             --addr 0xXXXX --value 0xYYYY [--submit] [--timeout SEC]
//
// Offline exit codes: 0 accepted, 1 refused (decode/structure/register),
// 2 usage or submission gating, 3 submission watchdog timeout.
#ifdef FREEANE_REG_HW
#include "ane_linux.h"
#include "device.h"
#endif
#include "h13g_linear.h"
#include "h13g_model.h"
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#ifdef FREEANE_REG_HW
#include <csignal>
#include <unistd.h>
#endif

namespace {
constexpr const char * stages[] = {"input", "matrix", "bias", "output"};

uint32_t read_word(const uint8_t *data, size_t byte) {
    uint32_t value = 0;
    std::memcpy(&value, data + byte, 4);
    return value;
}

void write_word(uint8_t *data, size_t byte, uint32_t value) {
    std::memcpy(data + byte, &value, 4);
}

// Locate a register word in a task by walking its packets (not fixed
// offsets). Returns a byte offset, or -1 if the task does not write it.
long register_byte(const uint8_t *data, size_t bytes, const h13g::Task &task,
                   uint32_t addr) {
    const size_t total = bytes / 4;
    const size_t base = task.offset / 4;
    const size_t limit = task.next_offset ? task.next_offset / 4 : total;
    size_t pos = base + 10; // header words
    if (task.stage == 1) ++pos; // matrix dependency word
    while (pos < limit) {
        const uint32_t header = read_word(data, pos * 4);
        if (!header) break; // padding
        const uint32_t count = ((header >> 26) & 0x3f) + 1;
        const uint32_t packet_addr = header & 0x3ffffff;
        if (addr >= packet_addr && addr < packet_addr + 4 * count &&
            (addr - packet_addr) % 4 == 0)
            return static_cast<long>((pos + 1) * 4 + (addr - packet_addr));
        pos += 1 + count;
    }
    return -1;
}

bool same_structure(const h13g::Decoded &base, const h13g::Decoded &mut,
                    size_t task_index, uint32_t addr, uint32_t old_value,
                    uint32_t new_value, std::string &why) {
    if (base.passes.size() != mut.passes.size()) { why = "pass count differs"; return false; }
    for (size_t p = 0; p < base.passes.size(); ++p) {
        const auto &b = base.passes[p], &m = mut.passes[p];
        if (b.tasks.size() != m.tasks.size() || b.rows != m.rows || b.n != m.n || b.k != m.k) {
            why = "pass geometry differs"; return false;
        }
        for (size_t i = 0; i < b.tasks.size(); ++i) {
            const auto &bt = b.tasks[i], &mt = m.tasks[i];
            if (bt.offset != mt.offset || bt.words != mt.words || bt.stage != mt.stage ||
                bt.end_of_network != mt.end_of_network || bt.next_offset != mt.next_offset ||
                bt.declared_next_words != mt.declared_next_words ||
                bt.dependency != mt.dependency) {
                why = "task structure differs"; return false;
            }
            if (bt.reg.size() != mt.reg.size()) { why = "register count differs"; return false; }
            for (const auto &entry : bt.reg) {
                const auto found = mt.reg.find(entry.first);
                if (found == mt.reg.end()) { why = "register dropped"; return false; }
                const uint32_t expected =
                    (p == 0 && i == task_index && entry.first == addr) ? new_value : entry.second;
                if (found->second != expected) { why = "register value changed unexpectedly"; return false; }
            }
        }
    }
    return true;
}

bool parse_uint(const char *text, uint32_t &value) {
    char *end = nullptr;
    unsigned long parsed = std::strtoul(text, &end, 0);
    if (!end || *end || parsed > 0xffffffffUL) return false;
    value = uint32_t(parsed);
    return true;
}

#ifdef FREEANE_REG_HW
constexpr int rows = 32, n = 576, k = 576, td_size = 504;
bool zeros_guard(int fd, h13g::buffer &b, size_t bytes) {
    if (!b.allocate(fd, bytes)) return false;
    std::memset(b.data, 0, bytes);
    return true;
}
volatile sig_atomic_t timed_out = 0;
void on_alarm(int) { timed_out = 1; }
double now_ms() {
    timespec t {};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
#endif
} // namespace

int main(int argc, char **argv) {
    uint32_t n_value = 576, k_value = 576;
    const char *task_arg = nullptr;
    uint32_t addr = 0, value = 0;
    bool have_task = false, have_addr = false, have_value = false;
    bool submit = false;
    int timeout = 10;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", arg);
                std::exit(2);
            }
            return argv[++i];
        };
        if (!std::strcmp(arg, "--n")) {
            if (!parse_uint(next(), n_value)) { std::fprintf(stderr, "bad --n\n"); return 2; }
        } else if (!std::strcmp(arg, "--k")) {
            if (!parse_uint(next(), k_value)) { std::fprintf(stderr, "bad --k\n"); return 2; }
        } else if (!std::strcmp(arg, "--task")) {
            task_arg = next(); have_task = true;
        } else if (!std::strcmp(arg, "--addr")) {
            if (!parse_uint(next(), addr)) { std::fprintf(stderr, "bad --addr\n"); return 2; }
            have_addr = true;
        } else if (!std::strcmp(arg, "--value")) {
            if (!parse_uint(next(), value)) { std::fprintf(stderr, "bad --value\n"); return 2; }
            have_value = true;
        } else if (!std::strcmp(arg, "--submit")) {
            submit = true;
        } else if (!std::strcmp(arg, "--timeout")) {
            long parsed = std::strtol(next(), nullptr, 10);
            if (parsed < 1 || parsed > 300) { std::fprintf(stderr, "bad --timeout\n"); return 2; }
            timeout = int(parsed);
        } else if (!std::strcmp(arg, "--help") || !std::strcmp(arg, "-h")) {
            std::fprintf(stderr,
                "usage: reg_probe [--n N] [--k K] [--task input|matrix|bias|output|0..3]\n"
                "         [--addr 0xXXXX --value 0xYYYY] [--submit] [--timeout SEC]\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", arg);
            return 2;
        }
    }
    if (n_value == 0 || k_value == 0 || (have_task != have_addr || have_addr != have_value)) {
        std::fprintf(stderr, "usage: reg_probe [--n N] [--k K] [--task ... --addr ... --value ...]\n");
        return 2;
    }
    const auto command = h13g::linear(n_value, k_value);
    const auto base = h13g::decode(command.data(), command.size());
    if (!base.ok()) {
        std::fprintf(stderr, "refusing undecodable baseline: %s\n", base.error.c_str());
        return 1;
    }
    if (!have_task) {
        if (submit) {
            std::fprintf(stderr, "refusing --submit without a register override\n");
            return 2;
        }
        std::printf("reg_probe: baseline linear(%u, %u) decodes: %zu pass, %zu tasks\n",
                    n_value, k_value, base.passes.size(), base.passes[0].tasks.size());
        return 0;
    }

    int task_index = -1;
    if (std::isdigit(static_cast<unsigned char>(task_arg[0]))) {
        uint32_t index = 0;
        if (!parse_uint(task_arg, index) || index >= 4) {
            std::fprintf(stderr, "bad --task %s\n", task_arg);
            return 2;
        }
        task_index = int(index);
    } else {
        for (int i = 0; i < 4; ++i)
            if (!std::strcmp(task_arg, stages[i])) task_index = i;
        if (task_index < 0) { std::fprintf(stderr, "bad --task %s\n", task_arg); return 2; }
    }
    const h13g::Task &task = base.passes[0].tasks[task_index];
    const auto known = task.reg.find(addr);
    if (known == task.reg.end()) {
        std::fprintf(stderr, "refusing: task %s does not write 0x%04x\n", stages[task_index], addr);
        return 1;
    }
    const uint32_t old_value = known->second;
    const long byte = register_byte(command.data(), command.size(), task, addr);
    if (byte < 0) {
        std::fprintf(stderr, "refusing: 0x%04x not found in task %s packets\n", addr, stages[task_index]);
        return 1;
    }
    std::vector<uint8_t> mutated(command.begin(), command.end());
    write_word(mutated.data(), size_t(byte), value);
    int changed_words = 0;
    for (size_t i = 0; i < command.size(); i += 4)
        if (read_word(command.data(), i) != read_word(mutated.data(), i)) ++changed_words;
    if (changed_words != (old_value == value ? 0 : 1)) {
        std::fprintf(stderr, "refusing: override changed %d words\n", changed_words);
        return 1;
    }
    const auto mut = h13g::decode(mutated.data(), mutated.size());
    if (!mut.ok()) {
        std::fprintf(stderr, "refusing structural mutation of %s 0x%04x: %s\n",
                     stages[task_index], addr, mut.error.c_str());
        return 1;
    }
    std::string why;
    if (!same_structure(base, mut, size_t(task_index), addr, old_value, value, why)) {
        std::fprintf(stderr, "refusing structural mutation of %s 0x%04x: %s\n",
                     stages[task_index], addr, why.c_str());
        return 1;
    }
    std::printf("reg_probe: %s 0x%04x 0x%08x -> 0x%08x, re-decode ok, %d word changed\n",
                stages[task_index], addr, old_value, value, changed_words);

    // With input height one, a nonzero pad can exhaust the DART drain
    // pool (T8103, 2026-12-31). Keep these words decode-only.
    if (submit && task_index == 0 && addr == 0x0028 && (value & 0x7fe00000u)) {
        std::fprintf(stderr, "refusing input padding: DART wedge risk\n");
        return 2;
    }
#ifndef FREEANE_REG_HW
    if (submit) {
        std::fprintf(stderr, "submission requires an Asahi Linux hardware build\n");
        return 2;
    }
    return 0;
#else
    if (!submit) return 0;
    if (!std::getenv("FREEANE_CHAIN_SUBMIT_CONFIRM")) {
        std::fprintf(stderr, "refusing submission without FREEANE_CHAIN_SUBMIT_CONFIRM=1\n");
        return 2;
    }
    if (n_value != n || k_value != k) {
        std::fprintf(stderr, "submission oracle requires --n 576 --k 576\n");
        return 2;
    }
    if (old_value != value && !std::getenv("FREEANE_REG_BASELINE_OK")) {
        std::fprintf(stderr, "refusing changed submission without FREEANE_REG_BASELINE_OK=1 "
                             "(run chain_probe 1 --submit first, bad=0)\n");
        return 2;
    }
    struct sigaction action {};
    action.sa_handler = on_alarm;
    sigaction(SIGALRM, &action, nullptr);
    const int fd = h13g::open_device();
    if (fd < 0) { std::perror("open"); return 1; }
    constexpr size_t guard_bytes = 4096;
    h13g::buffer cmd, boot, constant, scratch, input, weights, bias, output;
    bool ok = cmd.allocate(fd, mutated.size() + 1) && boot.allocate(fd, td_size) &&
              zeros_guard(fd, constant, 16384) && zeros_guard(fd, scratch, size_t(4096) * rows * 2) &&
              input.allocate(fd, size_t(rows) * k * 2) && weights.allocate(fd, size_t(k) * n * 2) &&
              zeros_guard(fd, bias, n * 2) &&
              output.allocate(fd, size_t(rows) * n * 2 + guard_bytes);
    if (!ok) { std::perror("allocate"); return 1; }
    std::memcpy(cmd.data, mutated.data(), mutated.size());
    std::memcpy(boot.data, mutated.data(), td_size);
    uint32_t header = 0;
    std::memcpy(&header, boot.data, 4);
    header = (header & ~(0xffu << 16)) | (0x40u << 16);
    std::memcpy(boot.data, &header, 4);
    auto *x = static_cast<uint16_t *>(input.data);
    auto *w = static_cast<uint16_t *>(weights.data);
    auto *expect = static_cast<double *>(std::calloc(rows, sizeof(double)));
    if (!expect) return 1;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < k; ++c) {
            const bool high = c < 8 * r;
            x[r * k + c] = high ? 0x3e00 : 0x3c00;
            expect[r] += high ? 0.75 : 0.5;
        }
    for (int i = 0; i < k * n; ++i) w[i] = 0x3800;
    std::memset(output.data, 0x7e, size_t(rows) * n * 2); // FP16 NaN canary
    uint8_t *guard = static_cast<uint8_t *>(output.data) + size_t(rows) * n * 2;
    std::memset(guard, 0x5a, guard_bytes);
    h13g::submit request {mutated.size(), 4, td_size, {cmd.bo.handle, 0,
        constant.bo.handle, scratch.bo.handle, input.bo.handle, weights.bo.handle,
        bias.bo.handle, output.bo.handle}, boot.bo.handle, 0};
    alarm(uint(timeout));
    const double before = now_ms();
    const int submit_rc = ioctl(fd, _IOWR('d', 0x43, h13g::submit), static_cast<void *>(&request));
    alarm(0);
    if (submit_rc) {
        if (timed_out) {
            std::fprintf(stderr, "reg_probe: submission timed out after %d s; driver may be wedged, reload required\n", timeout);
            return 3;
        }
        std::perror("submit");
        return 1;
    }
    const double elapsed = now_ms() - before;
    bool guard_ok = true;
    for (size_t i = 0; i < guard_bytes; ++i)
        if (guard[i] != 0x5a) guard_ok = false;
    const auto *y = static_cast<const __fp16 *>(output.data);
    int bad = 0;
    for (int i = 0; i < rows * n; ++i)
        if (double(y[i]) != expect[i / n] && ++bad <= 4)
            std::fprintf(stderr, "Y[%d,%d]: %g expected %g\n", i / n, i % n,
                         double(y[i]), expect[i / n]);
    std::printf("submit: %.3f ms, output: %d bad of %d, guard %s\n",
                elapsed, bad, rows * n, guard_ok ? "ok" : "VIOLATED");
    std::free(expect);
    return (bad || !guard_ok) ? 1 : 0;
#endif
}
