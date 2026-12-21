// Submits a linked multi-pass H13 command and verifies every output row.
// The command is decoded first; an inconsistent chain is never submitted.
// Usage: chain_probe [passes] [td_count] [--plan]
// --plan only encodes and decodes; it needs no device. Not run automatically
// otherwise: a real submission needs the ANE and a quiet host.
//
// Every pass currently targets the same buffers, so this is a repeat-safe
// smoke test: it shows the firmware accepts the chain without corrupting the
// output. Routing later passes to later input/output rows still needs a
// hardware session.
#include "ane_linux.h"
#include "h13g_linear.h"
#include "h13g_model.h"
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>

namespace {
constexpr int n = 576, k = 576, rows = 32, td_size = 504;

bool zeros(int fd, h13g::buffer &b, size_t bytes) {
    if (!b.allocate(fd, bytes)) return false;
    std::memset(b.data, 0, bytes);
    return true;
}

double now_ms() {
    timespec t {};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
} // namespace

int main(int argc, char **argv) {
    bool plan_only = false;
    int numbers[2] = {}, count = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--plan")) plan_only = true;
        else if (count < 2) numbers[count++] = std::atoi(argv[i]);
        else { std::fprintf(stderr, "usage: %s [passes] [td_count] [--plan]\n", argv[0]); return 2; }
    }
    const int passes = count > 0 ? numbers[0] : 2;
    const int td_count = count > 1 ? numbers[1] : 4*passes;
    if (passes < 1 || passes > 8) {
        std::fprintf(stderr, "passes must be 1..8\n");
        return 2;
    }
    const auto command = h13g::chain(n, k, passes);
    const auto decoded = h13g::decode(command.data(), command.size());
    if (!decoded.ok()) {
        std::fprintf(stderr, "refusing inconsistent chain: %s\n", decoded.error.c_str());
        return 1;
    }
    std::printf("chain: %zu passes of %d rows, td_count %d, %zu command bytes\n",
                decoded.passes.size(), decoded.passes[0].rows, td_count, command.size());
    for (size_t p = 0; p < decoded.passes.size(); ++p)
        std::printf("pass %zu: rows %d n %d k %d\n", p, decoded.passes[p].rows,
                    decoded.passes[p].n, decoded.passes[p].k);
    if (plan_only) {
        std::puts("plan: not submitting");
        return 0;
    }

    const int fd = open("/dev/accel/accel0", O_RDWR | O_CLOEXEC);
    if (fd < 0) { std::perror("open"); return 1; }
    h13g::buffer cmd, boot, constant, scratch, input, weights, bias, output;
    bool ok = cmd.allocate(fd, command.size()+1) && boot.allocate(fd, td_size) &&
              zeros(fd, constant, 16384) && zeros(fd, scratch, size_t(4096)*rows*2) &&
              input.allocate(fd, size_t(rows)*k*2) && weights.allocate(fd, size_t(k)*n*2) &&
              zeros(fd, bias, n*2) && output.allocate(fd, size_t(rows)*n*2);
    if (!ok) { std::perror("allocate"); return 1; }
    std::memcpy(cmd.data, command.data(), command.size());
    std::memcpy(boot.data, command.data(), td_size);
    uint32_t header;
    std::memcpy(&header, boot.data, 4);
    header = (header & ~(0xffu << 16)) | (0x40u << 16);
    std::memcpy(boot.data, &header, 4);

    // Distinct rows: alternate 1.0 and 1.5 across a row, shifted by the row.
    // With 0.5 weights every dot is a multiple of 0.25 near 360, well inside
    // the accumulator range and exactly representable in FP16.
    auto x = static_cast<uint16_t *>(input.data);
    auto w = static_cast<uint16_t *>(weights.data);
    auto expect = static_cast<double *>(std::calloc(rows, sizeof(double)));
    if (!expect) return 1;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < k; ++c) {
            const bool high = (r + c) & 1;
            x[r*k+c] = high ? 0x3e00 : 0x3c00; // 1.5 or 1.0
            expect[r] += high ? 0.75 : 0.5;
        }
    for (int i = 0; i < k*n; ++i) w[i] = 0x3800; // 0.5
    std::memset(output.data, 0x7e, size_t(rows)*n*2); // FP16 NaN canary

    h13g::submit request {command.size(), uint32_t(td_count), td_size, {cmd.bo.handle, 0,
        constant.bo.handle, scratch.bo.handle, input.bo.handle, weights.bo.handle,
        bias.bo.handle, output.bo.handle}, boot.bo.handle, 0};
    const double before = now_ms();
    if (ioctl(fd, _IOWR('d', 0x43, h13g::submit), static_cast<void *>(&request))) {
        std::perror("submit");
        return 1;
    }
    const double elapsed = now_ms() - before;

    const auto y = static_cast<const __fp16 *>(output.data);
    int bad = 0;
    for (int i = 0; i < rows*n; ++i)
        if (std::fabs(double(y[i]) - expect[i/n]) > 0.5 && ++bad <= 4)
            std::fprintf(stderr, "Y[%d,%d]: %g expected %g\n", i/n, i%n,
                         double(y[i]), expect[i/n]);
    std::printf("submit: %.3f ms, output: %d bad of %d\n", elapsed, bad, rows*n);
    std::free(expect);
    return bad ? 1 : 0;
}
