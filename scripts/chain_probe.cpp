// Decodes linked H13 passes; only a single pass may run on hardware.
// The command is decoded first; an inconsistent chain is never submitted.
// Usage: chain_probe [passes] [--submit]. Only Linux HW builds can submit.
#ifdef FREEANE_CHAIN_HW
#include "ane_linux.h"
#include "device.h"
#endif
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
constexpr int n = 576, k = 576, rows = 32;
#ifdef FREEANE_CHAIN_HW
constexpr int td_size = 504;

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
#endif
} // namespace

int main(int argc, char **argv) {
    char * end = nullptr;
    const long requested = argc > 1 ? std::strtol(argv[1], &end, 10) : 2;
    if (argc > 3 || (argc == 3 && std::strcmp(argv[2], "--submit")) ||
        (end && *end) || requested < 1 || requested > 16) {
        std::fprintf(stderr, "usage: chain_probe [1..16] [--submit]\n");
        return 2;
    }
    const int passes = int(requested);
    const auto command = h13g::chain(n, k, passes);
    const auto decoded = h13g::decode(command.data(), command.size());
    if (!decoded.ok() || decoded.passes.size() != size_t(passes)) {
        std::fprintf(stderr, "refusing inconsistent chain: %s\n", decoded.error.c_str());
        return 1;
    }
    uint32_t td_count = 0;
    for (const auto & pass : decoded.passes) {
        if (pass.rows != rows || pass.n != n || pass.k != k || pass.tasks.size() != 4) return 1;
        td_count += uint32_t(pass.tasks.size());
    }
    std::printf("chain: %zu passes of %d rows, td_count %u\n", decoded.passes.size(), rows, td_count);
    if (argc < 3) return 0;
    // Submission can wedge the ANE driver (bo mapping held, refusing bo init).
    // Require explicit confirmation so a bare --submit cannot wedge it.
    if (!std::getenv("FREEANE_CHAIN_SUBMIT_CONFIRM")) {
        std::fprintf(stderr, "refusing submission without FREEANE_CHAIN_SUBMIT_CONFIRM=1\n");
        std::fprintf(stderr, "a failed submit wedges the driver until reload; decode-only is safe\n");
        return 2;
    }
#ifndef FREEANE_CHAIN_HW
    std::fprintf(stderr, "submission requires an Asahi Linux hardware build\n");
    return 2;
#else

    if (decoded.passes.size() > 1) {
        std::fprintf(stderr,"linked TileDMA passes are decode-only after a T8103 DART fault\n");
        return 1;
    }
    const int fd = h13g::open_device();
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

    // Each row has a different count of 1.5 values.
    // With 0.5 weights every dot is a multiple of 0.25 near 360, well inside
    // the accumulator range and exactly representable in FP16.
    auto x = static_cast<uint16_t *>(input.data);
    auto w = static_cast<uint16_t *>(weights.data);
    auto expect = static_cast<double *>(std::calloc(rows, sizeof(double)));
    if (!expect) return 1;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < k; ++c) {
            const bool high = c < 8*r;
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
        if (double(y[i]) != expect[i/n] && ++bad <= 4)
            std::fprintf(stderr, "Y[%d,%d]: %g expected %g\n", i/n, i%n,
                         double(y[i]), expect[i/n]);
    std::printf("submit: %.3f ms, output: %d bad of %d\n", elapsed, bad, rows*n);
    std::free(expect);
    return bad ? 1 : 0;
#endif
}
