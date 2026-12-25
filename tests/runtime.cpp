#include "../src/device.h"
#include <freeane.h>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <sys/ioctl.h>
#include <unistd.h>

// Exercise the Linux allocation and error paths using a sparse temporary
// file as the mmap backing store. No device node is opened.
static int allocations, live, submits, fail_at;
static bool bad_mapping;
static off_t end;

int h13g::open_device(const char *, const char *) {
    allocations = 0;
    end = 0;
    FILE *file = std::tmpfile();
    if (!file) return -1;
    int fd = dup(fileno(file));
    std::fclose(file);
    return fd;
}

extern "C" int __wrap_ioctl(int fd, unsigned long request, ...) {
    va_list args;
    va_start(args, request);
    void *arg = va_arg(args, void *);
    va_end(args);
    if (_IOC_TYPE(request) != 'd') return -1;
    switch (_IOC_NR(request)) {
    case 0x41: {
        if (++allocations == fail_at) return -1;
        struct { uint32_t handle, pad; uint64_t size, offset; } bo;
        if (_IOC_SIZE(request) != sizeof(bo)) return -1;
        std::memcpy(&bo, arg, sizeof(bo));
        bo.handle = allocations;
        bo.offset = bad_mapping ? 1 : end;
        end += bo.size;
        if (ftruncate(fd, end)) return -1;
        std::memcpy(arg, &bo, sizeof(bo));
        ++live;
        return 0;
    }
    case 0x42:
        --live;
        return 0;
    case 0x43:
        ++submits;
        errno = EIO;
        return -1;
    }
    return -1;
}

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed: %s\n", #expr); return 1; } } while (0)

int main() {
    for (fail_at = 1; fail_at <= 7; ++fail_at)
        CHECK(!freeane_open() && !live);
    fail_at = 0;
    bad_mapping = true;
    CHECK(!freeane_open() && !live);
    bad_mapping = false;
    auto d = freeane_open();
    CHECK(d && live == 7);
    const uint16_t w = 0x3800, inf = 0x7c00;
    fail_at = 8;
    CHECK(!freeane_prepare(d, 1, 1, &w) && live == 7);
    fail_at = 0;
    CHECK(!freeane_prepare(d, 1, 1, &inf) && live == 7);
    auto p = freeane_prepare(d, 1, 1, &w);
    CHECK(p && live == 8);
    auto second = freeane_prepare(d, 1, 1, &w);
    CHECK(second && live == 9);
    freeane_weight_free(second);
    float x = NAN, y = 3;
    CHECK(!freeane_run(p, 1, &x, &y) && !submits && y == 3);
    x = 1;
    CHECK(!freeane_run(p, 1, &x, &y) && submits == 1);
    CHECK(!freeane_run(p, 1, &x, &y) && submits == 1);
    CHECK(!freeane_prepare(d, 1, 1, &w) && !freeane_submissions(d));
    freeane_weight_free(p);
    freeane_close(d);
    CHECK(!live);
    d = freeane_open();
    CHECK(d && !freeane_matmul(d, 1, 1, 1, &x, &w, &y) && submits == 2 && live == 7);
    freeane_close(d);
    CHECK(!live);
}
