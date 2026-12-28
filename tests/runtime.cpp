#include "../src/device.h"
#include "../src/ane_linux.h"
#include "../src/h13g_linear.h"
#include <vector>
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
static off_t offsets[32];
static int window_n;
freeane_weight * whisper_prepare_window(freeane_device *,int,int,const uint16_t *);

static uint16_t coefficient(int n, int k) {
    return uint16_t(0x3000 + (n*13+k*97)%4093);
}

// Check both halves against the original row-major weights, including
// each engine's short group after the first 32 channels.
static int check_window(int fd,const h13g::submit &req) {
    const int width = submits < 4 ? 512 : 476;
    const int half = submits%2, per_engine = window_n/32;
    const auto expected = h13g::kernel(window_n/2,384,width,2*per_engine,
                                        half*per_engine,half*1024*1024);
    h13g::KernelTask actual{};
    if (req.td_count != 1 || req.td_size != sizeof(actual) ||
        pread(fd,actual.data(),sizeof(actual),offsets[req.handles[0]]) != sizeof(actual) ||
        actual != expected || per_engine*384*2 > 40960) return -1;
    if (submits >= 2) return 0;
    std::vector<uint16_t> packed(window_n*384);
    const ssize_t bytes = packed.size()*2;
    if (pread(fd,packed.data(),bytes,offsets[req.handles[3]]) != bytes) return -1;
    for (int e=0;e<16;++e) {
        int pos = (2*e+half)*per_engine*384;
        for (int group : {32,per_engine-32}) {
            int first = half*window_n/2 + (group==32 ? 0 : 512) + e*group;
            for (int k=0;k<384;++k) for (int j=0;j<group;++j)
                if (packed[pos++] != coefficient(first+j,k)) return -1;
        }
    }
    return 0;
}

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
        if (bo.handle >= 32) return -1;
        offsets[bo.handle] = bo.offset;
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
        if (window_n) {
            int err = check_window(fd,*static_cast<h13g::submit *>(arg));
            ++submits;
            return err;
        }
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
    for (int n : {1152,1536}) {
        window_n = n;
        submits = 0;
        d = freeane_open();
        CHECK(d);
        std::vector<uint16_t> weights(n*384);
        for (int i=0;i<n;++i) for (int k=0;k<384;++k)
            weights[i*384+k] = coefficient(i,k);
        auto window = whisper_prepare_window(d,n,384,weights.data());
        std::vector<float> input(1500*384,1), output(1500*n);
        CHECK(window && freeane_run(window,1500,input.data(),output.data()) && submits == 6);
        freeane_weight_free(window);
        freeane_close(d);
        CHECK(!live);
    }
}
