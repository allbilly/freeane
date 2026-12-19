// Standalone base M1 1x1 matvec probe. See docs/m1-boundaries.md.
#include "../src/ane_linux.h"
#include "../src/device.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <time.h>

namespace {
using namespace h13g;
using word = uint32_t;
constexpr word engines = 16, stride = 64, descriptor = 628, payload = 640;
using Clock = std::chrono::steady_clock;
using Task = std::array<word, descriptor/4>;

// One input pixel, K input channels and N output channels. Each channel
// occupies one 64-byte plane. Constant weights start at BAR 1.
Task matvec(word n, word k) {
    Task t {};
    t[0] = (1u<<25) | (0x40u<<16);
    t[2] = 0x422;
    t[4] = 0xfff86a;
    t[6] = 0x30009800;
    t[8] = (5u<<24) | (36u<<12) | 37;
    t[9] = 0x21;
    size_t cursor = 10;
    auto packet = [&](word address, word count) {
        t.at(cursor++) = ((count-1)<<26) | address;
        cursor += count;
        return &t.at(cursor-count);
    };
    auto c = packet(0x1f800, 62);
    c[0] = stride;
    const word bytes = n*k*2/engines;
    for (word i = 0; i < engines; ++i) {
        c[2+i] = 0x81;
        c[18+i] = i*bytes;
        c[34+i] = bytes;
    }
    for (int i = 0; i < 4; ++i) c[50+i] = 0x80;

    auto common = packet(0, 16);
    common[0] = common[5] = 0x10001;
    common[1] = common[6] = 1;
    common[2] = 0x22;
    common[3] = k;
    common[4] = n;
    common[7] = 0x5000b421;
    common[8] = 0x2041;
    common[9] = 0x10001;
    common[10] = 1;
    common[13] = 0x244405;
    common[14] = 1<<20;
    auto src = packet(0x13800, 28);
    src[0] = 0x33881;
    src[1] = 0x8880;
    src[3] = src[4] = stride;
    src[5] = k*stride;
    src[14] = 0x1002031;
    src[16] = 0x100;
    auto l2 = packet(0x4800, 18);
    l2[1] = l2[12] = 0x500172;
    l2[3] = l2[14] = 16;
    l2[4] = l2[13] = k*16+48;
    l2[5] = l2[6] = k*16;
    l2[15] = n*16+32;
    l2[16] = l2[17] = n*16;
    packet(0x8800, 4);
    auto ne = packet(0xc800, 5);
    ne[0] = 0x82;
    ne[1] = 0x101c00;
    ne[4] = 0x3c00;
    auto dst = packet(0x17800, 7);
    dst[0] = 0xc1;
    dst[2] = dst[3] = stride;
    dst[4] = n*stride;
    dst[6] = 0x1302031;
    if (cursor != t.size()) std::abort();
    return t;
}

struct Plan {
    buffer command, input, output, bootstrap;
    word columns, per_engine;
    submit request {};
    bool prepare(int fd, word n, word k) {
        columns = n;
        const auto t = matvec(n, k);
        // Check the encoded CoeffDMAConfig, CoeffBaseAddr and CoeffBfrSize
        // for all 16 engines, independent of the requested sweep labels.
        per_engine = t[0xb4/4];
        if (per_engine*engines != n*k*2 || per_engine%64) return false;
        for (word i = 0; i < engines; ++i)
            if (t[0x34/4+i] != 0x81 || t[0x74/4+i] != i*per_engine ||
                t[0xb4/4+i] != per_engine) return false;
        if (!command.allocate(fd, payload+n*k*2) || !bootstrap.allocate(fd, descriptor) ||
            !input.allocate(fd, k*stride) || !output.allocate(fd, n*stride)) return false;
        std::memcpy(command.data, t.data(), descriptor);
        std::memcpy(bootstrap.data, t.data(), descriptor);
        auto weights = static_cast<uint16_t *>(command.data) + payload/2;
        std::fill_n(weights, n*k, 0x3800); // constant 0.5 under every interleave
        std::memset(input.data, 0, k*stride);
        for (word i = 0; i < k; ++i) static_cast<uint16_t *>(input.data)[i*stride/2] = 0x3c00;
        request = {payload, 1, descriptor, {command.bo.handle, 0, 0, 0, output.bo.handle,
                                          input.bo.handle}, bootstrap.bo.handle, 0};
        return true;
    }

    bool run(int fd) {
        if (ioctl(fd, _IOWR('d', 0x43, submit), &request)) {
            std::perror("matvec submit");
            return false;
        }
        return true;
    }

    bool verify(word k) const {
        const auto y = static_cast<const __fp16 *>(output.data);
        for (word i = 0; i < columns; ++i) {
            if (float(y[i*stride/2]) != k*0.5f) {
                std::fprintf(stderr, "N=%u K=%u channel %u: %g, expected %g\n",
                             columns, k, i, double(y[i*stride/2]), k*0.5);
                return false;
            }
        }
        return true;
    }
};

struct Experiment {
    const word n, k, parts;
    Plan plans[2];

    bool prepare(int fd) {
        for (word i = 0; i < parts; ++i)
            if (!plans[i].prepare(fd, n/parts, k)) return false;
        return true;
    }

    bool measure(int fd, int round) {
        for (word i = 0; i < parts; ++i)
            std::memset(plans[i].output.data, 0xff, (n/parts)*stride);
        timespec before {}, after {};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &before);
        auto start = Clock::now();
        for (word i = 0; i < parts; ++i)
            if (!plans[i].run(fd)) return false;
        auto stop = Clock::now();
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &after);
        for (word i = 0; i < parts; ++i)
            if (!plans[i].verify(k)) return false;
        if (round >= 0) {
            const double ns = std::chrono::duration<double, std::nano>(stop-start).count();
            const double cpu = (after.tv_sec-before.tv_sec)*1e9 + after.tv_nsec-before.tv_nsec;
            const word bytes = plans[0].per_engine;
            std::printf("%d,%u,%u,%u,%u,%u,%.3f,%.3f,%.3f\n", round, n, k, engines,
                        parts, bytes/1024, ns/1000, cpu/1000, double(bytes)*parts*engines/ns);
        }
        return true;
    }
};
}

int main() {
    h13g::connection device;
    int fd = device.fd = h13g::open_device();
    if (fd < 0) return 1;
    // Split N, concatenating disjoint output channels. Each partition has
    // its own weight BO. The 512x512 control includes real device work.
    Experiment tests[] = {
        {512,512,1,{}}, {1024,2048,1,{}}, {2048,2048,1,{}},
        {3840,2048,1,{}}, {4096,2048,1,{}}, {4352,2048,1,{}},
        {3840,2048,2,{}}, {4096,2048,2,{}}, {4352,2048,2,{}},
        {7936,2048,1,{}}, {8192,2048,1,{}}, {8448,2048,1,{}},
    };
    for (auto &test : tests) if (!test.prepare(fd)) return 1;
    std::array<unsigned, sizeof(tests)/sizeof(tests[0])> order;
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(8103);
    std::puts("round,n,k,engines,submits,KiB_per_engine_per_submit,wall_us,thread_us,GB_s");
    for (int round = -5; round < 101; ++round) {
        std::shuffle(order.begin(), order.end(), rng);
        for (auto index : order)
            if (!tests[index].measure(fd, round)) return 1;
    }
}
