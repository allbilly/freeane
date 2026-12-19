// M1 register stream and Linux ABI adapted from qwen3.c/ane (LICENSE.qwen3.c).
#include "freeane.h"
#include "scaling.h"
#include "linear_template.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <new>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {
constexpr int batch = 32, max_k = 4096, max_n = 16384, td_size = 504;
constexpr size_t cmd_size = sizeof(ane_linear_template);

#ifdef FREEANE_SIM
using half_t = _Float16;
struct buffer {
    void * data = nullptr;
    bool allocate(int, size_t bytes) { return (data = std::calloc(1, bytes)) != nullptr; }
    ~buffer() { std::free(data); }
};
struct connection { int fd = 0; };
#else
using half_t = __fp16;
// Asahi ane_accel UAPI (Eileen Yoon).
struct bo_init { uint32_t handle, pad; uint64_t size, offset; };
struct bo_free { uint32_t handle, pad; };
struct submit {
    uint64_t tsk_size;
    uint32_t td_count, td_size, handles[32], btsp_handle, pad;
};
static_assert(sizeof(bo_init) == 24 && sizeof(submit) == 152 && cmd_size == 2304, "ANE ABI");

struct buffer {
    int fd = -1;
    bo_init bo {};
    void * data = MAP_FAILED;
    bool allocate(int device, size_t bytes) {
        fd = device;
        const size_t page = getpagesize();
        bo.size = (bytes + page - 1) & ~(page - 1);
        if (ioctl(fd, _IOWR('d', 0x41, bo_init), &bo) || !bo.handle) return false;
        data = mmap(nullptr, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, bo.offset);
        return data != MAP_FAILED;
    }
    ~buffer() {
        if (data != MAP_FAILED) munmap(data, bo.size);
        if (bo.handle) {
            bo_free request {bo.handle, 0};
            ioctl(fd, _IOWR('d', 0x42, bo_free), &request);
        }
    }
};

struct connection {
    int fd = -1;
    ~connection() { if (fd >= 0) close(fd); }
};

bool supported_host() {
    char data[4096];
    int fd = open("/proc/device-tree/compatible", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    ssize_t bytes = read(fd, data, sizeof(data));
    close(fd);
    if (bytes <= 0 || !memmem(data, bytes, "apple,t8103", sizeof("apple,t8103"))) return false;
    if (!realpath("/sys/class/accel/accel0/device/driver", data)) return false;
    return std::strcmp(std::strrchr(data, '/'), "/ane") == 0;
}
#endif
}

struct freeane_device {
    std::mutex mutex;
    connection driver;
    buffer input, output, bootstrap, scratch, bias, constants;
    half_t x[max_k*batch], y[max_n*batch];
    uint64_t submissions = 0;
};

struct freeane_weight {
    freeane_device * device;
    buffer command, weights;
    int n, k, pitch_n, pitch_k;
    float limit;
};

freeane_device * freeane_open() {
#ifndef FREEANE_SIM
    if (!supported_host()) return nullptr;
#endif
    std::unique_ptr<freeane_device> d(new (std::nothrow) freeane_device);
    if (!d) return nullptr;
#ifdef FREEANE_SIM
    int fd = 0;
#else
    int fd = d->driver.fd = open("/dev/accel/accel0", O_RDWR | O_CLOEXEC);
#endif
    if (fd < 0 || !d->input.allocate(fd, sizeof(d->x)) || !d->output.allocate(fd, sizeof(d->y)) ||
        !d->bootstrap.allocate(fd, td_size) || !d->scratch.allocate(fd, sizeof(d->x)) ||
        !d->bias.allocate(fd, max_n*2) || !d->constants.allocate(fd, 16384)) return nullptr;
    return d.release();
}

void freeane_close(freeane_device * d) { delete d; }

uint64_t freeane_submissions(freeane_device * d) {
    std::lock_guard<std::mutex> lock(d->mutex);
    return d->submissions;
}

int freeane_supported(int n, int k) {
    return n >= 192 && n <= max_n && n % 32 == 0 && k >= 192 && k <= max_k && k % 32 == 0;
}

freeane_weight * freeane_prepare(freeane_device * d, int n, int k, const uint16_t * w) {
    if (!d || !w || !freeane_supported(n, k)) return nullptr;
    std::lock_guard<std::mutex> lock(d->mutex);
    std::unique_ptr<freeane_weight> p(new (std::nothrow) freeane_weight);
    if (!p) return nullptr;
    p->device = d;
    p->k = k;
    p->n = n;
    int K = p->pitch_k = std::max(768, k);
    int N = p->pitch_n = std::max(768, n);
    if (!p->command.allocate(d->driver.fd, cmd_size+1) ||
        !p->weights.allocate(d->driver.fd, K*N*2)) return nullptr;
    uint32_t program[cmd_size/4];
    std::memcpy(program, ane_linear_template, cmd_size);
    for (auto a : ane_k_patches) program[a.offset/4] += (K-768)*a.scale;
    for (auto a : ane_n_patches) program[a.offset/4] += (N-768)*a.scale;
    program[0x37c/4] = program[0x384/4] = program[0x388/4] = K*N*2;
    std::memcpy(p->command.data, program, cmd_size);

    // Transpose into contiguous DMA writes, padding small SmolLM projections.
    std::unique_ptr<float[]> sums(new (std::nothrow) float[n]());
    if (!sums) return nullptr;
    auto packed = static_cast<uint16_t *>(p->weights.data);
    if (K != k || N != n) std::memset(packed, 0, K*N*2);
    for (int j = 0; j < k; ++j) {
        for (int i = 0; i < n; ++i) {
            uint16_t bits = w[i*k+j];
            half_t v;
            std::memcpy(&v, &bits, 2);
            sums[i] += std::fabs(float(v));
            packed[j*N+i] = bits;
        }
    }
    float bound = 1;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(sums[i])) return nullptr;
        bound = std::max(bound, sums[i]);
    }
    p->limit = 32768.f / bound;
    return p.release();
}

void freeane_weight_free(freeane_weight * p) {
    if (!p) return;
    std::lock_guard<std::mutex> lock(p->device->mutex);
    delete p;
}

static int run_linear(const freeane_weight * p, int m, const float * x, float * y,
                      const uint16_t * raw_x, uint16_t * raw_y) {
    if (!p || m < 1 || (raw_x ? !raw_y : (!x || !y))) return 0;
    auto d = p->device;
    std::lock_guard<std::mutex> lock(d->mutex);
    const int K = p->pitch_k, N = p->pitch_n;
    std::memcpy(d->bootstrap.data, p->command.data, td_size);
    auto header = static_cast<uint32_t *>(d->bootstrap.data);
    header[0] = (header[0] & ~(0xffu<<16)) | (0x40u<<16);
    while (m) {
        int rows = std::min(m, batch);
        float scale[batch];
        std::memset(d->x, 0, batch*K*2);
        for (int i = 0; i < rows; ++i) {
            if (raw_x) std::memcpy(d->x+i*K, raw_x+i*p->k, p->k*2);
            else if (!scale_row(x+i*p->k, p->k, p->limit, d->x+i*K, scale[i])) return 0;
        }
        std::memcpy(d->input.data, d->x, batch*K*2);
        // Poison output with NaNs so incomplete submissions cannot return stale results.
        std::memset(d->output.data, 0xff, rows*N*2);
#ifdef FREEANE_SIM
        extern bool simulate_linear(const void *, const void *, const void *, void *, int, int, int, int);
        if (!simulate_linear(p->command.data, d->input.data, p->weights.data,
                             d->output.data, rows, p->n, K, N)) return 0;
#else
        submit request {cmd_size, 4, td_size, {p->command.bo.handle, 0, d->constants.bo.handle,
            d->scratch.bo.handle, d->input.bo.handle, p->weights.bo.handle, d->bias.bo.handle,
            d->output.bo.handle}, d->bootstrap.bo.handle, 0};
        if (ioctl(d->driver.fd, _IOWR('d', 0x43, submit), &request)) {
            std::perror("FreeANE submit");
            return 0;
        }
#endif
        ++d->submissions;
        std::memcpy(d->y, d->output.data, rows*N*2);
        if (raw_x) {
            for (int i=0; i<rows; ++i) std::memcpy(raw_y+i*p->n, d->y+i*N, p->n*2);
            raw_x += rows*p->k;
            raw_y += rows*p->n;
            m -= rows;
            continue;
        }
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < p->n; ++j) {
                float value = float(d->y[i*N+j]) / scale[i];
                if (!std::isfinite(value)) return 0;
                y[i*p->n+j] = value;
            }
        }
        x += rows*p->k;
        y += rows*p->n;
        m -= rows;
    }
    return 1;
}

int freeane_run(const freeane_weight * p, int m, const float * x, float * y) {
    return run_linear(p, m, x, y, nullptr, nullptr);
}

#ifdef FREEANE_RAW_PROBES
// Test-only: finite binary16 inputs, no scale or nonfinite output filtering.
extern "C" int freeane_probe(const freeane_weight * p, int m, const uint16_t * x, uint16_t * y) {
    return run_linear(p, m, nullptr, nullptr, x, y);
}
#endif
