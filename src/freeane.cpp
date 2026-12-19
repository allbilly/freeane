#include "freeane.h"
#include "device.h"
#include "scaling.h"
#include "h13g_linear.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#ifndef FREEANE_SIM
#include "ane_linux.h"
#endif

namespace {
constexpr int batch = 32, max_k = 4096, max_n = 16384, td_size = 504;
constexpr size_t cmd_size = h13g::Program{}.size();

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
using h13g::buffer;
using h13g::connection;
using h13g::submit;
static_assert(cmd_size == 2304, "ANE program size");
#endif
}

struct freeane_device {
    std::mutex mutex;
    connection driver;
    buffer input, output, bootstrap, scratch, bias, constants;
    half_t x[max_k*batch], y[max_n*batch];
    uint64_t submissions = 0;
    bool retired = false;
};

struct linear_tile {
    buffer command, weights;
#ifdef FREEANE_RAW_PROBES
    buffer unscaled;
#endif
    std::unique_ptr<int[]> weight_shift;
    int col, inner;
    int n, k, pitch_n, pitch_k;
    int split;
    float limit[2];
};

struct freeane_weight {
    freeane_device * device;
    int n, k;
    size_t count, chunks;
    bool has_reduction;
    std::unique_ptr<linear_tile[]> tiles;
};

freeane_device * freeane_open() {
    std::unique_ptr<freeane_device> d(new (std::nothrow) freeane_device);
    if (!d) return nullptr;
#ifdef FREEANE_SIM
    int fd = 0;
#else
    int fd = d->driver.fd = h13g::open_device();
#endif
    if (fd < 0 || !d->input.allocate(fd, sizeof(d->x)) || !d->output.allocate(fd, sizeof(d->y)) ||
        !d->bootstrap.allocate(fd, td_size) || !d->scratch.allocate(fd, sizeof(d->x)) ||
        !d->bias.allocate(fd, max_n*2) || !d->constants.allocate(fd, 16384)) return nullptr;
    return d.release();
}

void freeane_close(freeane_device * d) { delete d; }

uint64_t freeane_submissions(freeane_device * d) {
    if (!d) return 0;
    std::lock_guard<std::mutex> lock(d->mutex);
    return d->submissions;
}

int freeane_supported(int n, int k) {
    return n > 0 && k > 0 && size_t(n) <= PTRDIFF_MAX/sizeof(uint16_t)/size_t(k);
}

// Each tile owns one command and its transposed, zero-padded weight surface.
static bool prepare_tile(linear_tile * p, int fd, int n, int k, const uint16_t * w, size_t stride) {
    p->k = k;
    p->n = n;
    const int K = p->pitch_k = std::max(768, (k+31) & ~31);
    const int N = p->pitch_n = std::max(768, (n+31) & ~31);
    if (!p->command.allocate(fd, cmd_size+1) ||
        !p->weights.allocate(fd, K*N*2)) return false;
    const auto program = h13g::linear(N, K);
    std::memcpy(p->command.data, program.data(), cmd_size);

    // Transpose into contiguous DMA writes, padding the final tile.
    std::unique_ptr<float[]> sums(new (std::nothrow) float[2*n]());
    if (!sums) return false;
    auto packed = static_cast<uint16_t *>(p->weights.data);
    if (K != k || N != n) std::memset(packed, 0, K*N*2);
    for (int j = 0; j < k; ++j) {
        float * partial = sums.get() + (j < k/2 ? 0 : n);
        for (int i = 0; i < n; ++i) {
            uint16_t bits = w[i*stride+j];
            half_t v;
            std::memcpy(&v, &bits, 2);
            partial[i] += std::fabs(float(v));
            packed[j*N+i] = bits;
        }
    }
    float bound = 1;
    for (int i = 0; i < n; ++i) {
        const float total = sums[i] + sums[n+i];
        if (!std::isfinite(total)) return false;
        bound = std::max(bound, total);
    }
    // A shared activation scale can leave small output channels with fewer
    // than ten fractional bits on the 2^-16 product grid. Lift such weight
    // rows by an exact power of two, keeping the original tile bound.
    const float target = std::min(bound, 16384.f);
    float left = 0, right = 0;
    for (int i = 0; i < n; ++i) {
        const float total = sums[i] + sums[n+i];
        if (total > 0 && total < target/1024) {
            if (!p->weight_shift) {
                p->weight_shift.reset(new (std::nothrow) int[n]());
                if (!p->weight_shift) return false;
#ifdef FREEANE_RAW_PROBES
                if (!p->unscaled.allocate(fd, K*N*2)) return false;
                std::memcpy(p->unscaled.data, packed, K*N*2);
#endif
            }
            int shift = std::ilogb(target)-std::ilogb(total);
            if (std::ldexp(total, shift) > target) --shift;
            p->weight_shift[i] = shift;
            const float gain = std::ldexp(1.f, shift);
            sums[i] *= gain;
            sums[n+i] *= gain;
            for (int j = 0; j < k; ++j) {
                half_t v = static_cast<half_t>(activation(packed[j*N+i])*gain);
                std::memcpy(packed+j*N+i, &v, 2);
            }
        }
        left = std::max(left, sums[i]);
        right = std::max(right, sums[n+i]);
    }
    // The positive endpoint is already Inf on M1. Leave room for binary16
    // input rounding (up to 16 at this magnitude), norm and product rounding.
    constexpr float safe = 32736.f;
    // Split high-gain reductions when both halves lower the worst prefix
    // bound for unit activations. A concentrated product needs scaling alone.
    p->split = bound >= 32768.f && std::max(left, right) < bound ? k/2 : 0;
    p->limit[0] = safe / (p->split ? std::max(1.f, left) : bound);
    p->limit[1] = safe / std::max(1.f, right);
    return true;
}

freeane_weight * freeane_prepare(freeane_device * d, int n, int k, const uint16_t * w) {
    if (!d || !w || !freeane_supported(n, k)) return nullptr;
    std::lock_guard<std::mutex> lock(d->mutex);
    if (d->retired) return nullptr;
    std::unique_ptr<freeane_weight> p(new (std::nothrow) freeane_weight);
    if (!p) return nullptr;
    p->device = d;
    p->n = n;
    p->k = k;
    const size_t columns = 1 + (n-1)/max_n, chunks = 1 + (k-1)/max_k;
    p->count = columns*chunks;
    p->chunks = chunks;
    p->has_reduction = chunks > 1;
    p->tiles.reset(new (std::nothrow) linear_tile[p->count]);
    if (!p->tiles) return nullptr;
    for (size_t i = 0; i < p->count; ++i) {
        auto &tile = p->tiles[i];
        tile.col = int(i/chunks)*max_n;
        tile.inner = int(i%chunks)*max_k;
        if (!prepare_tile(&tile, d->driver.fd, std::min(max_n, n-tile.col),
                          std::min(max_k, k-tile.inner), w + size_t(tile.col)*k + tile.inner, k))
            return nullptr;
        if (tile.split) p->has_reduction = true;
    }
    return p.release();
}

void freeane_weight_free(freeane_weight * p) {
    if (!p) return;
    std::lock_guard<std::mutex> lock(p->device->mutex);
    delete p;
}

template<class Input>
static int run_tile(freeane_device * d, const linear_tile * p, int m,
                    const Input * x, float * y, size_t x_stride, size_t y_stride,
                    const uint16_t * raw_x, uint16_t * raw_y, int part = 0,
                    double * wide = nullptr) {
    const int K = p->pitch_k, N = p->pitch_n;
#ifdef FREEANE_RAW_PROBES
    const auto &weights = raw_x && p->weight_shift ? p->unscaled : p->weights;
#else
    const auto &weights = p->weights;
#endif
    // Reuse the packed matrix, masking the other K interval with zeros.
    // The raw hardware probe always submits the original dot product.
    const int start = part ? p->split : 0;
    const int end = !part && p->split && !raw_x ? p->split : p->k;
    std::memcpy(d->bootstrap.data, p->command.data, td_size);
    auto header = static_cast<uint32_t *>(d->bootstrap.data);
    header[0] = (header[0] & ~(0xffu<<16)) | (0x40u<<16);
    while (m) {
        int rows = std::min(m, batch);
        row_scale scale[batch];
        std::memset(d->x, 0, batch*K*2);
        for (int i = 0; i < rows; ++i) {
            if (raw_x) std::memcpy(d->x+i*K, raw_x+i*x_stride, p->k*2);
            else if (!scale_row(x+i*x_stride+start, end-start, p->limit[part],
                                d->x+i*K+start, scale[i])) return 0;
        }
        std::memcpy(d->input.data, d->x, batch*K*2);
        // Poison output with NaNs so incomplete submissions cannot return stale results.
        std::memset(d->output.data, 0xff, rows*N*2);
#ifdef FREEANE_SIM
        // The RTL writes pairs. For an odd tail the partner is a padded column.
        extern bool simulate_linear(const void *, const void *, const void *, void *, int, int, int, int);
        if (!simulate_linear(p->command.data, d->input.data, weights.data,
                             d->output.data, rows, (p->n+1)&~1, K, N)) return 0;
#else
        submit request {cmd_size, 4, td_size, {p->command.bo.handle, 0, d->constants.bo.handle,
            d->scratch.bo.handle, d->input.bo.handle, weights.bo.handle, d->bias.bo.handle,
            d->output.bo.handle}, d->bootstrap.bo.handle, 0};
        if (ioctl(d->driver.fd, _IOWR('d', 0x43, submit), static_cast<void *>(&request))) {
            d->retired = true;
            std::perror("FreeANE submit");
            return 0;
        }
#endif
        ++d->submissions;
        std::memcpy(d->y, d->output.data, rows*N*2);
        if (raw_x) {
            for (int i=0; i<rows; ++i) std::memcpy(raw_y+i*y_stride, d->y+i*N, p->n*2);
            m -= rows;
            if (m) {
                raw_x += rows*x_stride;
                raw_y += rows*y_stride;
            }
            continue;
        }
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < p->n; ++j) {
                const int shift = p->weight_shift ? p->weight_shift[j] : 0;
                if (wide) {
                    wide[i*p->n+j] += std::ldexp(double(d->y[i*N+j]), -scale[i].shift-shift);
                    continue;
                }
                float value = scale[i].undo(float(d->y[i*N+j]), shift);
                float &result = y[i*y_stride+j];
                if (p->inner || part) value += result;
                if (!std::isfinite(value)) return 0;
                result = value;
            }
        }
        m -= rows;
        if (m) {
            x += rows*x_stride;
            y += rows*y_stride;
        }
    }
    return 1;
}

template<class Input>
static int run(const freeane_weight * p, int m, const Input * x, float * y) {
    if (!p || m < 1 || !x || !y ||
        size_t(m) > PTRDIFF_MAX/sizeof(Input)/size_t(p->k) ||
        size_t(m) > PTRDIFF_MAX/sizeof(float)/size_t(p->n)) return 0;
    std::lock_guard<std::mutex> lock(p->device->mutex);
    if (p->device->retired) return 0;
    // A finite FP32 result can have unrepresentable intermediate K sums.
    // 2^80 * INT_MAX * max_binary16 still fits in FP32. Only extreme
    // activation exponents need a wider scratch stripe for host reduction.
    if (sizeof(Input) == sizeof(float) && p->has_reduction &&
        std::any_of(x, x+size_t(m)*p->k, [](Input v) {
            float a = std::fabs(activation(v));
            return a >= std::ldexp(1.f, 80) || (a && a < std::ldexp(1.f, -100));
        })) {
        std::unique_ptr<double[]> sums(new (std::nothrow) double[std::min(batch,m)*std::min(max_n,p->n)]);
        if (!sums) return 0;
        for (int rows; m; m -= rows) {
            rows = std::min(m, batch);
            for (size_t base = 0; base < p->count; base += p->chunks) {
                const auto &stripe = p->tiles[base];
                std::fill_n(sums.get(), rows*stripe.n, 0.);
                for (size_t i = base; i < base+p->chunks; ++i) {
                    const auto &tile = p->tiles[i];
                    for (int part = 0; part < (tile.split ? 2 : 1); ++part)
                        if (!run_tile(p->device, &tile, rows, x+tile.inner, y, p->k, p->n,
                                      nullptr, nullptr, part, sums.get())) return 0;
                }
                for (int i = 0; i < rows; ++i) for (int j = 0; j < stripe.n; ++j) {
                    const double value = sums[i*stripe.n+j];
                    if (!(std::fabs(value) <= std::numeric_limits<float>::max())) return 0;
                    y[size_t(i)*p->n+stripe.col+j] = float(value);
                }
            }
            x += size_t(rows)*p->k;
            y += size_t(rows)*p->n;
        }
        return 1;
    }
    // K chunks for each output stripe are consecutive. The first overwrites
    // the output; later chunks add their independently rescaled FP32 values.
    for (size_t i = 0; i < p->count; ++i) {
        const auto &tile = p->tiles[i];
        for (int part = 0; part < (tile.split ? 2 : 1); ++part)
            if (!run_tile(p->device, &tile, m, x+tile.inner, y+tile.col,
                          p->k, p->n, nullptr, nullptr, part)) return 0;
    }
    return 1;
}

int freeane_run(const freeane_weight * p, int m, const float * x, float * y) {
    return run(p, m, x, y);
}

int freeane_run_fp16(const freeane_weight * p, int m, const uint16_t * x, float * y) {
    return run(p, m, x, y);
}

#ifdef FREEANE_RAW_PROBES
// Test-only: finite binary16 inputs, no scale or nonfinite output filtering.
extern "C" int freeane_probe(const freeane_weight * p, int m, const uint16_t * x, uint16_t * y) {
    if (!p || p->count != 1 || m < 1 || !x || !y) return 0;
    std::lock_guard<std::mutex> lock(p->device->mutex);
    if (p->device->retired) return 0;
    return run_tile<float>(p->device, &p->tiles[0], m, nullptr, nullptr, p->k, p->n, x, y);
}
#endif
