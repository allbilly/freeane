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
#include <atomic>
#include <condition_variable>
#include <sched.h>
#include <thread>
#include <vector>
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

struct copy_pool {
    struct job {
        uint8_t * dst = nullptr;
        const uint8_t * src = nullptr;
        size_t total = 0, step = 1024;
        std::atomic<uint64_t> gen{0};
        std::atomic<size_t> next{0}, done{0};
        std::atomic<int> busy{0};
    };
    job jobs[8];
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> sleeping{0};
    std::atomic<bool> hot{false};
    uint64_t cur = 0;
    bool init = false, stop = false, running = false;

    static void pause() {
#if defined(__aarch64__)
        asm volatile("yield");
#endif
    }
    static void work(job & j) {
        for (;;) {
            size_t off = j.next.fetch_add(j.step, std::memory_order_relaxed);
            if (off >= j.total) break;
            size_t len = std::min(j.step, j.total - off);
            std::memcpy(j.dst + off, j.src + off, len);
            j.done.fetch_add(len, std::memory_order_release);
        }
    }
    void start(void * d, const void * s, size_t bytes, bool keep_hot) {
        if (bytes < 8192) { std::memcpy(d, s, bytes); return; }
        if (!init) {
            init = true;
            cpu_set_t set;
            int cpus = sched_getaffinity(0, sizeof(set), &set) == 0 ? CPU_COUNT(&set) : 1;
            int n = std::max(0, std::min(3, cpus - 1));
            for (int i = 0; i < n; ++i) threads.emplace_back([this] {
                uint64_t seen = 0;
                for (;;) {
                    uint64_t e = epoch.load(std::memory_order_acquire);
                    for (int k = 0; e == seen && hot.load(std::memory_order_relaxed) && k < 20000; ++k) {
                        pause();
                        e = epoch.load(std::memory_order_acquire);
                    }
                    if (e == seen) {
                        std::unique_lock<std::mutex> lk(mu);
                        sleeping.fetch_add(1);
                        cv.wait(lk, [&] { return stop || epoch.load() != seen; });
                        sleeping.fetch_sub(1, std::memory_order_relaxed);
                        if (stop) return;
                        e = epoch.load(std::memory_order_acquire);
                    }
                    seen = e;
                    job & j = jobs[e & 7];
                    j.busy.fetch_add(1, std::memory_order_seq_cst);
                    if (j.gen.load(std::memory_order_seq_cst) == e) work(j);
                    j.busy.fetch_sub(1, std::memory_order_release);
                }
            });
        }
        if (threads.empty()) { std::memcpy(d, s, bytes); return; }
        uint64_t g = ++cur;
        job & j = jobs[g & 7];
        j.gen.store(0, std::memory_order_seq_cst);
        for (int k = 0; j.busy.load(std::memory_order_seq_cst) > 0; ++k)
            if (k < 2000) pause(); else sched_yield();
        j.dst = static_cast<uint8_t *>(d);
        j.src = static_cast<const uint8_t *>(s);
        j.total = bytes;
        j.step = std::max<size_t>(1024, (bytes / 16) & ~size_t(63));
        j.next.store(0, std::memory_order_relaxed);
        j.done.store(0, std::memory_order_relaxed);
        j.gen.store(g, std::memory_order_release);
        hot.store(keep_hot, std::memory_order_relaxed);
        running = true;
        epoch.store(g);
        if (sleeping.load()) { std::lock_guard<std::mutex> lk(mu); cv.notify_all(); }
    }
    void finish(bool cool = false) {
        if (cool) hot.store(false, std::memory_order_relaxed);
        if (!running) return;
        running = false;
        job & j = jobs[cur & 7];
        work(j);
        for (int k = 0; j.done.load(std::memory_order_acquire) < j.total; ++k)
            if (k < 2000) pause(); else sched_yield();
    }
    ~copy_pool() {
        finish(true);
        if (!threads.empty()) {
            { std::lock_guard<std::mutex> lk(mu); stop = true; }
            cv.notify_all();
            for (auto & t : threads) t.join();
        }
    }
};
#endif
}

struct freeane_device {
    std::mutex mutex;
    connection driver;
    buffer input, output, output2, bootstrap, scratch, bias, constants;
    half_t x[max_k*batch], y[max_n*batch];
#ifndef FREEANE_SIM
    copy_pool pool;
#endif
    uint64_t submissions = 0;
    bool retired = false;
};

struct linear_tile {
    buffer command, weights;
#ifdef FREEANE_RAW_PROBES
    buffer unscaled;
#endif
    uint8_t boot[td_size];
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
    std::memset(d->input.data, 0, sizeof(d->x));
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
    const int K = p->pitch_k = (k+31) & ~31;
    const int N = p->pitch_n = (n+31) & ~31;
    if (!p->command.allocate(fd, cmd_size+1) ||
        !p->weights.allocate(fd, K*N*2)) return false;
    const auto program = h13g::linear(N, K);
    std::memcpy(p->command.data, program.data(), cmd_size);
    std::memcpy(p->boot, program.data(), td_size);
    uint32_t h0;
    std::memcpy(&h0, p->boot, 4);
    h0 = (h0 & ~(0xffu<<16)) | (0x40u<<16);
    std::memcpy(p->boot, &h0, 4);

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
    const int tile_n = std::min(max_n, int((size_t(32) << 20) / size_t((std::min(k, max_k) + 31) & ~31)) & ~31);
    const size_t columns = 1 + (n-1)/tile_n, chunks = 1 + (k-1)/max_k;
    p->count = columns*chunks;
    p->chunks = chunks;
    p->has_reduction = chunks > 1;
    p->tiles.reset(new (std::nothrow) linear_tile[p->count]);
    if (!p->tiles) return nullptr;
    for (size_t i = 0; i < p->count; ++i) {
        auto &tile = p->tiles[i];
        tile.col = int(i/chunks)*tile_n;
        tile.inner = int(i%chunks)*max_k;
        if (!prepare_tile(&tile, d->driver.fd, std::min(tile_n, n-tile.col),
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

template<bool Add>
static uint32_t store_row(const half_t * src, float * dst, int n, float inv) {
    uint32_t bad = 0;
    for (int j = 0; j < n; ++j) {
        float v = float(src[j]) * inv;
        if (Add) v += dst[j];
        uint32_t b;
        std::memcpy(&b, &v, 4);
        bad |= (b & 0x7f800000u) == 0x7f800000u;
        dst[j] = v;
    }
    return bad;
}

static bool unpack_tile(const freeane_device * d, const linear_tile * p, int rows,
                        const row_scale * scale, float * y, size_t y_stride,
                        uint16_t * raw_y, int part, double * wide) {
    const int N = p->pitch_n;
    if (raw_y) {
        for (int i = 0; i < rows; ++i) std::memcpy(raw_y+i*y_stride, d->y+i*N, p->n*2);
        return true;
    }
    const bool add = p->inner || part;
    for (int i = 0; i < rows; ++i) {
        const half_t * src = d->y + i*N;
        float * dst = y + i*y_stride;
        if (!wide && !p->weight_shift && scale[i].inv) {
            if (add ? store_row<true>(src, dst, p->n, scale[i].inv)
                    : store_row<false>(src, dst, p->n, scale[i].inv)) return false;
            continue;
        }
        for (int j = 0; j < p->n; ++j) {
            const int shift = p->weight_shift ? p->weight_shift[j] : 0;
            if (wide) {
                wide[i*p->n+j] += std::ldexp(double(src[j]), -scale[i].shift-shift);
                continue;
            }
            float value = scale[i].undo(float(src[j]), shift);
            if (add) value += dst[j];
            if (!std::isfinite(value)) return false;
            dst[j] = value;
        }
    }
    return true;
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
    std::memcpy(d->bootstrap.data, p->boot, td_size);
#ifndef FREEANE_SIM
    if (m > batch && !d->output2.bo.handle) d->output2.allocate(d->driver.fd, sizeof(d->y));
    const bool dbl = m > batch && d->output2.data != MAP_FAILED;
#else
    const bool dbl = false;
#endif
    bool pending = false;
    int p_rows = 0, step = 0;
    row_scale p_scale[batch];
    float * p_y = nullptr;
    uint16_t * p_raw_y = nullptr;
    auto drain = [&]() -> bool {
        if (!pending) return true;
        pending = false;
#ifndef FREEANE_SIM
        d->pool.finish();
#endif
        return unpack_tile(d, p, p_rows, p_scale, p_y, y_stride, p_raw_y, part, wide);
    };
    while (m) {
        int rows = std::min(m, batch);
        row_scale scale[batch];
        std::memset(d->x, 0, rows*K*2);
        for (int i = 0; i < rows; ++i) {
            if (raw_x) std::memcpy(d->x+i*K, raw_x+i*x_stride, p->k*2);
            else if (!scale_row(x+i*x_stride+start, end-start, p->limit[part],
                                d->x+i*K+start, scale[i])) {
#ifndef FREEANE_SIM
                d->pool.finish(true);
#endif
                return 0;
            }
        }
        std::memcpy(d->input.data, d->x, rows*K*2);
        auto & out = (dbl && (step & 1)) ? d->output2 : d->output;
        // Poison output with NaNs so incomplete submissions cannot return stale results.
        std::memset(out.data, 0xff, rows*N*2);
#ifdef FREEANE_SIM
        // The RTL writes pairs. For an odd tail the partner is a padded column.
        extern bool simulate_linear(const void *, const void *, const void *, void *, int, int, int, int);
        if (!simulate_linear(p->command.data, d->input.data, weights.data,
                             out.data, rows, (p->n+1)&~1, K, N)) return 0;
#else
        submit request {cmd_size, 4, td_size, {p->command.bo.handle, 0, d->constants.bo.handle,
            d->scratch.bo.handle, d->input.bo.handle, weights.bo.handle, d->bias.bo.handle,
            out.bo.handle}, d->bootstrap.bo.handle, 0};
        if (ioctl(d->driver.fd, _IOWR('d', 0x43, submit), static_cast<void *>(&request))) {
            d->pool.finish(true);
            d->retired = true;
            std::perror("FreeANE submit");
            return 0;
        }
#endif
        ++d->submissions;
        if (!drain()) {
#ifndef FREEANE_SIM
            d->pool.finish(true);
#endif
            return 0;
        }
#ifdef FREEANE_SIM
        std::memcpy(d->y, out.data, rows*N*2);
#else
        if (rows > 1) d->pool.start(d->y, out.data, size_t(rows)*N*2, m > rows);
        else std::memcpy(d->y, out.data, size_t(rows)*N*2);
#endif
        pending = true;
        p_rows = rows;
        if (!raw_x) std::memcpy(p_scale, scale, rows*sizeof(row_scale));
        p_y = y;
        p_raw_y = raw_y;
        if (!dbl && !drain()) return 0;
        m -= rows;
        ++step;
        if (m) {
            if (raw_x) { raw_x += rows*x_stride; raw_y += rows*y_stride; }
            else { x += rows*x_stride; y += rows*y_stride; }
        }
    }
    return drain() ? 1 : 0;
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

// Block fusion is implemented by the macOS backend only.
freeane_weight * freeane_prepare_ffn(freeane_device *, int, int, const uint16_t *, const uint16_t *, int, const uint16_t *) {
    return nullptr;
}

int freeane_run_ffn(const freeane_weight *, int, const float *, float *) {
    return 0;
}
