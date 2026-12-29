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
#ifdef FREEANE_KDM_PROFILE
#include <chrono>
#endif
#ifndef FREEANE_SIM
#include "ane_linux.h"
#include <atomic>
#include <condition_variable>
#include <sched.h>
#include <thread>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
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
constexpr int kdm_engines = 16, kdm_desc = 628, kdm_payload = 640, kdm_max_w = 512;
static_assert(cmd_size == 2304, "ANE program size");

struct copy_pool {
    using range_fn = void (*)(void *, size_t, size_t);
    struct job {
        range_fn fn = nullptr;
        void * ctx = nullptr;
        size_t total = 0, step = 1;
        std::atomic<uint64_t> gen{0};
        std::atomic<size_t> next{0}, done{0};
        std::atomic<int> busy{0};
    };
    job jobs[8];
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> sleeping{0}, waiter{0};
    std::atomic<bool> hot{false};
    uint64_t cur = 0;
    bool init = false, stop = false, running = false;

    static void pause() {
#if defined(__aarch64__)
        asm volatile("yield");
#endif
    }
    void work(job & j) {
        for (;;) {
            size_t off = j.next.fetch_add(j.step, std::memory_order_relaxed);
            if (off >= j.total) break;
            size_t len = std::min(j.step, j.total - off);
            j.fn(j.ctx, off, off + len);
            if (j.done.fetch_add(len, std::memory_order_seq_cst) + len >= j.total &&
                waiter.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mu);
                done_cv.notify_all();
            }
        }
    }
    void ensure_init() {
        if (init) return;
        init = true;
        cpu_set_t set;
        int ncpus = 0;
        if (sched_getaffinity(0, sizeof(set), &set) == 0) ncpus = CPU_COUNT(&set);
        int n = std::min(7, ncpus > 1 ? ncpus - 1 : 0);
        for (int i = 0; i < n; ++i) {
            threads.emplace_back([this] {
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
    }
    void start(range_fn fn, void * ctx, size_t total, size_t step, bool keep_hot) {
        ensure_init();
        if (threads.empty() || total <= step) { fn(ctx, 0, total); return; }
        uint64_t g = ++cur;
        job & j = jobs[g & 7];
        j.gen.store(0, std::memory_order_seq_cst);
        for (int k = 0; j.busy.load(std::memory_order_seq_cst) > 0; ++k)
            if (k < 2000) pause(); else sched_yield();
        j.fn = fn;
        j.ctx = ctx;
        j.total = total;
        j.step = step;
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
        if (j.done.load(std::memory_order_acquire) >= j.total) return;
        waiter.store(1, std::memory_order_seq_cst);
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return j.done.load(std::memory_order_seq_cst) >= j.total; });
        waiter.store(0, std::memory_order_relaxed);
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
    static constexpr size_t x_bytes = size_t(max_k)*batch*sizeof(half_t);
    static constexpr size_t y_bytes = size_t(max_n)*batch*sizeof(half_t);
    std::mutex mutex;
    connection driver;
    buffer input, output, output2, command, bootstrap, scratch, bias, constants;
    int cmd_n = 0, cmd_k = 0;
#ifndef FREEANE_SIM
    copy_pool pool;
    buffer kdm_input, kdm_cmd, kdm_boot;
#endif
    uint64_t submissions = 0;
    bool retired = false;
};

#ifdef FREEANE_H13G_SEGMENTS
int h13g_segment_fd(freeane_device * d) { return d->driver.fd; }
bool h13g_segment_submit(freeane_device * d, h13g::submit request) {
    std::lock_guard<std::mutex> lock(d->mutex);
    if (d->retired) return false;
    if (ioctl(d->driver.fd, _IOWR('d', 0x43, h13g::submit), static_cast<void *>(&request))) {
        d->retired = true;
        std::perror("FreeANE register submit");
        return false;
    }
    ++d->submissions;
    return true;
}
#endif

struct linear_tile {
    h13g::Program command;
    buffer weights;
#ifndef FREEANE_SIM
    mutable buffer kdm_weights;
    mutable int kdm_pitch_n = 0, kdm_slice_e = 0;
#ifdef FREEANE_WHISPER_WINDOWS
    int window_slice = 0;
#endif
#endif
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
    if (fd < 0 || !d->input.allocate(fd, freeane_device::x_bytes) ||
        !d->output.allocate(fd, 2 * freeane_device::y_bytes) ||
        !d->command.allocate(fd, cmd_size + 1) || !d->bootstrap.allocate(fd, td_size) ||
        !d->scratch.allocate(fd, freeane_device::x_bytes) || !d->bias.allocate(fd, max_n * 2) ||
        !d->constants.allocate(fd, 16384))
        return nullptr;
    std::memset(d->input.data, 0, freeane_device::x_bytes);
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
    if (!p->weights.allocate(fd, size_t(K) * N * 2)) return false;
    p->command = h13g::linear(N, K);
    std::memcpy(p->boot, p->command.data(), td_size);
    uint32_t h0;
    std::memcpy(&h0, p->boot, 4);
    h0 = (h0 & ~(0xffu<<16)) | (0x40u<<16);
    std::memcpy(p->boot, &h0, 4);

    // Transpose into contiguous DMA writes, padding the final tile.
    std::unique_ptr<float[]> sums(new (std::nothrow) float[2*n]());
    if (!sums) return false;
    auto packed = static_cast<uint16_t *>(p->weights.data);
    if (K != k || N != n) std::memset(packed, 0, size_t(K)*N*2);
    for (int j = 0; j < k; ++j) {
        float * partial = sums.get() + (j < k/2 ? 0 : n);
        for (int i = 0; i < n; ++i) {
            uint16_t bits = w[size_t(i)*stride+j];
            half_t v;
            std::memcpy(&v, &bits, 2);
            partial[i] += std::fabs(float(v));
            packed[size_t(j)*N+i] = bits;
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
                if (!p->unscaled.allocate(fd, size_t(K)*N*2)) return false;
                std::memcpy(p->unscaled.data, packed, size_t(K)*N*2);
#endif
            }
            int shift = std::ilogb(target)-std::ilogb(total);
            if (std::ldexp(total, shift) > target) --shift;
            p->weight_shift[i] = shift;
            const float gain = std::ldexp(1.f, shift);
            sums[i] *= gain;
            sums[n+i] *= gain;
            for (int j = 0; j < k; ++j) {
                half_t v = static_cast<half_t>(activation(packed[size_t(j)*N+i])*gain);
                std::memcpy(packed+size_t(j)*N+i, &v, 2);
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

#ifdef FREEANE_WHISPER_WINDOWS
// Private to the Linux native encoder. The two Tiny projections each fit
// two balanced submissions per row tile, with 27/36 KiB per engine.
freeane_weight * whisper_prepare_window(freeane_device *d, int n, int k, const uint16_t *w) {
    auto *p = freeane_prepare(d,n,k,w);
    if (p && p->count == 1 && k == 384 && (n == 1152 || n == 1536)) {
        const int slice = n/(2*kdm_engines);
        if (slice*p->tiles[0].pitch_k*2 <= 40960) p->tiles[0].window_slice = slice;
    }
    return p;
}
#endif

void freeane_weight_free(freeane_weight * p) {
    if (!p) return;
    std::lock_guard<std::mutex> lock(p->device->mutex);
    delete p;
}

template<bool Add>
static uint32_t store_row(const half_t * src, float * dst, int n, float inv) {
    uint32_t bad = 0;
    int j = 0;
#if defined(__aarch64__) && !defined(FREEANE_SIM)
    const float32x4_t vinv = vdupq_n_f32(inv);
    const uint32x4_t mask = vdupq_n_u32(0x7fffffffu), inf = vdupq_n_u32(0x7f800000u);
    uint32x4_t vbad = vdupq_n_u32(0);
    for (; j + 8 <= n; j += 8) {
        const float16x8_t h = vld1q_f16(reinterpret_cast<const float16_t *>(src + j));
        float32x4_t v0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), vinv);
        float32x4_t v1 = vmulq_f32(vcvt_high_f32_f16(h), vinv);
        if (Add) {
            v0 = vaddq_f32(v0, vld1q_f32(dst + j));
            v1 = vaddq_f32(v1, vld1q_f32(dst + j + 4));
        }
        vbad = vorrq_u32(vbad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(v0), mask), inf));
        vbad = vorrq_u32(vbad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(v1), mask), inf));
        vst1q_f32(dst + j, v0);
        vst1q_f32(dst + j + 4, v1);
    }
    if (vmaxvq_u32(vbad)) bad = 1;
#endif
    for (; j < n; ++j) {
        float v = float(src[j]) * inv;
        if (Add) v += dst[j];
        uint32_t b;
        std::memcpy(&b, &v, 4);
        bad |= (b & 0x7f800000u) == 0x7f800000u;
        dst[j] = v;
    }
    return bad;
}

static bool unpack_tile(const half_t * base, const linear_tile * p, int rows,
                        const row_scale * scale, float * y, size_t y_stride,
                        uint16_t * raw_y, int part, double * wide) {
    const int N = p->pitch_n;
    if (raw_y) {
        for (int i = 0; i < rows; ++i) std::memcpy(raw_y+i*y_stride, base+i*N, p->n*2);
        return true;
    }
    const bool add = p->inner || part;
    for (int i = 0; i < rows; ++i) {
        const half_t * src = base + i*N;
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

#ifndef FREEANE_SIM
#if defined(__aarch64__)
static inline void pack_f32_4x4(const float * r0, const float * r1, const float * r2, const float * r3,
                                float f0, float f1, float f2, float f3,
                                half_t * d0, half_t * d1, half_t * d2, half_t * d3) {
    const float32x4_t v0 = vmulq_n_f32(vld1q_f32(r0), f0);
    const float32x4_t v1 = vmulq_n_f32(vld1q_f32(r1), f1);
    const float32x4_t v2 = vmulq_n_f32(vld1q_f32(r2), f2);
    const float32x4_t v3 = vmulq_n_f32(vld1q_f32(r3), f3);
    const float32x4_t t0 = vtrn1q_f32(v0, v1), t1 = vtrn2q_f32(v0, v1);
    const float32x4_t t2 = vtrn1q_f32(v2, v3), t3 = vtrn2q_f32(v2, v3);
    const float32x4_t c0 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    const float32x4_t c1 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    const float32x4_t c2 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    const float32x4_t c3 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    vst1_f16(reinterpret_cast<float16_t *>(d0), vcvt_f16_f32(c0));
    vst1_f16(reinterpret_cast<float16_t *>(d1), vcvt_f16_f32(c1));
    vst1_f16(reinterpret_cast<float16_t *>(d2), vcvt_f16_f32(c2));
    vst1_f16(reinterpret_cast<float16_t *>(d3), vcvt_f16_f32(c3));
}

static inline void transpose4x4_store(float32x4_t r0, float32x4_t r1, float32x4_t r2, float32x4_t r3,
                                      float * y, size_t stride, bool add, uint32x4_t & bad) {
    const float32x4_t t0 = vtrn1q_f32(r0, r1), t1 = vtrn2q_f32(r0, r1);
    const float32x4_t t2 = vtrn1q_f32(r2, r3), t3 = vtrn2q_f32(r2, r3);
    float32x4_t c[4] = {
        vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))),
        vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))),
        vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))),
        vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))),
    };
    const uint32x4_t mask = vdupq_n_u32(0x7fffffffu), inf = vdupq_n_u32(0x7f800000u);
    for (int i = 0; i < 4; ++i) {
        float * dst = y + size_t(i) * stride;
        float32x4_t v = add ? vaddq_f32(c[i], vld1q_f32(dst)) : c[i];
        bad = vorrq_u32(bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(v), mask), inf));
        vst1q_f32(dst, v);
    }
}
#endif

struct kdm_repack_ctx {
    const uint16_t * src;
    uint16_t * dst;
    int K, src_N, e_ch, se;
};

static void repack_kdm_range(void * vp, size_t beg, size_t end_e) {
    const auto & a = *static_cast<const kdm_repack_ctx *>(vp);
    for (size_t e = beg; e < end_e; ++e) {
        size_t base = e * size_t(a.K) * a.e_ch, pos = 0;
        // Each submission restarts the hardware's 32-channel grouping.
        for (int blk = 0; blk < a.e_ch;) {
            const int len = std::min({32, a.se - blk%a.se, a.e_ch - blk});
            const int col0 = blk * kdm_engines + int(e) * len;
            for (int j = 0; j < a.K; ++j) {
                std::memcpy(a.dst + base + pos, a.src + size_t(j) * a.src_N + col0, size_t(len) * 2);
                pos += size_t(len);
            }
            blk += len;
        }
    }
}

static bool ensure_kdm(freeane_device * d, const linear_tile * p) {
    if (!d->kdm_input.bo.handle && !d->kdm_input.allocate(d->driver.fd, size_t(2) << 20)) return false;
    if (!d->kdm_cmd.bo.handle && !d->kdm_cmd.allocate(d->driver.fd, kdm_payload)) return false;
    if (!d->kdm_boot.bo.handle && !d->kdm_boot.allocate(d->driver.fd, kdm_payload)) return false;
    if (p->kdm_weights.bo.handle) return true;
    const int K = p->pitch_k, N = (p->n + 15) & ~15, e_ch = N / kdm_engines;
    const int raw_se = std::min(32, 20480 / K);
    int se = raw_se >= 4 ? (raw_se & ~3) : std::max(1, raw_se);
#ifdef FREEANE_WHISPER_WINDOWS
    if (p->window_slice) se = p->window_slice;
#endif
    if (!p->kdm_weights.allocate(d->driver.fd, size_t(K) * N * 2)) return false;
    p->kdm_pitch_n = N;
    p->kdm_slice_e = se;
    kdm_repack_ctx rctx{static_cast<const uint16_t *>(p->weights.data),
                        static_cast<uint16_t *>(p->kdm_weights.data), K, p->pitch_n, e_ch, se};
    d->pool.start(repack_kdm_range, &rctx, size_t(kdm_engines), 1, false);
    d->pool.finish(true);
    return true;
}

template<class Input>
struct pack_ctx {
    half_t * dst;
    const Input * x;
    row_scale * scale;
    size_t x_stride;
    float limit;
    int rows, start, end, k_pad, row_halfs;
    std::atomic<uint32_t> flags{0};
};

template<class Input>
static void pack_kdm_range(void * vp, size_t beg, size_t end_r) {
    auto & a = *static_cast<pack_ctx<Input> *>(vp);
    const int rh = a.row_halfs;
    uint32_t fl = 0;
    for (size_t r = beg; r < end_r; ++r) {
        if (!compute_row_scale(a.x + r * a.x_stride + a.start, a.end - a.start, a.limit, a.scale[r])) {
            a.flags.fetch_or(1, std::memory_order_relaxed);
            return;
        }
        if (!a.scale[r].inv) fl |= 2;
    }
    if (fl) a.flags.fetch_or(fl, std::memory_order_relaxed);
    for (size_t r0 = beg; r0 < end_r; r0 += 32) {
        const int rb = int(std::min<size_t>(32, end_r - r0));
        for (int c = 0; c < a.start; ++c)
            std::memset(a.dst + size_t(c) * rh + r0, 0, size_t(rb) * 2);
        int c = a.start;
#if defined(__aarch64__)
        bool all_fac = sizeof(Input) == sizeof(float);
        for (int r = 0; all_fac && r < rb; ++r) all_fac = a.scale[r0 + r].factor != 0.f;
        if (all_fac) {
            const auto * xf = reinterpret_cast<const float *>(a.x);
            for (; c + 4 <= a.end; c += 4) {
                half_t * d0 = a.dst + size_t(c + 0) * rh + r0;
                half_t * d1 = a.dst + size_t(c + 1) * rh + r0;
                half_t * d2 = a.dst + size_t(c + 2) * rh + r0;
                half_t * d3 = a.dst + size_t(c + 3) * rh + r0;
                int r = 0;
                for (; r + 4 <= rb; r += 4) {
                    const size_t rr = r0 + r;
                    pack_f32_4x4(xf + (rr+0)*a.x_stride + c, xf + (rr+1)*a.x_stride + c,
                                 xf + (rr+2)*a.x_stride + c, xf + (rr+3)*a.x_stride + c,
                                 a.scale[rr+0].factor, a.scale[rr+1].factor,
                                 a.scale[rr+2].factor, a.scale[rr+3].factor,
                                 d0 + r, d1 + r, d2 + r, d3 + r);
                }
                for (; r < rb; ++r) {
                    const float fac = a.scale[r0 + r].factor;
                    const float * src = xf + (r0 + r) * a.x_stride + c;
                    d0[r] = static_cast<half_t>(src[0] * fac);
                    d1[r] = static_cast<half_t>(src[1] * fac);
                    d2[r] = static_cast<half_t>(src[2] * fac);
                    d3[r] = static_cast<half_t>(src[3] * fac);
                }
            }
        }
#endif
        for (; c < a.end; ++c) {
            half_t * dc = a.dst + size_t(c) * rh + r0;
            for (int r = 0; r < rb; ++r) {
                const int rr = int(r0) + r;
                float v = activation(a.x[size_t(rr) * a.x_stride + c]);
                dc[r] = static_cast<half_t>(a.scale[rr].factor ? v * a.scale[rr].factor
                                                               : std::ldexp(v, a.scale[rr].shift));
            }
        }
        for (; c < a.k_pad; ++c)
            std::memset(a.dst + size_t(c) * rh + r0, 0, size_t(rb) * 2);
    }
}

struct unpack_ctx {
    const half_t * src;
    float * y;
    double * wide;
    const row_scale * scale;
    const int * wshift;
    size_t y_stride;
    int sn, row_halfs, oc_off, tile_n;
    bool add, fast;
    std::atomic<uint32_t> bad{0};
};

static void unpack_kdm_range(void * vp, size_t beg_r, size_t end_r) {
    auto & a = *static_cast<unpack_ctx *>(vp);
    const int sn = a.sn, rh = a.row_halfs;
    if (a.fast) {
        size_t r = beg_r;
        uint32_t sbad = 0;
#if defined(__aarch64__)
        uint32x4_t vbad = vdupq_n_u32(0);
        for (; r + 8 <= end_r; r += 8) {
            const float inv_lo[4] = {a.scale[r].inv, a.scale[r+1].inv, a.scale[r+2].inv, a.scale[r+3].inv};
            const float inv_hi[4] = {a.scale[r+4].inv, a.scale[r+5].inv, a.scale[r+6].inv, a.scale[r+7].inv};
            const float32x4_t il = vld1q_f32(inv_lo), ih = vld1q_f32(inv_hi);
            float * y0 = a.y + r * a.y_stride + a.oc_off;
            float * y4 = a.y + (r + 4) * a.y_stride + a.oc_off;
            int oc = 0;
            for (; oc + 4 <= sn; oc += 4) {
                const float16x8_t h0 = vld1q_f16(reinterpret_cast<const float16_t *>(a.src + size_t(oc + 0) * rh + r));
                const float16x8_t h1 = vld1q_f16(reinterpret_cast<const float16_t *>(a.src + size_t(oc + 1) * rh + r));
                const float16x8_t h2 = vld1q_f16(reinterpret_cast<const float16_t *>(a.src + size_t(oc + 2) * rh + r));
                const float16x8_t h3 = vld1q_f16(reinterpret_cast<const float16_t *>(a.src + size_t(oc + 3) * rh + r));
                transpose4x4_store(vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), il),
                                   vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), il),
                                   vmulq_f32(vcvt_f32_f16(vget_low_f16(h2)), il),
                                   vmulq_f32(vcvt_f32_f16(vget_low_f16(h3)), il),
                                   y0 + oc, a.y_stride, a.add, vbad);
                transpose4x4_store(vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)), ih),
                                   vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)), ih),
                                   vmulq_f32(vcvt_f32_f16(vget_high_f16(h2)), ih),
                                   vmulq_f32(vcvt_f32_f16(vget_high_f16(h3)), ih),
                                   y4 + oc, a.y_stride, a.add, vbad);
            }
            for (; oc < sn; ++oc) {
                for (size_t rr = r; rr < r + 8; ++rr) {
                    float v = float(a.src[size_t(oc) * rh + rr]) * a.scale[rr].inv;
                    float * dst = a.y + rr * a.y_stride + a.oc_off + oc;
                    if (a.add) v += *dst;
                    uint32_t b; std::memcpy(&b, &v, 4);
                    sbad |= (b & 0x7f800000u) == 0x7f800000u;
                    *dst = v;
                }
            }
        }
        if (vmaxvq_u32(vbad)) sbad = 1;
#endif
        for (; r < end_r; ++r) {
            const float inv = a.scale[r].inv;
            float * dst = a.y + r * a.y_stride + a.oc_off;
            for (int oc = 0; oc < sn; ++oc) {
                float v = float(a.src[size_t(oc) * rh + r]) * inv;
                if (a.add) v += dst[oc];
                uint32_t b; std::memcpy(&b, &v, 4);
                sbad |= (b & 0x7f800000u) == 0x7f800000u;
                dst[oc] = v;
            }
        }
        if (sbad) a.bad.fetch_or(1, std::memory_order_relaxed);
        return;
    }
    for (size_t r = beg_r; r < end_r; ++r) {
        for (int oc = 0; oc < sn; ++oc) {
            const int col = a.oc_off + oc;
            const int shift = a.wshift ? a.wshift[col] : 0;
            const half_t h = a.src[size_t(oc) * rh + r];
            if (a.wide) {
                a.wide[r * a.tile_n + col] += std::ldexp(double(h), -a.scale[r].shift - shift);
                continue;
            }
            float v = a.scale[r].undo(float(h), shift);
            float * dst = a.y + r * a.y_stride + col;
            if (a.add) v += *dst;
            if (!std::isfinite(v)) { a.bad.fetch_or(1, std::memory_order_relaxed); return; }
            *dst = v;
        }
    }
}

template<class Input>
static int run_kdm_tile(freeane_device * d, const linear_tile * p, int m,
                        const Input * x, float * y, size_t x_stride, size_t y_stride,
                        int part, double * wide) {
#ifdef FREEANE_KDM_PROFILE
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    const int total_rows = m;
    Clock::duration pack{}, submit_time{}, unpack_wait{};
#endif
    if (!ensure_kdm(d, p)) return 0;
    const int K = p->pitch_k, N = p->kdm_pitch_n, e_ch = N / kdm_engines, se = p->kdm_slice_e;
    const int start = part ? p->split : 0;
    const int end = !part && p->split ? p->split : p->k;
    const bool whole_multi = (se == 32 && size_t(e_ch) * size_t(K) * 2 <= 42000);
    const int max_sn = whole_multi ? N : std::min(N, se * kdm_engines);
    const int nslices = whole_multi ? 1 : (e_ch + se - 1) / se;
    int max_w = kdm_max_w;
    const size_t slot_bytes = freeane_device::y_bytes;
    while (max_w > 1) {
        const size_t ds = (size_t(max_w) * 2 + 63) & ~size_t(63);
        const size_t l2s = (size_t(max_w) * 2 + 15) & ~size_t(15);
        if (size_t(K) * ds <= d->kdm_input.bo.size && size_t(max_sn) * ds <= slot_bytes &&
            size_t(K + max_sn) * l2s <= (size_t(2) << 20)) break;
        max_w /= 2;
    }
    const int w_chunk = std::min(m, max_w);
    const bool dbl = m > w_chunk || nslices > 1;

    row_scale scales[2][kdm_max_w];
    unpack_ctx uctx[2];
    bool pending = false;
    int pending_slot = 0, step = 0, cur_scale = 0;
    auto drain = [&]() -> bool {
        if (!pending) return true;
        pending = false;
#ifdef FREEANE_KDM_PROFILE
        const auto wait_start = Clock::now();
#endif
        d->pool.finish();
#ifdef FREEANE_KDM_PROFILE
        unpack_wait += Clock::now()-wait_start;
#endif
        return uctx[pending_slot].bad.load(std::memory_order_relaxed) == 0;
    };

    while (m) {
        const int rows = std::min(m, w_chunk);
        const int dram_stride = (rows * 2 + 63) & ~63;
        const int row_halfs = dram_stride / 2;
        row_scale * sc = scales[cur_scale];
        pack_ctx<Input> pctx{static_cast<half_t *>(d->kdm_input.data), x, sc,
                             x_stride, p->limit[part], rows, start, end, K, row_halfs};
#ifdef FREEANE_KDM_PROFILE
        const auto pack_start = Clock::now();
#endif
        if (rows >= 64 && K >= 128) {
            if (pending && !drain()) return 0;
            d->pool.start(pack_kdm_range<Input>, &pctx, size_t(rows), 32, true);
            d->pool.finish();
        } else {
            pack_kdm_range<Input>(&pctx, 0, size_t(rows));
        }
#ifdef FREEANE_KDM_PROFILE
        pack += Clock::now()-pack_start;
#endif
        const uint32_t pflags = pctx.flags.load(std::memory_order_relaxed);
        if (pflags & 1) { d->pool.finish(true); return 0; }
        const bool all_inv = (pflags & 2) == 0;

        const int blk_step = whole_multi ? e_ch : se;
        const bool fast = !wide && !p->weight_shift && all_inv;
        for (int blk = 0; blk < e_ch; blk += blk_step) {
            const int len = std::min(blk_step, e_ch - blk);
            const int sn = len * kdm_engines, oc_off = blk * kdm_engines;
            const int real_sn = std::min(sn, p->n - oc_off);
            if (real_sn <= 0) break;
            const int slot = dbl ? (step & 1) : 0;
            const size_t dst_off = slot ? slot_bytes : 0;
            const auto task = h13g::kernel(uint32_t(sn), uint32_t(K), uint32_t(rows),
                                           uint32_t(e_ch), uint32_t(blk), uint32_t(dst_off));
            std::memcpy(d->kdm_cmd.data, task.data(), kdm_desc);
            std::memcpy(d->kdm_boot.data, task.data(), kdm_desc);
            submit request{kdm_payload, 1, kdm_desc, {d->kdm_cmd.bo.handle, 0, 0,
                p->kdm_weights.bo.handle, d->output.bo.handle, d->kdm_input.bo.handle},
                d->kdm_boot.bo.handle, 0};
#ifdef FREEANE_KDM_PROFILE
            const auto submit_start = Clock::now();
#endif
            if (ioctl(d->driver.fd, _IOWR('d', 0x43, submit), static_cast<void *>(&request))) {
                d->pool.finish(true);
                d->retired = true;
                std::perror("FreeANE submit");
                return 0;
            }
#ifdef FREEANE_KDM_PROFILE
            submit_time += Clock::now()-submit_start;
#endif
            ++d->submissions;
            if (!drain()) { d->pool.finish(true); return 0; }
            auto & u = uctx[slot];
            u.src = reinterpret_cast<const half_t *>(static_cast<const uint8_t *>(d->output.data) + dst_off);
            u.y = y; u.wide = wide; u.scale = sc; u.wshift = p->weight_shift.get();
            u.y_stride = y_stride; u.sn = real_sn; u.row_halfs = row_halfs;
            u.oc_off = oc_off; u.tile_n = p->n; u.add = p->inner || part; u.fast = fast;
            u.bad.store(0, std::memory_order_relaxed);
            const bool more = (blk + blk_step < e_ch) || (m > rows);
            if (rows >= 64 && size_t(real_sn) * size_t(rows) >= 16384)
                d->pool.start(unpack_kdm_range, &u, size_t(rows), 32, more);
            else
                unpack_kdm_range(&u, 0, size_t(rows));
            pending = true;
            pending_slot = slot;
            if (!dbl && !drain()) return 0;
            ++step;
        }
        cur_scale ^= 1;
        m -= rows;
        if (m) { x += size_t(rows) * x_stride; y += size_t(rows) * y_stride; }
    }
    bool ok = drain();
    d->pool.finish(true);
#ifdef FREEANE_KDM_PROFILE
    auto ms = [](Clock::duration t) { return std::chrono::duration<double,std::milli>(t).count(); };
    std::fprintf(stderr,"KDM M=%d K=%d N=%d submits=%d total_ms=%.3f pack_ms=%.3f ioctl_ms=%.3f unpack_wait_ms=%.3f\n",
                 total_rows,K,N,step,ms(Clock::now()-begin),ms(pack),ms(submit_time),ms(unpack_wait));
#endif
    return ok ? 1 : 0;
}
#endif

template<class Input>
static int run_tile(freeane_device * d, const linear_tile * p, int m,
                    const Input * x, float * y, size_t x_stride, size_t y_stride,
                    const uint16_t * raw_x, uint16_t * raw_y, int part = 0,
                    double * wide = nullptr) {
#ifndef FREEANE_SIM
    // A full TileDMA batch still needs only one submission per weight tile.
    // KernelDMA splits wide projections across multiple output slices.
    if (m > batch && !raw_x) return run_kdm_tile(d, p, m, x, y, x_stride, y_stride, part, wide);
#endif
    const int K = p->pitch_k, N = p->pitch_n;
#ifdef FREEANE_RAW_PROBES
    const auto &weights = raw_x && p->weight_shift ? p->unscaled : p->weights;
#else
    const auto &weights = p->weights;
#endif
    const int start = part ? p->split : 0;
    const int end = !part && p->split && !raw_x ? p->split : p->k;
    // Synchronous submits under the device mutex allow one stable DART mapping.
    if (d->cmd_n != N || d->cmd_k != K) {
        std::memcpy(d->command.data, p->command.data(), cmd_size);
        std::memcpy(d->bootstrap.data, p->boot, td_size);
        d->cmd_n = N;
        d->cmd_k = K;
    }
#ifndef FREEANE_SIM
    if (m > batch && !d->output2.bo.handle) d->output2.allocate(d->driver.fd, freeane_device::y_bytes);
    const bool dbl = m > batch && d->output2.data != MAP_FAILED;
#else
    const bool dbl = false;
#endif
    auto * in = static_cast<half_t *>(d->input.data);
    bool pending = false;
    int p_rows = 0, step = 0;
    row_scale p_scale[batch];
    const half_t * p_src = nullptr;
    float * p_y = nullptr;
    uint16_t * p_raw_y = nullptr;
    auto drain = [&]() -> bool {
        if (!pending) return true;
        pending = false;
#ifndef FREEANE_SIM
        d->pool.finish();
#endif
        return unpack_tile(p_src, p, p_rows, p_scale, p_y, y_stride, p_raw_y, part, wide);
    };
    while (m) {
        int rows = std::min(m, batch);
        row_scale scale[batch];
        if (K != p->k || p->split) std::memset(in, 0, size_t(rows)*K*2);
        for (int i = 0; i < rows; ++i) {
            if (raw_x) std::memcpy(in+i*K, raw_x+i*x_stride, p->k*2);
            else if (!scale_row(x+i*x_stride+start, end-start, p->limit[part],
                                in+i*K+start, scale[i])) {
#ifndef FREEANE_SIM
                d->pool.finish(true);
#endif
                return 0;
            }
        }
        auto & out = (dbl && (step & 1)) ? d->output2 : d->output;
#ifdef FREEANE_SIM
        extern bool simulate_linear(const void *, const void *, const void *, void *, int, int, int, int);
        if (!simulate_linear(d->command.data, d->input.data, weights.data, out.data, rows, (p->n + 1) & ~1, K,
                             N))
            return 0;
#else
        submit request{cmd_size,
                       4,
                       td_size,
                       {d->command.bo.handle, 0, d->constants.bo.handle, d->scratch.bo.handle,
                        d->input.bo.handle, weights.bo.handle, d->bias.bo.handle, out.bo.handle},
                       d->bootstrap.bo.handle,
                       0};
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
        pending = true;
        p_rows = rows;
        p_src = static_cast<const half_t *>(out.data);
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
    bool ok = drain();
#ifndef FREEANE_SIM
    d->pool.finish(true);
#endif
    return ok ? 1 : 0;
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

#ifdef FREEANE_WHISPER_WINDOWS
struct pack_cm_ctx {
    half_t * dst;
    const float * x_cm;
    const float * fac;
    const row_scale * sc;
    int total_rows, row_off, rows, k, row_halfs;
    bool all_fac;
};

static void pack_kdm_cm_range(void * vp, size_t beg_c, size_t end_c) {
    auto & a = *static_cast<pack_cm_ctx *>(vp);
    const int rows = a.rows, rh = a.row_halfs;
    for (size_t c = beg_c; c < end_c; ++c) {
        half_t * dst = a.dst + c * rh;
        if (int(c) >= a.k) {
            std::memset(dst, 0, size_t(rows) * 2);
            continue;
        }
        const float * src = a.x_cm + c * a.total_rows + a.row_off;
        int r = 0;
#if defined(__aarch64__)
        if (a.all_fac) {
            for (; r + 8 <= rows; r += 8) {
                auto lo = vcvt_f16_f32(vmulq_f32(vld1q_f32(src + r),     vld1q_f32(a.fac + r)));
                auto hi = vcvt_f16_f32(vmulq_f32(vld1q_f32(src + r + 4), vld1q_f32(a.fac + r + 4)));
                vst1q_f16(dst + r, vcombine_f16(lo, hi));
            }
            for (; r + 4 <= rows; r += 4)
                vst1_f16(dst + r, vcvt_f16_f32(vmulq_f32(vld1q_f32(src + r), vld1q_f32(a.fac + r))));
        }
#endif
        for (; r < rows; ++r) {
            float v = a.sc[r].factor ? src[r] * a.sc[r].factor : std::ldexp(src[r], a.sc[r].shift);
            dst[r] = static_cast<half_t>(v);
        }
    }
}

int whisper_run_cm(const freeane_weight * p, int m, const float * x_cm, const float * row_peaks, float * y) {
    if (!p || !x_cm || !row_peaks || !y || m <= 0 || p->count != 1 || p->tiles[0].split) return 0;
    freeane_device * d = p->device;
    std::lock_guard<std::mutex> lock(d->mutex);
    if (d->retired) return 0;
    const linear_tile * tile = &p->tiles[0];
    if (!ensure_kdm(d, tile)) return 0;
    const int K = tile->pitch_k, N = tile->kdm_pitch_n, e_ch = N / kdm_engines, se = tile->kdm_slice_e;
    const bool whole_multi = (se == 32 && size_t(e_ch) * size_t(K) * 2 <= 42000);
    const int max_sn = whole_multi ? N : std::min(N, se * kdm_engines);
    const int nslices = whole_multi ? 1 : (e_ch + se - 1) / se;
    int max_w = kdm_max_w;
    const size_t slot_bytes = freeane_device::y_bytes;
    while (max_w > 1) {
        const size_t ds = (size_t(max_w) * 2 + 63) & ~size_t(63);
        const size_t l2s = (size_t(max_w) * 2 + 15) & ~size_t(15);
        if (size_t(K) * ds <= d->kdm_input.bo.size && size_t(max_sn) * ds <= slot_bytes &&
            size_t(K + max_sn) * l2s <= (size_t(2) << 20)) break;
        max_w /= 2;
    }
    const int w_chunk = std::min(m, max_w);
    const bool dbl = m > w_chunk || nslices > 1;
    const int total_rows = m;

    row_scale scales[2][kdm_max_w];
    float fac_buf[kdm_max_w];
    unpack_ctx uctx[2];
    bool pending = false;
    int pending_slot = 0, step = 0, cur_scale = 0, row_off = 0;
    auto drain = [&]() -> bool {
        if (!pending) return true;
        pending = false;
        d->pool.finish();
        return uctx[pending_slot].bad.load(std::memory_order_relaxed) == 0;
    };

    while (row_off < total_rows) {
        const int rows = std::min(total_rows - row_off, w_chunk);
        const int dram_stride = (rows * 2 + 63) & ~63;
        const int row_halfs = dram_stride / 2;
        row_scale * sc = scales[cur_scale];
        bool all_inv = true, all_fac = true;
        for (int r = 0; r < rows; ++r) {
            if (!compute_row_scale_from_peak(row_peaks[row_off + r], tile->limit[0], sc[r])) {
                d->pool.finish(true);
                return 0;
            }
            if (!sc[r].inv) all_inv = false;
            if (!sc[r].factor) all_fac = false;
            fac_buf[r] = sc[r].factor;
        }
        if (pending && !drain()) return 0;
        pack_cm_ctx pctx{static_cast<half_t *>(d->kdm_input.data), x_cm, fac_buf, sc,
                         total_rows, row_off, rows, tile->k, row_halfs, all_fac};
        d->pool.start(pack_kdm_cm_range, &pctx, size_t(K), 32, true);
        d->pool.finish();

        const int blk_step = whole_multi ? e_ch : se;
        const bool fast = !tile->weight_shift && all_inv;
        for (int blk = 0; blk < e_ch; blk += blk_step) {
            const int len = std::min(blk_step, e_ch - blk);
            const int sn = len * kdm_engines, oc_off = blk * kdm_engines;
            const int real_sn = std::min(sn, tile->n - oc_off);
            if (real_sn <= 0) break;
            const int slot = dbl ? (step & 1) : 0;
            const size_t dst_off = slot ? slot_bytes : 0;
            const auto task = h13g::kernel(uint32_t(sn), uint32_t(K), uint32_t(rows),
                                           uint32_t(e_ch), uint32_t(blk), uint32_t(dst_off));
            std::memcpy(d->kdm_cmd.data, task.data(), kdm_desc);
            std::memcpy(d->kdm_boot.data, task.data(), kdm_desc);
            submit request{kdm_payload, 1, kdm_desc, {d->kdm_cmd.bo.handle, 0, 0,
                tile->kdm_weights.bo.handle, d->output.bo.handle, d->kdm_input.bo.handle},
                d->kdm_boot.bo.handle, 0};
            if (ioctl(d->driver.fd, _IOWR('d', 0x43, submit), static_cast<void *>(&request))) {
                d->pool.finish(true);
                d->retired = true;
                std::perror("FreeANE submit");
                return 0;
            }
            ++d->submissions;
            if (!drain()) return 0;
            auto & uc = uctx[slot];
            uc.src = reinterpret_cast<const half_t *>(static_cast<const uint8_t *>(d->output.data) + dst_off);
            uc.y = y + size_t(row_off) * p->n;
            uc.wide = nullptr;
            uc.scale = sc;
            uc.wshift = tile->weight_shift.get();
            uc.y_stride = size_t(p->n);
            uc.sn = real_sn;
            uc.row_halfs = row_halfs;
            uc.oc_off = oc_off;
            uc.tile_n = tile->n;
            uc.add = false;
            uc.fast = fast;
            uc.bad.store(0, std::memory_order_relaxed);
            const bool more = (blk + blk_step < e_ch) || (row_off + rows < total_rows);
            if (rows >= 64 && size_t(real_sn) * size_t(rows) >= 16384) {
                d->pool.start(unpack_kdm_range, &uc, size_t(rows), 32, more);
                pending = true;
                pending_slot = slot;
            } else {
                unpack_kdm_range(&uc, 0, size_t(rows));
                if (uc.bad.load(std::memory_order_relaxed)) { d->pool.finish(true); return 0; }
            }
            ++step;
        }
        row_off += rows;
        cur_scale ^= 1;
    }
    if (!drain()) return 0;
    d->pool.finish(true);
    return 1;
}
#endif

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
