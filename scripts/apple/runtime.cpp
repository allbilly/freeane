// CI-only FreeANE ABI for the SmolLM2 projection shapes. Never installed.
#include "freeane.h"
#include "scaling.h"
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

extern "C" bool apple_run(void **, long, long, long, const void *, const void *, void *);
extern "C" void apple_free(void *);

static std::mutex serial;
struct freeane_device {
    uint64_t calls = 0;
    std::vector<__fp16> x, y;
};
struct freeane_weight {
    freeane_device *device;
    int n, k;
    float limit;
    std::vector<uint16_t> w;
    mutable void *small = nullptr, *large = nullptr;
};

freeane_device *freeane_open() { return new freeane_device; }
void freeane_close(freeane_device *d) {
    if (d && d->calls) std::fprintf(stderr, "%s: %llu predictions\n", std::getenv("APPLE_API"), d->calls);
    delete d;
}
uint64_t freeane_submissions(freeane_device *d) {
    std::lock_guard<std::mutex> lock(serial);
    return d->calls;
}
int freeane_supported(int n, int k) {
    return (k == 576 && (n == 192 || n == 576 || n == 1536 || n == 49152)) ||
           (k == 1536 && n == 576);
}
freeane_weight *freeane_prepare(freeane_device *d, int n, int k, const uint16_t *w) {
    if (!freeane_supported(n, k)) return nullptr;
    float bound = 1;
    for (int i = 0; i < n; ++i) {
        float sum = 0;
        for (int j = 0; j < k; ++j) sum += std::fabs(activation(w[i*k+j]));
        if (!std::isfinite(sum)) return nullptr;
        bound = std::max(bound, sum);
    }
    return new freeane_weight{d, n, k, 32736.f/bound, {w, w+n*k}};
}
void freeane_weight_free(freeane_weight *p) {
    if (!p) return;
    apple_free(p->small);
    apple_free(p->large);
    delete p;
}

template<class T>
static int run(const freeane_weight *p, int m, const T *x, float *y) {
    std::lock_guard<std::mutex> lock(serial);
    auto &d = *p->device;
    const int n = p->n, k = p->k;
    const int cap = m >= 512 && n != 49152 ? 512 : 32;
    d.x.resize(cap*k);
    d.y.resize(cap*n);
    for (int start = 0; start < m; start += cap) {
        const int rows = std::min(cap, m-start);
        row_scale scales[512];
        for (int i = 0; i < rows; ++i)
            if (!scale_row(x+(start+i)*k, k, p->limit, d.x.data()+i*k, scales[i])) return 0;
        std::fill(d.x.begin()+rows*k, d.x.end(), 0);
        if (!apple_run(cap == 512 ? &p->large : &p->small, cap, n, k,
                       d.x.data(), p->w.data(), d.y.data())) return 0;
        ++d.calls;
        for (int i = 0; i < rows; ++i) {
            if (!undo_row(d.y.data()+i*n, y+(start+i)*n, n, scales[i])) return 0;
        }
    }
    return 1;
}
int freeane_run(const freeane_weight *p, int m, const float *x, float *y) { return run(p,m,x,y); }
int freeane_run_fp16(const freeane_weight *p, int m, const uint16_t *x, float *y) { return run(p,m,x,y); }
