#include "freeane.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef FREEANE_RAW_PROBES
extern "C" int freeane_probe(const freeane_weight *, int, const uint16_t *, uint16_t *);
#endif

static bool check(int n, int k) {
    constexpr int m = 33;
    std::vector<uint16_t> w(n*k);
    std::vector<float> x(m*k), y(m*n);
    for (int j = 0; j < n; ++j) w[j*k + (j*7)%k] = 0x3800; // 0.5
    for (int i = 0; i < m*k; ++i) x[i] = std::ldexp(float(i%127 - 63), i/k - 16);
    auto d = freeane_open();
    if (!d) return false;
    auto p = freeane_prepare(d, n, k, w.data());
    bool ok = p && !freeane_supported(n, k+1);
    for (int rows : {m, 1}) {
        x[0] *= -1;
        ok = ok && freeane_run(p, rows, x.data(), y.data());
        for (int i = 0; i < rows*n; ++i) {
            ok = ok && y[i] == 0.5f*x[(i/n)*k + (i%n*7)%k];
        }
    }
    // Switching layers with identical shapes must replace the resident RHS.
    w[0] = 0xb800;
    auto other = freeane_prepare(d, n, k, w.data());
    ok = ok && other && freeane_run(other, 1, x.data(), y.data()) && y[0] == -0.5f*x[0];
    ok = ok && freeane_run(p, 1, x.data(), y.data()) && y[0] == 0.5f*x[0];
    freeane_weight_free(other);
    int expected = 5;
#ifdef FREEANE_RAW_PROBES
    if (n == 192) {
        // The raw path must skip padding between rows and advance at row 32.
        std::vector<uint16_t> raw(m*k), result(m*n);
        for (int i = 0; i < m; ++i) raw[i*k] = i == 32 ? 0xc000 : 0x3c00;
        ok = ok && freeane_probe(p, m, raw.data(), result.data());
        for (int i = 0; i < m; ++i) ok = ok && result[i*n] == (i == 32 ? 0xbc00 : 0x3800);
        expected += 2;
    }
#endif
    auto count = freeane_submissions(d);
    std::printf("N=%d K=%d submissions: %llu\n", n, k, (unsigned long long)count);
    freeane_weight_free(p);
    freeane_close(d);
    return ok && count == expected;
}

int main(int argc, char ** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--api")) {
        float x = 1, y = 2;
        return freeane_supported(192, 576) && freeane_supported(576, 1536) &&
               !freeane_supported(191, 576) && !freeane_supported(576, 577) &&
               !freeane_supported(576, 4128) && !freeane_supported(16416, 576) &&
               !freeane_prepare(nullptr, 576, 576, nullptr) &&
               !freeane_run(nullptr, 1, &x, &y) && y == 2 ? 0 : 1;
    }
    return check(1536, 1024) && check(192, 576) && check(576, 1536) ? 0 : 1;
}
