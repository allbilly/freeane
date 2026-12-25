#include "freeane.h"
#include <algorithm>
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
    bool ok = p != nullptr;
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
#ifdef FREEANE_TILED
    const int k_pad = (k + 31) & ~31, e_ch = ((n + 15) & ~15) / 16;
    const int se = std::max(1, std::min(32, 20480 / k_pad));
    const uint64_t kdm_m = (se == 32 && size_t(e_ch) * k_pad * 2 <= 42000) ? 1u : uint64_t((e_ch + se - 1) / se);
    uint64_t expected = 5, alt_expected = 3 + kdm_m;
#else
    // macOS batches each 33-row call into one wide submission.
    uint64_t expected = 4, alt_expected = 4;
#endif
#ifdef FREEANE_RAW_PROBES
    if (n == 192) {
        // The raw path must skip padding between rows and advance at row 32.
        std::vector<uint16_t> raw(m*k), result(m*n);
        for (int i = 0; i < m; ++i) raw[i*k] = i == 32 ? 0xc000 : 0x3c00;
        ok = ok && freeane_probe(p, m, raw.data(), result.data());
        for (int i = 0; i < m; ++i) ok = ok && result[i*n] == (i == 32 ? 0xbc00 : 0x3800);
        expected += 2;
        alt_expected += 2;
    }
#endif
    // Public FP16 activation paths use scaling and FP32 results, including
    // the first row of the second batch. Failed input validation is recoverable.
    std::vector<uint16_t> halves(m*k);
    halves[0] = 0x7e00;
    ok = ok && !freeane_run_fp16(p, m, halves.data(), y.data());
    halves[0] = 0x3c00;
    halves[32*k] = 0xc000;
    ok = ok && freeane_run_fp16(p, m, halves.data(), y.data()) &&
         y[0] == 0.5f && y[32*n] == -1.f;
    ok = ok && freeane_matmul_fp16(d, 1, n, k, halves.data(), w.data(), y.data()) &&
         y[0] == -0.5f;
#ifdef FREEANE_TILED
    expected += 3;
    alt_expected += 1 + kdm_m;
#else
    expected += 2;
    alt_expected += 2;
#endif
    auto count = freeane_submissions(d);
    std::printf("N=%d K=%d submissions: %llu\n", n, k, (unsigned long long)count);
    freeane_weight_free(p);
    freeane_close(d);
    return ok && (count == expected || count == alt_expected);
}

#ifdef FREEANE_TILED
// Small integer dot products are exactly representable after row scaling.
// Include nonzero terms on both sides of every reduction boundary.
static bool dense(int m, int n, int k, uint64_t submissions) {
    std::vector<uint16_t> w(size_t(n)*k);
    std::vector<float> x(size_t(m)*k), y(size_t(m)*n, NAN);
    for (size_t i = 0; i < w.size(); ++i) w[i] = i%7 < 3 ? 0x3800 : 0xb800;
    for (size_t i = 0; i < x.size(); ++i) x[i] = int(i%5)-2;
    auto d = freeane_open();
    auto p = freeane_prepare(d, n, k, w.data());
    bool ok = p && freeane_run(p, m, x.data(), y.data());
    const uint64_t first = freeane_submissions(d);
    ok = ok && (first == submissions || (m > 32 && first > 0 && first <= submissions));
    std::vector<uint16_t> halves(x.size());
    const uint16_t values[] = {0xc000, 0xbc00, 0, 0x3c00, 0x4000};
    for (size_t i = 0; i < halves.size(); ++i) halves[i] = values[i%5];
    std::vector<float> from_half(y.size(), NAN);
    ok = ok && freeane_run_fp16(p, m, halves.data(), from_half.data()) &&
         from_half == y && freeane_submissions(d) == 2*first;
    for (int i = 0; ok && i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0;
            for (int t = 0; t < k; ++t)
                sum += x[i*k+t] * (w[j*k+t] == 0x3800 ? 0.5f : -0.5f);
            if (y[i*n+j] != sum) {
                std::fprintf(stderr, "Y[%d,%d]: %g expected %g\n", i, j, y[i*n+j], sum);
                ok = false;
                break;
            }
        }
    }
    std::printf("M=%d N=%d K=%d: %s\n", m, n, k, ok ? "PASS" : "FAIL");
    freeane_weight_free(p);
    freeane_close(d);
    return ok;
}
#endif

#ifndef FREEANE_TILED
// Exercise four 128-row batches and distinguish rows across repeated calls.
static bool wide() {
    const int n = 49152, k = 576, m = 512;
    std::vector<uint16_t> w(size_t(n)*k, 0x3800); // 0.5
    std::vector<float> x(size_t(m)*k, 1.f), y(size_t(m)*n);
    auto d = freeane_open();
    auto p = d ? freeane_prepare(d, n, k, w.data()) : nullptr;
    bool ok = p != nullptr;
    for (int t = 0; t < 3 && ok; ++t) {
        for (int r = 0; r < m; ++r) x[r*k] = 1.f + r + t;
        const auto before = freeane_submissions(d);
        ok = freeane_run(p, m, x.data(), y.data()) && freeane_submissions(d) - before == 4;
        for (int r = 0; ok && r < m; ++r) {
            const float expected = 288.f + 0.5f*(r + t);
            for (int c = 0; ok && c < n; ++c) ok = y[r*n+c] == expected;
        }
    }
    std::printf("wide: %s\n", ok ? "PASS" : "FAIL");
    freeane_weight_free(p);
    freeane_close(d);
    return ok;
}
#endif

int main(int argc, char ** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--api")) {
        float x = 1, y = 2;
        return freeane_supported(192, 576) && freeane_supported(576, 1536) &&
#ifdef FREEANE_TILED
               freeane_supported(1, 1) && freeane_supported(16385, 4097) &&
#else
               !freeane_supported(1<<14, 1<<14) &&
#endif
               !freeane_supported(0, 32) && !freeane_supported(32, -1) &&
               !freeane_prepare(nullptr, 576, 576, nullptr) &&
               !freeane_run(nullptr, 1, &x, &y) && y == 2 ? 0 : 1;
    }
#ifdef FREEANE_TILED
    if (!dense(1, 1, 1, 1) || !dense(3, 771, 801, 1) || !dense(9, 960, 576, 1) || !dense(32, 576, 1536, 1) ||
        !dense(33, 5, 4099, 4) || !dense(2, 16387, 7, 2) || !dense(2, 33, 8193, 3))
        return 1;
#endif
    bool ok = check(1536, 1024) && check(192, 576) && check(576, 1536);
#ifndef FREEANE_TILED
    ok = ok && wide();
#endif
    return ok ? 0 : 1;
}
