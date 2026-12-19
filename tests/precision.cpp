#include <freeane.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
// Evaluate binary16 values and rounding in double independently of the
// integer oracle. Each finite binary16 product fits exactly in a double.
double decode(uint16_t h) {
    int e = (h >> 10) & 31;
    double value = std::ldexp(double((h & 1023) + (e ? 1024 : 0)), std::max(1,e)-25);
    return h & 0x8000 ? -value : value;
}

std::vector<uint16_t> samples() {
    std::vector<uint16_t> v;
    for (int e = 0; e < 31; ++e)
        for (int f : {0, 1, 511, 512, 1023})
            for (int sign : {0, 0x8000})
                v.push_back(uint16_t(sign | (e<<10) | f));
    return v;
}

#ifdef FREEANE_RAW_PROBES
extern "C" int freeane_probe(const freeane_weight *, int, const uint16_t *, uint16_t *);

uint16_t raw_product(uint16_t a, uint16_t b) {
    const int ea = std::max(1, (a >> 10) & 31), eb = std::max(1, (b >> 10) & 31);
    if (ea + eb < 14) return 0;
    const double grid = std::round(std::fabs(decode(a)*decode(b))*65536)/65536;
    if (!grid) return 0;
    const uint16_t sign = (a ^ b) & 0x8000;
    if (grid >= 32768) return sign | 0x7c00;
    const int exponent = std::max(-14, std::ilogb(grid));
    int mantissa = int(std::round(std::ldexp(grid, 10-exponent)));
    return sign | uint16_t((exponent+14)*1024 + mantissa);
}

bool raw_sweep(freeane_device *d, const std::vector<uint16_t> &v) {
    auto p = freeane_prepare(d, int(v.size()), 1, v.data());
    std::vector<uint16_t> y(v.size()*v.size());
    bool ok = p && freeane_probe(p, int(v.size()), v.data(), y.data());
    freeane_weight_free(p);
    if (!ok) return false;
    int errors = 0, dropped = 0, overflow = 0, rounded = 0;
    size_t index = 0;
    for (auto a : v) for (auto b : v) {
        const auto expected = raw_product(a,b), actual = y[index++];
        if (expected != actual && ++errors <= 8)
            std::fprintf(stderr, "%04x * %04x: %04x expected %04x\n", a,b,actual,expected);
        const double exact = decode(a)*decode(b);
        if ((actual & 0x7fff) == 0x7c00) ++overflow;
        else if (!actual && exact) ++dropped;
        else if (decode(actual) != exact) ++rounded;
    }
    std::printf("raw: %zu products, %d dropped, %d rounded, %d overflow, %d mismatches\n",
                y.size(), dropped, rounded, overflow, errors);
    return errors == 0;
}
#endif

bool public_sweep(freeane_device *d, const std::vector<uint16_t> &v) {
    // Separate power-of-two weight scales so a large output channel cannot
    // determine the input scaling of a tiny one. A one-term dot is exact.
    std::vector<float> x(v.size()), y(v.size()), half(v.size());
    std::transform(v.begin(), v.end(), x.begin(), decode);
    int errors = 0;
    for (int e = -24; e <= 15; ++e) {
        uint16_t w = e < -14 ? 1<<(e+24) : (e+15)<<10;
        auto p = freeane_prepare(d, 1, 1, &w);
        bool ok = p && freeane_run_fp16(p, int(v.size()), v.data(), half.data()) &&
                  freeane_run(p, int(v.size()), x.data(), y.data());
        freeane_weight_free(p);
        if (!ok) return false;
        for (size_t i = 0; i < v.size(); ++i) {
            float expected = std::ldexp(x[i], e);
            if ((expected != y[i] || expected != half[i]) && ++errors <= 8)
                std::fprintf(stderr, "%04x * 2^%d: %g/%g expected %g\n",
                             v[i], e, half[i], y[i], expected);
        }
    }
    std::printf("scaled: %zu products per API, %d mismatches\n", v.size()*40, errors);
    return errors == 0;
}

bool mixed_scales(freeane_device *d) {
    // Exercise zero, the smallest half, unity and a large row in one tile.
    const uint16_t weights[] = {0, 1, 0x8001, 0x3c00, 0x7800};
    const uint16_t input[] = {0x3c01, 0xbc01, 1};
    float y[15];
    if (!freeane_matmul_fp16(d, 3, 5, 1, input, weights, y)) return false;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 5; ++j)
            if (y[5*i+j] != decode(input[i])*decode(weights[j])) {
                std::fprintf(stderr, "mixed [%d,%d]: %g expected %g\n",
                             i,j,y[5*i+j],decode(input[i])*decode(weights[j]));
                return false;
            }

    // Neither end of the FP32 exponent range permits a normal float
    // scale factor here. The second row must cancel before rescaling.
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float huge = std::ldexp(1.f, 127);
    const float x[] = {tiny, 0, huge, huge};
    const uint16_t pair[] = {0x7400, 0xf400};
    int ok = freeane_matmul(d, 2, 1, 2, x, pair, y);
    std::printf("extremes: ok=%d small=%g large=%g\n", ok,y[0],y[1]);
    if (!ok || y[0] != tiny*16384 || y[1] != 0) return false;

    // The two opposite terms now straddle a native K boundary, across
    // multiple row batches. A genuinely out-of-range final sum must fail.
    constexpr int k = 4097, m = 33;
    std::vector<uint16_t> w(k);
    std::vector<float> rows(m*k), results(m);
    w.front() = 0x7400;
    w.back() = 0xf400;
    for (int i = 0; i < m; ++i)
        rows[i*k] = rows[i*k+k-1] = huge;
    auto p = freeane_prepare(d, 1, k, w.data());
    bool valid = p && freeane_run(p, m, rows.data(), results.data()) &&
                 std::all_of(results.begin(), results.end(), [](float v) { return v == 0; });
    rows.back() = 0;
    valid = valid && !freeane_run(p, m, rows.data(), results.data());
    freeane_weight_free(p);
    return valid;
}

bool cancellation(freeane_device *d) {
    // Keep the residual above the grid. Test both term orders across
    // lane and 4-term beat boundaries, with positive and negative prefixes.
    constexpr int k = 32;
    std::vector<uint16_t> w;
    std::vector<float> expected;
    for (int e = -10; e <= 14; ++e) for (int offset : {0, 2, 3, 7, 15}) {
        for (int sign : {0, 0x8000}) for (int order : {1, 2}) {
            const auto base = w.size()+offset;
            w.resize(w.size()+k);
            w[base] = uint16_t(((e+15)<<10) | sign);
            w[base+order] = w[base]^0x8000;
            const int residual = e-10;
            w[base+3-order] = residual < -14 ? 1<<(residual+24) : (residual+15)<<10;
            expected.push_back(std::ldexp(1.f,residual));
        }
    }
    std::vector<float> ones(k, 1), y(expected.size());
    if (!freeane_matmul(d, 1, int(y.size()), k, ones.data(), w.data(), y.data())) return false;
    int errors = 0;
    for (size_t i=0; i<y.size(); ++i) if (y[i] != expected[i]) {
        if (++errors <= 5) std::fprintf(stderr, "cancellation %zu: %g expected %g\n", i,y[i],expected[i]);
    }
    std::printf("cancellation: %zu cases, %d mismatches\n", y.size(), errors);
    return errors == 0;
}
}

int main() {
    auto d = freeane_open();
    if (!d) return 1;
    const auto v = samples();
    bool ok = true;
#ifdef FREEANE_RAW_PROBES
    ok = raw_sweep(d, v);
#endif
    ok = public_sweep(d, v) && ok;
    if (!mixed_scales(d)) {
        std::fprintf(stderr, "mixed channel scales or FP32 extremes failed\n");
        ok = false;
    }
    ok = cancellation(d) && ok;
    freeane_close(d);
    return ok ? 0 : 1;
}
