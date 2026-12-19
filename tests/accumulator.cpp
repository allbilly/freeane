#include <freeane.h>
#include <cstdio>
#include <vector>

#ifdef FREEANE_RAW_PROBES
extern "C" int freeane_probe(const freeane_weight *, int, const uint16_t *, uint16_t *);
#endif

// Raw expectations are M1 bit patterns. Public results are FP32 references.
struct Case {
    const char * name;
    uint16_t first, second;
    int count;
    uint16_t raw;
    float expected;
    int passes;
};

static bool check(freeane_device * d, const Case & c) {
    constexpr int k = 256;
    std::vector<uint16_t> w(k), x(k, 0x3c00);
    for (int j = 0; j < c.count; ++j)
        w[j] = j < (c.count+1)/2 ? c.first : c.second;
    auto p = freeane_prepare(d, 1, k, w.data());
    if (!p) return false;
    bool ok = true;
#ifdef FREEANE_RAW_PROBES
    uint16_t raw = 0;
    ok = freeane_probe(p, 1, x.data(), &raw) && raw == c.raw;
    std::printf("%s raw=0x%04x expected=0x%04x ", c.name, unsigned(raw), unsigned(c.raw));
#else
    std::printf("%s ", c.name);
#endif
    std::vector<float> ones(k, 1);
    float half_result = 0, result = 0;
    auto before = freeane_submissions(d);
    bool half_ok = freeane_run_fp16(p, 1, x.data(), &half_result);
    bool float_ok = freeane_run(p, 1, ones.data(), &result);
    auto count = freeane_submissions(d)-before;
    ok = ok && half_ok && float_ok && result == c.expected && half_result == c.expected &&
         count == 2u*c.passes;
    std::printf("fp32=%g fp16=%g calls=%llu %s\n", result, half_result,
                (unsigned long long)count, ok ? "PASS" : "FAIL");
    freeane_weight_free(p);
    return ok;
}

int main() {
    auto d = freeane_open();
    if (!d) return 1;
    const Case cases[] = {
        {"127.9375", 0x57ff, 0x57ff, 256, 0x77ff, 32752, 1},
        {"+128", 0x5800, 0x5800, 256, 0x7c00, 32768, 2},
        {"-128", 0xd800, 0xd800, 256, 0xf800, -32768, 2},
        {"-128.125", 0xd801, 0xd801, 256, 0xfc00, -32800, 2},
        // First 128 products reach +/-32768. Only the negative prefix
        // remains finite and can cancel in an unscaled M1 reduction.
        {"positive prefix", 0x5c00, 0xdc00, 256, 0x7c00, 0, 2},
        {"negative prefix", 0xdc00, 0x5c00, 256, 0x0000, 0, 2},
        {"partial cancellation", 0x5c00, 0xd800, 256, 0x7c00, 16384, 2},
        {"one negative product", 0xf800, 0, 1, 0xfc00, -32768, 1},
        {"one positive product", 0x7800, 0, 1, 0x7c00, 32768, 1},
        {"two negative products", 0xf400, 0xf400, 2, 0xf800, -32768, 1},
        // The exact sum 32760 rounds up at FP16 readout.
        {"rounded endpoint", 0x77ff, 0x4800, 2, 0x7800, 32768, 1},
    };
    bool ok = true;
    for (const auto &c : cases) ok = check(d, c) && ok;
    freeane_close(d);
    return ok ? 0 : 1;
}
