#include <freeane.h>
#include <chrono>
#include <cstdio>
#include <vector>

// Time prepared projections, including transfers and host-side conversion.
static bool measure(freeane_device * device, int m, int n, int k) {
    std::vector<uint16_t> w(n * k, 0x3800); // 0.5
    std::vector<float> x(m * k, 0.25f), y(m * n);
    auto plan = freeane_prepare(device, n, k, w.data());
    if (!plan) return false;
    auto run = [&]() { return freeane_run(plan, m, x.data(), y.data()); };
    bool ok = run() && y.front() == k / 8.0f && y.back() == k / 8.0f;
    using clock = std::chrono::steady_clock;
    const int calls = m == 32 ? 1024 : 128;
    for (int trial = 0; ok && trial < 3; ++trial) {
        const auto before = freeane_submissions(device);
        const auto start = clock::now();
        for (int i = 0; ok && i < calls; ++i)
            ok = run();
        const std::chrono::duration<double, std::micro> elapsed = clock::now() - start;
        ok = ok && freeane_submissions(device) - before >= static_cast<uint64_t>(calls);
        if (ok) std::printf("%dx%dx%d %.6f\n", m, n, k, elapsed.count() / calls);
    }
    freeane_weight_free(plan);
    return ok;
}

int main() {
    auto device = freeane_open();
    if (!device) return 1;
    bool ok = true;
    for (int m : {32, 512}) {
        ok = ok && measure(device, m, 576, 576) && measure(device, m, 1536, 576) &&
             measure(device, m, 576, 1536);
    }
    freeane_close(device);
    return ok ? 0 : 1;
}
