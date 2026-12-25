#include <freeane.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

// Include plan creation and destruction only in the unprepared measurements.
static bool measure(freeane_device * device, int m, int n, int k, bool prepared, const char * key) {
    std::vector<uint16_t> w(n * k, 0x3800); // 0.5
    std::vector<float> x(m * k, 0.25f), y(m * n);
    auto plan = prepared ? freeane_prepare(device, n, k, w.data()) : nullptr;
    if (prepared && !plan) return false;
    auto run = [&]() {
        return prepared ? freeane_run(plan, m, x.data(), y.data())
                        : freeane_matmul(device, m, n, k, x.data(), w.data(), y.data());
    };
    bool ok = run() && y.front() == k / 8.0f && y.back() == k / 8.0f;
    using clock = std::chrono::steady_clock;
    const int calls = prepared ? (m == 32 ? 1024 : 128) : 32;
    for (int trial = 0; ok && trial < 3; ++trial) {
        const auto before = freeane_submissions(device);
        const auto start = clock::now();
        for (int i = 0; ok && i < calls; ++i)
            ok = run();
        const std::chrono::duration<double, std::micro> elapsed = clock::now() - start;
        ok = ok && freeane_submissions(device) - before >= static_cast<uint64_t>(calls);
        if (ok) std::printf("%s %.6f\n", key, elapsed.count() / calls);
    }
    if (plan) freeane_weight_free(plan);
    return ok;
}

int main(int argc, char ** argv) {
    auto device = freeane_open();
    if (!device) return 1;
    bool ok = true;
    bool matched = false;
    for (bool prepared : {true, false}) {
        for (int m : {32, 512}) {
            for (int n : {576, 1536}) {
                for (int k : {576, 1536}) {
                    if (n == 1536 && k == 1536) continue;
                    char key[64];
                    std::snprintf(key, sizeof(key), "%s:%dx%dx%d", prepared ? "prepared" : "unprepared", m, n,
                                  k);
                    if (argc > 1 && std::strcmp(argv[1], key) != 0) continue;
                    matched = true;
                    ok = ok && measure(device, m, n, k, prepared, key);
                }
            }
        }
    }
    freeane_close(device);
    return ok && matched ? 0 : 1;
}
