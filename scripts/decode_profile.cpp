// Linux static build only: link with -Wl,--wrap=ioctl. Time the synchronous
// submit including kernel and device time, without modifying the installed ABI.
#include "ane_linux.h"
#include <freeane.h>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using timer = std::chrono::steady_clock;
using micros = std::chrono::duration<double, std::micro>;
static double submit_us;
static uint64_t calls;

extern "C" int __real_ioctl(int, unsigned long, ...);
extern "C" int __wrap_ioctl(int fd, unsigned long op, ...) {
    va_list args;
    va_start(args, op);
    void * arg = va_arg(args, void *);
    va_end(args);
    if (op != _IOWR('d', 0x43, h13g::submit)) return __real_ioctl(fd, op, arg);
    auto t = timer::now();
    int rc = __real_ioctl(fd, op, arg);
    submit_us += micros(timer::now() - t).count();
    ++calls;
    return rc;
}

struct projection {
    int n, k, layers;
};

// Read only after the timed loop. These are snapshots of its final submission.
static bool snapshot(projection s, int trial) {
    const std::string root = "/sys/module/ane/parameters/";
    std::string enabled, stages, setup;
    if (!(std::ifstream(root + "profile_submit") >> enabled) || enabled != "Y") return true;
    std::ifstream timing(root + "profile_last"), mapping(root + "profile_setup_last");
    if (!std::getline(timing, stages) || stages.find("wait_ns=") == std::string::npos) return false;
    if (mapping && (!std::getline(mapping, setup) || setup.find("confine_ns=") == std::string::npos))
        return false;
    std::fprintf(stderr, "n=%d k=%d trial=%d %s %s\n", s.n, s.k, trial, stages.c_str(), setup.c_str());
    return true;
}

static bool measure(freeane_device * dev, projection s) {
    const int n = s.n, k = s.k;
    std::vector<uint16_t> w(n * k, 0x3800);
    std::vector<float> x(k, 0.25f), y(n);
    std::vector<std::unique_ptr<freeane_weight, decltype(&freeane_weight_free)>> plans;
    for (int i = 0; i < s.layers; ++i) {
        w[0] = i % 2 ? 0xb800 : 0x3800;
        plans.emplace_back(freeane_prepare(dev, n, k, w.data()), freeane_weight_free);
        if (!plans.back() || !freeane_run(plans.back().get(), 1, x.data(), y.data()) ||
            y.front() != k / 8.f - (i % 2) * .25f || y.back() != k / 8.f)
            return false;
    }
    const int passes = s.layers == 1 ? 16 : 8;
    const int count = passes * s.layers;
    for (int trial = 1; trial <= 7; ++trial) {
        const auto before = freeane_submissions(dev);
        calls = 0;
        submit_us = 0;
        auto start = timer::now();
        for (int r = 0; r < passes; ++r)
            for (auto & p : plans)
                if (!freeane_run(p.get(), 1, x.data(), y.data())) return false;
        double total = micros(timer::now() - start).count();
        if (calls != freeane_submissions(dev) - before || !calls) return false;
        if (!snapshot(s, trial)) return false;
        std::printf("%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f\n", n, k, s.layers, trial, double(calls) / count,
                    total / count, submit_us / count, 2.0 * n * k * count / total / 1000);
    }
    return true;
}

int main() {
    std::unique_ptr<freeane_device, decltype(&freeane_close)> dev(freeane_open(), freeane_close);
    if (!dev) return 1;
    std::puts("n,k,layers,trial,submissions,total_us,ioctl_us,logical_GBs");
    for (auto s : {projection{384, 576, 30},
                   {576, 576, 30},
                   {960, 576, 30},
                   {3072, 576, 30},
                   {576, 1536, 30},
                   {49152, 576, 1},
                   {8192, 4096, 1}})
        if (!measure(dev.get(), s)) return 1;
}
