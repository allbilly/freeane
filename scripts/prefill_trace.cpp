// Standalone profiling plugin only. Keep timing and row splitting out of the library.
#include "freeane.h"
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#define freeane_run untraced_run
#ifdef __APPLE__
#include "../src/macos.mm"
#else
#include "../src/freeane.cpp"
#endif
#undef freeane_run

int freeane_run(const freeane_weight * p, int m, const float * x, float * y) {
    using clock = std::chrono::steady_clock;
    if (!p || !x || !y || m < 1) return 0;
    static const bool split = std::getenv("PREFILL_SPLIT32") != nullptr;
    const auto before = freeane_submissions(p->device);
    const auto start = clock::now();
    for (int row = 0; row < m;) {
        const int rows = split ? std::min(32, m-row) : m;
        if (!untraced_run(p, rows, x + size_t(row)*p->k, y + size_t(row)*p->n)) return 0;
        row += rows;
    }
    const auto stop = clock::now();
#ifdef __APPLE__
    if (const char * dir = std::getenv("PREFILL_PORTS")) @autoreleasepool {
        // These plans only see a single M per weight in the pp512 workload.
        auto op = m <= 32 ? p->op : p->widest ? p->widest : p->wider ? p->wider : p->wide ? p->wide : p->op;
        auto & shape = *op->owner;
        NSString * path = [NSString stringWithFormat:@"%s/m%d-n%d-k%d", dir, shape.cap, p->n, p->k];
        NSString * json = [path stringByAppendingString:@".json"];
        if (![[NSFileManager defaultManager] fileExistsAtPath:json]) {
            NSData * mil = [NSData dataWithContentsOfFile:[shape.directory stringByAppendingPathComponent:@"model.mil"]];
            NSData * ports = [NSJSONSerialization dataWithJSONObject:[shape.model modelAttributes][@"NetworkStatusList"]
                             options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:nullptr];
            if (![mil writeToFile:[path stringByAppendingString:@".mil"] atomically:YES] ||
                ![ports writeToFile:json atomically:YES]) return 0;
        }
    }
#endif
    std::fprintf(stderr, "TRACE,%d,%d,%d,%llu,%.3f\n", m, p->n, p->k,
                 (unsigned long long)(freeane_submissions(p->device)-before),
                 std::chrono::duration<double,std::micro>(stop-start).count());
    return 1;
}
