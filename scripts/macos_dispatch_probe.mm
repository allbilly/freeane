// clang++ -O3 -std=c++17 -Iinclude -fobjc-arc scripts/macos_dispatch_probe.mm \
//   -framework Foundation -framework IOSurface -o .ci/dispatch
// Build standalone to access the same request and surfaces on both paths.
#include "../src/macos.mm"
#include <chrono>

@protocol DirectProbe
- (id)model;
- (id)sharedConnection;
- (BOOL)doEvaluateDirectWithModel:(id)m options:(NSDictionary *)o request:(id)r qos:(unsigned)q error:(NSError **)e;
@end

static bool compare(freeane_device * d, int n, int rows, int count) {
    const int k = 576;
    std::vector<uint16_t> w(size_t(n)*k, 0x3800);
    for (int c = 0; c < n; ++c) w[c*k+1] = c % 2 ? 0x3c00 : 0;
    auto op = bind_plan(d, w.data(), n, k, rows);
    if (!op) {
        std::printf("N=%d rows=%d unavailable (bind failed)\n", n, rows);
        return rows > 128;
    }
    auto & p = *op->owner;
    id<DirectProbe> wrapper = (id)p.model;
    if (![(id)wrapper respondsToSelector:@selector(model)] ||
        ![(id)wrapper respondsToSelector:@selector(sharedConnection)]) return false;
    id model = [wrapper model], client = [wrapper sharedConnection];
    if (!model || ![client respondsToSelector:@selector(doEvaluateDirectWithModel:options:request:qos:error:)]) return false;
    std::vector<double> times[2];
    std::fill(p.input.begin(), p.input.end(), 1);
    for (int t = 0; t < count+2; ++t) {
        for (int j = 0; j < 2; ++j) @autoreleasepool {
            const int direct = j ^ (t & 1);
            for (int r = 0; r < rows; ++r) p.input[r*k] = 1+r+2*(t%8)+j;
            if (!p.lhs.transfer(p.input.data(), false, rows)) return false;
            NSError * error = nil;
            const auto start = std::chrono::steady_clock::now();
            BOOL ok = direct ? [client doEvaluateDirectWithModel:model options:@{} request:op->request qos:21 error:&error]
                             : [p.model evaluateWithQoS:21 options:@{} request:op->request error:&error];
            const auto end = std::chrono::steady_clock::now();
            if (!ok || !p.result.transfer(p.output.data(), true, rows)) return false;
            if (t >= 2) times[direct].push_back(std::chrono::duration<double,std::micro>(end-start).count());
            for (int r = 0; r < rows; ++r) for (int c = 0; c < n; ++c) {
                float expected = 287.f + .5f*float(p.input[r*k]) + (c%2);
                float got = p.output[r*n+c];
                if (got != expected) {
                    std::fprintf(stderr, "direct=%d tier=%d trial=%d [%d,%d]: %g expected %g\n",
                                 direct, rows, t, r, c, got, expected);
                    return false;
                }
            }
        }
    }
    for (auto & v : times) std::sort(v.begin(), v.end());
    std::printf("N=%d rows=%d wrapper %.1f direct %.1f us, outputs exact\n",
                n, rows, times[0][count/2], times[1][count/2]);
    return true;
}

int main() {
    @autoreleasepool {
        auto d = freeane_open();
        bool ok = d && compare(d, 576, 32, 301) && compare(d, 1536, 32, 301) &&
                  compare(d, 49152, 128, 7) && compare(d, 49152, 256, 7) && compare(d, 49152, 512, 7);
        freeane_close(d);
        return ok ? 0 : 1;
    }
}
