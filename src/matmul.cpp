#include "freeane.h"
#include <cstdlib>
#include <cstring>

int freeane_prefers_matmul(int m, int n, int k) {
    if (m <= 0 || !freeane_supported(n, k)) return 0;
    const char * force = std::getenv("FREEANE_FORCE_MATMUL");
    return m > 1 || (force && std::strcmp(force, "1") == 0);
}

template<class T>
static int multiply(freeane_device * device, int m, int n, int k, const T * input,
                    const uint16_t * weights, float * output,
                    int (*run)(const freeane_weight *, int, const T *, float *)) {
    if (m <= 0 || !input || !output) return 0;
    auto plan = freeane_prepare(device, n, k, weights);
    if (!plan) return 0;
    int ok = run(plan, m, input, output);
    freeane_weight_free(plan);
    return ok;
}

int freeane_matmul(freeane_device * device, int m, int n, int k, const float * input,
                   const uint16_t * weights, float * output) {
    return multiply(device, m, n, k, input, weights, output, freeane_run);
}

int freeane_matmul_fp16(freeane_device * device, int m, int n, int k, const uint16_t * input,
                        const uint16_t * weights, float * output) {
    return multiply(device, m, n, k, input, weights, output, freeane_run_fp16);
}
