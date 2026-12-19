#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct freeane_device freeane_device;
typedef struct freeane_weight freeane_weight;

freeane_device * freeane_open(void);
void freeane_close(freeane_device * device);
uint64_t freeane_submissions(freeane_device * device);
int freeane_supported(int n, int k);
// Copies row-major IEEE binary16 weights [n,k]. Release before closing the device.
freeane_weight * freeane_prepare(freeane_device * device, int n, int k, const uint16_t * weights);
void freeane_weight_free(freeane_weight * weight);
// output[m,n] = input[m,k] @ weights.T. Buffers must be disjoint. Returns 1 on success.
int freeane_run(const freeane_weight * weight, int m, const float * input, float * output);

#ifdef __cplusplus
}
#endif
