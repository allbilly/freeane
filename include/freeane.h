#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct freeane_device freeane_device;
typedef struct freeane_weight freeane_weight;

// Open and prepare return NULL on failure. Finish all calls and release all
// weights before closing. Calls on one device are serialized internally.
// Do not free a plan while a call is using it.
freeane_device * freeane_open(void);
void freeane_close(freeane_device * device);
uint64_t freeane_submissions(freeane_device * device);
// Checks N and K only. Allocation or macOS compilation can still fail.
int freeane_supported(int n, int k);
// Placement hint for host schedulers. Single-row decode defaults to CPU.
// Set FREEANE_FORCE_MATMUL=1 before startup to exercise all supported rows.
#define FREEANE_HAS_MATMUL_POLICY 1
int freeane_prefers_matmul(int m, int n, int k);
// Copies row-major IEEE binary16 weights [n,k]. Release before closing the device.
freeane_weight * freeane_prepare(freeane_device * device, int n, int k, const uint16_t * weights);
void freeane_weight_free(freeane_weight * weight);
// output[m,n] = input[m,k] @ weights.T. Use finite inputs and disjoint buffers.
// Returns 1 on success, 0 on failure. Discard the entire output on failure.
// After a Linux submit error, free weights, close and reopen the device.
int freeane_run(const freeane_weight * weight, int m, const float * input, float * output);
// Same operation without retaining a weight plan. Prefer prepare/run for reuse.
int freeane_matmul(freeane_device * device, int m, int n, int k, const float * input,
                   const uint16_t * weights, float * output);
// Binary16 activation variants. Each uint16_t stores the bits of one finite
// IEEE half. Scaling, FP32 output and return values match the float variants.
int freeane_run_fp16(const freeane_weight * weight, int m, const uint16_t * input, float * output);
int freeane_matmul_fp16(freeane_device * device, int m, int n, int k, const uint16_t * input,
                        const uint16_t * weights, float * output);
// Fused FFN block: output = down(silu(gate(input)) * up(input)).
// gate and up are [n,k]; down is [down_n,n]. Release before closing the device.
freeane_weight * freeane_prepare_ffn(freeane_device * device, int n, int k,
    const uint16_t * gate, const uint16_t * up, int down_n, const uint16_t * down);
int freeane_run_ffn(const freeane_weight * weight, int m, const float * input, float * output);

#ifdef __cplusplus
}
#endif
