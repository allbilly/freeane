#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct freeane_encoder freeane_encoder;
// Trusted local bundle matching the checkpoint. One caller per context.
freeane_encoder * freeane_encoder_open(const char * directory, int state, int layers);
// FP32 channel-major [80,3000] to row-major [1500,state]. Returns 1 on success.
int freeane_encoder_run(freeane_encoder *, const float *, size_t, float *, size_t);
void freeane_encoder_close(freeane_encoder *);
#ifdef __APPLE__
// Fused encoder FFN: F16 row-major weights [4d,d], [d,4d], F32 biases.
typedef struct freeane_ffn freeane_ffn;
freeane_ffn * freeane_ffn_open(int d, const void * up, const float * bias, const void * down);
int freeane_ffn_run(freeane_ffn *, const float *, float *, size_t elements);
void freeane_ffn_close(freeane_ffn *);
#endif
#ifdef __cplusplus
}
#endif
