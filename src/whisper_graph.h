#pragma once
#include <cstddef>
#include <cstdint>

struct whisper_graph;
struct freeane_weight;
struct freeane_device;
struct whisper_segment;
whisper_segment * whisper_segment_bind(int d, const char * text, size_t n, const void * blob, size_t bytes);
bool whisper_segment_run(whisper_segment *, freeane_device *, const float * input, float * residual, const float * bias);
void whisper_segment_free(whisper_segment *);
int whisper_window_run(const freeane_weight *, int, const float *, float *);
whisper_graph * whisper_graph_build(const char * dir, int d, int layers, const uint16_t * positions, bool selective);
whisper_graph * whisper_graph_bind(int d, const char * text, size_t n, const void * blob,
                                   size_t bytes, const uint16_t * positions);
int whisper_graph_run(whisper_graph *, uint16_t *, uint16_t *);
void whisper_graph_free(whisper_graph *);
