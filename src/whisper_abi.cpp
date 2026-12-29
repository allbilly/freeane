// The synchronous subset of the dispatch ABI used by whisper.cpp PR 3905.
// Each handle is owned by one whisper state. Only complete FP16 ports are valid.
#include "freeane_whisper.h"
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#if defined(__APPLE__) && defined(FREEANE_NATIVE_ENCODER)
#include "whisper_graph.h"
#include <cstdlib>
#define FREEANE_GRAPH_OPTION
#endif

#if defined(__APPLE__) && !defined(FREEANE_NATIVE_ENCODER)
#define FREEANE_DIRECT_HALF
extern "C" int freeane_encoder_half(freeane_encoder *, uint16_t *, uint16_t *);
#endif
#ifdef FREEANE_NATIVE_ENCODER
extern "C" int freeane_encoder_init_cross(freeane_encoder *, int, int, float,
                                          const uint16_t * const *, const uint16_t * const *,
                                          const float * const *);
extern "C" int freeane_encoder_exec_cross(freeane_encoder *, const float *, size_t, float *, size_t,
                                          uint16_t *, uint16_t *, int);
#endif

struct ane_e5rt_program {
    std::unique_ptr<freeane_encoder, decltype(&freeane_encoder_close)> encoder{nullptr, freeane_encoder_close};
    std::string mel, pos, out;
    std::vector<uint16_t> positions;
#ifdef FREEANE_GRAPH_OPTION
    std::unique_ptr<whisper_graph, decltype(&whisper_graph_free)> graph{nullptr,whisper_graph_free};
    std::vector<uint16_t> graph_input, graph_output;
#endif
#ifdef FREEANE_DIRECT_HALF
    std::vector<uint16_t> input, output;
#else
    std::vector<float> input, output;
#endif
    bool positioned = false, ready = false, valid = false, failed = false;
    size_t runs = 0;
};

extern "C" {
ane_e5rt_program * ane_e5rt_program_compile(const char * path, const char *, uint64_t mask,
        const char * const * names, const size_t * bytes, size_t ni,
        const char * const * outputs, const size_t * sizes, size_t no) try {
    if (!path || mask != 4 || ni != 2 || no != 1 || !names || !bytes || !outputs || !sizes ||
        !names[0] || !names[1] || !outputs[0] || bytes[0] != 480000 || bytes[1] != sizes[0]) return nullptr;
    const int d = sizes[0] == 1152000 ? 384 : sizes[0] == 1536000 ? 512 : sizes[0] == 2304000 ? 768 : 0;
    if (!d) return nullptr;
    std::string dir(path);
    const auto slash = dir.rfind('/');
    if (slash == std::string::npos || dir.substr(slash+1) != "model.mil") return nullptr;
    dir.resize(slash);
    auto p = std::make_unique<ane_e5rt_program>();
    size_t a, b, c;
    std::ifstream ports(dir+"/ports.txt");
    if (!(ports >> p->mel >> a >> p->pos >> b >> p->out >> c) ||
        p->mel != names[0] || p->pos != names[1] || p->out != outputs[0] || p->mel == p->pos ||
        a != 240000 || b != 1500u*d || c != b) return nullptr;
    p->positions.resize(b);
#if defined(__linux__) && !defined(FREEANE_NATIVE_ENCODER)
    std::ifstream pos(dir+"/positions.bin", std::ios::binary);
#else
    std::ifstream pos(dir+"/pos.f16", std::ios::binary);
#endif
    if (!pos.read(reinterpret_cast<char *>(p->positions.data()), 2*b) || pos.peek() != EOF) return nullptr;
#ifdef FREEANE_GRAPH_OPTION
    const char * mode = std::getenv("FREEANE_NATIVE_GRAPH");
    const bool selective = mode && !std::strcmp(mode,"selective");
    if (selective || (mode && !std::strcmp(mode,"1"))) {
        p->graph_input.resize(a);
        p->graph_output.resize(c);
        p->graph.reset(whisper_graph_build(dir.c_str(),d,d==384 ? 4 : d==512 ? 6 : 12,p->positions.data(),selective));
        if (p->graph && selective) std::fprintf(stderr,"FreeANE selective graph loaded\n");
        if (!p->graph) std::fprintf(stderr,"FreeANE: native graph build failed\n");
        return p->graph ? p.release() : nullptr;
    }
#endif
    p->input.resize(a);
    p->output.resize(c);
    p->encoder.reset(freeane_encoder_open(dir.c_str(), d, d == 384 ? 4 : d == 512 ? 6 : 12));
    return p->encoder ? p.release() : nullptr;
} catch (...) { return nullptr; }

int ane_e5rt_program_set_input_fp16(ane_e5rt_program * p, const char * name,
                                    const uint16_t * data, size_t n) {
    if (!p || p->failed) return -1;
    p->valid = false;
    if (name && p->pos == name) {
        p->ready = false;
        p->positioned = data && n == p->positions.size() &&
                        !std::memcmp(data, p->positions.data(), n*2);
        return p->positioned ? 0 : -1;
    }
    p->ready = false;
#ifdef FREEANE_GRAPH_OPTION
    if (p->graph) {
        if (!name || p->mel != name || !data || n != p->graph_input.size()) return -1;
        std::memcpy(p->graph_input.data(),data,2*n);
        p->ready = true;
        return 0;
    }
#endif
    if (!name || p->mel != name || !data || n != p->input.size()) return -1;
#ifdef FREEANE_DIRECT_HALF
    std::memcpy(p->input.data(),data,2*n);
#else
    for (size_t i=0; i<n; ++i) {
        __fp16 x;
        std::memcpy(&x, data+i, sizeof(x));
        p->input[i] = x;
    }
#endif
    p->ready = true;
    return 0;
}

int ane_e5rt_program_execute(ane_e5rt_program * p) {
    if (!p) return -1;
    p->valid = false;
    if (!p->ready || !p->positioned || p->failed) return -1;
    p->ready = false;
#ifdef FREEANE_DIRECT_HALF
    const int ok = freeane_encoder_half(p->encoder.get(),p->input.data(),p->output.data());
#else
    const int ok =
#ifdef FREEANE_GRAPH_OPTION
        p->graph ? whisper_graph_run(p->graph.get(),p->graph_input.data(),p->graph_output.data()) :
#endif
        freeane_encoder_run(p->encoder.get(),p->input.data(),p->input.size(),
                                        p->output.data(),p->output.size());
#endif
    if (!ok) {
        p->failed = true;
        std::fprintf(stderr,"FreeANE: encoder execution failed\n");
        return -1;
    }
    p->valid = true;
    ++p->runs;
    return 0;
}

int ane_e5rt_program_get_output_fp16(ane_e5rt_program * p, const char * name,
                                     uint16_t * data, size_t n) {
    if (!p || !p->valid || !name || p->out != name || !data) return -1;
#ifdef FREEANE_GRAPH_OPTION
    if (p->graph) {
        if (n != p->graph_output.size()) return -1;
        std::memcpy(data,p->graph_output.data(),2*n);
        return 0;
    }
#endif
    if (n != p->output.size()) return -1;
#ifdef FREEANE_DIRECT_HALF
    std::memcpy(data,p->output.data(),2*n);
#else
    for (size_t i=0; i<n; ++i) {
        __fp16 x = p->output[i];
        std::memcpy(data+i, &x, sizeof(x));
    }
#endif
    return 0;
}

void ane_e5rt_program_release(ane_e5rt_program * p) {
    if (p) std::fprintf(stderr,"FreeANE dispatch: %zu completed submissions\n",p->runs);
#ifdef FREEANE_GRAPH_OPTION
    if (p && p->graph) std::fprintf(stderr,"FreeANE native graph: %zu device submissions\n",p->runs);
#endif
    delete p;
}

#ifdef FREEANE_NATIVE_ENCODER
int ane_e5rt_program_init_cross(ane_e5rt_program * p, int n_layers, int d, float k_scale,
                                const uint16_t * const * k_w, const uint16_t * const * v_w,
                                const float * const * v_b) {
    if (!p || p->failed || !p->encoder) return -1;
    return freeane_encoder_init_cross(p->encoder.get(), n_layers, d, k_scale, k_w, v_w, v_b) ? 0 : -1;
}

int ane_e5rt_program_execute_f32_cross(ane_e5rt_program * p, const float * mel, size_t n_mel,
                                       float * out, size_t n_out,
                                       uint16_t * kv_k, uint16_t * kv_v, int n_ctx_pad) {
    if (!p || p->failed || !p->positioned || !p->encoder) return -1;
    if (!mel || !out || n_mel != p->input.size() || n_out != p->output.size()) return -1;
    const int ok = freeane_encoder_exec_cross(p->encoder.get(), mel, n_mel, out, n_out, kv_k, kv_v, n_ctx_pad);
    if (!ok) {
        p->failed = true;
        std::fprintf(stderr,"FreeANE: encoder execution failed\n");
        return -1;
    }
    ++p->runs;
    return 0;
}
#endif
}
