// Dump-free encoder: ANE projections or fused segments, with FP32 host
// normalization and residuals.
#include "freeane.h"
#include "freeane_whisper.h"
#ifdef __APPLE__
#include "whisper_graph.h"
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#include "whisper_exp.h"
#else
#include <cblas.h>
#ifdef FREEANE_H13G_SEGMENTS
#include "whisper_fp32_ffn.h"
#endif
#if defined(__aarch64__)
#include "whisper_exp.h"
#include "whisper_m1.h"
#endif
#endif
#include <algorithm>
#ifdef FREEANE_WHISPER_PROFILE
#include <chrono>
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef __APPLE__
freeane_weight * whisper_prepare_window(freeane_device *,int,int,const uint16_t *);
int whisper_run_cm(const freeane_weight *,int,const float *,const float *,float *);
#endif
#ifdef FREEANE_H13G_SEGMENTS
#include "ane_linux.h"
#include "h13g_segments.h"
#include "scaling.h"
int h13g_segment_fd(freeane_device *);
bool h13g_segment_submit(freeane_device *, h13g::submit);
#endif

namespace {
#ifdef FREEANE_WHISPER_PROFILE
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double,std::milli>;
struct StageTimer {
    Clock::time_point last = Clock::now();
    double lap() {
        const auto now = Clock::now();
        const double elapsed = Ms(now-last).count();
        last = now;
        return elapsed;
    }
};
#endif
constexpr int S = 1500, H = 64;
using Vec = std::vector<float>;
using Half = std::vector<uint16_t>;
using Weight = std::unique_ptr<freeane_weight, decltype(&freeane_weight_free)>;
// One scratch area per worker, allocated outside the row and head loops.
template<class Fn> void workers(Fn fn) {
#ifdef __APPLE__
    dispatch_apply_f(4, DISPATCH_APPLY_AUTO, &fn, [](void * ctx, size_t id) {
        (*static_cast<Fn *>(ctx))(int(id));
    });
#else
#ifdef _OPENMP
#pragma omp parallel for num_threads(4)
#endif
    for (int id=0; id<4; ++id) fn(id);
#endif
}
void check(bool ok) {
    if (!ok) throw std::runtime_error("invalid encoder data or device failure");
}
struct Entry { size_t offset, count; int kind; };
struct Model {
    std::ifstream file;
    std::map<std::string, Entry> entries;
    Model(const std::string & dir, int d, int layers) : file(dir+"/model.bin", std::ios::binary | std::ios::ate) {
        std::ifstream index(dir+"/encoder.idx");
        std::string name;
        int width, depth;
        size_t bytes;
        check(bool(index >> name >> width >> depth >> bytes) && name == "FREEANE_V1" &&
              width == d && depth == layers && file && size_t(file.tellg()) == bytes);
        for (int i=0;i<7+15*layers;++i) {
            Entry e;
            check(bool(index >> name >> e.offset >> e.count >> e.kind) &&
                  (e.kind == 0 || e.kind == 1) && e.offset < bytes &&
                  e.count <= (bytes-e.offset)/(e.kind ? 2 : 4) && entries.emplace(name,e).second);
        }
    }
    Half matrix(const std::string & key, int count) {
        const auto & e = entries.at(key);
        check(e.count == size_t(count) && e.kind == 1);
        Half a(count);
        check(bool(file.seekg(e.offset).read(reinterpret_cast<char *>(a.data()), 2*count)));
        return a;
    }
    Vec values(const std::string & key, int count) {
        const auto & e = entries.at(key);
        check(e.count == size_t(count));
        Vec v(count);
        if (e.kind) {
            auto h = matrix(key,count);
            for (int i=0;i<count;++i) {
                __fp16 x;
                std::memcpy(&x,&h[i],2);
                v[i] = x;
            }
        } else {
            check(bool(file.seekg(e.offset).read(reinterpret_cast<char *>(v.data()),4*count)));
        }
        return v;
    }
};
void scale_matrix(Half & data, float gain) {
    for (auto & bits : data) {
        __fp16 x;
        std::memcpy(&x,&bits,2);
        x = float(x)*gain;
        check(std::isfinite(float(x)));
        std::memcpy(&bits,&x,2);
    }
}
struct Linear {
    Weight w{nullptr, freeane_weight_free};
    Vec bias;
    int n, k;
    Linear(freeane_device * dev, Model & model, std::string key, int rows, int cols, bool qkv=false, float gain=1)
        : n(rows), k(cols) {
        Half data;
        if (qkv) {
            for (auto proj : {"query","key","value"}) {
                auto a = model.matrix(key+proj+".weight", k*k);
                data.insert(data.end(),a.begin(),a.end());
                auto b = std::string(proj) == "key" ? Vec(k) : model.values(key+proj+".bias",k);
                bias.insert(bias.end(),b.begin(),b.end());
            }
        } else {
            data = model.matrix(key+".weight",n*k);
            bias = model.values(key+".bias",n);
        }
        if (gain != 1) scale_matrix(data,gain);
#ifdef __APPLE__
        w.reset(freeane_prepare(dev,n,k,data.data()));
#else
        w.reset(whisper_prepare_window(dev,n,k,data.data()));
#endif
        check(bool(w));
    }
#ifndef __APPLE__
    void run_cm(const Vec & x_cm, const float * row_peaks, Vec & y, Vec * residual=nullptr) const {
        const int m = int(x_cm.size()/k);
        y.resize(m*n);
#ifdef FREEANE_WHISPER_PROFILE
        StageTimer timer;
#endif
        check(x_cm.size() == size_t(m*k) && whisper_run_cm(w.get(),m,x_cm.data(),row_peaks,y.data()));
#ifdef FREEANE_WHISPER_PROFILE
        const double projection = timer.lap();
#endif
        workers([&](int id) {
            const int i0 = id*m/4, i1 = (id+1)*m/4;
            for (int i=i0;i<i1;++i) {
                const float * row = y.data()+i*n;
                if (residual) {
                    float * dst = residual->data()+i*n;
#if defined(__aarch64__)
                    for (int j=0;j<n;j+=4)
                        vst1q_f32(dst+j, vaddq_f32(vld1q_f32(dst+j), vaddq_f32(vld1q_f32(row+j), vld1q_f32(bias.data()+j))));
#else
                    for (int j=0;j<n;++j) dst[j] += row[j]+bias[j];
#endif
                }
            }
        });
#ifdef FREEANE_WHISPER_PROFILE
        std::fprintf(stderr,"WhisperLinear m=%d k=%d n=%d projection=%.5f bias_residual=%.5f\n",
                     m,k,n,projection,timer.lap());
#endif
    }
#endif
    void run(const Vec & x, Vec & y, bool gelu=false, Vec * residual=nullptr) const {
        const int m = int(x.size()/k);
        y.resize(m*n);
#ifdef FREEANE_WHISPER_PROFILE
        StageTimer timer;
#endif
#ifdef __APPLE__
        check(x.size() == size_t(m*k) && whisper_window_run(w.get(),m,x.data(),y.data()));
#else
        check(x.size() == size_t(m*k) && freeane_run(w.get(),m,x.data(),y.data()));
#endif
#ifdef FREEANE_WHISPER_PROFILE
        const double projection = timer.lap();
        auto report = [&] {
            std::fprintf(stderr,"WhisperLinear m=%d k=%d n=%d projection=%.5f %s=%.5f\n",
                         m,k,n,projection,gelu ? "gelu" : "bias_residual",timer.lap());
        };
#endif
        workers([&](int id) {
            for (int i=id*m/4;i<(id+1)*m/4;++i) {
                float * row = y.data()+i*n;
#if defined(__aarch64__)
                if (gelu && !residual && n%4 == 0) {
                    for (int j=0;j<n;j+=4)
                        vst1q_f32(row+j,whisper_gelu(vaddq_f32(vld1q_f32(row+j),vld1q_f32(bias.data()+j))));
                    continue;
                }
#endif
#if defined(__aarch64__)
                if (residual && n % 4 == 0) {
                    auto * dst = residual->data()+i*n;
                    for (int j=0;j<n;j+=4)
                        vst1q_f32(dst+j, vaddq_f32(vld1q_f32(dst+j), vaddq_f32(vld1q_f32(row+j), vld1q_f32(bias.data()+j))));
                    continue;
                }
#endif
                if (residual) {
                    auto * dst = residual->data()+i*n;
                    for (int j=0;j<n;++j) dst[j] += row[j]+bias[j];
                } else for (int j=0;j<n;++j) {
                    const float a = row[j]+bias[j];
                    row[j] = gelu ? 0.5f*a*(1+std::tanh(0.79788456f*a*(1+0.044715f*a*a))) : a;
                }
            }
        });
#ifdef FREEANE_WHISPER_PROFILE
        report();
#endif
    }
};
struct Norm {
    Vec scale, bias;
    Norm(Model & m, const std::string & key, int d)
        : scale(m.values(key+".weight",d)), bias(m.values(key+".bias",d)) {}
    void run(const Vec & x, Vec & y) const {
#ifdef FREEANE_WHISPER_PROFILE
        StageTimer timer;
#endif
        y.resize(x.size());
        const int d = int(scale.size());
        workers([&](int id) {
          for (int i=id*S/4;i<(id+1)*S/4;++i) {
            const float * a = x.data()+i*d;
            float mean=0, variance=0;
#ifdef __APPLE__
            vDSP_sve(a,1,&mean,d);
            mean /= d;
            const float shift = -mean;
            vDSP_vsadd(a,1,&shift,y.data()+i*d,1,d);
            vDSP_svesq(y.data()+i*d,1,&variance,d);
#elif defined(__aarch64__)
            whisper_moments(a,d,mean,variance);
#else
            for (int j=0;j<d;++j) mean += a[j];
            mean /= d;
            for (int j=0;j<d;++j) variance += (a[j]-mean)*(a[j]-mean);
#endif
            const float inv = 1/std::sqrt(variance/d+1e-5f);
            float * dst = y.data()+i*d;
#if defined(__aarch64__)
            if (d % 8 == 0) {
                const auto vmean = vdupq_n_f32(mean), vinv = vdupq_n_f32(inv);
                for (int j=0;j<d;j+=8) {
                    auto diff0 = vsubq_f32(vld1q_f32(a+j),   vmean);
                    auto diff1 = vsubq_f32(vld1q_f32(a+j+4), vmean);
                    vst1q_f32(dst+j,   vfmaq_f32(vld1q_f32(bias.data()+j),   vmulq_f32(diff0, vinv), vld1q_f32(scale.data()+j)));
                    vst1q_f32(dst+j+4, vfmaq_f32(vld1q_f32(bias.data()+j+4), vmulq_f32(diff1, vinv), vld1q_f32(scale.data()+j+4)));
                }
            } else
#endif
            for (int j=0;j<d;++j) dst[j] = (a[j]-mean)*inv*scale[j]+bias[j];
          }
        });
#ifdef FREEANE_WHISPER_PROFILE
        std::fprintf(stderr,"WhisperNorm norm=%.5f\n",timer.lap());
#endif
    }
};
template<bool packed>
void attention_tiles(const Vec & qkv, int d, Vec & y, Vec & scratch) {
    // Tile the queries; never allocate a full head's 1500 x 1500 scores.
#if defined(__aarch64__) && !defined(__APPLE__)
    static_assert(S == whisper_m1::rows && H == whisper_m1::head);
    constexpr int tile = packed ? whisper_m1::tile : 100;
    constexpr int pitch = packed ? whisper_m1::padded : S;
    constexpr int space = packed ? whisper_m1::workspace : tile*S;
#else
    constexpr int tile = 100;
    constexpr int pitch = S, space = tile*S;
#endif
    y.resize(S*d);
    scratch.resize(4*space);
#ifdef FREEANE_WHISPER_PROFILE
    struct alignas(64) Times { double qk=0, softmax=0, av=0; } times[4];
#endif
    workers([&](int id) {
        float *buf = scratch.data()+id*space;
        float *scores = buf;
#if defined(__aarch64__) && !defined(__APPLE__)
        int last = -1;
        if constexpr (packed) scores += whisper_m1::kv_size;
#endif
        constexpr int tiles = S/tile;
        const int count = d/H*tiles;
        for (int task=id*count/4;task<(id+1)*count/4;++task) {
            const int h = task/tiles*H, t = task%tiles*tile;
            const float * q = qkv.data()+h;
#ifdef FREEANE_WHISPER_PROFILE
            StageTimer timer;
#endif
#if defined(__aarch64__) && !defined(__APPLE__)
            if constexpr (packed) {
                if (last != h) {
                    whisper_m1::pack_kv(q,d,buf);
                    last = h;
                }
                whisper_m1::qk(q+t*3*d,3*d,buf);
            } else
#endif
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,tile,S,H,0.125f,
                        q+t*3*d,3*d,q+d,3*d,0,scores,S);
#ifdef FREEANE_WHISPER_PROFILE
            times[id].qk += timer.lap();
#endif
            for (int i=0;i<tile;++i) {
                float * row = scores+i*pitch;
                float sum=0;
#if defined(__APPLE__) || defined(__aarch64__)
#if defined(__aarch64__)
                // Three independent reductions shorten the dependency chain.
                // (Same on macOS and Asahi; the Asahi packed path uses this too.)
                auto x0 = vld1q_f32(row), x1 = vld1q_f32(row+4), x2 = vld1q_f32(row+8);
                for (int j=12;j<S;j+=12) {
                    x0 = vmaxq_f32(x0,vld1q_f32(row+j));
                    x1 = vmaxq_f32(x1,vld1q_f32(row+j+4));
                    x2 = vmaxq_f32(x2,vld1q_f32(row+j+8));
                }
                const float peak = vmaxvq_f32(vmaxq_f32(x0,vmaxq_f32(x1,x2)));
#else
                // Three independent reductions shorten the dependency chain.
                auto x0 = vld1q_f32(row), x1 = vld1q_f32(row+4), x2 = vld1q_f32(row+8);
                for (int j=12;j<S;j+=12) {
                    x0 = vmaxq_f32(x0,vld1q_f32(row+j));
                    x1 = vmaxq_f32(x1,vld1q_f32(row+j+4));
                    x2 = vmaxq_f32(x2,vld1q_f32(row+j+8));
                }
                const float peak = vmaxvq_f32(vmaxq_f32(x0,vmaxq_f32(x1,x2)));
#endif
                static_assert(S%12 == 0);
                auto a = vdupq_n_f32(0), b = a, c = a;
                for (int j=0;j<S;j+=12) {
                    auto u = exp_shift(vld1q_f32(row+j),vdupq_n_f32(peak));
                    auto v = exp_shift(vld1q_f32(row+j+4),vdupq_n_f32(peak));
                    auto w = exp_shift(vld1q_f32(row+j+8),vdupq_n_f32(peak));
                    a = vaddq_f32(a,u); b = vaddq_f32(b,v); c = vaddq_f32(c,w);
                    vst1q_f32(row+j,u); vst1q_f32(row+j+4,v); vst1q_f32(row+j+8,w);
                }
                sum = vaddvq_f32(vaddq_f32(a,vaddq_f32(b,c)));
#else
                const float peak = *std::max_element(row,row+S);
                for (int j=0;j<S;++j) sum += (row[j] = std::exp(row[j]-peak));
#endif
                const float inv = 1/sum;
                for (int j=0;j<S;++j) row[j] *= inv;
            }
#ifdef FREEANE_WHISPER_PROFILE
            times[id].softmax += timer.lap();
#endif
#if defined(__aarch64__) && !defined(__APPLE__)
            if constexpr (packed) whisper_m1::av(buf,y.data()+t*d+h,d);
            else
#endif
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,tile,H,S,1,
                        scores,S,q+2*d,3*d,0,y.data()+t*d+h,d);
#ifdef FREEANE_WHISPER_PROFILE
            times[id].av += timer.lap();
#endif
        }
    });
#ifdef FREEANE_WHISPER_PROFILE
    Times avg;
    for (auto t:times) {
        avg.qk += t.qk/4;
        avg.softmax += t.softmax/4;
        avg.av += t.av/4;
    }
    std::fprintf(stderr,"WhisperTiles qk_avg=%.5f softmax_avg=%.5f av_avg=%.5f\n",
                 avg.qk,avg.softmax,avg.av);
#endif
}
void attention(const Vec & qkv, int d, Vec & y, Vec & scratch) {
#if defined(__aarch64__) && !defined(__APPLE__)
    if (d == 384 && !std::getenv("HOST_UNPACKED"))
        return attention_tiles<true>(qkv,d,y,scratch);
#endif
    attention_tiles<false>(qkv,d,y,scratch);
}
}

#ifdef __APPLE__
#include "whisper_mil.inc"
#endif

namespace {
struct HostAttention {
    Linear qkv, out;
    HostAttention(freeane_device * dev, Model & m, const std::string & key, int d)
        : qkv(dev,m,key+"attn.",3*d,d,true), out(dev,m,key+"attn.out",d,d) {}
};
struct HostFFN {
    Linear up, down;
    HostFFN(freeane_device * dev, Model & m, const std::string & key, int d)
        : up(dev,m,key+"mlp.0",4*d,d), down(dev,m,key+"mlp.2",d,4*d) {}
};
#if defined(__APPLE__) || defined(FREEANE_H13G_SEGMENTS)
// Use the checkpoint header, not the filename: multilingual models have
// identical encoder dimensions but a different vocabulary.
bool default_blocks(Model & m, int d, int layers) {
#ifdef __APPLE__
    char brand[128] = {};
    size_t size = sizeof(brand);
    if (sysctlbyname("machdep.cpu.brand_string",brand,&size,nullptr,0) ||
        size != sizeof("Apple M1") || std::memcmp(brand,"Apple M1",size)) return false;
    if (!((d == 384 && layers == 4) || (d == 512 && layers == 6))) return false;
#else
    if (d != 384 || layers != 4) return false;
#endif
    const int32_t expected[] = {0x67676d6c,51864,S,d,d/H,layers,448,d,d/H,layers,80,1};
    int32_t header[12];
    check(bool(m.file.seekg(0).read(reinterpret_cast<char *>(header),sizeof(header))));
    return !std::memcmp(header,expected,sizeof(header));
}
#endif
#ifdef __APPLE__
struct SegmentUnavailable : std::runtime_error {
    SegmentUnavailable() : std::runtime_error("could not compile or bind Whisper segment") {}
};
struct Segment {
    std::unique_ptr<whisper_segment,decltype(&whisper_segment_free)> graph{nullptr,whisper_segment_free};
    Vec bias;
    void build(Model & m, int d, const std::string & key, bool ffn) {
        graph.reset(EncoderMIL(m,d,true).segment(key,ffn));
        if (!graph) throw SegmentUnavailable();
        bias = m.values(key+(ffn ? "mlp.2.bias" : "attn.out.bias"),d);
    }
    void run(freeane_device * dev, const Vec & input, Vec & residual) const {
        check(whisper_segment_run(graph.get(),dev,input.data(),residual.data(),bias.data()));
    }
};
#endif
#ifdef FREEANE_H13G_SEGMENTS
#include "whisper_h13g.inc"
#endif
struct Block {
    Norm self, ff;
    std::unique_ptr<HostAttention> host;
    std::unique_ptr<HostFFN> mlp;
#ifdef __APPLE__
    Segment attn_graph, mlp_graph;
#elif defined(FREEANE_H13G_SEGMENTS)
    std::unique_ptr<RegisterAttention> registers;
    std::unique_ptr<HostAttention> compare_attention;
    std::unique_ptr<RegisterFFN> ffn;
    std::unique_ptr<RegisterFFNUp> ffn_up;
    std::unique_ptr<Linear> ffn_down;
    std::unique_ptr<HostFFN> compare_ffn;
    bool split_ffn = false;
    Vec cpu_up, cpu_bias, cpu_down, cpu_out_bias;
#endif
    Block(freeane_device * dev, Model & m, const std::string & key, int d, bool fuse_attention, bool fuse_ffn,
          [[maybe_unused]] bool host_heads=false, [[maybe_unused]] bool cpu_ffn=false)
        : self(m,key+"attn_ln",d), ff(m,key+"mlp_ln",d) {
        if (!fuse_attention) host = std::make_unique<HostAttention>(dev,m,key,d);
#ifdef __APPLE__
        if (!fuse_ffn) mlp = std::make_unique<HostFFN>(dev,m,key,d);
        if (fuse_attention) attn_graph.build(m,d,key,false);
        if (fuse_ffn) mlp_graph.build(m,d,key,true);
#elif defined(FREEANE_H13G_SEGMENTS)
        if (fuse_attention) registers = std::make_unique<RegisterAttention>(dev,m,key,d,host_heads);
        if (cpu_ffn) {
            cpu_up = m.values(key+"mlp.0.weight",4*d*d);
            cpu_bias = m.values(key+"mlp.0.bias",4*d);
            cpu_down = m.values(key+"mlp.2.weight",4*d*d);
            cpu_out_bias = m.values(key+"mlp.2.bias",d);
        } else if (fuse_ffn) ffn = std::make_unique<RegisterFFN>(dev,m,key,d);
        else if (fuse_attention && d == 384) {
            ffn_up = std::make_unique<RegisterFFNUp>(dev,m,key,d);
            ffn_down = std::make_unique<Linear>(dev,m,key+"mlp.2",d,4*d);
        } else {
            mlp = std::make_unique<HostFFN>(dev,m,key,d);
        }
#else
        if (!fuse_ffn) mlp = std::make_unique<HostFFN>(dev,m,key,d);
#endif
    }
};
#if defined(FREEANE_WHISPER_PROFILE) && defined(FREEANE_H13G_SEGMENTS)
void capture_first(const Block &b, const Vec &qkv, const Vec &norm, const Vec &tmp, int d) {
    const char *path = std::getenv("FREEANE_FIRST_TRACE");
    if (!path || !*path) return;
    std::ofstream f(path,std::ios::binary);
    if (b.host) {
        f.write(reinterpret_cast<const char *>(qkv.data()),3*S*d*sizeof(float));
        f.write(reinterpret_cast<const char *>(norm.data()),S*d*sizeof(float));
    } else {
        Vec data;
        if (b.registers->projection_bias.empty()) b.registers->unpack_qkv(data);
        const auto &values = data.empty() ? tmp : data;
        f.write(reinterpret_cast<const char *>(values.data()),3*S*d*sizeof(float));
        f.write(reinterpret_cast<const char *>(qkv.data()),S*d*sizeof(float));
    }
    f.close();
    check(bool(f));
}
#endif
void windows(const float * x, int rows, int d, int stride, bool channel_major, Vec & y) {
    const int out_rows = rows/stride;
    y.resize(size_t(out_rows)*3*d);
    workers([&](int id) {
        const int i0 = id*out_rows/4, i1 = (id+1)*out_rows/4;
        for (int i=i0;i<i1;++i) {
            float * dst = y.data() + size_t(i)*3*d;
            const int t0 = stride*i-1;
            if (t0 >= 0 && t0+2 < rows) {
                if (channel_major) {
                    for (int j=0;j<d;++j) {
                        const float * p = x + size_t(j)*rows + t0;
                        dst[j*3+0] = p[0]; dst[j*3+1] = p[1]; dst[j*3+2] = p[2];
                    }
                } else {
                    const float * p0 = x + size_t(t0)*d, * p1 = p0 + d, * p2 = p1 + d;
                    for (int j=0;j<d;++j) {
                        dst[j*3+0] = p0[j]; dst[j*3+1] = p1[j]; dst[j*3+2] = p2[j];
                    }
                }
            } else {
                for (int j=0;j<d;++j) for (int k=0;k<3;++k) {
                    int t = t0+k;
                    dst[j*3+k] = (t>=0 && t<rows) ? x[channel_major ? size_t(j)*rows+t : size_t(t)*d+j] : 0.f;
                }
            }
        }
    });
}

// Mel padding often creates thousands of identical convolution windows.
// Keep the final window separate: it may include the right zero boundary.
void convolve(const Linear &op, Vec & input, Vec &output) {
    const int rows = int(input.size()/op.k);
    int last = rows-2;
    while (last > 0 && !std::memcmp(input.data()+(last-1)*op.k,
                                    input.data()+last*op.k,op.k*sizeof(float)))
        --last;
    if (last == rows-2) {
        op.run(input,output,true);
        return;
    }
    std::copy_n(input.data()+(rows-1)*op.k,op.k,input.data()+(last+1)*op.k);
    input.resize((last+2)*op.k);
    op.run(input,output,true);
    output.resize(rows*op.n);
    std::copy_n(output.data()+(last+1)*op.n,op.n,output.data()+(rows-1)*op.n);
    for (int i=last+1;i<rows-1;++i)
        std::copy_n(output.data()+last*op.n,op.n,output.data()+i*op.n);
}
}

struct freeane_encoder {
    std::unique_ptr<freeane_device,decltype(&freeane_close)> dev{freeane_open(),freeane_close};
    int d;
    Linear conv1, conv2;
    Vec positions;
    Norm final_norm;
    std::vector<Block> blocks;
#ifdef FREEANE_H13G_SEGMENTS
    std::unique_ptr<RegisterCrossKV> cross;
#endif
    Vec x, r, norm, qkv, scores, hidden, conv_a, win_buf;
    size_t attention_runs = 0, ffn_runs = 0, projection_runs = 0;
    freeane_encoder(Model & m, int width, int layers)
        : d(width), conv1(dev.get(),m,"conv1",d,3*80), conv2(dev.get(),m,"conv2",d,3*d),
          positions(m.values("positional_embedding",S*d)), final_norm(m,"ln_post",d) {
        // first_ffn == layers means no FFN segment; 2 is the late-FFN
        // default, 0 is the opt-in all-FFN experiment.
        auto build = [&](bool fused, int first_ffn, int first_attention=0) {
            for (int i=0;i<layers;++i)
                blocks.emplace_back(dev.get(),m,"blocks."+std::to_string(i)+".",d,fused && i>=first_attention,i>=first_ffn);
        };
#ifdef __APPLE__
        const char * mode = std::getenv("FREEANE_NATIVE_GRAPH");
        if (mode && *mode) {
            if (!std::strcmp(mode,"blocks")) build(true,2);
            else if (!std::strcmp(mode,"blocks-all-ffn")) build(true,0);
            else if (!std::strcmp(mode,"blocks-ffn1")) build(true,1);
            else if (!std::strcmp(mode,"blocks-ffn3")) build(true,3);
            else if (!std::strcmp(mode,"blocks-ffn-only0")) {
                for (int i=0;i<layers;++i)
                    blocks.emplace_back(dev.get(),m,"blocks."+std::to_string(i)+".",d,true,i==0);
                return;
            }
            else if (!std::strcmp(mode,"attention")) build(true,layers);
            else build(false,layers);
            return;
        }
        if (default_blocks(m,d,layers)) {
            try {
                build(true,2);
                return;
            } catch (const SegmentUnavailable & ex) {
                blocks.clear();
                std::fprintf(stderr,"FreeANE: %s; using host attention\n",ex.what());
            }
        }
#else
        const char * mode = std::getenv("FREEANE_NATIVE_GRAPH");
#ifdef FREEANE_H13G_SEGMENTS
        const bool automatic = !mode || !*mode;
        if (mode && !std::strcmp(mode,"register-fp32-ffn")) {
            check(d == 384 && layers == 4);
            for (int i=0;i<layers;++i)
                blocks.emplace_back(dev.get(),m,"blocks."+std::to_string(i)+".",d,true,false,false,true);
            return;
        }
        if (mode && !std::strcmp(mode,"register-projections")) {
            check(d == 384 && layers == 4);
            for (int i=0;i<layers;++i)
                blocks.emplace_back(dev.get(),m,"blocks."+std::to_string(i)+".",d,true,false,true);
            return;
        }
        if (mode && !std::strcmp(mode,"register-attn-compare")) {
            check(d == 384 && layers == 4);
            build(true,layers);
            for (int i=0;i<layers;++i)
                blocks[i].compare_attention = std::make_unique<HostAttention>(
                    dev.get(),m,"blocks."+std::to_string(i)+".",d);
            return;
        }
        if (mode && (!std::strcmp(mode,"register-hybrid-split") ||
                     !std::strcmp(mode,"register-late-split") ||
                     !std::strcmp(mode,"register-last-split"))) {
            check(d == 384 && layers == 4);
            const int first = !std::strcmp(mode,"register-hybrid-split") ? 1 :
                              !std::strcmp(mode,"register-late-split") ? 2 : 3;
            build(true,layers,first);
            return;
        }
        if (mode && !std::strcmp(mode,"register-late-attn-split")) {
            check(d == 384 && layers == 4);
            for (int i = 0; i < layers; ++i) {
                const auto key = "blocks."+std::to_string(i)+".";
                blocks.emplace_back(dev.get(),m,key,d,i >= 2,false);
                auto & block = blocks.back();
                block.mlp.reset();
                block.ffn_up = std::make_unique<RegisterFFNUp>(dev.get(),m,key,d);
                block.ffn_down = std::make_unique<Linear>(dev.get(),m,key+"mlp.2",d,4*d);
                block.split_ffn = true;
            }
            return;
        }
        if (mode && (!std::strcmp(mode,"register-split") || !std::strcmp(mode,"register-compare"))) {
            check(d == 384 && layers == 4);
            const bool compare = !std::strcmp(mode,"register-compare");
            for (int i = 0; i < layers; ++i) {
                const auto key = "blocks."+std::to_string(i)+".";
                blocks.emplace_back(dev.get(),m,key,d,false,false);
                if (i < 2) continue;
                auto & block = blocks.back();
                if (compare) {
                    block.compare_ffn = std::move(block.mlp);
                    block.ffn = std::make_unique<RegisterFFN>(dev.get(),m,key,d);
                } else block.mlp.reset();
                block.ffn_up = std::make_unique<RegisterFFNUp>(dev.get(),m,key,d);
                block.ffn_down = std::make_unique<Linear>(dev.get(),m,key+"mlp.2",d,4*d);
                block.split_ffn = true;
            }
            return;
        }
        if (mode && (!std::strcmp(mode,"register-only2") || !std::strcmp(mode,"register-only3"))) {
            check(d == 384 && layers == 4);
            const int selected = mode[std::strlen(mode)-1] - '0';
            for (int i = 0; i < layers; ++i)
                blocks.emplace_back(dev.get(),m,"blocks."+std::to_string(i)+".",d,false,i==selected);
            return;
        }
        if ((!automatic && !std::strcmp(mode,"register-hybrid")) ||
            (automatic && programs::default_knots && default_blocks(m,d,layers))) {
            check(d == 384 && layers == 4);
            // The first attention block is sensitive to half rounding.
            try {
                build(true,2,1);
                return;
            } catch (const std::exception & ex) {
                blocks.clear();
                std::fprintf(stderr,"FreeANE: register construction failed (%s); using host attention\n",ex.what());
            }
        }
#else
        if (mode && !std::strcmp(mode,"register-hybrid"))
            throw std::runtime_error("register segments require FREEANE_H13G_SEGMENTS");
#endif
        if (mode && (!std::strcmp(mode,"registers") || !std::strcmp(mode,"register-ffn") ||
                     !std::strcmp(mode,"register-attention"))) {
#ifdef FREEANE_H13G_SEGMENTS
            check(d==384 || d==512);
            try {
                build(std::strcmp(mode,"register-ffn")!=0,
                      std::strcmp(mode,"register-attention")==0 ? layers : 2);
                return;
            } catch (const std::exception & ex) {
                blocks.clear();
                std::fprintf(stderr,"FreeANE: register construction failed (%s); using host attention\n",ex.what());
            }
#else
            throw std::runtime_error("register segments require FREEANE_H13G_SEGMENTS");
#endif
        }
        if (mode && (!std::strcmp(mode,"register-all-ffn0") ||
                     !std::strcmp(mode,"register-all-ffn1") ||
                     !std::strcmp(mode,"register-hybrid-ffn1") ||
                     !std::strcmp(mode,"register-hybrid-ffn0"))) {
#ifdef FREEANE_H13G_SEGMENTS
            check(d == 384 && layers == 4);
            const int first_ffn = mode[std::strlen(mode)-1] - '0';
            const int first_attention = std::strstr(mode,"hybrid") ? 1 : 0;
            try {
                for (int i=0;i<layers;++i)
                    blocks.emplace_back(dev.get(),m,"blocks."+std::to_string(i)+".",d,i>=first_attention,i>=first_ffn);
                return;
            } catch (const std::exception & ex) {
                blocks.clear();
                std::fprintf(stderr,"FreeANE: register construction failed (%s); using host attention\n",ex.what());
            }
#else
            throw std::runtime_error("register segments require FREEANE_H13G_SEGMENTS");
#endif
        }
        if (mode && !std::strcmp(mode,"register-first")) {
#ifdef FREEANE_H13G_SEGMENTS
            check(d == 384 && layers == 4);
            try {
                for (int i=0;i<layers;++i)
                    blocks.emplace_back(dev.get(),m,"blocks."+std::to_string(i)+".",d,i==0,false);
                return;
            } catch (const std::exception & ex) {
                blocks.clear();
                std::fprintf(stderr,"FreeANE: register construction failed (%s); using host attention\n",ex.what());
            }
#else
            throw std::runtime_error("register segments require FREEANE_H13G_SEGMENTS");
#endif
        }
#endif
        build(false,layers);
    }
};
freeane_encoder * freeane_encoder_open(const char * dir, int d, int layers) try {
    if (!dir || !((d==384 && layers==4) || (d==512 && layers==6) || (d==768 && layers==12))) return nullptr;
    Model m(dir,d,layers);
    return new freeane_encoder(m,d,layers);
} catch (const std::exception & e) {
    std::fprintf(stderr,"FreeANE native: %s\n",e.what());
    return nullptr;
}
int freeane_encoder_run_cross(freeane_encoder * e, const float * mel, size_t nx, float * y, size_t ny,
                              uint16_t * kv_k, uint16_t * kv_v, int n_ctx_pad) try {
    if (!e || !mel || !y || nx != 240000 || ny != size_t(S*e->d)) return 0;
#ifdef FREEANE_WHISPER_PROFILE
    const auto begin = Clock::now();
    Clock::duration host_attention{}, register_attention{}, register_ffn{},
                    apple_attention{}, apple_ffn{};
#endif
    Vec & x = e->x, & r = e->r, & norm = e->norm, & qkv = e->qkv, & scores = e->scores, & hidden = e->hidden;
    {
        windows(mel,3000,80,1,true,e->win_buf);
        convolve(e->conv1,e->win_buf,e->conv_a);
        windows(e->conv_a.data(),3000,e->d,2,false,e->win_buf);
        convolve(e->conv2,e->win_buf,x);
    }
    workers([&](int id) {
        const size_t i0 = (id*ny/4)&~size_t(3), i1 = id==3 ? ny : (((id+1)*ny/4)&~size_t(3));
#if defined(__aarch64__)
        if (ny % 4 == 0) {
            for (size_t i=i0;i<i1;i+=4)
                vst1q_f32(x.data()+i, vaddq_f32(vld1q_f32(x.data()+i), vld1q_f32(e->positions.data()+i)));
        } else
#endif
        for (size_t i=i0;i<i1;++i) x[i] += e->positions[i];
    });
    for (const auto & b : e->blocks) {
        b.self.run(x,norm);
        if (b.host) {
            b.host->qkv.run(norm,qkv);
#ifdef FREEANE_WHISPER_PROFILE
            const auto start = Clock::now();
#endif
            attention(qkv,e->d,norm,scores);
#ifdef FREEANE_WHISPER_PROFILE
            host_attention += Clock::now()-start;
#endif
            b.host->out.run(norm,r,false,&x);
        }
#ifdef __APPLE__
        else {
#ifdef FREEANE_WHISPER_PROFILE
            const auto start = Clock::now();
#endif
            b.attn_graph.run(e->dev.get(),norm,x);
#ifdef FREEANE_WHISPER_PROFILE
            apple_attention += Clock::now()-start;
#endif
            ++e->attention_runs;
        }
#elif defined(FREEANE_H13G_SEGMENTS)
        else {
#ifdef FREEANE_WHISPER_PROFILE
            const auto start = Clock::now();
#endif
            Vec before;
            if (b.compare_attention) before = x;
            b.registers->run(norm,x,qkv,r,scores);
            if (b.compare_attention) {
                Vec reg, ref, merged, same, projected = before, expected = before;
                b.registers->unpack_qkv(reg);
                b.compare_attention->qkv.run(norm,ref);
                merged.resize(x.size());
                same.resize(x.size());
                attention(ref,e->d,merged,scores);
                attention(reg,e->d,same,scores);
                b.compare_attention->out.run(merged,r,false,&expected);
                b.compare_attention->out.run(qkv,r,false,&projected);
                auto error = [](const Vec & a,const Vec & b,const Vec * base=nullptr) {
                    check(a.size()==b.size());
                    double diff=0, energy=0;
                    for (size_t i=0;i<a.size();++i) {
                        const double delta=a[i]-b[i], value=b[i]-(base ? (*base)[i] : 0.f);
                        diff+=delta*delta;
                        energy+=value*value;
                    }
                    check(energy>0 && std::isfinite(diff));
                    return std::sqrt(diff/energy);
                };
                std::fprintf(stderr,"Attention compare layer=%d qkv=%g heads=%g same_qkv=%g out_only=%g total=%g\n",
                             b.registers->layer,error(reg,ref),error(qkv,merged),error(qkv,same),
                             error(x,projected,&before),error(x,expected,&before));
                x.swap(expected);
            }
#ifdef FREEANE_WHISPER_PROFILE
            register_attention += Clock::now()-start;
#endif
            if (b.registers->projection_bias.empty()) ++e->attention_runs;
            else ++e->projection_runs;
        }
#endif
#if defined(FREEANE_WHISPER_PROFILE) && defined(FREEANE_H13G_SEGMENTS)
        if (&b == &e->blocks.front()) capture_first(b,qkv,norm,r,e->d);
#endif
        b.ff.run(x,norm);
        if (b.mlp) {
            b.mlp->up.run(norm,hidden,true);
            b.mlp->down.run(hidden,r,false,&x);
        }
#ifdef __APPLE__
        else {
#ifdef FREEANE_WHISPER_PROFILE
            const auto start = Clock::now();
#endif
            b.mlp_graph.run(e->dev.get(),norm,x);
#ifdef FREEANE_WHISPER_PROFILE
            apple_ffn += Clock::now()-start;
#endif
            ++e->ffn_runs;
        }
#elif defined(FREEANE_H13G_SEGMENTS)
        else if (!b.cpu_up.empty()) {
            hidden.resize(S*4*e->d);
            r.resize(S*e->d);
            whisper_fp32_ffn(S,e->d,norm.data(),b.cpu_up.data(),b.cpu_bias.data(),
                             b.cpu_down.data(),b.cpu_out_bias.data(),hidden.data(),r.data(),x.data());
        } else if (b.ffn_up) {
            float row_peaks[S];
            Vec original;
            if (b.compare_ffn) original = x;
            b.ffn_up->run_cm(norm,hidden,row_peaks);
            b.ffn_down->run_cm(hidden,row_peaks,r,&x);
            if (b.split_ffn) ++e->ffn_runs;
            if (b.compare_ffn) {
                Vec fused = original, ref = original, gelu;
                b.ffn->run(norm,fused);
                b.compare_ffn->up.run(norm,gelu,true);
                b.compare_ffn->down.run(gelu,r,false,&ref);
                double g2=0, gd=0, y2=0, fd=0, sd=0;
                for (size_t i=0; i<gelu.size(); ++i) {
                    const double delta = hidden[(i%(4*e->d))*S+i/(4*e->d)]-gelu[i];
                    gd += delta*delta;
                    g2 += double(gelu[i])*gelu[i];
                }
                for (size_t i=0; i<ref.size(); ++i) {
                    const double y=ref[i]-original[i], f=fused[i]-ref[i], s=x[i]-ref[i];
                    y2 += y*y;
                    fd += f*f;
                    sd += s*s;
                }
                check(g2>0 && y2>0);
                std::fprintf(stderr,"FFN compare layer=%d split_gelu=%g fused_delta=%g split_delta=%g\n",
                             b.ffn->layer,std::sqrt(gd/g2),std::sqrt(fd/y2),std::sqrt(sd/y2));
                x.swap(ref);
            }
        } else {
#ifdef FREEANE_WHISPER_PROFILE
            const auto start = Clock::now();
#endif
            b.ffn->run(norm,x);
#ifdef FREEANE_WHISPER_PROFILE
            register_ffn += Clock::now()-start;
#endif
            ++e->ffn_runs;
        }
#endif
    }
    e->final_norm.run(x,norm);
    std::memcpy(y, norm.data(), ny * sizeof(float));
#ifdef FREEANE_WHISPER_PROFILE
    std::fprintf(stderr,"Whisper body_ms=%.3f host_attention_ms=%.3f register_attention_ms=%.3f register_ffn_ms=%.3f apple_attention_ms=%.3f apple_ffn_ms=%.3f\n",
                 Ms(Clock::now()-begin).count(),Ms(host_attention).count(),
                  Ms(register_attention).count(),Ms(register_ffn).count(),
                  Ms(apple_attention).count(),Ms(apple_ffn).count());
#endif
#ifdef FREEANE_H13G_SEGMENTS
    if (kv_k && kv_v) {
        if (!e->cross || n_ctx_pad < S) return 0;
        e->cross->run(norm, kv_k, kv_v, n_ctx_pad);
    }
#else
    (void)kv_k; (void)kv_v; (void)n_ctx_pad;
#endif
    return 1;
} catch (...) { return 0; }
int freeane_encoder_run(freeane_encoder * e, const float * mel, size_t nx, float * y, size_t ny) {
    return freeane_encoder_run_cross(e, mel, nx, y, ny, nullptr, nullptr, 0);
}
extern "C" int freeane_encoder_init_cross(freeane_encoder * e, int n_layers, int d, float k_scale,
                                          const uint16_t * const * k_w, const uint16_t * const * v_w,
                                          const float * const * v_b) try {
#ifdef FREEANE_H13G_SEGMENTS
    if (!e || e->d != 384 || d != 384 || n_layers <= 0 || std::getenv("FREEANE_NO_CROSS_KV")) return 0;
    e->cross = std::make_unique<RegisterCrossKV>(e->dev.get(), n_layers, d, k_scale, k_w, v_w, v_b);
    return 1;
#else
    (void)e; (void)n_layers; (void)d; (void)k_scale; (void)k_w; (void)v_w; (void)v_b;
    return 0;
#endif
} catch (const std::exception & ex) {
    std::fprintf(stderr,"FreeANE cross KV init failed: %s\n",ex.what());
    return 0;
} catch (...) { return 0; }
extern "C" int freeane_encoder_exec_cross(freeane_encoder * e, const float * mel, size_t nx, float * y, size_t ny,
                                          uint16_t * kv_k, uint16_t * kv_v, int n_ctx_pad) {
    return freeane_encoder_run_cross(e, mel, nx, y, ny, kv_k, kv_v, n_ctx_pad);
}
void freeane_encoder_close(freeane_encoder * e) {
    if (e) std::fprintf(stderr,"FreeANE native: %llu device submissions\n",
                        (unsigned long long)freeane_submissions(e->dev.get()));
    if (e && e->attention_runs)
        std::fprintf(stderr,"FreeANE attention: %zu completed blocks\n",e->attention_runs);
    if (e && e->projection_runs)
        std::fprintf(stderr,"FreeANE projections: %zu completed blocks\n",e->projection_runs);
    if (e && e->ffn_runs)
        std::fprintf(stderr,"FreeANE segment FFN: %zu completed blocks\n",e->ffn_runs);
    delete e;
}
