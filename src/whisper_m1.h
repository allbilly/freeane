#pragma once
#include <arm_neon.h>
#include <cstring>

// Tiny encoder: four independent workers, each processing contiguous ranges
// of (head, query tile). No padding participates in a softmax reduction.
namespace whisper_m1 {
constexpr int rows = 1500, padded = 1504, head = 64, tile = 12;
constexpr int kv_size = (padded+rows)*head;
constexpr int workspace = kv_size + tile*(padded+rows);
static_assert(rows%tile == 0 && padded%8 == 0 && head%8 == 0);

// Transpose the 12 rows of Q or probabilities into consecutive K panels.
inline void pack12(const float *x, int stride, float *dst, int k) {
    for (int i=0;i<tile;i+=4) for (int j=0;j<k;j+=4) {
        const float *p = x+i*stride+j;
        auto a = vld1q_f32(p), b = vld1q_f32(p+stride);
        auto c = vld1q_f32(p+2*stride), d = vld1q_f32(p+3*stride);
        auto ab = vtrn1q_f32(a,b), ba = vtrn2q_f32(a,b);
        auto cd = vtrn1q_f32(c,d), dc = vtrn2q_f32(c,d);
        float *out = dst+j*tile+i;
        vst1q_f32(out,        vcombine_f32(vget_low_f32(ab),vget_low_f32(cd)));
        vst1q_f32(out+tile,   vcombine_f32(vget_low_f32(ba),vget_low_f32(dc)));
        vst1q_f32(out+2*tile, vcombine_f32(vget_high_f32(ab),vget_high_f32(cd)));
        vst1q_f32(out+3*tile, vcombine_f32(vget_high_f32(ba),vget_high_f32(dc)));
    }
}

// FP32 12x8 outer product. Keep 24 accumulator vectors live across K.
template<int K>
inline void gemm(const float *a, const float *b, float *dst, int stride) {
    float32x4_t x[tile]={}, y[tile]={};
    for (int k=0;k<K;++k) {
        auto u = vld1q_f32(b+8*k), v = vld1q_f32(b+8*k+4);
#pragma GCC unroll 3
        for (int i=0;i<tile;i+=4) {
            auto w = vld1q_f32(a+tile*k+i);
#define WHISPER_FMA(j) x[i+j] = vfmaq_laneq_f32(x[i+j],u,w,j); \
                       y[i+j] = vfmaq_laneq_f32(y[i+j],v,w,j)
            WHISPER_FMA(0); WHISPER_FMA(1); WHISPER_FMA(2); WHISPER_FMA(3);
#undef WHISPER_FMA
        }
    }
#pragma GCC unroll 12
    for (int i=0;i<tile;++i) {
        vst1q_f32(dst+i*stride,x[i]);
        vst1q_f32(dst+i*stride+4,y[i]);
    }
}

// Transpose eight rows into [col][row] layout, scaling by 0.125.
inline void pack8_scaled(const float *x, int stride, float *dst, int k) {
    for (int i=0;i<8;i+=4) for (int j=0;j<k;j+=4) {
        const float *p = x+i*stride+j;
        const float32x4_t s = vdupq_n_f32(0.125f);
        auto a = vmulq_f32(vld1q_f32(p),s), b = vmulq_f32(vld1q_f32(p+stride),s);
        auto c = vmulq_f32(vld1q_f32(p+2*stride),s), d = vmulq_f32(vld1q_f32(p+3*stride),s);
        auto ab = vtrn1q_f32(a,b), ba = vtrn2q_f32(a,b);
        auto cd = vtrn1q_f32(c,d), dc = vtrn2q_f32(c,d);
        float *out = dst+j*8+i;
        vst1q_f32(out,        vcombine_f32(vget_low_f32(ab),vget_low_f32(cd)));
        vst1q_f32(out+8,     vcombine_f32(vget_low_f32(ba),vget_low_f32(dc)));
        vst1q_f32(out+16,    vcombine_f32(vget_high_f32(ab),vget_high_f32(cd)));
        vst1q_f32(out+24,    vcombine_f32(vget_high_f32(ba),vget_high_f32(dc)));
    }
}

// Inputs are [time, Q|K|V, channel], q points to the head's first Q.
inline void pack_kv(const float *q, int d, float *buf) {
    std::memset(buf+(padded-8)*head,0,8*head*sizeof(float));
    for (int i=0;i<rows;i+=8)
        pack8_scaled(q+d+i*3*d, 3*d, buf+(i/8)*8*head, head);
    for (int i=0;i<rows;++i)
        for (int j=0;j<head;j+=8)
            std::memcpy(buf+padded*head+j*rows+i*8,q+2*d+i*3*d+j,8*sizeof(float));
}

inline void qk(const float *q, int stride, float *buf) {
    float *scores = buf+kv_size, *tmp = scores+tile*padded;
    pack12(q,stride,tmp,head);
    for (int j=0;j<padded;j+=8) gemm<head>(tmp,buf+j*head,scores+j,padded);
}

inline void av(float *buf, float *dst, int stride) {
    float *scores = buf+kv_size, *tmp = scores+tile*padded;
    pack12(scores,padded,tmp,rows);
    for (int j=0;j<head;j+=8) gemm<rows>(tmp,buf+padded*head+j*rows,dst+j,stride);
}
}
