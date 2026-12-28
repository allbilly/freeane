#pragma once
#include <arm_neon.h>

// Stable softmax only needs exp on the negative half-line. Clamp before
// exponent reconstruction to keep 2^n normal, then reduce to ±ln(2)/2
// with a split ln(2) and evaluate the degree-six Taylor polynomial.
static inline float32x4_t exp_shift(float32x4_t x, float32x4_t peak) {
    x = vmaxq_f32(vsubq_f32(x,peak),vdupq_n_f32(-87.f));
    const auto n = vrndnq_f32(vmulq_n_f32(x,1.44269504089f));
    auto r = vfmsq_n_f32(x,n,0.693145751953125f);
    r = vfmsq_n_f32(r,n,1.42860676533e-6f);
    auto p = vfmaq_n_f32(vdupq_n_f32(1.f/120),r,1.f/720);
    p = vfmaq_f32(vdupq_n_f32(1.f/24),p,r);
    p = vfmaq_f32(vdupq_n_f32(1.f/6),p,r);
    p = vfmaq_f32(vdupq_n_f32(.5f),p,r);
    p = vfmaq_f32(vdupq_n_f32(1.f),p,r);
    p = vfmaq_f32(vdupq_n_f32(1.f),p,r);
    auto bits = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n),vdupq_n_s32(127)),23);
    return vmulq_f32(p,vreinterpretq_f32_s32(bits));
}

// tanh(z) = sign(z) * (1-exp(-2|z|))/(1+exp(-2|z|)).
static inline float32x4_t whisper_gelu(float32x4_t x) {
    const auto one = vdupq_n_f32(1);
    auto z = vmulq_f32(vmulq_n_f32(x,0.79788456f),
                       vfmaq_n_f32(one,vmulq_f32(x,x),0.044715f));
    auto e = exp_shift(vmulq_n_f32(vabsq_f32(z),-2),vdupq_n_f32(0));
    auto t = vdivq_f32(vsubq_f32(one,e),vaddq_f32(one,e));
    t = vbslq_f32(vcltq_f32(z,vdupq_n_f32(0)),vnegq_f32(t),t);
    return vmulq_f32(vmulq_n_f32(x,0.5f),vaddq_f32(one,t));
}

static inline void whisper_moments(const float *x,int n,float &mean,float &variance) {
    auto sum = vdupq_n_f32(0);
    int i=0;
    for (;i+4<=n;i+=4) sum = vaddq_f32(sum,vld1q_f32(x+i));
    mean = vaddvq_f32(sum);
    for (;i<n;++i) mean += x[i];
    mean /= n;
    sum = vdupq_n_f32(0);
    for (i=0;i+4<=n;i+=4) {
        auto diff = vsubq_f32(vld1q_f32(x+i),vdupq_n_f32(mean));
        sum = vfmaq_f32(sum,diff,diff);
    }
    variance = vaddvq_f32(sum);
    for (;i<n;++i) variance += (x[i]-mean)*(x[i]-mean);
}
