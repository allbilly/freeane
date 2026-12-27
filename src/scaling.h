#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

inline float activation(float value) { return value; }
inline float activation(uint16_t bits) {
#ifdef FREEANE_SIM
    _Float16 value;
#else
    __fp16 value;
#endif
    std::memcpy(&value, &bits, sizeof(value));
    return float(value);
}

// The required power of two need not itself fit in a normal float, even
// when the scaled input and the final result are both representable.
struct row_scale {
    int shift;
    float factor;
    float inv;

    float undo(float value, int weight_shift = 0) const {
        if (inv && !weight_shift) return value * inv;
        if (factor && !weight_shift) return value / factor;
        return std::ldexp(value, -shift-weight_shift);
    }
};

inline float pow2f(int shift) {
    uint32_t bits = uint32_t(shift + 127) << 23;
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

inline bool row_peak(const float * x, int k, float & peak) {
    uint32_t max_u = 0;
    int j = 0;
#if defined(__aarch64__)
    const uint32x4_t mask = vdupq_n_u32(0x7fffffffu);
    uint32x4_t m0 = vdupq_n_u32(0), m1 = vdupq_n_u32(0), m2 = vdupq_n_u32(0), m3 = vdupq_n_u32(0);
    for (; j + 16 <= k; j += 16) {
        m0 = vmaxq_u32(m0, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(x + j)), mask));
        m1 = vmaxq_u32(m1, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(x + j + 4)), mask));
        m2 = vmaxq_u32(m2, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(x + j + 8)), mask));
        m3 = vmaxq_u32(m3, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(x + j + 12)), mask));
    }
    max_u = vmaxvq_u32(vmaxq_u32(vmaxq_u32(m0, m1), vmaxq_u32(m2, m3)));
#endif
    for (; j < k; ++j) {
        uint32_t bits;
        std::memcpy(&bits, x + j, 4);
        uint32_t u = bits & 0x7fffffffu;
        max_u = u > max_u ? u : max_u;
    }
    if (max_u >= 0x7f800000u) return false;
    std::memcpy(&peak, &max_u, 4);
    return true;
}

inline bool row_peak(const uint16_t * x, int k, float & peak) {
    uint16_t max_u = 0;
    for (int j = 0; j < k; ++j) {
        uint16_t u = x[j] & 0x7fffu;
        max_u = u > max_u ? u : max_u;
    }
    if (max_u >= 0x7c00u) return false;
    peak = activation(max_u);
    return true;
}

template<class Input>
bool compute_row_scale(const Input * x, int k, float limit, row_scale & scale) {
    float peak = 0;
    if (!row_peak(x, k, peak)) return false;
    int shift = 0;
    if (peak) {
        uint32_t peak_u, lim_u;
        std::memcpy(&peak_u, &peak, 4);
        std::memcpy(&lim_u, &limit, 4);
        if (peak_u >= 0x00800000u && lim_u >= 0x00800000u) {
            shift = int(lim_u >> 23) - int(peak_u >> 23);
            if ((peak_u & 0x7fffffu) > (lim_u & 0x7fffffu)) --shift;
        } else {
            shift = std::ilogb(limit) - std::ilogb(peak);
            if (std::ldexp(peak, shift) > limit) --shift;
        }
    }
    scale.shift = shift;
    scale.inv = (shift >= -126 && shift <= 126) ? pow2f(-shift) : 0.f;
    scale.factor = (shift >= -126 && shift <= 127) ? pow2f(shift) : 0.f;
    return true;
}

template<class Input, class T>
inline void scale_copy(const Input * x, int k, float factor, T * out) {
    for (int j = 0; j < k; ++j) out[j] = static_cast<T>(activation(x[j])*factor);
}

#if defined(__aarch64__) && !defined(FREEANE_SIM)
inline void scale_copy(const float * x, int k, float factor, __fp16 * out) {
    int j = 0;
    const float32x4_t vf = vdupq_n_f32(factor);
    auto * dst = reinterpret_cast<float16_t *>(out);
    for (; j + 16 <= k; j += 16) {
        const float16x8_t h0 = vcvt_high_f16_f32(vcvt_f16_f32(vmulq_f32(vld1q_f32(x + j), vf)),
                                                 vmulq_f32(vld1q_f32(x + j + 4), vf));
        const float16x8_t h1 = vcvt_high_f16_f32(vcvt_f16_f32(vmulq_f32(vld1q_f32(x + j + 8), vf)),
                                                 vmulq_f32(vld1q_f32(x + j + 12), vf));
        vst1q_f16(dst + j, h0);
        vst1q_f16(dst + j + 8, h1);
    }
    for (; j < k; ++j) out[j] = static_cast<__fp16>(x[j]*factor);
}
#endif

template<class Input, class T>
bool scale_row(const Input * x, int k, float limit, T * out, row_scale & scale) {
    if (!compute_row_scale(x, k, limit, scale)) return false;
    if (scale.factor) {
        scale_copy(x, k, scale.factor, out);
    } else {
        for (int j = 0; j < k; ++j) out[j] = static_cast<T>(std::ldexp(activation(x[j]), scale.shift));
    }
    return true;
}
