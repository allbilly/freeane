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
    uint32x4_t m0 = vdupq_n_u32(0), m1 = vdupq_n_u32(0);
    for (; j + 8 <= k; j += 8) {
        m0 = vmaxq_u32(m0, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(x + j)), mask));
        m1 = vmaxq_u32(m1, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(x + j + 4)), mask));
    }
    max_u = vmaxvq_u32(vmaxq_u32(m0, m1));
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
        shift = std::ilogb(limit) - std::ilogb(peak);
        if (std::ldexp(peak, shift) > limit) --shift;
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
    for (; j + 8 <= k; j += 8) {
        vst1_f16(dst + j, vcvt_f16_f32(vmulq_f32(vld1q_f32(x + j), vf)));
        vst1_f16(dst + j + 4, vcvt_f16_f32(vmulq_f32(vld1q_f32(x + j + 4), vf)));
    }
    for (; j < k; ++j) out[j] = static_cast<__fp16>(x[j]*factor);
}
#endif

#ifdef __APPLE__
// Reverse the row scale and reject non-finite results. The common path (a
// representable inverse) runs eight lanes at a time.
static bool undo_row(const __fp16 * src, float * dst, int n, const row_scale & s) {
#if defined(__aarch64__)
    if (s.inv) {
        const float32x4_t inv = vdupq_n_f32(s.inv);
        const uint32x4_t magnitude = vdupq_n_u32(0x7fffffffu), infinity = vdupq_n_u32(0x7f800000u);
        uint32x4_t bad = vdupq_n_u32(0);
        int j = 0;
        for (; j + 8 <= n; j += 8) {
            const float32x4_t v0 = vmulq_f32(vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t *>(src + j))), inv);
            const float32x4_t v1 = vmulq_f32(vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t *>(src + j + 4))), inv);
            vst1q_f32(dst + j, v0);
            vst1q_f32(dst + j + 4, v1);
            bad = vorrq_u32(bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(v0), magnitude), infinity));
            bad = vorrq_u32(bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(v1), magnitude), infinity));
        }
        uint32_t lanes[4];
        vst1q_u32(lanes, bad);
        if (lanes[0] | lanes[1] | lanes[2] | lanes[3]) return false;
        for (; j < n; ++j) {
            dst[j] = float(src[j]) * s.inv;
            if (!std::isfinite(dst[j])) return false;
        }
        return true;
    }
#endif
    for (int j = 0; j < n; ++j) {
        dst[j] = s.undo(float(src[j]));
        if (!std::isfinite(dst[j])) return false;
    }
    return true;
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
