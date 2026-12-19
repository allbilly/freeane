#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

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
    for (int j = 0; j < k; ++j) {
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

template<class Input, class T>
bool scale_row(const Input * x, int k, float limit, T * out, row_scale & scale) {
    float peak = 0;
    if (!row_peak(x, k, peak)) return false;
    int shift = 0;
    if (peak) {
        shift = std::ilogb(limit) - std::ilogb(peak);
        if (std::ldexp(peak, shift) > limit) --shift;
    }
    scale.shift = shift;
    scale.inv = (shift >= -126 && shift <= 126) ? pow2f(-shift) : 0.f;
    if (shift >= -126 && shift <= 127) {
        const float factor = scale.factor = pow2f(shift);
        for (int j = 0; j < k; ++j) out[j] = static_cast<T>(activation(x[j])*factor);
    } else {
        scale.factor = 0;
        for (int j = 0; j < k; ++j) out[j] = static_cast<T>(std::ldexp(activation(x[j]), shift));
    }
    return true;
}
