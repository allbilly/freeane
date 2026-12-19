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

    float undo(float value, int weight_shift = 0) const {
        if (factor && !weight_shift) return value / factor;
        return std::ldexp(value, -shift-weight_shift);
    }
};

template<class Input, class T>
bool scale_row(const Input * x, int k, float limit, T * out, row_scale & scale) {
    float peak = 0;
    for (int j = 0; j < k; ++j) {
        float v = std::fabs(activation(x[j]));
        if (!std::isfinite(v)) return false;
        peak = std::max(peak, v);
    }
    int shift = 0;
    if (peak) {
        shift = std::ilogb(limit) - std::ilogb(peak);
        if (std::ldexp(peak, shift) > limit) --shift;
    }
    scale.shift = shift;
    if (shift >= -126 && shift <= 127) {
        scale.factor = std::ldexp(1.f, shift);
        for (int j = 0; j < k; ++j) out[j] = static_cast<T>(activation(x[j])*scale.factor);
    } else {
        scale.factor = 0;
        for (int j = 0; j < k; ++j) out[j] = static_cast<T>(std::ldexp(activation(x[j]), shift));
    }
    return true;
}
