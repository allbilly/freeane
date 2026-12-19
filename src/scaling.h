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

// Use an exact power of two to keep the FP16 dot product within range.
template<class Input, class T>
bool scale_row(const Input * x, int k, float limit, T * out, float & scale) {
    float peak = 0;
    for (int j = 0; j < k; ++j) {
        float v = std::fabs(activation(x[j]));
        if (!std::isfinite(v)) return false;
        peak = std::max(peak, v);
    }
    int shift = peak ? int(std::floor(std::log2(limit) - std::log2(peak))) : 0;
    scale = std::ldexp(1.f, std::max(-126, std::min(126, shift)));
    for (int j = 0; j < k; ++j) out[j] = static_cast<T>(activation(x[j])*scale);
    return true;
}
