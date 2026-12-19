#pragma once
#include <algorithm>
#include <cmath>

// Use an exact power of two to keep the FP16 dot product within range.
template<class T>
bool scale_row(const float * x, int k, float limit, T * out, float & scale) {
    float peak = 0;
    for (int j = 0; j < k; ++j) {
        float v = std::fabs(x[j]);
        if (!std::isfinite(v)) return false;
        peak = std::max(peak, v);
    }
    int shift = peak ? int(std::floor(std::log2(limit) - std::log2(peak))) : 0;
    scale = std::ldexp(1.f, std::max(-126, std::min(126, shift)));
    for (int j = 0; j < k; ++j) out[j] = static_cast<T>(x[j]*scale);
    return true;
}
