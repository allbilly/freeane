#include "../src/whisper_exp.h"
#include <cmath>
#include <cstdio>

int main() {
    for (int i=0;i<1024*1024;i+=4) {
        float x[4], y[4];
        for (int j=0;j<4;++j) x[j] = 8.f - (i+j)/8192.f;
        vst1q_f32(y,exp_shift(vld1q_f32(x),vdupq_n_f32(8.f)));
        for (int j=0;j<4;++j) {
            double ref = std::exp(double(x[j])-8);
            if (!(y[j]>0 && y[j]<=1 && std::abs(y[j]-ref)<=ref*4e-7+2e-38)) {
                std::fprintf(stderr,"shifted exp at %g: %g vs %g\n",x[j],y[j],ref);
                return 1;
            }
        }
    }
    return 0;
}
