#include "../src/whisper_exp.h"
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    for (int n : {383,384,512,768}) {
        std::vector<float> x(n);
        double mean=0, ss=0;
        for (int i=0;i<n;++i) mean += (x[i]=std::sin(i*0.3)+0.25);
        mean /= n;
        for (float v:x) ss += (v-mean)*(v-mean);
        float m,s;
        whisper_moments(x.data(),n,m,s);
        if (!(std::abs(m-mean)<1e-6 && std::abs(s-ss)<1e-6*ss)) return 1;
    }
    for (int i=-32768;i<32768;i+=4) {
        float x[4],y[4];
        for (int j=0;j<4;++j) x[j]=(i+j)/1024.f;
        vst1q_f32(y,whisper_gelu(vld1q_f32(x)));
        for (int j=0;j<4;++j) {
            float a=x[j];
            float ref=0.5f*a*(1+std::tanh(0.79788456f*a*(1+0.044715f*a*a)));
            if (!(std::abs(y[j]-ref)<1e-6f)) return 1;
        }
    }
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
