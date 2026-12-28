#include "../src/whisper_exp.h"
#if defined(__linux__) && defined(__aarch64__)
#include "../src/whisper_m1.h"
#endif
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
#if defined(__linux__) && defined(__aarch64__)
    {
        using namespace whisper_m1;
        constexpr int d = 384, h = d-head, start = rows-tile;
        std::vector<float> input(rows*3*d), tmp(workspace,NAN), output(tile*d,-1);
        for (size_t i=0;i<input.size();++i) input[i] = float(int(i*173%251)-125)/256;
        auto q = input.data()+h;
        pack_kv(q,d,tmp.data());
        qk(q+start*3*d,3*d,tmp.data());
        auto scores = tmp.data()+kv_size;
        for (int i=0;i<tile;++i) {
            for (int j=0;j<rows;++j) {
                double ref = 0;
                for (int k=0;k<head;++k) ref += q[(start+i)*3*d+k]*q[j*3*d+d+k];
                if (scores[i*padded+j] != ref/8) return 1;
            }
            for (int j=rows;j<padded;++j) {
                if (scores[i*padded+j] != 0) return 1;
                scores[i*padded+j] = NAN;
            }
        }
        av(tmp.data(),output.data()+h,d);
        for (int i=0;i<tile;++i) {
            for (int j=0;j<h;++j) if (output[i*d+j] != -1) return 1;
            for (int j=0;j<head;++j) {
                float ref = 0;
                for (int k=0;k<rows;++k)
                    ref = std::fma(scores[i*padded+k],q[k*3*d+2*d+j],ref);
                if (output[i*d+h+j] != ref) {
                    std::fprintf(stderr,"AV[%d,%d]: %g vs %g\n",i,j,output[i*d+h+j],ref);
                    return 1;
                }
            }
        }
    }
#endif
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
