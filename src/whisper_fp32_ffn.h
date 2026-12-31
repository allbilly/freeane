#pragma once
#include <cblas.h>
#include <cmath>

// Tiny diagnostic path. Keep normalized inputs and both projections in FP32.
inline void whisper_fp32_ffn(int rows, int d, const float *input,
                             const float *up, const float *bias,
                             const float *down, const float *out_bias,
                             float *hidden, float *tmp, float *residual) {
    const int n = 4*d;
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,rows,n,d,1,
                input,d,up,d,0,hidden,n);
    for (int r=0;r<rows;++r)
        for (int j=0;j<n;++j) {
            const float a = hidden[r*n+j]+bias[j];
            hidden[r*n+j] = .5f*a*(1+std::tanh(.79788456f*a*(1+.044715f*a*a)));
        }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,rows,d,n,1,
                hidden,n,down,n,0,tmp,d);
    for (int r=0;r<rows;++r)
        for (int j=0;j<d;++j) residual[r*d+j] += tmp[r*d+j]+out_bias[j];
}
