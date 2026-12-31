#include "../src/whisper_fp32_ffn.h"

// CPU-only test bridge, independent of encoder and driver initialization.
extern "C" void test_ffn(int rows, int d, const float *input, const float *up,
                         const float *bias, const float *down, const float *out_bias,
                         float *hidden, float *tmp, float *residual) {
#ifdef TEST_HALF_INPUT
    for (int i=0;i<rows*d;++i) tmp[i] = float(__fp16(input[i]));
    input = tmp;
#endif
    whisper_fp32_ffn(rows,d,input,up,bias,down,out_bias,hidden,tmp,residual);
}
