#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <initializer_list>
#include "h13g_linear.h"
#include "h13g_model.h"
#ifdef FREEANE_RTL
#include "Vlinear_engine.h"
#else
// Integer units of 2^-16. The exponent gate precedes rounding to the grid.
static int64_t product(uint16_t a, uint16_t b) {
    int ea = (a >> 10) & 31, eb = (b >> 10) & 31;
    int shift = 34 - (ea ? ea : 1) - (eb ? eb : 1);
    if (shift > 20) return 0;
    int64_t units = ((a & 1023) + (ea ? 1024 : 0)) *
                    ((b & 1023) + (eb ? 1024 : 0));
    if (shift > 0) units = (units + (1 << (shift-1))) >> shift;
    else units <<= -shift;
    return (a ^ b) & 0x8000 ? -units : units;
}

static uint16_t encode(int64_t sum) {
    if (!sum) return 0;
    uint16_t sign = sum < 0 ? 0x8000 : 0;
    uint64_t a = std::abs(sum);
    if (a < 4) return sign | (a << 8);
    int msb = 63 - __builtin_clzll(a);
    // A finite signed minimum and a finite value rounded up to 32768
    // survive readout. Only the accumulator's overflow states yield Inf.
    const int64_t limit = 1ll << 31;
    if (sum < -limit || sum >= limit) return sign | 0x7c00;
    unsigned sig = msb <= 10 ? a << (10-msb) :
                   (a + (1ull << (msb-11))) >> (msb-10);
    unsigned bits = ((msb-2) << 10) + sig;
    return sign | bits;
}
#endif

bool simulate_linear(const void * command, const void * input, const void * weights,
                     void * output, int rows, int n, int K, int N) {
#ifdef FREEANE_RTL
    static const int notice = std::fputs("FreeANE simulation: RTL (no hardware)\n", stderr);
#else
    static const int notice = std::fputs("FreeANE simulation: ORACLE (no hardware)\n", stderr);
#endif
    (void)notice;
    // Decode the task chain and take the geometry from the command itself.
    const auto decoded = h13g::decode(command, h13g::Program{}.size());
    if (!decoded.ok() || decoded.passes.size() != 1 || n > N || n%2) return false;
    const auto & pass = decoded.passes[0];
    // The command always describes a full 32-row pass; shorter calls use
    // only a prefix of it.
    constexpr int array_rows = 32;
    if (pass.rows != array_rows || rows < 1 || rows > array_rows ||
        pass.n != N || pass.k != K) return false;
    // Reject unrelated descriptors and inconsistent DMA strides.
    const auto expected = h13g::linear(N, K);
    if (std::memcmp(expected.data(), command, expected.size())) return false;
    auto x = static_cast<const uint16_t *>(input);
    auto w = static_cast<const uint16_t *>(weights);
    auto y = static_cast<uint16_t *>(output);
#ifdef FREEANE_RTL
    VerilatedContext context;
    context.threads(1);
    Vlinear_engine dut(&context);
    auto tick = [&] {
        dut.clk = 0; dut.eval();
        dut.clk = 1; dut.eval();
    };
    dut.rst_n = 0; dut.start = 0; dut.data_valid = 0; tick();
    dut.pitch_k = K; dut.columns = n; dut.rows = rows;
    dut.rst_n = 1; dut.start = 1; tick();
    dut.start = 0; dut.data_valid = 1;
    int written = 0;
    for (int cycle = 0; cycle < rows*n*(K/8)+16 && !dut.done; ++cycle) {
        if (dut.reading) {
            if (dut.row >= rows || dut.col+1 >= n || dut.k+4 > K) return false;
            uint64_t a=0, b=0, c=0;
            for (int i=0; i<4; ++i) {
                int k = dut.k+i;
                a |= uint64_t(x[dut.row*K+k]) << (16*i);
                b |= uint64_t(w[k*N+dut.col]) << (16*i);
                c |= uint64_t(w[k*N+dut.col+1]) << (16*i);
            }
            dut.x = a; dut.w0 = b; dut.w1 = c;
        }
        if (dut.writing) {
            if (dut.out_row >= rows || dut.out_col+1 >= n ||
                dut.out_row*n+dut.out_col != written) return false;
            for (int i=0; i<2; ++i) y[dut.out_row*N+dut.out_col+i] = dut.y[i];
            written += 2;
        }
        tick();
    }
    dut.final();
    return dut.done && written == rows*n;
#else
    for (int i=0; i<rows; ++i) {
        int64_t sums[16384] = {};
        for (int k=0; k<K; ++k) {
            uint16_t a = x[i*K+k];
            if (!(a & 0x7fff)) continue;
            for (int j=0; j<n; ++j) {
                constexpr int64_t limit = 1ll << 31, zero = 1ll << 55;
                int64_t & sum = sums[j];
                const int64_t term = product(a, w[k*N+j]);
                if (sum == zero) continue;
                if (std::abs(term) >= limit) {
                    if ((sum < -limit || sum >= limit) && (sum < 0) != (term < 0)) sum = zero;
                    else sum = term < 0 ? -limit-1 : limit;
                } else if (sum >= -limit && sum < limit) {
                    sum += term;
                }
            }
        }
        for (int j=0; j<n; ++j) y[i*N+j] = sums[j] == (1ll << 55) ? 0 : encode(sums[j]);
    }
    return true;
#endif
}
