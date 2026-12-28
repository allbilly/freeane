#include "freeane_whisper.h"
#include <cstdlib>
#include <vector>
#include <cmath>
#include <cstdio>
int main(int argc, char ** argv) {
    if (freeane_encoder_open(nullptr,384,4) || freeane_encoder_open("",512,6) ||
        freeane_encoder_open(".",384,6) || freeane_encoder_run(nullptr,nullptr,0,nullptr,0)) return 1;
    freeane_encoder_close(nullptr);
    if (argc == 1) return 0;
    if (argc != 4) return 2;
    const int d = std::atoi(argv[2]);
    auto e = freeane_encoder_open(argv[1],d,std::atoi(argv[3]));
    if (!e) return 3;
    std::vector<float> x(240000), y(1500*d);
    bool ok = !freeane_encoder_run(e,x.data(),x.size(),y.data(),y.size()-1) &&
              !freeane_encoder_run(e,x.data(),x.size()-1,y.data(),y.size()) &&
              freeane_encoder_run(e,x.data(),x.size(),y.data(),y.size());
    freeane_encoder_close(e);
    double sum = 0;
    for (float v : y) sum += v*v;
    std::printf("output energy: %g\n",sum);
    return ok && sum > 0 && std::isfinite(sum) ? 0 : 4;
}
