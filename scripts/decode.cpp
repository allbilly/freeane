// SmolLM2 prepared projection replay. Build instructions in docs/performance.md.
#include <freeane.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

struct shape {
    int n, k, layers;
};

static void replay(ggml_backend_t cpu, freeane_device * dev, shape s, int m, std::mt19937 & rng) {
    const int n = s.n, k = s.k, layers = s.layers;
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<float> x(m * k), out(m * n);
    std::vector<ggml_fp16_t> w(n * k);
    std::vector<freeane_weight *> plans;
    auto ctx = ggml_init({2 << 20, nullptr, true});
    GGML_ASSERT(ctx);
    auto graph = ggml_new_graph(ctx);
    auto a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, n);
    auto b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    auto y = ggml_mul_mat(ctx, a, b);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    GGML_ASSERT(buf);
    auto original = a->data;
    std::vector<std::vector<ggml_fp16_t>> weights;
    for (auto & v : x)
        v = random(rng);
    ggml_backend_tensor_set(b, x.data(), 0, x.size() * sizeof(float));
    for (int i = 0; i < layers; ++i) {
        for (auto & v : w)
            v = ggml_fp32_to_fp16(random(rng) / 32);
        weights.push_back(w);
        plans.push_back(freeane_prepare(dev, n, k, w.data()));
        GGML_ASSERT(plans.back());
    }
    auto run = [&](bool ane, int layer) {
        if (ane) {
            GGML_ASSERT(freeane_run(plans[layer], m, x.data(), out.data()));
        } else {
            a->data = weights[layer].data();
            GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
        }
    };
    double worst = 0;
    for (int i = 0; i < layers; ++i) {
        run(false, i);
        run(true, i);
        double error = 0, norm = 0;
        for (int j = 0; j < m * n; ++j) {
            double ref = static_cast<float *>(y->data)[j];
            error += (ref - out[j]) * (ref - out[j]);
            norm += ref * ref;
        }
        double rel = std::sqrt(error / norm);
        GGML_ASSERT(rel < .01);
        worst = std::max(worst, rel);
    }
    const int rounds = layers == 1 ? 3 : 4;
    auto measure = [&](bool ane) {
        using clock = std::chrono::steady_clock;
        auto start = clock::now();
        for (int r = 0; r < rounds; ++r)
            for (int i = 0; i < layers; ++i)
                run(ane, i);
        return std::chrono::duration<double, std::micro>(clock::now() - start).count() / (rounds * layers);
    };
    for (int t = 1; t <= 6; ++t) {
        auto before = freeane_submissions(dev);
        double first = measure(t % 2), second = measure(!(t % 2));
        auto count = freeane_submissions(dev) - before;
        GGML_ASSERT(count >= uint64_t(rounds * layers));
        std::printf("%d,%d,%d,%d,%d,%.4f,%.4f,%.8f,%.2f\n", m, n, k, layers, t, t % 2 ? second : first,
                    t % 2 ? first : second, worst, double(count) / (rounds * layers));
    }
    for (auto plan : plans)
        freeane_weight_free(plan);
    a->data = original;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    auto cpu = ggml_backend_cpu_init();
    auto dev = freeane_open();
    GGML_ASSERT(cpu && dev);
    auto params = ggml_threadpool_params_default(4);
    auto pool = ggml_threadpool_new(&params);
    GGML_ASSERT(pool);
    ggml_backend_cpu_set_n_threads(cpu, 4);
    ggml_backend_cpu_set_threadpool(cpu, pool);
    std::puts("m,n,k,layers,trial,cpu_us,ane_us,relative_l2,submissions");
    for (shape s : {shape{960, 576, 30},
                    {384, 576, 30},
                    {576, 576, 30},
                    {3072, 576, 30},
                    {576, 1536, 30},
                    {49152, 576, 1}}) {
        for (int m : {1, 2, 4, 8, 9, 16, 32}) {
            std::mt19937 rng(42);
            replay(cpu, dev, s, m, rng);
        }
    }
    ggml_backend_free(cpu);
    ggml_threadpool_free(pool);
    freeane_close(dev);
}
