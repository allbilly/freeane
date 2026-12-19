// Compare prepared GGML MUL_MAT calls in the same dynamic build. See docs/performance.md.
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

struct product {
    ggml_backend_t backend;
    ggml_context * ctx;
    ggml_cgraph * graph;
    ggml_backend_buffer_t buffer;
    ggml_tensor * y;

    product(ggml_backend_t dev, int m, int n, int k, const ggml_fp16_t * weights, const float * input) : backend(dev) {
        ctx = ggml_init({2 << 20, nullptr, true});
        GGML_ASSERT(ctx);
        auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, n);
        auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
        y = ggml_mul_mat(ctx, w, x);
        GGML_ASSERT(ggml_backend_supports_op(dev, y));
        graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, dev);
        GGML_ASSERT(buffer);
        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(w, weights, 0, ggml_nbytes(w));
        ggml_backend_tensor_set(x, input, 0, ggml_nbytes(x));
    }
    ~product() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    double time_us(int calls) {
        using clock = std::chrono::steady_clock;
        auto start = clock::now();
        for (int i = 0; i < calls; ++i)
            GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        return std::chrono::duration<double, std::micro>(clock::now() - start).count()/calls;
    }
};

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    ggml_backend_load_all_from_path(argv[1]);
    auto cpu = ggml_backend_init_by_name("CPU", nullptr);
    auto ane = ggml_backend_init_by_name("FreeANE", nullptr);
    GGML_ASSERT(cpu && ane);
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    auto threads = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    GGML_ASSERT(threads);
    threads(cpu, 4);
    auto create = (decltype(&ggml_threadpool_new))ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
    auto destroy = (decltype(&ggml_threadpool_free))ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");
    auto attach = (decltype(&ggml_backend_cpu_set_threadpool))ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
    GGML_ASSERT(create && destroy && attach);
    auto params = ggml_threadpool_params_default(4);
    auto pool = create(&params);
    GGML_ASSERT(pool);
    attach(cpu, pool);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> random(-1.f, 1.f);
    std::puts("m,n,k,trial,first,cpu_us,ane_us,relative_l2");
    int order = 0;
    for (auto [n,k] : {std::array<int,2>{576,576}, {192,576}, {1536,576}, {576,1536}, {49152,576}}) {
        std::vector<ggml_fp16_t> w(n*k);
        std::vector<float> x(512*k), ref(512*n), out(512*n);
        for (auto & v : w) v = ggml_fp32_to_fp16(random(rng)/32);
        for (auto & v : x) v = random(rng);
        for (int m : {1,2,4,8,16,32,33,64,128,256,512}) {
            product a(cpu,m,n,k,w.data(),x.data()), b(ane,m,n,k,w.data(),x.data());
            a.time_us(1);
            b.time_us(1);
            ggml_backend_tensor_get(a.y, ref.data(), 0, m*n*sizeof(float));
            ggml_backend_tensor_get(b.y, out.data(), 0, m*n*sizeof(float));
            double err = 0, norm = 0;
            for (int i = 0; i < m*n; ++i) {
                double delta = ref[i] - out[i];
                err += delta*delta;
                norm += ref[i]*ref[i];
            }
            double rel = std::sqrt(err/norm);
            GGML_ASSERT(rel < 0.01);
            for (int t = 1; t <= 3; ++t) {
                double c, h;
                bool cpu_first = order++ % 2 == 0;
                if (cpu_first) { c = a.time_us(8); h = b.time_us(8); }
                else { h = b.time_us(8); c = a.time_us(8); }
                std::printf("%d,%d,%d,%d,%s,%.6f,%.6f,%.8f\n", m,n,k,t,cpu_first?"CPU":"ANE",c,h,rel);
            }
        }
    }
    ggml_backend_free(ane);
    ggml_backend_free(cpu);
    destroy(pool);
}
