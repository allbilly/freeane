#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <cstdio>
#include <cstring>

// Two adjacent projections share x. Their weights are mutable, so a plan
// cached by pointer alone would return the first result after a write.
static bool check(ggml_backend_t backend, int seed) {
    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 2);
    auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 32, 32);
    auto * b = ggml_dup_tensor(ctx, a);
    auto * y = ggml_mul_mat(ctx, a, x);
    auto * z = ggml_mul_mat(ctx, b, x);
    auto * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, y);
    ggml_build_forward_expand(graph, z);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(buf, 0);
    float input[64] = {};
    input[0] = input[32] = 1;
    ggml_backend_tensor_set(x, input, 0, sizeof(input));
    const auto fixed = ggml_fp32_to_fp16(0.5f);
    ggml_backend_tensor_set(b, &fixed, 0, sizeof(fixed));
    bool ok = true;
    for (int i = 0; i < 4 && ok; ++i) {
        const float expected = float(seed + i) / 8;
        const auto half = ggml_fp32_to_fp16(expected);
        if (i == 2) {
            std::memcpy(a->data, &half, sizeof(half));
        } else {
            if (i == 3) ggml_backend_buffer_reset(buf);
            ggml_backend_tensor_set(a, &half, 0, sizeof(half));
        }
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        float left[64], right[64];
        ggml_backend_tensor_get(y, left, 0, sizeof(left));
        ggml_backend_tensor_get(z, right, 0, sizeof(right));
        for (int j = 0; j < 64; ++j) {
            ok &= left[j] == (j % 32 ? 0 : expected) && right[j] == (j % 32 ? 0 : 0.5f);
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main() {
    auto * backend = ggml_backend_init_by_name("FreeANE", nullptr);
    if (!backend) return 1;
    const bool ok = check(backend, 1) && check(backend, 4);
    ggml_backend_free(backend);
    std::puts(ok ? "weight updates: PASS" : "weight updates: FAIL");
    return ok ? 0 : 1;
}
