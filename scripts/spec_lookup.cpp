// Greedy prompt-lookup speculation against the same llama.cpp target as CI.
#include <llama.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using Tokens = std::vector<llama_token>;
using Clock = std::chrono::steady_clock;

// The final token is sampled but not in the KV cache yet. Look for its
// longest matching suffix and copy only tokens already in the history.
static Tokens propose(const Tokens & history, int width) {
    Tokens input{history.back()};
    const int end = int(history.size());
    for (int n = std::min(12, end - 1); width > 1 && n >= 2; --n) {
        for (int i = end - n - 1; i >= 0; --i) {
            if (std::equal(history.end() - n, history.end(), history.begin() + i)) {
                int count = std::min(width - 1, end - i - n);
                input.insert(input.end(), history.begin() + i + n, history.begin() + i + n + count);
                return input;
            }
        }
    }
    return input;
}

static void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "spec lookup failed: %s\n", what);
        std::exit(1);
    }
}

static void run(llama_context * ctx, const llama_vocab * vocab, const std::string & text,
                int prompt, int width, int round) {
    constexpr int steps = 64;
    Tokens history(512);
    int n = llama_tokenize(vocab, text.data(), text.size(), history.data(), history.size(), true, false);
    check(n > 0 && n <= 512, "tokenize");
    history.resize(n);
    auto memory = llama_get_memory(ctx);
    llama_memory_clear(memory, true);
    auto batch = llama_batch_ext_init(ctx);
    check(batch, "batch");
    auto decode = [&](const Tokens & input, int past, bool all) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < int(input.size()); ++i) {
            llama_pos pos = past + i;
            check(llama_batch_ext_add_token(batch, 0, input[i]) == i, "batch entry");
            check(llama_batch_ext_set_pos(batch, i, &pos), "position");
            check(llama_batch_ext_set_output_logits(batch, i, all || i + 1 == int(input.size())), "output");
        }
        check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode");
    };
    auto greedy = [&](int i) {
        auto p = llama_get_logits_ith(ctx, i);
        check(p != nullptr, "logits");
        return llama_token(std::max_element(p, p + llama_vocab_n_tokens(vocab)) - p);
    };
    decode(history, 0, false);
    history.push_back(greedy(-1));
    int calls = 0, proposed = 0, accepted = 0, batched = 0;
    const auto start = Clock::now();
    while (int(history.size()) < n + 1 + steps) {
        const int past = int(history.size()) - 1;
        Tokens input = propose(history, std::min(width, n + steps - past));
        decode(input, past, true);
        ++calls;
        batched += input.size() > 1;
        proposed += int(input.size()) - 1;
        int used = 0;
        while (true) {
            auto token = greedy(used++);
            history.push_back(token);
            if (used == int(input.size()) || input[used] != token) break;
            ++accepted;
        }
        if (used < int(input.size()))
            check(llama_memory_seq_rm(memory, 0, past + used, -1), "KV rollback");
    }
    double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    llama_batch_ext_free(batch);
    check(accepted + calls == steps, "token accounting");
    std::printf("%d,%d,%d,%d,%d,%d,%d,%.4f,", round, prompt, width, calls, batched, proposed, accepted, ms);
    for (int i = n; i < int(history.size()); ++i) std::printf("%d ", history[i]);
    std::puts("");
    std::fflush(stdout);
}

int main(int argc, char ** argv) {
    check(argc == 5, "expected plugin directory, model, CPU|FreeANE, width");
    int width = std::atoi(argv[4]);
    check(width >= 1 && width <= 32, "width");
    bool cpu = std::string(argv[3]) == "CPU";
    check(ggml_backend_load((std::string(argv[1]) + "/libggml-cpu.so").c_str()), "CPU plugin");
    if (!cpu) {
        check(std::getenv("FREEANE_SPEC_GATED") && std::string(std::getenv("FREEANE_SPEC_GATED")) == "1",
              "use scripts/spec_lookup.py --submit");
        check(ggml_backend_load((std::string(argv[1]) + "/libggml-freeane.so").c_str()), "FreeANE plugin");
    }
    llama_backend_init();
    check(!cpu || !ggml_backend_dev_by_name("FreeANE"), "CPU isolation");
    ggml_backend_dev_t devices[] = {cpu ? nullptr : ggml_backend_dev_by_name("FreeANE"), nullptr};
    check(cpu || (std::string(argv[3]) == "FreeANE" && devices[0]), "backend");
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = cpu ? 0 : 99;
    auto model = llama_model_load_from_file(argv[2], mp);
    check(model, "model");
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto ctx = llama_init_from_model(model, cp);
    check(ctx, "context");
    const char * prompts[] = {
        "The history of the printing press begins with movable type in East Asia. "
        "By the fifteenth century, metal type and oil-based ink made books cheap enough for ordinary",
        "Write a Python function to generate the Fibonacci sequence.\n```python\ndef fibonacci(n):\n",
        "Repeat this sentence ten times:\nThe quick brown fox jumps over the lazy dog.\n"
        "The quick brown fox jumps over the lazy dog.\n",
    };
    for (int r = 0; r <= 4; ++r) {
        for (int i = 0; i < 3; ++i) {
            for (int w : {r % 2 ? width : 1, r % 2 ? 1 : width})
                run(ctx, llama_model_get_vocab(model), prompts[i], i, w, r);
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
