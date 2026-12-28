#include "whisper.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Single English, greedy, no-timestamps sequence. Check the raw row against
// every unmasked value before recording it. Multilingual adds language and task.
static void capture(whisper_context * ctx, whisper_state * state, const whisper_token_data * tokens,
                    int n, float * masked, void * file) {
    int v = whisper_n_vocab(ctx);
    float * raw = whisper_get_logits_from_state(state) + (n ? 0 : v*(whisper_is_multilingual(ctx) ? 3 : 1));
    for (int i = 0; i < v; ++i) {
        if (!std::isfinite(raw[i]) || (std::isfinite(masked[i]) && masked[i] != raw[i])) std::abort();
    }
    if (std::fwrite(raw, sizeof(float), v, static_cast<FILE *>(file)) != size_t(v)) std::abort();
    // Only the first warmup installs this callback. Keep the binary trace
    // compatible and record the exact context of each row separately.
    std::printf("history %d", n);
    for (int i = 0; i < n; ++i) std::printf(" %d", int(tokens[i].id));
    std::puts("");
}

int main(int argc, char ** argv) {
    if (argc != 5) return 1;
    using clock = std::chrono::steady_clock;
    std::vector<float> pcm(30*16000);
    const size_t samples = std::fread(pcm.data(), sizeof(float), pcm.size(), stdin);
    if (!samples || std::ferror(stdin) || std::getc(stdin) != EOF) return 2;
    pcm.resize(samples);
    auto start = clock::now();
    ggml_backend_load_all();
    auto cp = whisper_context_default_params();
    cp.use_gpu = std::atoi(argv[2]) != 0;
    cp.flash_attn = true;
    auto ctx = whisper_init_from_file_with_params(argv[1], cp);
    if (!ctx) return 3;
    std::printf("init %.2f vocab %d\n", std::chrono::duration<double,std::milli>(clock::now()-start).count(),
                whisper_n_vocab(ctx));
    auto p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.n_threads = 4;
    p.language = "en";
    p.no_context = p.no_timestamps = true;
    p.print_progress = p.print_realtime = p.print_timestamps = false;
    p.temperature = p.temperature_inc = 0;
    p.greedy.best_of = 1;
    p.suppress_nst = false;
    const int count = std::atoi(argv[3]);
    for (int i = 0; i < count; ++i) {
        FILE * trace = nullptr;
        if (!i) {
            trace = std::fopen(argv[4], "wb");
            if (!trace) return 4;
        }
        p.logits_filter_callback = trace ? capture : nullptr;
        p.logits_filter_callback_user_data = trace;
        whisper_reset_timings(ctx);
        start = clock::now();
        if (whisper_full(ctx, p, pcm.data(), pcm.size())) return 5;
        double elapsed = std::chrono::duration<double,std::milli>(clock::now()-start).count();
        if (trace && std::fclose(trace)) return 6;
        whisper_print_timings(ctx);
        std::printf("run %.3f ", elapsed);
        for (int j = 0; j < whisper_full_n_segments(ctx); ++j)
            std::printf("%s", whisper_full_get_segment_text(ctx, j));
        std::puts("");
    }
    whisper_free(ctx);
}
