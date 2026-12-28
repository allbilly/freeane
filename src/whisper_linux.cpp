#include "freeane_whisper.h"
// Keep external replay helpers private; bypass the standalone abort-on-error wrapper.
#pragma GCC visibility push(hidden)
#define whisper_aneforge_context asahi_context
#define whisper_aneforge_init asahi_init
#define whisper_aneforge_free asahi_free
#define whisper_aneforge_encode asahi_encode
#include "asahi_full_encoder.cpp"
#undef whisper_aneforge_context
#undef whisper_aneforge_init
#undef whisper_aneforge_free
#undef whisper_aneforge_encode
#pragma GCC visibility pop

struct freeane_encoder { std::unique_ptr<asahi_context> ctx; };
freeane_encoder * freeane_encoder_open(const char * dir, int state, int layers) try {
    auto e = std::make_unique<freeane_encoder>();
    e->ctx.reset(asahi_init(dir));
    return whisper_asahi_full_model_matches(e->ctx.get(), 80, 1500, state, layers) ? e.release() : nullptr;
} catch (...) { return nullptr; }

int freeane_encoder_run(freeane_encoder * e, const float * x, size_t nx, float * y, size_t ny) try {
    if (!e || !x || !y || nx != 240000 || ny != 1500u * e->ctx->runtime->plan.state) return 0;
    e->ctx->runtime->encode(80, 3000, x, y);
    return 1;
} catch (...) { return 0; }
void freeane_encoder_close(freeane_encoder * e) { delete e; }
