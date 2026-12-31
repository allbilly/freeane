// Test-only adapter for whisper_abi.cpp. Exchange one mel and encoder state.
#include "freeane_whisper.h"
#include <cstdlib>
#include <sys/socket.h>

struct freeane_encoder { int fd; };
freeane_encoder *freeane_encoder_open(const char *, int d, int layers) {
    const char *s = std::getenv("OFFLINE_ENCODER_FD");
    return s && d == 384 && layers == 4 ? new freeane_encoder{std::atoi(s)} : nullptr;
}
void freeane_encoder_close(freeane_encoder *e) { delete e; }
int freeane_encoder_run(freeane_encoder *e, const float *x, size_t n, float *y, size_t m) {
    if (n != 240000 || m != 576000) return 0;
    return send(e->fd,x,n*4,MSG_NOSIGNAL) == ssize_t(n*4) &&
           recv(e->fd,y,m*4,MSG_WAITALL) == ssize_t(m*4);
}
