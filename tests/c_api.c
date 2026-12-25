#include <freeane.h>
#include <stddef.h>

int main(void) {
    float x = 1, y = 7;
    uint16_t w = 0x3800;
    freeane_weight_free(NULL);
    freeane_close(NULL);
    return freeane_submissions(NULL) || !freeane_supported(576, 576) ||
           freeane_prefers_matmul(0, 576, 576) || freeane_prefers_matmul(2, 0, 576) ||
           !freeane_prefers_matmul(2, 576, 576) ||
           freeane_prepare(NULL, 576, 576, &w) || freeane_run(NULL, 1, &x, &y) ||
           freeane_matmul(NULL, 1, 576, 576, &x, &w, &y) ||
           freeane_run_fp16(NULL, 1, &w, &y) ||
           freeane_matmul_fp16(NULL, 1, 576, 576, &w, &w, &y) || y != 7;
}
