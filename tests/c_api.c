#include <freeane.h>
#include <stddef.h>
#include <stdlib.h>

int main(void) {
    float x = 1, y = 7;
    uint16_t w = 0x3800;
    freeane_weight_free(NULL);
    freeane_close(NULL);
    if (freeane_prefers_matmul(0, 576, 576) || freeane_prefers_matmul(1, 0, 576) ||
        !freeane_prefers_matmul(2, 576, 576))
        return 1;
    const char * modes[] = {"1", "cpu", "0"};
    for (int i = 0; i < 3; ++i) {
        if (setenv("FREEANE_FORCE_MATMUL", modes[i], 1) || freeane_prefers_matmul(1, 576, 576) != (i == 0) ||
            !freeane_prefers_matmul(32, 576, 576))
            return 1;
    }
    return freeane_submissions(NULL) || !freeane_supported(576, 576) ||
           freeane_prefers_matmul(0, 576, 576) || freeane_prefers_matmul(2, 0, 576) ||
           !freeane_prefers_matmul(2, 576, 576) ||
           freeane_prepare(NULL, 576, 576, &w) || freeane_run(NULL, 1, &x, &y) ||
           freeane_matmul(NULL, 1, 576, 576, &x, &w, &y) ||
           freeane_run_fp16(NULL, 1, &w, &y) ||
           freeane_matmul_fp16(NULL, 1, 576, 576, &w, &w, &y) || y != 7;
}
