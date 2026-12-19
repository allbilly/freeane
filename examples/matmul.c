#include <freeane.h>
#include <stdio.h>

int main(void) {
    static const uint16_t w[576 * 576] = {0x3800}; // W[0,0] = 0.5
    float x[576] = {1}, y[576];
    freeane_device *device = freeane_open();
    if (!device) return 1;
    int ok = freeane_matmul(device, 1, 576, 576, x, w, y);
    freeane_close(device);
    if (!ok) return 1;
    printf("%g\n", y[0]);
    return y[0] != 0.5f;
}
