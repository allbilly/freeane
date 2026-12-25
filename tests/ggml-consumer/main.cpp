#include <ggml-freeane.h>

int main() {
    return ggml_backend_freeane_reg() == nullptr;
}
