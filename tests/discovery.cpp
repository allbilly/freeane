#include "../src/device.h"
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include <sys/ioctl.h>

namespace fs = std::filesystem;
static const char *driver = "ane";
static int major_version;

extern "C" int __wrap_ioctl(int, unsigned long request, ...) {
    if (_IOC_TYPE(request) != 'd' || _IOC_NR(request) != 0 || _IOC_SIZE(request) != 64) return -1;
    va_list args;
    va_start(args, request);
    auto bytes = static_cast<char *>(va_arg(args, void *));
    va_end(args);
    char *name;
    std::memcpy(&name, bytes+24, sizeof(name));
    std::memcpy(bytes, &major_version, sizeof(major_version));
    const size_t length = std::strlen(driver);
    std::memcpy(bytes+16, &length, sizeof(length));
    std::memcpy(name, driver, length);
    return 0;
}

int main() {
    char path[] = "/tmp/freeane-discovery-XXXXXX";
    if (!mkdtemp(path)) return 1;
    const fs::path root(path), sys = root/"sys", dev = root/"dev";
    fs::create_directories(dev);
    auto node = [&](const char *name, const char *compatible) {
        fs::create_directories(sys/name/"device/of_node");
        std::ofstream(sys/name/"device/of_node/compatible") << compatible << '\0';
        std::ofstream(sys/name/"dev") << "1:3\n";
        fs::create_symlink("/dev/null", dev/name);
    };
    auto found = [&] {
        int fd = h13g::open_device(sys.c_str(), dev.c_str());
        if (fd < 0) return false;
        close(fd);
        return true;
    };
    node("accel0", "apple,t8112-ane");
    node("accel2extra", "apple,t8103-ane");
    node("accel3", "prefixapple,t8103-ane");
    bool ok = !found();
    node("accel12", "apple,t8103-ane");
    ok = ok && found();
    driver = "gpu";
    ok = ok && !found();
    driver = "ane";
    major_version = 1;
    ok = ok && !found();
    major_version = 0;
    std::ofstream(sys/"accel12/dev") << "1:5\n";
    ok = ok && !found();
    fs::remove_all(root);
    return !ok;
}
