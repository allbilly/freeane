#include "device.h"
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

namespace {
// Linux DRM_IOCTL_VERSION (LP64). Match the opened fd before any private ioctl.
struct version {
    int major, minor, patch;
    size_t name_len;
    char * name;
    size_t date_len;
    char * date;
    size_t desc_len;
    char * desc;
};
static_assert(sizeof(version) == 64, "DRM version ABI");

bool matches(int sys, int fd) {
    struct stat st {};
    if (fstat(fd, &st) || !S_ISCHR(st.st_mode)) return false;
    char data[128] = {};
    int file = openat(sys, "dev", O_RDONLY | O_CLOEXEC);
    if (file < 0) return false;
    ssize_t size = read(file, data, sizeof(data)-1);
    close(file);
    unsigned maj, min;
    if (size <= 0 || std::sscanf(data, "%u:%u", &maj, &min) != 2 ||
        st.st_rdev != makedev(maj, min)) return false;

    char name[16] = {};
    version v {};
    v.name = name;
    v.name_len = sizeof(name);
    return !ioctl(fd, _IOWR('d', 0, version), static_cast<void *>(&v)) && v.name_len == 3 &&
           !std::memcmp(name, "ane", 3) && v.major == 0;
}

bool t8103(int sys) {
    int file = openat(sys, "device/of_node/compatible", O_RDONLY | O_CLOEXEC);
    if (file < 0) return false;
    char data[512];
    ssize_t size = read(file, data, sizeof(data));
    close(file);
    // Device-tree strings are NUL-separated, including the final terminator.
    constexpr char target[] = "apple,t8103-ane";
    for (ssize_t i = 0; i + ssize_t(sizeof(target)) <= size; ++i)
        if ((!i || !data[i-1]) && !std::memcmp(data+i, target, sizeof(target))) return true;
    return false;
}
}

int h13g::open_device(const char * sys, const char * dev) {
    DIR * entries = opendir(sys);
    if (!entries) return -1;
    int nodes = open(dev, O_DIRECTORY | O_RDONLY | O_CLOEXEC);
    int result = -1;
    while (nodes >= 0) {
        const auto entry = readdir(entries);
        if (!entry) break;
        const char * name = entry->d_name;
        if (std::strncmp(name, "accel", 5) || !name[5] ||
            name[5 + std::strspn(name+5, "0123456789")]) continue;
        int sysfd = openat(dirfd(entries), name, O_DIRECTORY | O_RDONLY | O_CLOEXEC);
        if (sysfd < 0) continue;
        if (t8103(sysfd)) {
            int fd = openat(nodes, name, O_RDWR | O_CLOEXEC);
            if (fd >= 0 && matches(sysfd, fd)) result = fd;
            else if (fd >= 0) close(fd);
        }
        close(sysfd);
        if (result >= 0) break;
    }
    if (nodes >= 0) close(nodes);
    closedir(entries);
    return result;
}
