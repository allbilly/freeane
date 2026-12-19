#pragma once
#include <cstdint>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace h13g {
// Asahi ane_accel UAPI (Eileen Yoon; GPL-2.0-only OR MIT).
struct bo_init { uint32_t handle, pad; uint64_t size, offset; };
struct bo_free { uint32_t handle, pad; };
struct submit {
    uint64_t tsk_size;
    uint32_t td_count, td_size, handles[32], btsp_handle, pad;
};
static_assert(sizeof(bo_init) == 24 && sizeof(submit) == 152, "ANE ABI");

struct buffer {
    int fd = -1;
    bo_init bo {};
    void * data = MAP_FAILED;
    bool allocate(int device, size_t bytes) {
        fd = device;
        const size_t page = getpagesize();
        bo.size = (bytes + page - 1) & ~(page - 1);
        if (ioctl(fd, _IOWR('d', 0x41, bo_init), static_cast<void *>(&bo)) || !bo.handle) return false;
        data = mmap(nullptr, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, bo.offset);
        return data != MAP_FAILED;
    }
    ~buffer() {
        if (data != MAP_FAILED) munmap(data, bo.size);
        if (bo.handle) {
            bo_free request {bo.handle, 0};
            ioctl(fd, _IOWR('d', 0x42, bo_free), static_cast<void *>(&request));
        }
    }
};

struct connection {
    int fd = -1;
    ~connection() { if (fd >= 0) close(fd); }
};
} // namespace h13g
