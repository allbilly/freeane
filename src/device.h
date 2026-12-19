#pragma once

namespace h13g {
int open_device(const char * sys = "/sys/class/accel", const char * dev = "/dev/accel");
}
