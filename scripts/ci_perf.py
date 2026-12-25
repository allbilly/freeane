"""Compare hardware matmul latency against a reviewed runner-local baseline."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

from ci_hardware import log_host

BUILD = Path(".ci/build")
RESULTS = Path(".ci/results")
KEYS = [f"{mode}:{m}x{n}x{k}" for mode in ("prepared", "unprepared")
        for m in (32, 512) for n, k in ((576, 576), (1536, 576), (576, 1536))]


def host():
    info = dict(os=platform.system(), machine=platform.machine(), kernel=platform.release(),
                hostname=platform.node())
    if info["os"] == "Darwin":
        info["model"] = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
        return info
    module = Path("/sys/module/ane")
    for accel in Path("/sys/class/accel").glob("accel*"):
        if (accel / "device/driver/module").resolve() != module:
            continue
        compatible = (accel / "device/of_node/compatible").read_bytes().split(b"\0")
        node = Path("/dev/accel") / accel.name
        if b"apple,t8103-ane" in compatible and node.is_char_device() and os.access(node, os.R_OK | os.W_OK):
            break
    else:
        raise RuntimeError("No accessible M1 ANE device bound to the ane module")
    info["board"] = Path("/proc/device-tree/model").read_bytes().rstrip(b"\0").decode()
    info["module_build_note"] = (module / "notes/.note.gnu.build-id").read_bytes().hex()
    info["parameters"] = {p: (module / "parameters" / p).read_text().strip()
                          for p in ("map_wc", "reuse_bars", "poll_sleep_us", "poll_spin_us", "profile_submit")}
    if info["parameters"]["profile_submit"] != "N":
        raise RuntimeError("Disable ANE submission profiling before timing")
    if not set(range(4, 8)).issubset(os.sched_getaffinity(0)):
        raise RuntimeError("Hardware CI requires CPUs 4-7")
    policy = Path("/sys/devices/system/cpu/cpu4/cpufreq")
    info["cpu4"] = {p: (policy / p).read_text().strip()
                    for p in ("scaling_governor", "scaling_min_freq", "scaling_max_freq")}
    return info


def fingerprint():
    cache = {}
    for line in (BUILD / "CMakeCache.txt").read_text().splitlines():
        if line and not line.startswith(("#", "//")) and "=" in line:
            key, value = line.split("=", 1)
            cache[key.split(":")[0]] = value
    settings = {k: cache[k] for k in ("CMAKE_BUILD_TYPE", "BUILD_SHARED_LIBS", "FREEANE_BACKEND",
                                      "CMAKE_CXX_FLAGS", "CMAKE_CXX_FLAGS_RELEASE")}
    if (settings["CMAKE_BUILD_TYPE"], settings["BUILD_SHARED_LIBS"], settings["FREEANE_BACKEND"]) != (
            "Release", "OFF", "HW"):
        raise RuntimeError("Run bash scripts/ci_build.sh before benchmarking")
    settings["compiler"] = subprocess.check_output([cache["CMAKE_CXX_COMPILER"], "--version"], text=True).splitlines()[0]
    return dict(version=2, host=host(), build=settings)


def medians(lines, keys=KEYS):
    samples = {key: [] for key in keys}
    for line in lines:
        shape, value = line.split()
        us = float(value)
        if shape not in samples or not math.isfinite(us) or us <= 0:
            raise ValueError(f"Invalid benchmark row: {line}")
        samples[shape].append(us)
    if any(len(values) != 3 for values in samples.values()):
        raise ValueError("Expected three trials per shape")
    return {shape: statistics.median(values) for shape, values in samples.items()}


def measure(output, keys=None):
    cmd = [str(BUILD / "ci-matmul")]
    if platform.system() == "Linux":
        cmd = ["taskset", "-c", "4", *cmd]
    log_host(f"before {output}")
    with (RESULTS / output).open("w") as stream:
        if keys is None:
            subprocess.run(cmd, stdout=stream, check=True)
        else:
            for key in keys:
                subprocess.run([*cmd, key], stdout=stream, check=True)
    log_host(f"after {output}")
    return (RESULTS / output).read_text().splitlines()


def regressions(current, previous):
    failed = []
    for shape, us in current.items():
        base = previous[shape]
        print(f"{shape}: {us:.2f} us vs {base:.2f} us ({us/base-1:+.1%})")
        if us > base * 1.10:
            failed.append(shape)
    return failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path, nargs="?")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        print(json.dumps(host(), indent=2))
        return
    if not args.baseline:
        parser.error("baseline path required")
    metadata = fingerprint()
    (RESULTS / "fingerprint.json").write_text(json.dumps(metadata, indent=2))
    if not args.candidate:
        if not args.baseline.exists():
            raise SystemExit("Missing performance baseline; dispatch hardware with save_baseline")
        baseline = json.loads(args.baseline.read_text())
        for key, value in metadata.items():
            if baseline.get(key) != value:
                raise SystemExit(f"Baseline {key} changed: {baseline.get(key)} -> {value}")
        previous = medians(baseline["trials"])
    lines = measure("trials.txt")
    current = medians(lines)
    if not args.candidate:
        failed = regressions(current, previous)
        if failed:
            print("Cooling for 10 seconds before one retry:", failed)
            time.sleep(10)
            retry = medians(measure("retry.txt", failed), failed)
            if regressions(retry, previous):
                raise SystemExit("Matmul latency regression exceeded 10% on retry")
    if metadata != fingerprint():
        raise SystemExit("Hardware or build configuration changed during measurement")
    if args.candidate:
        revision = os.getenv("GITHUB_SHA") or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        args.candidate.write_text(json.dumps(dict(metadata, trials=lines, revision=revision), indent=2))
        print(json.dumps(current, indent=2))


if __name__ == "__main__":
    main()
