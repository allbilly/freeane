#!/usr/bin/env bash
# CI-only phase probe for Private 32x576x576. macOS only; never installs
# the probed library over .ci/prefix. Builds a separate prefix with
# -DFREEANE_PHASE_PROBE=ON, links scripts/ci_matmul.cpp against it, and
# runs only the prepared 32x576x576 measurement (1024 calls x 3 trials).
# Phase lines (scale / evaluate / undo, ns) go to stderr; the three
# trial medians go to stdout.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -s)" == Darwin ]] || { echo "phase probe is macOS-only" >&2; exit 1; }
mkdir -p .ci/results
build=.ci/phase-probe
prefix="$PWD/.ci/phase-probe-prefix"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DFREEANE_PHASE_PROBE=ON -DBUILD_TESTING=OFF
cmake --build "$build" -j4 --target freeane
cmake --install "$build" --prefix "$prefix"
c++ -std=c++17 -O3 -Iinclude -Isrc scripts/ci_matmul.cpp \
    "$prefix/lib/libfreeane.a" -framework Foundation -framework IOSurface \
    -o "$build/phase-private"
"$build/phase-private" "prepared:32x576x576" \
    > .ci/results/phase-32x576x576.out 2> .ci/results/phase-32x576x576.log
python3 scripts/phase_probe_analyze.py \
    .ci/results/phase-32x576x576.log .ci/results/phase-32x576x576.out
