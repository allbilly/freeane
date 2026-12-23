#!/usr/bin/env bash
# Require a real pass, even if CTest treats a skipped device test as success.
set -euo pipefail
dir=${1:?build directory}
log=${2:?log path}
ctest --test-dir "$dir" -R '^hardware' -V --no-tests=error | tee "$log"
tests=(hardware hardware-example)
if [[ $(uname -s) == Linux ]]; then
    tests+=(hardware-accumulator hardware-precision)
fi
for name in "${tests[@]}"; do
    grep -Eq "Test +# *[0-9]+: $name .*Passed" "$log" || {
        echo "Missing hardware pass: $name" >&2
        exit 1
    }
done
