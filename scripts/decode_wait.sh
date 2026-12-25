#!/usr/bin/env bash
# Run as the benchmark user. Never install or reload a driver.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:---current}
if (( EUID == 0 || $# > 1 )) || [[ $mode != --current && $mode != --compare ]]; then
    echo "usage: bash scripts/decode_wait.sh [--current|--compare] (as an unprivileged user)" >&2
    exit 2
fi
params=/sys/module/ane/parameters
model="$HOME/.cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf"
[[ -r $params/poll_sleep_us && -x .ci/dl/bin/llama-bench && -r $model ]]
c++ -O3 -std=c++17 -Iinclude -Isrc scripts/decode_profile.cpp .ci/build/libfreeane.a \
    -Wl,--wrap=ioctl -o .ci/decode-profile
exec 9>"$HOME/ane.lock"
flock -n 9 || { echo "ANE is busy" >&2; exit 1; }
out=$(mktemp -d .ci/decode-wait.XXXXXXXX)
echo "Results: $out"
uname -a > "$out/host"
git rev-parse HEAD >> "$out/host"
cat .ci/results/llama-revision.log >> "$out/host"
sleep_us=$(<"$params/poll_sleep_us")
spin_us=0
if [[ -r $params/poll_spin_us ]]; then spin_us=$(<"$params/poll_spin_us"); fi
echo "original: sleep=$sleep_us spin=$spin_us" >> "$out/host"
set_param() {
    local path="$params/$1" value=$2
    sudo -n tee "$path" >/dev/null <<< "$value" && [[ $(<"$path") == "$value" ]]
}
restore() {
    local failed=0
    if [[ -e $params/poll_spin_us ]]; then
        set_param poll_spin_us "$spin_us" || failed=1
    fi
    set_param poll_sleep_us "$sleep_us" || failed=1
    if (( failed )); then
        echo "Restore poll_spin_us=$spin_us and poll_sleep_us=$sleep_us manually" >&2
        exit 1
    fi
}
cases=(current)
if [[ $mode == --compare ]]; then
    sudo -n -v
    trap restore EXIT
    trap 'exit 130' INT TERM HUP
    cases=(sleep busy)
    if [[ -e $params/poll_spin_us ]]; then cases=(sleep 25 50 100 busy); fi
fi
export FREEANE_FORCE_MATMUL=1 LLAMA_FREEANE_DECODE_QKV=1 OMP_WAIT_POLICY=PASSIVE
for name in "${cases[@]}"; do
    case "$name" in
        current) ;;
        busy) set_param poll_sleep_us 0 ;;
        sleep)
            set_param poll_sleep_us 1
            if [[ -e $params/poll_spin_us ]]; then set_param poll_spin_us 0; fi ;;
        *) set_param poll_spin_us "$name" ;;
    esac
    echo "$name: sleep=$(<"$params/poll_sleep_us") spin=$(cat "$params/poll_spin_us" 2>/dev/null || echo unavailable)" |
        tee -a "$out/host"
    taskset -c 4 .ci/decode-profile > "$out/$name.csv" 2> "$out/$name.stages"
    python3 scripts/decode_summary.py "$out/$name.csv"
    time taskset -c 4-7 .ci/dl/bin/llama-bench -m "$model" -dev FreeANE -ngl 99 -fa 1 \
        -t 1 -C f0 --cpu-strict 1 -p 0 -n 128 -r 3 -v -o json > "$out/$name.json" 2>"$out/$name.log"
    grep -Eq 'FreeANE: [1-9][0-9]* device submissions' "$out/$name.log"
    python3 -c 'import json, statistics, sys; print(statistics.median(json.load(open(sys.argv[1]))[0]["samples_ts"]), "tok/s")' "$out/$name.json"
done
