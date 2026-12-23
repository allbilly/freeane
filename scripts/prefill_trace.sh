#!/usr/bin/env bash
# Run after ci_llamacpp.sh. Relink a copy of its plugin; leave the normal build intact.
set -euo pipefail
out=${1:-.ci/prefill}
model=${2:-"$HOME/.cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf"}
test -f "$model"
mkdir -p "$out"
bin="$(cd "$out" && pwd)/bin"
mkdir "$bin"
cp -R .ci/dl/bin/. "$bin/"
mv "$bin/libggml-freeane.so" "$out/original.so"
cp -R "$bin" "$out/cpu-bin"
obj=${PREFILL_ADAPTER_OBJECT:-$(find .ci/dl -name ggml-freeane.cpp.o -print -quit)}
test -f "$obj"
flags=(-O3 -DNDEBUG -std=c++17 -Iinclude -fPIC)
pin=(env)
case $(uname -s) in
    Darwin)
        c++ "${flags[@]}" -x objective-c++ -fobjc-arc -fobjc-arc-exceptions -c scripts/prefill_trace.cpp -o "$out/trace.o"
        c++ -bundle "$obj" "$out/trace.o" -L"$bin" -lggml-base -Wl,-rpath,"$bin" \
            -framework Foundation -framework IOSurface -o "$bin/libggml-freeane.so"
        ;;
    Linux)
        c++ "${flags[@]}" -shared "$obj" scripts/prefill_trace.cpp src/device.cpp src/h13g_linear.cpp \
            -L"$bin" -lggml-base -Wl,-rpath,"$bin" -pthread -o "$bin/libggml-freeane.so"
        pin=(taskset -c 4-7)
        ;;
    *) exit 2 ;;
esac
unset PREFILL_SPLIT32 PREFILL_PORTS
for mode in cpu native split32; do
    exe="$bin/llama-bench"
    device=(-dev FreeANE -ngl 99)
    if [[ $mode == cpu ]]; then
        device=(-dev none -ngl 0)
        exe="$out/cpu-bin/llama-bench"
    fi
    if [[ $mode == native ]]; then
        mkdir "$out/ports"
        export PREFILL_PORTS="$out/ports"
    fi
    if [[ $mode == split32 ]]; then export PREFILL_SPLIT32=1; fi
    "${pin[@]}" "$exe" -m "$model" -p 512 -n 0 -r 5 -t 4 -fa 1 "${device[@]}" -o json \
        > "$out/$mode.json" 2> "$out/$mode.log"
    unset PREFILL_PORTS
    if [[ $mode == cpu ]]; then
        if grep -Eq 'FreeANE|^TRACE,' "$out/cpu.log"; then exit 1; fi
    else
        echo 'm,n,k,submissions,us' > "$out/$mode.csv"
        grep '^TRACE,' "$out/$mode.log" | cut -d, -f2- >> "$out/$mode.csv"
    fi
done
python3 scripts/prefill_summary.py "$out"
