#!/usr/bin/env bash
set -euo pipefail
out=${1:?absolute output directory}
bin="$out/bin"
mkdir "$bin"
cp -R .ci/dl/bin/. "$bin/"
obj=$(find .ci/dl -name ggml-freeane.cpp.o -print -quit)
test -f "$obj"
swiftc -O -parse-as-library -emit-library scripts/apple/Product.swift -o "$out/libProduct.dylib"
flags=(-std=c++17 -O3 -Iinclude -Isrc)
runtime=(scripts/apple/runtime.cpp src/matmul.cpp "$out/libProduct.dylib")
c++ "${flags[@]}" -bundle "$obj" "${runtime[@]}" -L"$bin" -lggml-base \
    -Wl,-rpath,"$bin" -o "$bin/libggml-freeane.so"
c++ "${flags[@]}" scripts/ci_matmul.cpp "${runtime[@]}" -o "$bin/public"
c++ "${flags[@]}" scripts/ci_matmul.cpp .ci/prefix/lib/libfreeane.a \
    -framework Foundation -framework IOSurface -o "$bin/private"
