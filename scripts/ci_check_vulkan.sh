#!/usr/bin/env bash
set -euo pipefail

# Use the same CMake discovery as ggml-vulkan, without cached runner paths.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.22)
project(check_vulkan LANGUAGES CXX)
find_package(Vulkan REQUIRED)
find_program(GLSLC glslc HINTS "$ENV{VULKAN_SDK}/bin" REQUIRED)
EOF
if ! cmake -S "$tmp" -B "$tmp/build"; then
    echo "::error::Vulkan preflight failed. Check CMake and the C++ compiler. On Fedora install: sudo dnf install vulkan-loader-devel vulkan-headers glslc" >&2
    exit 1
fi
