#!/usr/bin/env bash
# The approved Asahi runners keep object files across clean checkouts.
# Use a job-local compiler launcher, without changing installed tools.
set -euo pipefail
name=ccache-4.14.4-linux-aarch64-musl-static
sha=9d0232495e07dc10ba498b33a3650db339b8970ed022f254af6d8270250be490
dir=$(mktemp -d "$RUNNER_TEMP/freeane-ccache.XXXXXX")
if ! curl -fsSL --retry 2 --max-time 30 \
    "https://github.com/ccache/ccache/releases/download/v4.14.4/$name.tar.gz" -o "$dir/tool.tar.gz"; then
    echo "::warning::ccache download unavailable; continuing with uncached builds"
    exit 0
fi
echo "$sha  $dir/tool.tar.gz" | sha256sum -c -
tar -xzf "$dir/tool.tar.gz" -C "$dir" --strip-components=1 "$name/ccache"
"$dir/ccache" --version
touch "$dir/stats"
{
    echo "CMAKE_C_COMPILER_LAUNCHER=$dir/ccache"
    echo "CMAKE_CXX_COMPILER_LAUNCHER=$dir/ccache"
    echo "CCACHE_DIR=$HOME/.cache/freeane/ccache"
    echo "CCACHE_MAXSIZE=160M"
    echo "CCACHE_COMPILERCHECK=content"
    echo "CCACHE_STATSLOG=$dir/stats"
} >> "$GITHUB_ENV"
