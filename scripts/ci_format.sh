#!/usr/bin/env bash
# Check formatting and shell script syntax across tracked files.
set -euo pipefail
cd "$(dirname "$0")/.."

# Raw capture artifacts (dmesg .txt, .patch files) carry inherent
# trailing whitespace; scope the whitespace/conflict check to source.
if git grep -nI -e '[[:blank:]]$' -e '^\(<<<<<<<\|=======\|>>>>>>>\)' -e $'\r' -- . ':!*.patch' ':!docs/results/'; then
    echo "error: trailing whitespace, conflict marker, or CRLF found" >&2
    exit 1
fi
git ls-files -z '*.sh' | xargs -0 -r -n1 bash -n --
formatter=$(command -v clang-format-18 || command -v clang-format || true)
if [ -n "$formatter" ]; then
    echo "format: checking with $formatter (informational)"
    git ls-files -z '*.c' '*.cpp' '*.h' | xargs -0 -r "$formatter" --dry-run || true
fi
echo "format: OK"
