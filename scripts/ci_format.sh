#!/usr/bin/env bash
# Check formatting and shell script syntax across tracked files.
set -euo pipefail
cd "$(dirname "$0")/.."

if git grep -nI -e '[[:blank:]]$' -e '^\(<<<<<<<\|=======\|>>>>>>>\)' -e $'\r'; then
    echo "error: trailing whitespace, conflict marker, or CRLF found" >&2
    exit 1
fi
git ls-files -z '*.sh' | xargs -0 -n1 bash -n --
# Enforce clang-format on changed lines without rewriting legacy sources.
if [[ -n ${FORMAT_BASE:-} && ! $FORMAT_BASE =~ ^0+$ ]]; then
    git clang-format-18 --binary clang-format-18 --diff --extensions c,cpp,h,mm "$FORMAT_BASE" HEAD
fi
echo "format: OK"
