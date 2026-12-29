#!/bin/bash
# Read-only check: never open accel0 or load a module.
set -euo pipefail
cd "$(dirname "$0")/.."
expected="$PWD/.ci/ane-driver/ane.ko"
selected=$(modinfo -n ane)
live=/sys/module/ane/notes/.note.gnu.build-id
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf 'Built: %s\nSelected: %s\n' "$expected" "$selected"
sha256sum "$expected" "$selected"
objcopy --dump-section .note.gnu.build-id="$tmp/id" "$expected" /dev/null
test -s "$tmp/id"
if ! cmp -s "$tmp/id" "$live"; then
    echo "Loaded ANE build ID differs from the build or is unreadable. Stop." >&2
    exit 1
fi
if ! cmp -s "$expected" "$selected"; then
    echo "modinfo selects a different ANE module. Stop." >&2
    exit 1
fi
# The refusal string alone also appears in old debug-only builds.
if ! git -C "$HOME/ane_driver" merge-base --is-ancestor 8213e57 HEAD ||
   ! cmp -s "$HOME/ane_driver/ane_dart.c" .ci/ane-driver/ane_dart.c ||
   ! grep -aFq 'fault drain refused at %#llx: %d stage=' "$expected"; then
    echo "Rebuild the diagnostic driver with scripts/repair-ane-driver.sh. Stop." >&2
    exit 1
fi
echo "Loaded build ID matches the selected and built ANE module."
