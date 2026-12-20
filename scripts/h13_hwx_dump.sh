#!/usr/bin/env bash
# Dump Apple-format H13 HWX for one matvec (M=1) and one prefill (M=64) MIL
# program using the offline mil-hwx-compiler. No Apple compiler is involved.
set -euo pipefail
compiler=${1:?usage: h13_hwx_dump.sh PATH_TO_mil-hwx-compiler [OUT_DIR]}
out=${2:-.ci/h13-hwx}
bin="$compiler/build/mil-hwxc"
decoder="$compiler/research/inspect_hwx.py"
test -x "$bin"
mkdir -p "$out/model" "$out/out"

python3 - "$out/model/weights.bin" <<'PY'
import random, struct, sys
rng = random.Random(7)
weights = b"".join(struct.pack("<e", rng.uniform(-1, 1)) for _ in range(1024 * 256))
header = bytearray(128)
struct.pack_into("<IIQQ", header, 64, 0xDEADBEEF, 1, len(weights), 128)
open(sys.argv[1], "wb").write(bytes(header) + weights)
PY

write_mil() { # rows cols reduction
    cat > "$out/$1.mil" <<EOF
program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [$2, $4]> x) {
    bool f = const()[name = string("f"), val = bool(false)];
    bool ty = const()[name = string("ty"), val = bool(true)];
    tensor<fp16, [$3, $4]> w = const()[name = string("w"), val = tensor<fp16, [$3, $4]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, [$2, $3]> product = matmul(transpose_x = f, transpose_y = ty, x = x, y = w)[name = string("product")];
  } -> (product);
}
EOF
}
write_mil decode 1 256 256
write_mil prefill 64 1024 256

for name in decode prefill; do
    mkdir -p "$out/$name"
    "$bin" --mil "$out/$name.mil" --model-root "$out/model" \
        --target H13 --format hwx --output "$out/$name"
    echo "== $name =="
    python3 "$decoder" "$out/$name/program-0.hwx" | grep -E 'h13_task|h13_block|h13_tasks|h13_anec_content'
done
