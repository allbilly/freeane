# H13G: FreeANE versus Apple's compiler

This note compares FreeANE's four-task [H13G linear stream](h13g-linear.md) with
the H13 task streams decoded from Apple's compiler in the
[mil-hwx-compiler](https://github.com/joshuaswarren/mil-hwx-compiler) checkout
(`research/h13-td-fields.md`, `plugins/H13`). Both encode the same seven
register blocks in the same order; they differ in how many tasks carry them and
where the weights live.

## Task structure

| Program | Tasks | Task sizes (words) | Notes |
| --- | ---: | --- | --- |
| Apple matvec oracle | 2 | 126 + 157 | preparation `5→3` (configure only), compute `3→4` (matvec and store) |
| Apple `matmul_m64_k256_n1024_ty1` | 3 | 126 + 157 + 126 | second store task for the 64-row case |
| Apple rank-3 linear | 2-17 | 126 + (tasks-1)·157 | one compute task per output tile |
| FreeANE `h13g::linear` | 4 | 126 + 158 + 126 + 126 | input→scratch, weights, bias, L2→output |

FreeANE's matrix task is Apple's compute task plus one word: the extended
header word (`DTID`) that makes it depend on the input task. Apple's two-task
form is `prep: 5 → 3` followed by `compute: 3 → 4`; the legacy single-task
encoder is byte-layout-identical to the compute task alone.

## Register blocks

Both emit the same seven records per task, in this stream order:
`kernel_dma_src` (0x1f800), `common` (0x00000), `tile_dma_src` (0x13800),
`l2` (0x04800), `pe` (0x08800), `ne` (0x0c800), `tile_dma_dst` (0x17800).
Sizes are identical (16, 28, 18, 4, 5, 7 words), and only `kernel_dma_src`
changes size by role (18+12 for the short form, 62 for the long form).
FreeANE repeats the whole set four times; Apple repeats it once per task.

Several words match exactly between the two encoders, for example
`common[7] = 0x5000a021` in the staging task and `ne[1] = 0x00101c00` in the
matrix task.

## Weights

- **Apple** stages the FP16 matrix in `__const__` (`K·N·2` bytes) and reads it
  with `kernel_dma_src`: all 16 engines, equal `K·N·2/16` chunks, with a plane
  permutation (`q = (p%16)·(planes/16) + p/16`). The 16 plane addresses are
  kernel relocations.
- **FreeANE** passes a runtime weight IOSurface through `tile_dma_src`
  (transposed `[K,N]`, zero padded, no permutation) and reuses
  `kernel_dma_src` for activations from scratch with four engines. Bias and
  output are separate tasks.
- `scripts/kernel_dma.cpp` already implements the Apple-style 16-engine,
  weights-in-kernel form as a probe.

## What each side explains for the other

FreeANE's hardware-verified values answer some open fields in the H13 report:
the low header bits (`ExeCycles` and the next task's size in bits 24:16), the
L2 words derived from N and K, the extended header word (`DTID`), the scratch
binding, and the 16 KiB zero constant section it binds for every submission.

The report supplies what FreeANE marks as observed settings: Apple's decoded
register values at the same addresses, the 16-lane weight split, and the
constant-weight permutation.

## Candidate improvements

1. Merge the output task into the matrix task, as Apple's compute task stores
   directly. Removes 126 words and a serial stage; needs a hardware check,
   since the four-stage order is documented as fixed.
2. Fold the bias into the matrix task with an NE immediate or constant tile.
3. Re-test 16 coefficient lanes: the earlier E=8 fault may be a slice
   alignment limit rather than an engine limit.
4. Diff Apple's L2 words across its 36 geometries against FreeANE's derived
   values to resolve the stride semantics.

## Documented MIL programs

These are the MIL forms that run on the macOS ANE path, written down so they
can be compiled on another host later. The macOS backend generates the first
per call and the second for fused FFN plans (`src/macos.mm`).

Matrix multiply, with `cap` in {32, 128, 256, 512}:

```
program(1.3) {
 func main<ios18>(tensor<fp16,[1,1,{cap},{k}]> lhs, tensor<fp16,[1,1,{n},{k}]> rhs) {
 bool tx = const()[name=string("tx"), val=bool(false)];
 bool ty = const()[name=string("ty"), val=bool(true)];
 tensor<fp16,[1,1,{cap},{n}]> product =
   matmul(x=lhs,y=rhs,transpose_x=tx,transpose_y=ty)[name=string("product")];
 } -> (product);
}
```

Fused FFN block (`s` carries the per-row inverse of the input scale):

```
program(1.3) {
 func main<ios18>(tensor<fp16,[1,1,32,{k}]> x, tensor<fp16,[1,1,{n},{k}]> wg,
                  tensor<fp16,[1,1,{n},{k}]> wu, tensor<fp16,[1,1,{dn},{n}]> wd,
                  tensor<fp16,[1,1,32,1]> s) {
 bool tx = const()[name=string("tx"), val=bool(false)];
 bool ty = const()[name=string("ty"), val=bool(true)];
 tensor<fp16,[1,1,32,{n}]> g = matmul(x=x,y=wg,transpose_x=tx,transpose_y=ty)[name=string("g")];
 tensor<fp16,[1,1,32,{n}]> u = matmul(x=x,y=wu,transpose_x=tx,transpose_y=ty)[name=string("u")];
 tensor<fp16,[1,1,32,{n}]> g2 = mul(x=g,y=s)[name=string("g2")];
 tensor<fp16,[1,1,32,{n}]> u2 = mul(x=u,y=s)[name=string("u2")];
 tensor<fp16,[1,1,32,{n}]> sg = sigmoid(x=g2)[name=string("sg")];
 tensor<fp16,[1,1,32,{n}]> a = mul(x=g2,y=sg)[name=string("a")];
 tensor<fp16,[1,1,32,{n}]> b = mul(x=a,y=u2)[name=string("b")];
 tensor<fp16,[1,1,32,{dn}]> out = matmul(x=b,y=wd,transpose_x=tx,transpose_y=ty)[name=string("out")];
 } -> (out);
}
```

The FFN block evaluates in 215.6 us for 32 rows at 576 hidden, about one
matmul dispatch. Two routes compile these on another host:

- Offline on Asahi with `mil-hwx-compiler` (`--target H13 --format hwx`), which
  never calls Apple's compiler.
- On a macOS GitHub Actions runner through Apple's compiler. The e5rt path
  writes its bundle cache to a caller-chosen directory, so the compiled
  artifact can be uploaded without root access.

## Reproduce

`scripts/h13_hwx_dump.sh` compiles one matvec (M=1, K=256, N=256) and one
64-row prefill (M=64, K=256, N=1024) MIL program to H13 HWX with the offline
compiler and prints the decoded task and block tables. It needs a local
`mil-hwx-compiler` checkout with `build/mil-hwxc`, and runs on Linux or macOS
without Apple's compiler:

```sh
make -C ~/mil-hwx-compiler build/mil-hwxc
bash scripts/h13_hwx_dump.sh ~/mil-hwx-compiler
```

The 64-row case decodes to three tasks (126 + 157 + 126 words), matching the
single-row two-task form plus a second store task.

## WIP: merging the store into the matrix task

The 256x256 matvec dump shows Apple can emit a **single** 157-word task for a
whole matvec. Its header carries the drain words (`h[2] = 0x422`,
`h[4] = 0xfff86a`), `h[6] = 0x30009800` (the staging selector pair FreeANE uses
in its input task), and an L2 record that mixes compute and drain fields
(`0x500172` at both positions 1 and 12, plane sizes `0x2030`/`0x2000`). The
destination record is `c1 0 40 40 8000 0 01302031` and NE is
`82 00101c00 0 0 3c00`.

Merging FreeANE's matrix and output tasks means building one descriptor whose
L2 record serves both the accumulate and the drain phase, with the header
carrying source and destination selectors. The local RTL build validates a
candidate without hardware:

```sh
cmake -S . -B build-rtl -DFREEANE_BACKEND=RTL -DFREEANE_RTL_ROOT="$HOME/Apple-Neural-Engine"
cmake --build build-rtl -j4
ctest --test-dir build-rtl -R simulation-RTL --output-on-failure
```

Note that the checked-in RTL instantiates two MAC engines while M1 has 16, so
engine-count changes cannot be validated this way. A 1x1 conv form of the same
MIL does not compile on H13 through `_ANEInMemoryModel` - tested with runtime
and constant weights, including the exact form published for M4/M5 - so the
conv datapath claim does not transfer to M1 through this API. This section is
WIP: no merged encoder is committed yet.
