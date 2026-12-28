# Whisper dispatch compatibility

The existing [whisper.cpp PR 3905](https://github.com/ggml-org/whisper.cpp/pull/3905)
loader resolves five synchronous program symbols from `ANEFORGE_DYLIB`.
FreeANE implements those calls for Whisper only, with complete FP16 ports.
It does not need ANEForge installed at inference. Use stock whisper.cpp on
macOS. On ARM64 Linux apply `scripts/whisper-linux.patch` to enable the
same runtime loader and link libdl. This patch targets `c331e9ca`, and
does not introduce FreeANE-specific source dependencies.

| Library | macOS | Base M1 Asahi |
|---|---|---|
| `freeane-whisper` | Complete weighted MIL compiled by Apple | One native submission of an HWX-derived replay plan |
| `freeane-whisper-native` | FreeANE MIL linear kernels + host | Independently generated H13G register packets + host |

Neither library runs the decoder. Use only trusted matching model and
bundle pairs. The stock loader cannot tell the library the decoder model
dimensions, and ignores the dispatch return codes after initialization.
An incorrect bundle can overrun the caller's output allocation. Do not use
reduced audio contexts or pass arbitrary bundles. Inspect completion counts.
The tested inputs are 80 mel channels and 3000 frames. Models supported by
geometry: tiny, base and small. Small was not tested here.

## No HWX or external ANE source

The native library uses the existing linear generator for both convolution
window projections, packed QKV, attention output and FFN projections. Host
code runs attention in 100-query tiles, LayerNorm, GELU and residuals. This
requires many hardware submissions. It does not generate a single fused
transformer command stream. On Linux install OpenBLAS development files
and use an M1 Asahi machine with the ANE driver. Python and NumPy are only
needed to create the index and run the validation scripts.

```sh
git clone https://github.com/ggml-org/whisper.cpp .ci/whisper
git -C .ci/whisper checkout c331e9ca30b539cb5104150cabd654b6d6cd011c
ext=dylib
if [ "$(uname)" = Linux ]; then
    git -C .ci/whisper apply "$PWD/scripts/whisper-linux.patch"
    ext=so
fi
cmake -S . -B .ci/runtime -DCMAKE_BUILD_TYPE=Release -DFREEANE_WHISPER_NATIVE=ON
cmake --build .ci/runtime -j4
cmake -S .ci/whisper -B .ci/cli -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
cmake --build .ci/cli --target whisper-cli -j4
python3 scripts/prepare_native.py "$MODEL" .ci/native-bundle
export ANEFORGE_ENCODER="$PWD/.ci/native-bundle"
export ANEFORGE_DYLIB="$PWD/.ci/runtime/libfreeane-whisper-native.$ext"
.ci/runtime/test-dispatch "$ANEFORGE_DYLIB" "$ANEFORGE_ENCODER"
.ci/cli/bin/whisper-cli -ng -t 4 -l en -m "$MODEL" -f .ci/whisper/samples/jfk.wav
```

`MODEL` must point to the original unquantized F16 GGML checkpoint. The
index references its bytes through a symlink. Recreate the directory after
changing models. No additional copy of the checkpoint is made.

## Full encoder and benchmarks

`bash scripts/build_fused.sh .ci/whisper dispatch` builds both libraries
and an unmodified macOS CLI and benchmark driver. On Linux this additionally
requires the external `ane/whisper` replay source (`FREEANE_ASAHI_SOURCE`,
default `$HOME/ane/whisper`, revision `6d69a20`). Check its distribution
terms separately. For the macOS full graph use the matching channels-first
MIL bundle described in [the reference integration](whisper-fused.md).
For Linux prepare the corresponding pinned multilingual checkpoint as follows:

```sh
PYTHONPATH="$HOME/ane" python3 -m whisper.pr_encoder_replay prepare \
    --checkpoint "$MODEL" --kernels "$HOME/ane/whisper/kernels/pr3905/base" \
    --output .ci/replay-base
python3 scripts/prepare_replay.py .ci/replay-base
```

Match the kernel size to the checkpoint. Verify the native fixtures as
described in `ane/whisper/docs/pr3905-packing.md` before hardware use.
`prepare_replay.py` checks payload hashes, writes the port descriptor and
links the original position payload. The loader passes a `model.mil` path
as an ABI convention; the Linux runtime reads the replay directory.

```sh
export ANEFORGE_DYLIB="$PWD/.ci/fused-install/lib/libfreeane-whisper.$ext"
export ANEFORGE_ENCODER="$BUNDLE"
.ci/fused-w/bin/whisper-cli -ng -t 4 -l en -m "$MODEL" -f .ci/whisper/samples/jfk.wav
python3 scripts/ci_fused.py --binary .ci/fused-w/bin/fused-bench \
    --audio .ci/whisper/samples/jfk.wav --model "$MODEL" --encoder "$BUNDLE" \
    --dispatch "$ANEFORGE_DYLIB" --strict
```

On Mac add `--blas .ci/fused-plugins/bin/libggml-blas.so` for an Accelerate
control, and `--aneforge /path/to/libane_e5rt_dispatch.dylib` to compare
the same graph. For native validation use `--native`, the native library
and index directory instead. The manual hardware workflow runs both gates
and preserves failure status. On macOS provision `~/.local/share/freeane/base.en`
and on Linux `~/.local/share/freeane/base` as described above.

### M1 macOS validation

Four threads, greedy JFK 11 seconds, two rounds in reverse order with two
warmups and five measurements each. Median `whisper_full` time excluding
initialization. CPU + BLAS controls were measured separately for each pair.

| Model | Full FreeANE | ANEForge | Native FreeANE | Native CPU control |
|---|---:|---:|---:|---:|
| tiny.en | 71.95 ms | 71.95 ms | 277.50 ms | 201.09 ms |
| base.en | 122.75 ms | 123.00 ms | 521.69 ms | 341.44 ms |

Full graph and ANEForge raw logits matched bit for bit. Both failed the
0.5% numerical gate relative to CPU (3.0579% and 1.9127%). Native passed
on JFK, the 5-second prefix and a repeated clip (max 0.2798% on 80 vectors
and 0.2140% on 82 vectors). These variants do not establish broader WER.
No physical Asahi performance or accuracy result is claimed.
