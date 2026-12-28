# Development simulations

The default `FREEANE_BACKEND=HW` uses the physical device. Two explicit
development builds reuse the Linux weight packing, register encoder and row
scaling without opening an accelerator. Neither simulator is installed.

```sh
cmake -S . -B build/oracle -DFREEANE_BACKEND=ORACLE -DFREEANE_RAW_PROBES=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/oracle -j4
ctest --test-dir build/oracle --output-on-failure
```

`ORACLE` models the M1 fixed-point product and rounding rules in C++.
`RTL` runs a Verilated linear engine. It requires Verilator and a separate
Apple-Neural-Engine tree with `rtl/core/*.sv` and the
`rtl/freeane/linear_engine.sv` wrapper. Check for the wrapper before building;
it was a local addition to the tree based on `0bae7b2`, not part of that commit.

```sh
cmake -S . -B build/rtl -DFREEANE_BACKEND=RTL -DCMAKE_BUILD_TYPE=Release \
  -DFREEANE_RAW_PROBES=ON \
  -DFREEANE_RTL_ROOT="$HOME/Apple-Neural-Engine"
cmake --build build/rtl -j4
ctest --test-dir build/rtl --output-on-failure
```

The RTL build uses the external `FREEANE_LINEAR` MAC and accumulator with
FreeANE's [M1 readout](../rtl/m2_to_fp16.sv) in place of the generic M2
converter. Raw probes check the [signed boundary and cancellation cases](m1-boundaries.md)
before runtime scaling or splitting.

Both paths decode the command stream before running a row. The decoder follows
the task links, checks packet structure and register blocks, and requires the
row count, N and K to agree across the input, matrix, bias and output stages.
It also checks that the coefficient DMA slices cover exactly the activation
bytes. The engine is then driven by the geometry read from the command rather
than by caller arguments alone. A command may contain several linked passes;
[`test-h13g-model`](../tests/h13g_model.cpp) checks a two-pass stream and
rejects broken links, mismatched geometry, bad coefficient splits, truncation
and a missing end of network. See [`h13g_model.cpp`](../src/h13g_model.cpp).

With testing enabled, `build/chain_probe 16` decodes 16 linked passes
(64 tasks) without opening a device. Only an Asahi Linux `HW` build accepts
`build/chain_probe 2 --submit`. This experimental command can time out and
require a driver reload. Run it manually on an idle base M1. Each pass reuses
the same buffers, so a correct final output alone cannot prove every pass ran.

Submission is gated behind `FREEANE_CHAIN_SUBMIT_CONFIRM=1` and refuses
otherwise. A failed submit wedges the driver (`ane: wedged: preserving bo
mapping`, `refusing bo init`) until a reload or reboot; no user process holds
the device, so `modprobe -r ane` reports the module in use. Prevention:
decode-only for register experiments, one submit attempt per fresh boot,
stop at the first failure, keep no other ANE clients running, and have a
driver reload (`sudo modprobe -r ane; sudo modprobe ane`) or reboot ready
before any `--submit`.

They do not simulate the full driver or firmware. Submission counts in these
builds count simulated batches. Do not use them for hardware validation or
performance comparisons. Use a separate build directory for each backend.
