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
before runtime scaling or splitting. Both paths check selected command fields
and process the requested rows.
They do not simulate the full driver or firmware. Submission counts in these
builds count simulated batches. Do not use them for hardware validation or
performance comparisons. Use a separate build directory for each backend.
