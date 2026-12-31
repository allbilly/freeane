# Agent guidance: ANE wedge handling

This repo targets Asahi Linux M1 (T8103, kernel `7.3.8+`). The ANE
driver can wedge on a failed submission. Follow this file whenever
`/dev/accel/accel0` or a submit failure is involved.

## Wedge detection

- A wedge pins the module. Refcount 1 also persists after successful
  unbind/bind; it alone cannot establish current health.
- `/dev/accel/accel0` being present and decode-only `build/chain_probe 1`
  exiting 0 do **not** prove health — both are true while wedged.
- Health is proven only by the baseline gate:
  `FREEANE_CHAIN_SUBMIT_CONFIRM=1 build/chain_probe 1 --submit`
  → exactly `output: 0 bad of 18432`.

## Rules (hard)

0. **Python first for every ANE submission.** Before any hardware
   submission through C++ (descriptor, KDM, head, or Whisper path),
   verify the same geometry/descriptor in a Python probe first
   (`scripts/*_probe.py`, `scripts/kdm_conv_probe.py`,
   `~/ane/examples/*.py`): printable descriptor, host oracle, dump,
   and a single guarded submission. Python is printable and debuggable;
   do not debug descriptor geometry by editing C++ and re-running
   hardware blind. C++ runs only after the Python probe passes.
1. **No hardware submissions while wedged.** Decode-only probes only.
   Stop on the first fault — never retry a failed submit.
2. **Baseline gate before every hardware experiment.** Any bad count or
   ioctl failure stops all mutation work. Changed `reg_probe --submit`
   additionally requires `FREEANE_REG_BASELINE_OK=1`.
3. **`--chain-head` is hard-disabled** in `scripts/ci_fused.py` (exit 2)
   except via `FREEANE_CHAIN_HEAD_DIAGNOSTIC=1` in
   `scripts/chained-head-capture.sh`, which enforces pre/post `sudo
   dmesg`, a passing baseline gate, and a hybrid `--strict` control
   before exactly one diagnostic attempt.
4. **Do not run `--chain-head` on the old driver.** Build and install
   `8213e57` or later (includes `6bcf2d0`), resolve duplicate modules,
   reboot and require `bash scripts/check-ane-driver.sh` to pass.
   Checking only the SHA of `extra/ane/ane.ko` missed a stale `extra/ane.ko`.
5. `sudo -n true` requires a password on this machine — do not assume
   sudo works non-interactively.

## Recovery without reboot (proven once, 2026-12-30)

`modprobe -r` fails (refcount 1 via `__module_get`), but platform
unbind/bind works: `remove()` reclaims preserved BOs, `probe()`
resets `wedged=0`:

```bash
# confirm nothing holds /dev/accel/accel0 first (sudo fuser)
echo 26bc04000.ane | sudo tee /sys/bus/platform/drivers/ane/unbind
echo 26bc04000.ane | sudo tee /sys/bus/platform/drivers/ane/bind
ls -l /dev/accel/
sudo dmesg | tail -n 30
# expect: "reclaimed N wedge-preserved mapping(s)", "[drm] Initialized ane"
FREEANE_CHAIN_SUBMIT_CONFIRM=1 build/chain_probe 1 --submit
# required: 0 bad of 18432
```

Unbind/bind revives the device on the **currently loaded** `.ko` only.
Installing a new `.ko` still requires a reboot (refcount stays 1).
If unbind hangs or the baseline gate fails, reboot is the fallback.

Full procedure: `docs/ane-recovery.md`. Chained-head ERANGE analysis:
`docs/chained-head-erange.md`. Current state and todos: `todo.md`.
