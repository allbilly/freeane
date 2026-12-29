# ANE driver recovery and baseline gate

Recovery must be established before any register mutation. A failed
submission can wedge the driver (BO mapping held, refusing BO init)
until reload; multi-pass linked TileDMA submissions are decode-only.

This procedure is for Asahi Linux (kernel `7.3.8+`, T8103). It needs
privileged access; on this machine `sudo -n true` returns
`sudo: a password is required`, so sudo steps must be run by the user
with a password. The unbind/bind recovery below was executed and
proven on 2026-12-30 (see `Unbind/bind recovery`); the currently
loaded driver is still the pre-fix build `b240785f…` (drain fix
`6bcf2d0` is committed but not installed).

## Health check (no submission)

```bash
ls -l /dev/accel/                       # expect accel0
cat /sys/class/accel/accel0/device/of_node/compatible
# expect: apple,t8103-ane
# Decode-only chain check (no device open, safe):
build/chain_probe 1
build/reg_probe
```

## Baseline gate (submission, only after health check)

```bash
FREEANE_CHAIN_SUBMIT_CONFIRM=1 build/chain_probe 1 --submit
# Required: `output: 0 bad of 18432` (32 rows x 576). Any bad count or
# ioctl failure stops all mutation work; do not retry until recovered.
```

Record `uname -r`, the FreeANE commit, and the driver commit for every
run. A changed `reg_probe --submit` additionally requires
`FREEANE_REG_BASELINE_OK=1`, attesting this gate passed.

## Reload (sudo required)

Stop ANE clients first, then:

```bash
sudo modprobe -r -i ane
make -j"$(nproc)"            # in ~/ane_driver, against matching headers
sudo make install
sudo modprobe ane
ls -l /dev/accel/
```

`ane_dt` and its overlay intentionally remain until reboot; `-i` skips
removal of its persistent overlay soft dependency. Driver code changes
can be reloaded independently; changing the resource overlay requires a
reboot. Rebuild `.ko` files against the matching kernel headers after a
kernel update.

## Reboot fallback

If `modprobe -r` fails or `/dev/accel/accel0` does not reappear, reboot
and re-run the health check above before any submission. Do not attempt
register mutations, `chain_probe` multi-pass submissions, or
`FREEANE_CHAIN_SUBMIT_CONFIRM` runs while the driver is wedged.

## Unbind/bind recovery (proven once, 2026-12-30)

A wedge sets `wedged` and pins the module (`__module_get`), so
`modprobe -r` fails — but platform unbind/bind works: `remove()` tears
down and reclaims preserved BOs, `probe()` resets `wedged=0`. Proven
once on the chained-head wedge (no reboot; uptime unchanged):

```bash
echo 26bc04000.ane | sudo tee /sys/bus/platform/drivers/ane/unbind
echo 26bc04000.ane | sudo tee /sys/bus/platform/drivers/ane/bind
ls -l /dev/accel/
sudo dmesg | tail -n 30
# expect: "reclaimed 8 wedge-preserved mapping(s)", "[drm] Initialized ane"
FREEANE_CHAIN_SUBMIT_CONFIRM=1 build/chain_probe 1 --submit
# observed: submit 0.069 ms, output: 0 bad of 18432
```

Caveats: unbind/bind revives the device on the **currently loaded**
`.ko` — it does not install a new driver (refcount stays 1, `rmmod`
still fails; a new `.ko` still needs a reboot). One success is not
proof for all fault types; if unbind hangs or the baseline gate fails,
reboot is the fallback.
