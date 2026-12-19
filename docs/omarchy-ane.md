# Proposal: support more Linux ANE generations

**Status: proposal.** The verified FreeANE hardware path is base M1 on Linux.
No omarchy-ane userspace code or driver is bundled by this proposal. Keep the
public C interface and the llama.cpp `MUL_MAT` adapter independent of the SoC.

## Why can't we submit the M1 command stream on later chips?

Linux userspace can still call the driver directly. What changes is **what the
driver accepts**. M1's `DRM_ANE_SUBMIT` takes task descriptors and buffer
handles. M2's Linux driver instead exposes a firmware program lifecycle.
Sending the M1 ioctl to the M2 driver is explicitly rejected before execution:

```c
return -ENOTTY; /* ABI 1 SUBMIT is rejected on T6021/M2 */
```

See the [M2 submit handler](https://github.com/joshuaswarren/omarchy-ane/blob/3da7be7410746a8f04b8f7922f12cf1bcda5fc77/ane/t6021/ane_t6021_rtclient_main.c#L2328-L2332)
and the [UAPI definitions](https://github.com/joshuaswarren/omarchy-ane/blob/3da7be7410746a8f04b8f7922f12cf1bcda5fc77/ane/src/uapi/drm/ane_accel.h#L15-L47).
This establishes a driver contract. It does not prove that a later chip is
physically incapable of any lower-level submission mechanism.

Boot also differs. On M1, iBoot preloads the firmware. On M2, the
[omarchy-ane driver starts the ASC firmware from Linux](https://github.com/joshuaswarren/omarchy-ane/blob/3da7be7410746a8f04b8f7922f12cf1bcda5fc77/README.md#firmware).
That boot step is separate from loading a matmul program. Installing firmware
does not add an ABI 1 command interpreter to the M2 driver.

| Family                 | Linux interface                       | What the client supplies                                    |
| ---------------------- | ------------------------------------- | ----------------------------------------------------------- |
| M1 / H13               | ABI 1, `SUBMIT`                       | Task stream, bootstrap and buffer handles                   |
| M2 / H14               | ABI 2, `PROG_LOAD`, `PROC_CREATE`, `EXEC` | Firmware sections, buffer bindings and procedure inputs   |
| M3–M5 / H15–H17        | ABI 3 on supported Aurora nodes       | Family-compatible HWX sections and surfaces                 |
| M6 / H18               | Experimental resident program path    | Separate resident program format and execution interface    |

The [M1 template](../src/linear_template.h) contains a specific instruction
stream. Patching dimensions changes a known H13 matmul. It cannot produce
H14 firmware sections or turn an H15 program into H16 code. Even devices
sharing ABI 3 need the right HWX subtype. On macOS, Apple's compiler and
private framework handle that translation; the Linux kernel interface does
not compile MIL for us.

## What to reuse

Review against pinned omarchy-ane revision
[`3da7be74`](https://github.com/joshuaswarren/omarchy-ane/tree/3da7be7410746a8f04b8f7922f12cf1bcda5fc77).
Its [hardware table](https://github.com/joshuaswarren/omarchy-ane/blob/3da7be7410746a8f04b8f7922f12cf1bcda5fc77/README.md#chip-coverage)
distinguishes packaged M1/M2 support from experimental newer generations.
An upstream FP16 add test establishes neither FreeANE matmul nor model parity.

1. **Discovery.** Use the [device information API](https://github.com/joshuaswarren/omarchy-ane/blob/3da7be7410746a8f04b8f7922f12cf1bcda5fc77/libane/ane.h#L138-L174)
   as a reference. Enumerate `/dev/accel/accel*`, verify the driver and query
   `DRM_IOCTL_VERSION` on the opened node. Check `GET_CAPS` when available.
   Family 13 alone cannot distinguish base M1 from M1 Pro. Also verify the SoC
   and die. For legacy drivers lacking capabilities, retain only the verified
   T8103 path. Reject unknown combinations without sending trial commands.
2. **H13 first.** Replace duplicated ABI definitions with reviewed UAPI
   declarations and retain size checks. Qualify T6000/T6001/T6002 individually.
   Start with one die. Do not broaden the T8103 check based on family alone.
3. **H14 prototype.** In an isolated build, compare against the pinned static
   `libane.a` and [M2 section builder](https://github.com/joshuaswarren/omarchy-ane/blob/3da7be7410746a8f04b8f7922f12cf1bcda5fc77/libane/ane_m2.h).
   Verify section bytes offline against upstream fixtures. Obtain a reproducible,
   redistributable H14 matmul program for the target shape and weight layout.
   `freeane_prepare` would load it and create the procedure, `freeane_run`
   would bind inputs and execute, and teardown would release owned resources.
   A working loader alone cannot generate that program.
4. **Production import.** Once hardware results justify it, vendor only needed
   userspace declarations and helpers under `third_party/omarchy-ane/`.
   Record upstream SHA, paths, hashes, licenses and local edits. Preserve
   copyright and SPDX notices, including the MIT option for dual-licensed UAPI
   files. Review fixture rights separately. Keep kernel modules, firmware and
   device-tree installation outside the library. Require no `libane.so`.
5. **Later families.** Revisit the [ABI 3 loader](https://github.com/joshuaswarren/omarchy-ane/blob/3da7be7410746a8f04b8f7922f12cf1bcda5fc77/libane/ane_v3.h)
   and [H18 resident interface](https://github.com/joshuaswarren/omarchy-ane/blob/3da7be7410746a8f04b8f7922f12cf1bcda5fc77/libane/ane_h18_resident.h)
   separately. No generic compiler or fusion layer is needed for the first PR.

## Acceptance for each new device

- Capture SoC, die, driver revision, ABI, capabilities, firmware and program
  provenance. Test discovery and incompatible program rejection offline.
- Run the prepared-weight tests including padding, 1/32/33-row boundaries,
  weight switching, repeated execution, teardown and reopen. Compare results
  with CPU and verify actual submission counts. Exercise failed loads and
  partial allocations without reusing stale output.
- Test linked and dynamic GGML, F16 and Q8_0, and the pinned SmolLM2 CPU
  comparison. Report every performance trial with host conditions. Preserve
  T8103 coverage. Only advertise shapes proven on the selected backend.
- If platforms support different shapes in one Linux build, revisit the
  device-independent `freeane_supported(n,k)` query before enabling them.
  GGML must know unsupported shapes before graph scheduling. Never silently
  run a claimed ANE operation on CPU.
