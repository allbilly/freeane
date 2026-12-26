# FreeANE iPhone research app

Target: iPhone 15 (A16), arm64 iOS 18+, pending device validation.
On iPhone SE 2 (`iPhone12,8`, A13), iOS 18.0's `ANECompilerService`
reported `MIL is only supported for H13+ ANE architectures.` The app and
runtime skip this device before compilation. This restriction applies to
the private MIL path; it does not imply that the phone has no ANE.

This uses Apple's private AppleNeuralEngine
compiler and runtime, IOSurface, and the system driver. No custom iPhone
driver or firmware is involved. Private APIs can change, return permission
errors, or be unavailable. Use development signing on a research device only.
Do not submit this app to the App Store.

## Build and run

Use full Xcode with the iPhoneOS SDK, CMake 3.24+, and the matching
`allbilly/llama.cpp` branch `freeane-fea/ios` at
`2653187ddeb72b8e0ff96258db8cc3860b1ee272`. The adapter uses `vm_region_64`
because the iPhone SDK rejects `<mach/mach_vm.h>`.

```sh
BUNDLE_ID=your.unique.bundle.id bash ios/build.sh ~/llama-freeane-ios
open .ci/phone/FreeANEPhone.xcodeproj
```

The script verifies an unsigned Release build. In Xcode select the
FreeANEPhone target, enable automatic signing, choose your development team,
select the connected phone with Developer Mode enabled, and run the
FreeANEPhone scheme. Use Release for timings. No private entitlements are
requested. A successful build does not establish runtime access.

1. Tap **FP16 matmul**. Check all 32×576 outputs and at least one submission.
2. Tap **GGML MUL_MAT**. Check the same projection through the linked GGML backend.
3. In Finder Files, transfer the existing `SmolLM2-135M-Instruct-F16.gguf`
   from the hardware CI cache into FreeANEPhone's Documents folder.
   Tap **SmolLM2 CPU vs ANE**. The app verifies the CI SHA-256, loads one
   model at a time, and compares eight greedy token IDs. The CPU pass disables
   FreeANE placement and requires zero submissions. The ANE pass requires
   at least 203 submissions (29 complete layers × 7 projections). The last
   layer can prune to one token. Single-row decode stays on CPU.

Keep the phone unlocked and the app foregrounded. Record OS build, device,
submission count, tokens and Xcode logs for each test. Stop after any error.
Monitor memory pressure on the SE 2. The test excludes Metal, quantization,
and exhaustive operator sweeps.

## Storage precautions

The iOS runtime allows only four SmolLM2 `(N,K)` pairs and one 32-row tier.
Weights are runtime inputs, so changing layers does not produce new MIL.
Compilation requires 4 GiB available and reserves one of 24 attempts in
`Library/freeane-attempts` before each compile, including failed attempts.
The app removes its own staging directories during normal teardown.
The OS compiler cache is outside the app's control; these limits cannot
guarantee a byte cap or reclaim OS files. Do not automate retries, erase
the ledger, or reinstall to reset it. Check device storage between trials.

## Credit

[ngxson's llama.cpp PR #31969](https://github.com/ggml-org/llama.cpp/pull/31969)
and its [runtime source](https://github.com/ggml-org/llama.cpp/blob/a45d7d2e0bf74fb825d02eed1a6fd5d7c0f2f812/ggml/src/ggml-ane/ggml-ane-runtime.m)
informed the iOS SDK header choice, private runtime approach and compile
storage precautions. That PR credits [maderix/ANE](https://github.com/maderix/ANE).
The implementation here adapts FreeANE's existing macOS runtime. PR results
on the SE 3 do not establish compatibility or performance on either target.
