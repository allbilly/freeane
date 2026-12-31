#!/usr/bin/env python3
"""Offline: out-projection FP16-accum vs host FP32 dot, per layer.

Register attention (FP16-accum QKV + FP16 head QK) with out_mode
host vs fp16, residual added. Per-head oracle via host attention.
"""
import numpy as np
from register_fp16_dot_probe import load
from register_chain_probe import register_attn, ln_norm
D, S = 384, 1500

def main(layer, mode):
    mat, bias = load()
    rng = np.random.default_rng(1)
    if mode == "quiet":
        x = rng.normal(0, 0.01, size=(S, D)) + rng.normal(0, 1.0, size=(S, 1))
    elif mode == "heavy":
        x = rng.standard_t(3, size=(S, D)) / np.sqrt(3)
    else:
        x = rng.normal(0, 1.0, size=(S, D))
    x = ln_norm(x, layer, bias)
    host = register_attn(x, layer, "host", "host") + x
    for out_mode in ("host", "fp16"):
        reg = register_attn(x, layer, "register", out_mode) + x
        err = reg - host
        print(f"layer {layer} {mode} out={out_mode}: NRMSE={np.sqrt(np.mean(err**2))/np.sqrt(np.mean(host**2))*100:.4f}% "
              f"max_abs_err={np.max(np.abs(err)):.5f}")

if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0,
         sys.argv[2] if len(sys.argv) > 2 else "ln")
