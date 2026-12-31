#!/usr/bin/env python3
"""Offline: magnitude-split QKV device passes vs channel-halves, layer 0.

Per row, channels sorted by |x| descending; top half in pass 1, rest
in pass 2. FP16 sequential accumulation per pass, raw device outputs
summed in float64, undo once with n=2 bias correction. Per-head oracle.
"""
import numpy as np
from register_fp16_dot_probe import load, row_limit, shift_for, fp16_dot
from register_splitk_probe import fp16_block_dot
D, S, H = 384, 1500, 64

def per_head(Q, K, V):
    out = np.empty((S, D))
    for h0 in range(0, D, H):
        sc = 0.125 * (Q[:, h0:h0+H] @ K[:, h0:h0+H].T)
        sc -= sc.max(axis=1, keepdims=True)
        p = np.exp(sc); p /= p.sum(axis=1, keepdims=True)
        out[:, h0:h0+H] = p @ V[:, h0:h0+H]
    return out

def main(layer=0):
    mat, bias = load()
    Wq, Wk, Wv = (mat(f"blocks.{layer}.attn.{n}.weight") for n in ("query", "key", "value"))
    bq, bv = bias(f"blocks.{layer}.attn.query.bias"), bias(f"blocks.{layer}.attn.value.bias")
    limit = min(row_limit(Wq), row_limit(Wk), row_limit(Wv))
    Ws, bs, vinv = Wv.copy(), bv.copy(), np.ones(D)
    for r in range(D):
        l1 = abs(bs[r]) + np.sum(np.abs(Ws[r].astype(np.float64)))
        exp = max(-4, min(12, int(np.floor(np.log2(2048.0/l1))) if l1 > 0 else 0))
        s = np.ldexp(1.0, exp); vinv[r] = np.ldexp(1.0, -exp)
        bs[r] *= s; Ws[r] = np.float16(Ws[r].astype(np.float64) * s)
    limit = min(limit, row_limit(Ws))
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1.0, size=(S, D))
    lw = bias(f"blocks.{layer}.attn_ln.weight"); lb = bias(f"blocks.{layer}.attn_ln.bias")
    x = (x - x.mean(axis=1, keepdims=True)) / np.sqrt(x.var(axis=1, keepdims=True) + 1e-5)
    x = x * lw + lb
    oracle = per_head(x @ Wq.astype(np.float64).T + bq, x @ Wk.astype(np.float64).T,
                      x @ Wv.astype(np.float64).T + bv)
    for mode in ("single", "halves", "mag", "mag_fp16head", "mag_blocked"):
        Qh = np.empty((S, D)); Kh = np.empty((S, D)); Vh = np.empty((S, D))
        for t in range(S):
            shift = shift_for(np.max(np.abs(x[t])), limit)
            factor, inv = np.ldexp(1.0, shift), np.ldexp(1.0, -shift)
            xin_full = np.float16(x[t] * factor).astype(np.float64)
            if mode == "single":
                groups = [(0, D)]
            elif mode == "halves":
                groups = [(0, D//2), (D//2, D)]
            elif mode in ("mag_fp16head", "mag_blocked"):
                order = np.argsort(-np.abs(x[t]))
                groups = [order[:D//2], order[D//2:]]
            else:
                order = np.argsort(-np.abs(x[t]))
                groups = [order[:D//2], order[D//2:]]
            devs = []
            for W, b in ((Wq, np.float16(bq)), (Wk, np.zeros(D, dtype=np.float16)), (Ws, np.float16(bs))):
                total = np.zeros(D, dtype=np.float64)
                for g in groups:
                    if isinstance(g, tuple):
                        xin = np.zeros(D); xin[g[0]:g[1]] = xin_full[g[0]:g[1]]
                    else:
                        xin = np.zeros(D); xin[g] = xin_full[g]
                    total += (fp16_block_dot(xin[None, :], W, b)[0] if mode == "mag_blocked"
                              else fp16_dot(xin[None, :], W, b)[0]).astype(np.float64)
                devs.append(total)
            n = len(groups)
            Qh[t] = np.float16(devs[0] * inv + bq * (1 - n * inv)).astype(np.float64)
            Kh[t] = np.float16(devs[1] * inv).astype(np.float64)
            Vh[t] = np.float16(devs[2] * inv + bs * (1 - n * inv)).astype(np.float64)
        Qh, Kh, Vh = (np.float16(a).astype(np.float64) for a in (Qh, Kh, Vh))
        if mode in ("mag_fp16head", "mag_blocked"):
            merged = np.empty((S, D))
            for h0 in range(0, D, H):
                sc = np.zeros((S, S), dtype=np.float64)
                for base in range(0, H, 8):
                    part = np.zeros((S, S), dtype=np.float64)
                    for c in range(base, min(base + 8, H)):
                        part += Qh[:, h0+c][:, None] * Kh[:, h0+c][None, :]
                    sc = np.float16(sc + np.float16(part).astype(np.float64)).astype(np.float64)
                sc = np.float16(sc).astype(np.float64) * 0.125
                sc -= sc.max(axis=1, keepdims=True)
                p = np.exp(sc); p /= p.sum(axis=1, keepdims=True)
                merged[:, h0:h0+H] = p @ Vh[:, h0:h0+H]
            merged *= vinv
        else:
            merged = per_head(Qh, Kh, Vh) * vinv
        err = merged - oracle
        print(f"layer {layer} {mode}: NRMSE={np.sqrt(np.mean(err**2))/np.sqrt(np.mean(oracle**2))*100:.4f}% "
              f"max_abs_err={np.max(np.abs(err)):.5f}")

if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
