#!/usr/bin/env python3
"""Offline: head QK accumulation FP16 variants vs float32, layer 0.

Reuses register_fp16_dot_probe device model (FP16-accum QKV + undo),
then computes per-head (64 channels) QK scores under:
  float32, fp16-accum scale-at-end, fp16-accum scale-per-product.
AV in float32. Reports merged NRMSE vs FP32 oracle.
"""
import numpy as np
from register_fp16_dot_probe import load, row_limit, shift_for, attention, fp16_dot
D, S, H = 384, 1500, 64

def main(v_target=2048.0, safe=16384.0, layer=0):
    mat, bias = load()
    Wq, Wk, Wv = (mat(f"blocks.{layer}.attn.{n}.weight") for n in ("query", "key", "value"))
    bq, bv = bias(f"blocks.{layer}.attn.query.bias"), bias(f"blocks.{layer}.attn.value.bias")
    def rl(W):
        return min(safe, safe / max(1.0, np.max(np.sum(np.abs(W.astype(np.float64)), axis=1))))
    limit = min(rl(Wq), rl(Wk), rl(Wv))
    Ws, bs, vinv = Wv.copy(), bv.copy(), np.ones(D)
    for r in range(D):
        l1 = abs(bs[r]) + np.sum(np.abs(Ws[r].astype(np.float64)))
        exp = max(-4, min(12, int(np.floor(np.log2(v_target/l1))) if l1 > 0 else 0))
        s = np.ldexp(1.0, exp); vinv[r] = np.ldexp(1.0, -exp)
        bs[r] *= s; Ws[r] = np.float16(Ws[r].astype(np.float64) * s)
    limit = min(limit, rl(Ws))
    rng = np.random.default_rng(1)
    if len(sys.argv) > 1 and sys.argv[1] == "quiet":
        # Low-variance residual rows (quiet clip): near-constant rows with
        # small fluctuations; LN epsilon 1e-5 then amplifies tails.
        x = rng.normal(0, 0.01, size=(S, D)) + rng.normal(0, 1.0, size=(S, 1))
    elif len(sys.argv) > 1 and sys.argv[1] == "heavy":
        x = rng.standard_t(3, size=(S, D)) / np.sqrt(3)
    else:
        x = rng.normal(0, 1.0, size=(S, D))
    if len(sys.argv) > 1 and sys.argv[1] in ("ln", "quiet", "heavy"):
        lw = bias(f"blocks.{layer}.attn_ln.weight"); lb = bias(f"blocks.{layer}.attn_ln.bias")
        x = (x - x.mean(axis=1, keepdims=True)) / np.sqrt(x.var(axis=1, keepdims=True) + 1e-5)
        x = x * lw + lb
        print(f"LN input peak={np.max(np.abs(x)):.3f} row-peak mean={np.mean(np.max(np.abs(x), axis=1)):.3f}")
    def per_head(Q, K, V):
        out = np.empty((S, D))
        for h0 in range(0, D, H):
            sc = 0.125 * (Q[:, h0:h0+H] @ K[:, h0:h0+H].T)
            sc -= sc.max(axis=1, keepdims=True)
            p = np.exp(sc); p /= p.sum(axis=1, keepdims=True)
            out[:, h0:h0+H] = p @ V[:, h0:h0+H]
        return out
    oracle = per_head(x @ Wq.astype(np.float64).T + bq, x @ Wk.astype(np.float64).T,
                      x @ Wv.astype(np.float64).T + bv)
    Qh = np.empty((S, D)); Kh = np.empty((S, D)); Vh = np.empty((S, D))
    for t in range(S):
        shift = shift_for(np.max(np.abs(x[t])), limit)
        factor, inv = np.ldexp(1.0, shift), np.ldexp(1.0, -shift)
        xin = np.float16(x[t] * factor).astype(np.float64)
        dev = [fp16_dot(xin[None, :], W, b)[0].astype(np.float64)
               for W, b in ((Wq, np.float16(bq)), (Wk, np.zeros(D, dtype=np.float16)), (Ws, np.float16(bs)))]
        Qh[t] = np.float16(dev[0] * inv + bq * (1 - inv)).astype(np.float64)
        Kh[t] = np.float16(dev[1] * inv).astype(np.float64)
        Vh[t] = np.float16(dev[2] * inv + bs * (1 - inv)).astype(np.float64)
    Qh, Kh, Vh = (np.float16(a).astype(np.float64) for a in (Qh, Kh, Vh))
    for model in ("float32", "fp16-end", "fp16-per-product"):
        merged = np.empty((S, D))
        for h0 in range(0, D, H):
            Q, K, V = Qh[:, h0:h0+H], Kh[:, h0:h0+H], Vh[:, h0:h0+H]
            if model == "float32":
                sc = 0.125 * (Q @ K.T)
            else:
                sc = np.zeros((S, S), dtype=np.float16)
                for c in range(H):
                    prod = np.float16(Q[:, c][:, None] * K[:, c][None, :]) if model == "fp16-end" \
                        else np.float16(0.125 * Q[:, c][:, None] * K[:, c][None, :])
                    sc = np.float16(sc.astype(np.float64) + prod.astype(np.float64))
                if model == "fp16-end":
                    sc = sc.astype(np.float64) * 0.125
                else:
                    sc = sc.astype(np.float64)
            sc -= sc.max(axis=1, keepdims=True)
            p = np.exp(sc); p /= p.sum(axis=1, keepdims=True)
            merged[:, h0:h0+H] = p @ V
        merged *= vinv
        err = merged - oracle
        print(f"{model}: NRMSE={np.sqrt(np.mean(err**2))/np.sqrt(np.mean(oracle**2))*100:.4f}% "
              f"max_abs_err={np.max(np.abs(err)):.5f}")

if __name__ == "__main__":
    import sys
    main(float(sys.argv[2]) if len(sys.argv) > 2 else 2048.0,
         float(sys.argv[3]) if len(sys.argv) > 3 else 16384.0,
         int(sys.argv[4]) if len(sys.argv) > 4 else 0)
