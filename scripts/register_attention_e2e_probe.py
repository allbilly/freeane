#!/usr/bin/env python3
"""End-to-end Python probe of the register-path input-scaling fix.

Simulates: row-scaled FP16 input -> QKV device output (FP16) -> de-scaled
head copies (undo_bias, V kept s-scaled) -> attention (0.125 QK, softmax,
softmax*V, v_inv_scale merge) vs FP32 host oracle. Offline only.
"""
import numpy as np

D, S = 384, 1500
IDX = ".ci/native-bundle/encoder.idx"
BIN = ".ci/native-bundle/model.bin"

def load():
    ent = {}
    with open(IDX) as f:
        next(f)
        for line in f:
            p = line.split()
            if len(p) >= 4:
                ent[p[0]] = (int(p[1]), int(p[2]), int(p[3]))
    data = open(BIN, "rb").read()
    def mat(key):
        off, n, kind = ent[key]
        assert kind == 1
        return np.frombuffer(data[off:off + 2 * n], dtype=np.float16).reshape(D, D).copy()
    def bias(key):
        off, n, kind = ent[key]
        if kind == 1:
            return np.frombuffer(data[off:off + 2 * n], dtype=np.float16).astype(np.float64)
        return np.frombuffer(data[off:off + 4 * n], dtype=np.float32).astype(np.float64)
    return mat, bias

def row_limit(W):
    bound = np.max(np.sum(np.abs(W.astype(np.float64)), axis=1))
    return min(16384.0, 16384.0 / max(1.0, bound))

def shift_for(peak, limit):
    if peak == 0:
        return 0
    shift = int(np.floor(np.log2(limit))) - int(np.floor(np.log2(peak)))
    if np.ldexp(peak, shift) > limit:
        shift -= 1
    return shift

def attention(Q, K, V):
    scores = 0.125 * (Q @ K.T)
    scores = scores - scores.max(axis=1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=1, keepdims=True)
    return p @ V

def main(scale=1.0):
    mat, bias = load()
    Wq, Wk, Wv = mat("blocks.0.attn.query.weight"), mat("blocks.0.attn.key.weight"), mat("blocks.0.attn.value.weight")
    bq, bv = bias("blocks.0.attn.query.bias"), bias("blocks.0.attn.value.bias")
    limit = min(row_limit(Wq), row_limit(Wk), row_limit(Wv))
    # V per-row rescale (constructor): target L1 2048, exp clamped [-4,12]
    Ws, bs, vinv = Wv.copy(), bv.copy(), np.ones(D)
    for r in range(D):
        l1 = abs(bs[r]) + np.sum(np.abs(Ws[r].astype(np.float64)))
        exp = int(np.floor(np.log2(2048.0 / l1))) if l1 > 0 else 0
        exp = max(-4, min(12, exp))
        s = np.ldexp(1.0, exp)
        vinv[r] = np.ldexp(1.0, -exp)
        bs[r] *= s
        Ws[r] = np.float16(Ws[r].astype(np.float64) * s)
    limit = min(limit, row_limit(Ws))  # rescaled V weights dominate
    rng = np.random.default_rng(1)
    x = (rng.normal(0, 1.0, size=(S, D)) * scale).astype(np.float64)
    # Oracle
    Q0 = x @ Wq.astype(np.float64).T + bq
    K0 = x @ Wk.astype(np.float64).T
    V0 = x @ Wv.astype(np.float64).T + bv
    oracle = attention(Q0, K0, V0)
    # Device simulation
    Qd = np.empty((S, D)); Kd = np.empty((S, D)); Vd = np.empty((S, D))
    Qh = np.empty((S, D)); Kh = np.empty((S, D)); Vh = np.empty((S, D))
    dev_max = 0.0; bad_dev = 0
    for t in range(S):
        shift = shift_for(np.max(np.abs(x[t])), limit)
        factor, inv = np.ldexp(1.0, shift), np.ldexp(1.0, -shift)
        xin = np.float16(x[t] * factor).astype(np.float64)
        dev = []
        for W, b in ((Wq, np.float16(bq)), (Wk, np.zeros(D, dtype=np.float16)), (Ws, np.float16(bs))):
            dev.append(np.float16(xin @ W.astype(np.float64).T + b.astype(np.float64)).astype(np.float64))
        Qd[t], Kd[t], Vd[t] = dev
        dev_max = max(dev_max, max(np.max(np.abs(v)) for v in dev))
        bad_dev += int(np.sum(~np.isfinite(np.concatenate(dev))))
        # undo_bias: v*inv + bias*(1-inv); V uses scaled bias, stays s-scaled
        Qh[t] = np.float16(dev[0] * inv + bq * (1 - inv)).astype(np.float64)
        Kh[t] = np.float16(dev[1] * inv).astype(np.float64)
        Vh[t] = np.float16(dev[2] * inv + bs * (1 - inv)).astype(np.float64)
    merged = attention(np.float16(Qh).astype(np.float64), np.float16(Kh).astype(np.float64),
                       np.float16(Vh).astype(np.float64)) * vinv
    err = merged - oracle
    print(f"limit={limit:.2f} dev_max={dev_max:.2f} bad_dev={bad_dev}")
    print(f"Q err max={np.max(np.abs(Qh-Q0)):.5f} K err max={np.max(np.abs(Kh-K0)):.5f} "
          f"V(s-scaled) err max={np.max(np.abs(Vh - V0*vinv**-1)):.5f}")
    print(f"merged finite={np.all(np.isfinite(merged))} max_abs={np.max(np.abs(merged)):.4f} "
          f"oracle max_abs={np.max(np.abs(oracle)):.4f}")
    print(f"merged NRMSE={np.sqrt(np.mean(err**2))/np.sqrt(np.mean(oracle**2))*100:.4f}% "
          f"max_abs_err={np.max(np.abs(err)):.5f}")
    assert np.all(np.isfinite(merged)), "merged nonfinite"
    assert np.sqrt(np.mean(err**2)) / np.sqrt(np.mean(oracle**2)) < 0.005, "NRMSE >= 0.5%"

if __name__ == "__main__":
    import sys
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
