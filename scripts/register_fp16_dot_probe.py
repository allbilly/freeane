#!/usr/bin/env python3
"""Offline: QKV device dot in FP16 sequential accumulation vs float64.

Loads real layer-0 weights, row-scales input (limit from rescaled V),
computes device Q/K/V under float64 and FP16-accumulate models, undoes
bias correctly (absolute channel bias), runs attention vs FP32 oracle.
"""
import numpy as np
D, S = 384, 1500
IDX, BIN = ".ci/native-bundle/encoder.idx", ".ci/native-bundle/model.bin"

def load():
    ent = {}
    for line in open(IDX):
        p = line.split()
        if len(p) >= 4:
            ent[p[0]] = (int(p[1]), int(p[2]), int(p[3]))
    data = open(BIN, "rb").read()
    def mat(k):
        off, n, kind = ent[k]
        return np.frombuffer(data[off:off+2*n], dtype=np.float16).reshape(D, D).copy()
    def bias(k):
        off, n, kind = ent[k]
        if kind == 1:
            return np.frombuffer(data[off:off+2*n], dtype=np.float16).astype(np.float64)
        return np.frombuffer(data[off:off+4*n], dtype=np.float32).astype(np.float64)
    return mat, bias

def row_limit(W):
    return min(16384.0, 16384.0 / max(1.0, np.max(np.sum(np.abs(W.astype(np.float64)), axis=1))))

def shift_for(peak, limit):
    if peak == 0:
        return 0
    s = int(np.floor(np.log2(limit))) - int(np.floor(np.log2(peak)))
    return s - 1 if np.ldexp(peak, s) > limit else s

def attention(Q, K, V):
    sc = 0.125 * (Q @ K.T)
    sc -= sc.max(axis=1, keepdims=True)
    p = np.exp(sc); p /= p.sum(axis=1, keepdims=True)
    return p @ V

def fp16_dot(xin, W, b):
    """xin (S,D) FP16 values, W (D,D) FP16: sequential FP16 accumulation."""
    acc = np.zeros((xin.shape[0], D), dtype=np.float16)
    for k in range(D):
        prod = np.float16(xin[:, k:k+1].astype(np.float64) * W[:, k][None, :].astype(np.float64))
        acc = np.float16(acc.astype(np.float64) + prod.astype(np.float64))
    return np.float16(acc.astype(np.float64) + b[None, :].astype(np.float64))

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
    oracle = attention(x @ Wq.astype(np.float64).T + bq, x @ Wk.astype(np.float64).T,
                       x @ Wv.astype(np.float64).T + bv)
    for model in ("float64", "fp16-accum"):
        Qh = np.empty((S, D)); Kh = np.empty((S, D)); Vh = np.empty((S, D))
        for t in range(S):
            shift = shift_for(np.max(np.abs(x[t])), limit)
            factor, inv = np.ldexp(1.0, shift), np.ldexp(1.0, -shift)
            xin = np.float16(x[t] * factor).astype(np.float64)
            if model == "float64":
                dev = [np.float16(xin @ W.astype(np.float64).T + b.astype(np.float64)).astype(np.float64)
                       for W, b in ((Wq, np.float16(bq)), (Wk, np.zeros(D, dtype=np.float16)), (Ws, np.float16(bs)))]
            else:
                dev = [fp16_dot(xin[None, :], W, b)[0].astype(np.float64)
                       for W, b in ((Wq, np.float16(bq)), (Wk, np.zeros(D, dtype=np.float16)), (Ws, np.float16(bs)))]
            Qh[t] = np.float16(dev[0] * inv + bq * (1 - inv)).astype(np.float64)
            Kh[t] = np.float16(dev[1] * inv).astype(np.float64)
            Vh[t] = np.float16(dev[2] * inv + bs * (1 - inv)).astype(np.float64)
        merged = attention(np.float16(Qh).astype(np.float64), np.float16(Kh).astype(np.float64),
                           np.float16(Vh).astype(np.float64)) * vinv
        err = merged - oracle
        print(f"{model}: NRMSE={np.sqrt(np.mean(err**2))/np.sqrt(np.mean(oracle**2))*100:.4f}% "
              f"max_abs_err={np.max(np.abs(err)):.5f} finite={np.all(np.isfinite(merged))}")

if __name__ == "__main__":
    import sys
    for layer in (int(a) for a in sys.argv[1:]) or (0,):
        print(f"--- layer {layer}")
        main(layer)
