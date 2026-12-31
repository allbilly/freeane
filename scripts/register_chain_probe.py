#!/usr/bin/env python3
"""Offline: two consecutive register-attention layers (2 -> host FFN -> 3)
vs host chain. FP16-accum QKV + FP16 head QK per register layer,
host FF32 FFN between. Per-head oracle. Tests whether layer 2+3
register errors compound above 0.5% where isolated layers do not.
"""
import numpy as np
from register_fp16_dot_probe import load, row_limit, shift_for, fp16_dot
D, S, H = 384, 1500, 64

def per_head(Q, K, V):
    out = np.empty((S, D))
    for h0 in range(0, D, H):
        sc = 0.125 * (Q[:, h0:h0+H] @ K[:, h0:h0+H].T)
        sc -= sc.max(axis=1, keepdims=True)
        p = np.exp(sc); p /= p.sum(axis=1, keepdims=True)
        out[:, h0:h0+H] = p @ V[:, h0:h0+H]
    return out

def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.79788456 * x * (1 + 0.044715 * x * x)))

def register_attn(x, layer, mode, out_mode="host"):
    mat, bias = load()
    Wq, Wk, Wv = (mat(f"blocks.{layer}.attn.{n}.weight") for n in ("query", "key", "value"))
    bq, bv = bias(f"blocks.{layer}.attn.query.bias"), bias(f"blocks.{layer}.attn.value.bias")
    ow, ob = mat(f"blocks.{layer}.attn.out.weight"), bias(f"blocks.{layer}.attn.out.bias")
    limit = min(row_limit(Wq), row_limit(Wk), row_limit(Wv))
    Ws, bs, vinv = Wv.copy(), bv.copy(), np.ones(D)
    for r in range(D):
        l1 = abs(bs[r]) + np.sum(np.abs(Ws[r].astype(np.float64)))
        exp = max(-4, min(12, int(np.floor(np.log2(2048.0/l1))) if l1 > 0 else 0))
        s = np.ldexp(1.0, exp); vinv[r] = np.ldexp(1.0, -exp)
        bs[r] *= s; Ws[r] = np.float16(Ws[r].astype(np.float64) * s)
    limit = min(limit, row_limit(Ws))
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
    if mode == "register":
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
        merged = per_head(x @ Wq.astype(np.float64).T + bq, x @ Wk.astype(np.float64).T,
                          x @ Wv.astype(np.float64).T + bv)
    if out_mode == "fp16":
        limit = row_limit(ow)
        out = np.empty((S, D))
        for t in range(S):
            shift = shift_for(np.max(np.abs(merged[t])), limit)
            factor, inv = np.ldexp(1.0, shift), np.ldexp(1.0, -shift)
            xin = np.float16(merged[t] * factor).astype(np.float64)
            out[t] = fp16_dot(xin[None, :], ow, np.zeros(D, dtype=np.float16))[0].astype(np.float64) * inv + ob
        return out
    return merged @ ow.astype(np.float64).T + ob

def load_rect(key, rows, cols):
    ent = {}
    for line in open(".ci/native-bundle/encoder.idx"):
        p = line.split()
        if len(p) >= 4:
            ent[p[0]] = (int(p[1]), int(p[2]), int(p[3]))
    data = open(".ci/native-bundle/model.bin", "rb").read()
    off, n, kind = ent[key]
    assert kind == 1 and n == rows * cols
    return np.frombuffer(data[off:off + 2 * n], dtype=np.float16).reshape(rows, cols).copy()

def host_ffn(x, layer, mat, bias):
    lw, lb = bias(f"blocks.{layer}.mlp_ln.weight"), bias(f"blocks.{layer}.mlp_ln.bias")
    n = (x - x.mean(axis=1, keepdims=True)) / np.sqrt(x.var(axis=1, keepdims=True) + 1e-5)
    n = n * lw + lb
    up, ub = load_rect(f"blocks.{layer}.mlp.0.weight", 4 * D, D), bias(f"blocks.{layer}.mlp.0.bias")
    down, db = load_rect(f"blocks.{layer}.mlp.2.weight", D, 4 * D), bias(f"blocks.{layer}.mlp.2.bias")
    return x + gelu(n @ up.astype(np.float64).T + ub) @ down.astype(np.float64).T + db

def ln_norm(x, layer, bias):
    lw, lb = bias(f"blocks.{layer}.attn_ln.weight"), bias(f"blocks.{layer}.attn_ln.bias")
    return (x - x.mean(axis=1, keepdims=True)) / np.sqrt(x.var(axis=1, keepdims=True) + 1e-5) * lw + lb

def main(mode):
    mat, bias = load()
    rng = np.random.default_rng(1)
    if mode == "quiet":
        x = rng.normal(0, 0.01, size=(S, D)) + rng.normal(0, 1.0, size=(S, 1))
    elif mode == "heavy":
        x = rng.standard_t(3, size=(S, D)) / np.sqrt(3)
    else:
        x = rng.normal(0, 1.0, size=(S, D))
    x = ln_norm(x, 1, bias)
    # Chain: layers 1,2,3 register (hybrid's register layers) vs host
    reg = x; host = x
    for layer in (1, 2, 3):
        reg = register_attn(reg, layer, "register") + reg
        host = register_attn(host, layer, "host") + host
        if layer < 3:
            reg = host_ffn(reg, layer, mat, bias)
            host = host_ffn(host, layer, mat, bias)
            reg = ln_norm(reg, layer + 1, bias)
            host = ln_norm(host, layer + 1, bias)
    reg = host_ffn(reg, 3, mat, bias)
    host = host_ffn(host, 3, mat, bias)
    lw, lb = bias("ln_post.weight"), bias("ln_post.bias")
    reg = (reg - reg.mean(axis=1, keepdims=True)) / np.sqrt(reg.var(axis=1, keepdims=True) + 1e-5) * lw + lb
    host = (host - host.mean(axis=1, keepdims=True)) / np.sqrt(host.var(axis=1, keepdims=True) + 1e-5) * lw + lb
    err = reg - host
    print(f"{mode}: chain 1-3 encoder NRMSE={np.sqrt(np.mean(err**2))/np.sqrt(np.mean(host**2))*100:.4f}% "
          f"max_abs_err={np.max(np.abs(err)):.5f}")

if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "ln")
