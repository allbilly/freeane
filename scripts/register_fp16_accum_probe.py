#!/usr/bin/env python3
"""Offline FP16-accumulation probe for the Whisper register-path failure.

No hardware submission. Models the device arithmetic that
scripts/register_attention_e2e_probe.py deliberately omits (it uses
float64 accumulation + a single FP16 cast):

* QKV: sequential FP16 accumulation and blocked partial sums (block sizes
  8/16/24/32/64; 24 = 384/16 engines) instead of float64.
* Head QK: FP16 accumulation with the 0.125 scale (h13g_segments.cpp
  head-tile loop, scale word 0x3000 = float16 0.125), either scaled per
  product or accumulated unscaled and scaled at the end.
* Device bias handling under the *unchanged* de-scaled head-copy undo
  from src/whisper_h13g.inc RegisterAttention::run:

      undo_bias(v, row, bias) = fp16(float(v)*inv + bias*(1-inv))

  The C++ pack_slice() stores bias as a single FP16 value, i.e. the
  unscaled variant. The scaled variant adds fp16(bias * input_factor)
  on the device. Both are tested against the same undo, so a scaled
  device bias is expected to leave a bias*(1-inv) residue.

Softmax and softmax*V stay in float64 throughout, as in the e2e probe,
so the QK stage isolates QK accumulation only. Real layer-0 weights.
"""
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
np.seterr(all="ignore")

D, S = 384, 1500
IDX = ".ci/native-bundle/encoder.idx"
BIN = ".ci/native-bundle/model.bin"
H = 64
NHEADS = D // H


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


def fp16(a):
    return np.asarray(a, dtype=np.float64).astype(np.float16)


def attention_f64(Q, K, V):
    scores = 0.125 * (Q @ K.T)
    scores = scores - scores.max(axis=1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=1, keepdims=True)
    return p @ V


def qkv_device(xin, W, b_fp16, factor, kind, block, bias_scaled):
    """xin: (S,D) FP16; W: (D,D) FP16 row-major; b_fp16: (D,) FP16.

    kind 'f64': float64 accumulation, one FP16 cast at the end (e2e probe).
    kind 'fp16': FP16-rounded product and partial sum at every step.
    Bias is added after the dot, in the accumulation precision.
    """
    if kind == "f64":
        dot = xin.astype(np.float64) @ W.astype(np.float64).T
        if bias_scaled:
            dot += b_fp16.astype(np.float64)[None, :] * factor[:, None]
        else:
            dot += b_fp16.astype(np.float64)[None, :]
        return dot.astype(np.float16)
    acc = np.zeros((S, D), dtype=np.float16)

    def accumulate(start, stop):
        partial = np.zeros((S, D), dtype=np.float16)
        for k in range(start, stop):
            prod = fp16(xin[:, k:k + 1].astype(np.float64) * W[:, k].astype(np.float64)[None, :])
            partial = fp16(partial.astype(np.float64) + prod.astype(np.float64))
        return partial

    if block is None:
        acc = accumulate(0, D)
    else:
        for start in range(0, D, block):
            acc = fp16(acc.astype(np.float64) + accumulate(start, min(start + block, D)).astype(np.float64))
    if bias_scaled:
        bias_term = fp16(b_fp16.astype(np.float64)[None, :] * factor[:, None])
    else:
        bias_term = np.broadcast_to(b_fp16, (S, D))
    return fp16(acc.astype(np.float64) + bias_term.astype(np.float64))


def undo(dev, inv, bias):
    # undo_bias(v, row, bias) = fp16(v*inv + bias*(1-inv)); bias=0 for K.
    return fp16(dev.astype(np.float64) * inv[:, None] + bias[None, :] * (1.0 - inv)[:, None])


def attention_per_head_f64(Q, K, V):
    """Per-head (64-channel) attention, as in whisper_native.cpp attention_tiles.
    Unlike the e2e probe's full-384 dot, this is the hardware head shape."""
    out = np.empty((S, D), dtype=np.float64)
    for h in range(NHEADS):
        sl = slice(h * H, (h + 1) * H)
        scores = 0.125 * (Q[:, sl] @ K[:, sl].T)
        scores = scores - scores.max(axis=1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(axis=1, keepdims=True)
        out[:, sl] = p @ V[:, sl]
    return out


def qk_scores_fp16(Q, K, mode):
    """Q, K: (S,64) FP16. Returns (S,S) FP16 scores."""
    if mode == "f64":
        return (0.125 * (Q.astype(np.float64) @ K.astype(np.float64).T)).astype(np.float16)

    def accumulate(start, stop, scaled):
        partial = np.zeros((S, S), dtype=np.float16)
        for d in range(start, stop):
            term = fp16(Q[:, d].astype(np.float64)[:, None] * K[:, d].astype(np.float64)[None, :])
            if scaled:
                term = fp16(term.astype(np.float64) * 0.125)
            partial = fp16(partial.astype(np.float64) + term.astype(np.float64))
        return partial

    if mode == "fp16_seq_scaled":
        return accumulate(0, H, True)
    if mode == "fp16_seq_unscaled":
        return fp16(accumulate(0, H, False).astype(np.float64) * 0.125)
    if mode in ("fp16_block8_scaled", "fp16_block16_scaled"):
        block = 8 if mode == "fp16_block8_scaled" else 16
        acc = np.zeros((S, S), dtype=np.float16)
        for start in range(0, H, block):
            acc = fp16(acc.astype(np.float64) + accumulate(start, min(start + block, H), True).astype(np.float64))
        return acc
    raise ValueError(mode)


def merged_qk(Qh, Kh, Vh, mode, vinv):
    """Returns (merged, score_max_err, score_rms) vs f64 QK on same Qh/Kh."""
    merged = np.empty((S, D), dtype=np.float64)
    score_max_err, score_sq = 0.0, 0.0
    for h in range(NHEADS):
        sl = slice(h * H, (h + 1) * H)
        Q, K, V = Qh[:, sl], Kh[:, sl], Vh[:, sl]
        ref = 0.125 * (Q.astype(np.float64) @ K.astype(np.float64).T)
        if mode == "f64":
            scores = ref
        else:
            scores = qk_scores_fp16(Q, K, mode).astype(np.float64)
            err = scores - ref
            score_max_err = max(score_max_err, float(np.max(np.abs(err))))
            score_sq += float(np.sum(err * err))
        scores = scores - scores.max(axis=1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(axis=1, keepdims=True)
        merged[:, sl] = p @ V.astype(np.float64)
    return merged * vinv[None, :], score_max_err, np.sqrt(score_sq / (NHEADS * S * S))


def nrmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)) * 100)


def prepare(scale):
    mat, bias = load()
    Wq, Wk, Wv = mat("blocks.0.attn.query.weight"), mat("blocks.0.attn.key.weight"), mat("blocks.0.attn.value.weight")
    bq, bv = bias("blocks.0.attn.query.bias"), bias("blocks.0.attn.value.bias")
    limit = min(row_limit(Wq), row_limit(Wk), row_limit(Wv))
    Ws, bs, vinv = Wv.copy(), bv.copy(), np.ones(D)
    for r in range(D):
        l1 = abs(bs[r]) + np.sum(np.abs(Ws[r].astype(np.float64)))
        exp = int(np.floor(np.log2(2048.0 / l1))) if l1 > 0 else 0
        exp = max(-4, min(12, exp))
        s = np.ldexp(1.0, exp)
        vinv[r] = np.ldexp(1.0, -exp)
        bs[r] *= s
        Ws[r] = np.float16(Ws[r].astype(np.float64) * s)
    limit = min(limit, row_limit(Ws))
    rng = np.random.default_rng(1)
    x = (rng.normal(0, 1.0, size=(S, D)) * scale).astype(np.float64)
    Q0 = x @ Wq.astype(np.float64).T + bq
    K0 = x @ Wk.astype(np.float64).T
    V0 = x @ Wv.astype(np.float64).T + bv
    oracle = attention_f64(Q0, K0, V0)
    shifts = np.array([shift_for(np.max(np.abs(x[t])), limit) for t in range(S)])
    factor = np.ldexp(1.0, shifts)
    inv = np.ldexp(1.0, -shifts)
    xin = np.float16(x * factor[:, None])
    return {
        "Wq": Wq, "Wk": Wk, "Ws": Ws, "bq": bq, "bs": bs, "vinv": vinv,
        "limit": limit, "x": x, "Q0": Q0, "K0": K0, "V0": V0, "oracle": oracle,
        "shifts": shifts, "factor": factor, "inv": inv, "xin": xin,
    }


def run_qkv_variant(p, kind, block, bias_scaled):
    Qd = qkv_device(p["xin"], p["Wq"], np.float16(p["bq"]), p["factor"], kind, block, bias_scaled)
    Kd = qkv_device(p["xin"], p["Wk"], np.zeros(D, dtype=np.float16), p["factor"], kind, block, bias_scaled)
    Vd = qkv_device(p["xin"], p["Ws"], np.float16(p["bs"]), p["factor"], kind, block, bias_scaled)
    Qh = undo(Qd, p["inv"], p["bq"])
    Kh = undo(Kd, p["inv"], np.zeros(D))
    Vh = undo(Vd, p["inv"], p["bs"])  # stays s-scaled; vinv applied in merge
    merged = attention_f64(Qh.astype(np.float64), Kh.astype(np.float64), Vh.astype(np.float64)) * p["vinv"][None, :]
    dev = np.concatenate([Qd.astype(np.float64).ravel(), Kd.astype(np.float64).ravel(), Vd.astype(np.float64).ravel()])
    return {
        "Qh": Qh, "Kh": Kh, "Vh": Vh, "merged": merged,
        "q_err": float(np.max(np.abs(Qh.astype(np.float64) - p["Q0"]))),
        "k_err": float(np.max(np.abs(Kh.astype(np.float64) - p["K0"]))),
        "v_err": float(np.max(np.abs(Vh.astype(np.float64) - p["V0"] / p["vinv"][None, :]))),
        "nrmse": nrmse(merged, p["oracle"]),
        "max_err": float(np.max(np.abs(merged - p["oracle"]))),
        "finite": bool(np.all(np.isfinite(merged)) and np.all(np.isfinite(dev))),
        "bad_dev": int(np.sum(~np.isfinite(dev))),
        "dev_max": float(np.max(np.abs(dev))),
    }


def main():
    scales = [float(a) for a in sys.argv[1:]] or [0.3, 1.0, 3.0, 10.0]
    variants = [
        ("f64_unscaled", "f64", None, False),
        ("f64_scaled_bias", "f64", None, True),
        ("fp16_seq_unscaled", "fp16", None, False),
        ("fp16_seq_scaled_bias", "fp16", None, True),
        ("fp16_block8_unscaled", "fp16", 8, False),
        ("fp16_block16_unscaled", "fp16", 16, False),
        ("fp16_block24_unscaled", "fp16", 24, False),
        ("fp16_block32_unscaled", "fp16", 32, False),
        ("fp16_block64_unscaled", "fp16", 64, False),
        ("fp16_block16_scaled_bias", "fp16", 16, True),
    ]
    for scale in scales:
        p = prepare(scale)
        print(f"\n=== QKV scale={scale} limit={p['limit']:.2f} "
              f"shift range=[{p['shifts'].min()},{p['shifts'].max()}] "
              f"inv range=[{p['inv'].min():.4g},{p['inv'].max():.4g}] ===")
        print("variant                Qerr     Kerr     Verr(s-scaled)  NRMSE%  max_err  finite bad_dev dev_max")
        for name, kind, block, scaled in variants:
            r = run_qkv_variant(p, kind, block, scaled)
            print(f"{name:<20} {r['q_err']:.5f}  {r['k_err']:.5f}  {r['v_err']:.5f}  "
                  f"{r['nrmse']:.4f}  {r['max_err']:.5f}  {r['finite']} {r['bad_dev']} {r['dev_max']:.2f}")
    # QK stage: clean f64/unscaled QKV device at scale 1.0, vary only QK.
    # Per-head oracle here (hardware head shape); QKV stage above keeps the
    # e2e probe's full-384 attention for continuity with its reported numbers.
    p = prepare(1.0)
    base = run_qkv_variant(p, "f64", None, False)
    oracle_h = attention_per_head_f64(p["Q0"], p["K0"], p["V0"])
    base_h, _, _ = merged_qk(base["Qh"], base["Kh"], base["Vh"], "f64", p["vinv"])
    print("\n=== QK scale=1.0 (device=f64_unscaled; per-head oracle; softmax/softmax*V float64) ===")
    print("mode                score_max score_rms  NRMSE_vs_oracle  NRMSE_vs_f64qk  finite")
    for mode in ["f64", "fp16_seq_scaled", "fp16_seq_unscaled",
                 "fp16_block8_scaled", "fp16_block16_scaled"]:
        merged, smax, srms = merged_qk(base["Qh"], base["Kh"], base["Vh"], mode, p["vinv"])
        print(f"{mode:<20} {smax:.6f}  {srms:.6f}  {nrmse(merged, oracle_h):.4f}  "
              f"{nrmse(merged, base_h):.4f}  {bool(np.all(np.isfinite(merged)))}")
    print("\nInterpretation: rows with NRMSE >= 0.5% (e2e-probe acceptance) or "
          "nonfinite/bad_dev reproduce a failure offline; the f64_scaled_bias "
          "control isolates bias handling from FP16 accumulation.")


if __name__ == "__main__":
    main()
