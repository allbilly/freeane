"""Offline Tiny.en bias precision study. Synthetic inputs, no device access."""
import argparse
from pathlib import Path

import numpy as np


def half(x):
    return x.astype(np.float16).astype(np.float32)


def compensated(x):
    """Two half components; requires the pre-rounding residual to be available."""
    high = half(x)
    return high + half(x-high)


def gelu(x):
    return .5*x*(1+np.tanh(.79788456*x*(1+.044715*x*x)))


def attention(q, k, v):
    logits = q @ k.swapaxes(-2, -1) / 8
    weights = np.exp(logits-logits.max(axis=-1, keepdims=True))
    return (weights/weights.sum(axis=-1, keepdims=True)) @ v


def relative(x, ref):
    return 100*np.linalg.norm(x-ref)/np.linalg.norm(ref)


def load(bundle, prefixes=("blocks.",)):
    header, *entries = (bundle/"encoder.idx").read_text().splitlines()
    if header.split()[:3] != ["FREEANE_V1", "384", "4"]:
        raise ValueError("expected Tiny encoder index")
    model = bundle/"model.bin"
    if model.stat().st_size != int(header.split()[3]):
        raise ValueError("model size mismatch")
    vals = {}
    for line in entries:
        name, off, count, kind = line.split()
        if name.startswith(prefixes):
            vals[name] = np.fromfile(model, ("<f4", "<f2")[int(kind)],
                                     count=int(count), offset=int(off)).astype(np.float32)
    return vals


def study(bundle):
    vals = load(bundle)
    rng = np.random.default_rng(631)
    rows = 128
    print("layer,ffn_half_pct,ffn_fp32_bias_gelu_pct,ffn_two_half_pct,"
          "head_half_pct,head_deferred_v_bias_pct,head_two_pass_pct")
    for layer in range(4):
        def get(name):
            return vals[f"blocks.{layer}.{name}"]

        def inputs(name):
            x = rng.standard_normal((rows, 384), dtype=np.float32)
            x = (x-x.mean(1, keepdims=True))/x.std(1, keepdims=True)
            return half(x*get(name+"_ln.weight")+get(name+"_ln.bias"))

        up = inputs("mlp") @ get("mlp.0.weight").reshape(-1, 384).T
        bias = get("mlp.0.bias")
        down = get("mlp.2.weight").reshape(384, -1).T
        ref = gelu(up+bias) @ down
        fused = half(gelu(half(up+half(bias)))) @ down
        split = gelu(half(up)+bias) @ down
        corrected = gelu(compensated(up)+bias) @ down
        x = inputs("attn")

        def heads(a):
            return a.reshape(rows, 6, 64).transpose(1, 0, 2)

        def project(name):
            return x @ get("attn."+name+".weight").reshape(384, 384).T

        q = heads(half(project("query")+half(get("attn.query.bias"))))
        k = heads(half(project("key")))
        v = project("value")
        bias = get("attn.value.bias")
        target = attention(q, k, heads(v+bias))
        original = half(attention(q, k, heads(half(v+half(bias)))))
        deferred = half(attention(q, k, heads(half(v)))) + bias.reshape(6, 1, 64)
        # With Q/K fixed, attention is linear in V. Test a second pass
        # over just the residual, undoing its power-of-two scale in FP32.
        low = half((v-half(v))*1024)
        two_pass = deferred + half(attention(q, k, heads(low)))/1024
        print(f"{layer},{relative(fused,ref):.6f},{relative(split,ref):.6f},"
              f"{relative(corrected,ref):.6f},{relative(original,target):.6f},"
              f"{relative(deferred,target):.6f},{relative(two_pass,target):.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    study(parser.parse_args().bundle)
