"""CPU-only Tiny encoder experiment. No dispatch or device imports."""
import argparse
from pathlib import Path
import wave
import numpy as np
from whisper_rounding import attention, compensated, gelu, half, load, relative


def pcm(path):
    with wave.open(str(path)) as f:
        if f.getparams()[:3] != (1, 2, 16000):
            raise ValueError("expected mono PCM16 at 16 kHz")
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("f") / 32768


def frontend(audio, filters, weights):
    samples = np.zeros(480000+200, dtype="f")
    samples[:min(len(audio), 480000)] = audio[:480000]
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(samples, (200, 0), mode="reflect"), 400)[::160][:3000]
    power = abs(np.fft.rfft(frames*np.hanning(401)[:-1]))**2
    mel = np.log10(np.maximum(power.astype("f") @ filters.T, 1e-10))
    x = (np.maximum(mel, mel.max()-8)+4)/4
    return convolutions(x, weights)


def convolutions(x, weights):
    for i in (1, 2):
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(x, ((1, 1), (0, 0))), 3, axis=0)[::i]
        matrix = weights[f"conv{i}.weight"].reshape(384, -1)
        x = gelu(windows.reshape(len(windows), -1) @ matrix.T + weights[f"conv{i}.bias"])
    return x + weights["positional_embedding"].reshape(x.shape)


def norm(x, w, key):
    centered = x-x.mean(1, keepdims=True)
    return (centered/np.sqrt((centered**2).mean(1, keepdims=True)+1e-5)
            * w[key+".weight"] + w[key+".bias"])


def merge(q, k, v, bias, mode):
    def run(values):
        result = attention(q, k, values.reshape(-1, 6, 64).transpose(1, 0, 2))
        return result.transpose(1, 0, 2).reshape(-1, 384)

    if mode == "reference":
        return run(v+bias)
    if mode == "half":
        return half(run(half(v+half(bias))))
    if mode != "corrected":
        raise ValueError(mode)
    high = half(v)
    return half(run(high)) + half(run(half((v-high)*1024)))/1024 + bias


def cpu_kernel(path):
    import ctypes
    fn = ctypes.CDLL(str(path.resolve())).test_ffn
    fn.restype = None
    fn.argtypes = [ctypes.c_int]*2 + [np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")]*8
    return fn


def encode(x, w, mode, trace=None, kernel=None, observe=None):
    attn_mode = "corrected" if mode == "attention" else "half" if mode == "ffn" else mode
    ffn_mode = "corrected" if mode == "ffn" else "half" if mode == "attention" else mode
    for i in range(4):
        prefix = f"blocks.{i}."

        def dot(a, key):
            return a @ w[prefix+key+".weight"].reshape(-1, a.shape[1]).T

        def linear(a, key):
            if observe is not None and key in ("attn.out", "mlp.2"):
                observe(i, key, x, a)
            return dot(a, key)+w[prefix+key+".bias"]

        a = half(norm(x, w, prefix+"attn_ln"))
        # Keep Q/K quantization common to isolate V and FFN rounding.
        q, k = (half(t).reshape(-1, 6, 64).transpose(1, 0, 2)
                for t in (linear(a, "attn.query"), dot(a, "attn.key")))
        heads = merge(q, k, dot(a, "attn.value"), w[prefix+"attn.value.bias"], attn_mode)
        x = x + linear(heads, "attn.out")
        if trace is not None:
            trace.append(x)
        normalized = norm(x, w, prefix+"mlp_ln")
        if kernel is not None:
            rows, d = x.shape
            x = x.copy()
            kernel(rows, d, normalized, w[prefix+"mlp.0.weight"], w[prefix+"mlp.0.bias"],
                   w[prefix+"mlp.2.weight"], w[prefix+"mlp.2.bias"],
                   np.empty((rows, 4*d), "f"), np.empty_like(x), x)
            if trace is not None:
                trace.append(x)
            continue
        up = dot(half(normalized), "mlp.0")
        bias = w[prefix+"mlp.0.bias"]
        if ffn_mode == "half":
            hidden = half(gelu(half(up+half(bias))))
        else:
            hidden = gelu((compensated(up) if ffn_mode == "corrected" else up)+bias)
        x = x + linear(hidden, "mlp.2")
        if trace is not None:
            trace.append(x)
    return norm(x, w, "ln_post")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("extras", type=Path, nargs="*")
    parser.add_argument("--cpu-ffn", type=Path)
    args = parser.parse_args()
    w = load(args.bundle, ("",))
    filters = np.fromfile(args.bundle/"model.bin", "<f4", count=80*201, offset=56).reshape(80, 201)
    audio = pcm(args.audio)
    clips = [(args.audio.stem, audio), ("prefix", audio[:80000]),
             ("repeat", np.concatenate([audio, np.zeros(16000, "f"), audio]))]
    clips.extend((path.stem, pcm(path)) for path in args.extras)
    modes = ("half", "attention", "ffn", "corrected")
    kernel = cpu_kernel(args.cpu_ffn) if args.cpu_ffn else None
    if kernel:
        modes = ("half", "cpu_ffn")
    print("clip,stage," + ",".join(modes))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for name, samples in clips:
            x = frontend(samples, filters, w)
            reference = []
            reference.append(encode(x, w, "reference", reference))
            errors = []
            for mode in modes:
                trace = []
                trace.append(encode(x, w, "half" if mode == "cpu_ffn" else mode, trace,
                                    kernel if mode == "cpu_ffn" else None))
                errors.append([relative(a, b) for a, b in zip(trace, reference, strict=True)])
            stages = [f"{i}.{op}" for i in range(4) for op in ("attention", "ffn")] + ["encoder"]
            for stage, row in zip(stages, zip(*errors), strict=True):
                print(f"{name},{stage}," + ",".join(f"{v:.6f}" for v in row), flush=True)
