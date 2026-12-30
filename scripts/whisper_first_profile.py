"""Compare Tiny block zero, using a profiled Linux native build. Hardware opt-in."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np


def capture(pcm, mode, tmp):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("WHISPER_", "FREEANE_", "ANEFORGE_", "GGML_"))}
    base = Path(".ci").resolve()
    trace = tmp / mode
    env.update(ANEFORGE_ENCODER=str(base/"native-bundle"),
               ANEFORGE_DYLIB=str(base/"fused-install/lib/libfreeane-whisper-native.so"),
               GGML_BACKEND_PATH=str(base/"fused-plugins/bin/libggml-blas.so"),
               FREEANE_NATIVE_GRAPH=mode, FREEANE_FIRST_TRACE=str(trace))
    gate = subprocess.check_output(["build/chain_probe", "1", "--submit"],
                                   env=dict(env, FREEANE_CHAIN_SUBMIT_CONFIRM="1"), text=True)
    print(gate.strip(), flush=True)
    if not gate.rstrip().endswith("output: 0 bad of 18432"):
        raise RuntimeError("baseline failed")
    result = subprocess.run([base/"fused-w/bin/fused-bench",
                             Path.home()/".cache/freeane/models/ggml-tiny.en.bin",
                             "0", "1", tmp/"logits"], env=env, input=pcm,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    blocks = 3 if mode == "register-hybrid" else 4
    if f"FreeANE attention: {blocks} completed blocks".encode() not in result.stderr:
        raise RuntimeError(result.stderr.decode()[-1000:])
    data = np.fromfile(trace, "<f4").reshape(6000, 6, 64)
    return (*data[:4500].reshape(1500, 3, 6, 64).transpose(1, 2, 0, 3),
            data[4500:].transpose(1, 0, 2))


def attention(q, k, v):
    s = q @ k.swapaxes(1, 2) / 8
    s -= s.max(axis=2, keepdims=True)
    np.exp(s, out=s)
    s /= s.sum(axis=2, keepdims=True)
    return s @ v


def error(x, ref):
    return 100 * np.linalg.norm(x-ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true", required=True)
    parser.parse_args()
    with wave.open(".ci/whisper/samples/jfk.wav") as f:
        audio = (np.frombuffer(f.readframes(176000), "<i2").astype("<f4") / 32768).tobytes()
    for label, pcm in [("JFK", audio), ("prefix", audio[:320000]),
                       ("repeat", audio + bytes(64000) + audio)]:
        with tempfile.TemporaryDirectory() as tmp:
            host = capture(pcm, "register-hybrid", Path(tmp))
            reg = capture(pcm, "registers", Path(tmp))
        ref = host[3]
        replay = attention(*reg[:3])
        print(label, "relative L2 %, heads 0 through 5")
        for key, values in zip(("Q", "K", "V", "merged"), map(error, reg, host)):
            print(key, values.round(4))
        print("host replay", error(attention(*host[:3]), ref).round(4))
        print("projection only", error(replay, ref).round(4))
        print("head only", error(reg[3], replay).round(4))
