"""CPU-only Tiny.en decoder check with simulated register attention."""
import argparse
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import numpy as np
from ci_fused import LIMIT, histories, compare_logits
from whisper_residual import pcm, load, cpu_kernel, convolutions, encode


def run(args, audio, weights, kernel, folder):
    trace = folder/"trace"
    trace.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("WHISPER_", "FREEANE_", "ANEFORGE_", "GGML_"))}
    env["GGML_BACKEND_PATH"] = str(args.blas.resolve(strict=True))
    parent, child = socket.socketpair()
    with parent, child, tempfile.TemporaryFile() as log, tempfile.TemporaryFile() as source:
        source.write(audio.astype("<f4").tobytes())
        source.seek(0)
        if kernel:
            env.update(ANEFORGE_ENCODER=str(args.bundle.resolve()),
                       ANEFORGE_DYLIB=str(args.adapter.resolve(strict=True)),
                       OFFLINE_ENCODER_FD=str(child.fileno()))
        p = subprocess.Popen([args.binary, args.bundle/"model.bin", "0", "1", trace],
                             env=env, stdin=source, stdout=log, stderr=log,
                             pass_fds=(child.fileno(),))
        child.close()
        try:
            if kernel:
                parent.settimeout(60)
                with parent.makefile("rb") as stream:
                    mel = np.frombuffer(stream.read(240000*4), "<f4").reshape(80, 3000)
                x = convolutions(mel.T, weights)
                output = encode(x, weights, "half", kernel=kernel)
                parent.sendall(output.astype("<f4").tobytes())
                parent.shutdown(socket.SHUT_WR)
            if p.wait(timeout=90):
                raise RuntimeError("decoder failed")
        except BaseException:
            p.kill()
            p.wait()
            log.seek(0)
            print(log.read().decode(errors="replace")[-1000:])
            raise
        log.seek(0)
        text = log.read().decode()
    if "using BLAS backend" not in text or (kernel and "FreeANE dispatch: 1 completed submissions" not in text):
        raise RuntimeError("missing backend evidence")
    vocab = int(re.search(r"vocab (\d+)", text)[1])
    logits = np.fromfile(trace, "<f4").reshape(-1, vocab).astype(float)
    return logits, histories(text, len(logits)), re.search(r"^run [\d.]+ (.*)$", text, re.M)[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "binary", "blas", "adapter", "kernel", "jfk"):
        parser.add_argument(key, type=Path)
    parser.add_argument("extras", nargs=4, type=Path)
    args = parser.parse_args()
    weights = load(args.bundle, ("",))
    kernel = cpu_kernel(args.kernel)
    audio = pcm(args.jfk)
    clips = [("jfk", audio), ("prefix", audio[:80000]),
             ("repeat", np.concatenate([audio, np.zeros(16000, "f"), audio]))]
    clips.extend((p.stem, pcm(p)) for p in args.extras)
    failures = 0
    print("clip,row,relative_error")
    with tempfile.TemporaryDirectory() as tmp:
        for (label, samples), count in zip(clips, (25, 8, 47, 12, 12, 12, 2)):
            ref, context, expected = run(args, samples, weights, None, Path(tmp))
            candidate, history, text = run(args, samples, weights, kernel, Path(tmp))
            if len(ref) != count or text != expected:
                raise RuntimeError(f"{label}: reference count or transcript mismatch")
            errors = compare_logits(candidate, ref, history, context)
            for i, error in enumerate(errors):
                print(f"{label},{i},{error}", flush=True)
            failures += int(sum(errors >= LIMIT))
    raise SystemExit(int(failures > 0))
