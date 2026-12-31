"""Stage MIL, compile on macOS, and check offline references. No device execution."""
import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np

from asahi_pe_audit import cross_swap
from h13_common_decode import hwx_text, task_values
from whisper_pe import check


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mil(c, h, w):
    t = f"tensor<fp16,[1,{c},{h},{w}]>"
    return (f"program(1.3) {{\n func main<ios18>({t} x, {t} y) {{\n"
            f'  {t} z = add(x=x,y=y)[name=string("z")];\n }} -> (z);\n}}\n')


def fixture(c, h):
    channel, row, col = np.ogrid[:c, :h, :144]
    a = col+32*row+channel
    b = 256*row+1+col%17+2*channel
    return {key: value[None].astype("<f2") for key, value in zip("xyz", (a, b, a+b))}


def stage(root, c):
    for h in (2, 4):
        path = root/f"c{c}-h{h}"
        path.mkdir(parents=True)
        (path/"model.mil").write_text(mil(c, h, 144))
        np.savez(path/"reference.npz", **fixture(c, h))


def validate_pair(pair, c):
    for data, h in zip(pair, (2, 4), strict=True):
        r, _ = task_values(data, 0)
        check(r[0] == r[20] == (h << 16 | 144) and r[12] == r[16] == c,
              "unexpected add shape")
        check(r[48] == 0 and r[0x8800] == 0x80000 and r[0x4820] == 288,
              "expected unbroadcast two-source add")
    swaps = cross_swap(*pair)
    return [hashlib.sha256(x).hexdigest() for x in (*pair, *swaps)]


def compiler_pair(root, c, compiler):
    pair = []
    for h in (2, 4):
        path = (root/f"c{c}-h{h}").resolve()
        check((path/"model.mil").read_text() == mil(c, h, 144), "changed MIL")
        with np.load(path/"reference.npz", allow_pickle=False) as refs:
            for name, want in fixture(c, h).items():
                check(refs[name].dtype == want.dtype and np.array_equal(refs[name], want),
                      "changed reference")
        out = path/"compiled"
        image = out/"model.hwx"
        manifest = path/"compiler.json"
        if compiler:
            check(platform.system() == "Darwin", "Apple compiler requires macOS")
            out.mkdir()
            subprocess.run([compiler.resolve(), path, out, "h13g"], check=True)
            manifest.write_text(json.dumps(dict(os=platform.platform(), target="h13g",
                exporter=digest(compiler), mil=digest(path/"model.mil"), hwx=digest(image)), indent=2))
        record = json.loads(manifest.read_text())
        check(record["target"] == "h13g" and record["mil"] == digest(path/"model.mil")
              and record["hwx"] == digest(image), "compiler provenance mismatch")
        pair.append(hwx_text(image.read_bytes()))
    print("A B C D (offline only):", *validate_pair(pair, c))


def verify_residuals(path):
    with np.load(path, allow_pickle=False) as data:
        check(set(data.files) == {f"{i}_{k}" for i in range(8) for k in "xyz"}, "missing add")
        for i in range(8):
            x, y, z = (data[f"{i}_{k}"] for k in "xyz")
            for a in (x, y, z):
                check(a.shape == (1500, 384) and a.dtype == np.float32 and
                      np.isfinite(a).all(), "invalid residual tensor")
            check(np.array_equal(x+y, z), f"add {i} mismatch")
            if i:
                check(np.array_equal(x, previous), f"broken chain at {i}")
            previous = z
    print("CPU residuals: 8 adds, 4608000 exact FP32 sums")


def capture(root, bundle, audio):
    # Separate CPU implementation: no register simulation or replay imports.
    from whisper_residual import pcm, frontend, load
    weights = load(bundle, ("",))
    model = bundle/"model.bin"
    filters = np.fromfile(model, "<f4", 80*201, offset=56).reshape(80, 201)
    x = frontend(pcm(audio), filters, weights)
    tensors = {}
    for layer in range(4):
        w = {k.split(".", 2)[2]: v for k, v in weights.items() if k.startswith(f"blocks.{layer}.")}

        def normalize(key):
            centered = x-x.mean(axis=1, keepdims=True)
            return centered/np.sqrt(x.var(axis=1, keepdims=True)+1e-5)*w[key+".weight"]+w[key+".bias"]

        def project(a, key):
            return a @ w[key+".weight"].reshape(-1, a.shape[1]).T+w.get(key+".bias", 0)

        a = normalize("attn_ln")
        q, k, v = [project(a, "attn."+name).reshape(1500, 6, 64)
                   for name in ("query", "key", "value")]
        heads = []
        for h in range(6):
            scores = q[:, h] @ k[:, h].T / 8
            p = np.exp(scores-scores.max(axis=1, keepdims=True))
            heads.append((p/p.sum(axis=1, keepdims=True)) @ v[:, h])
        y = project(np.concatenate(heads, axis=1), "attn.out")
        for i in (2*layer, 2*layer+1):
            if i % 2:
                u = project(normalize("mlp_ln"), "mlp.0")
                y = project(.5*u*(1+np.tanh(.79788456*(u+.044715*u**3))), "mlp.2")
            z = x+y
            tensors.update({f"{i}_{key}": value for key, value in zip("xyz", (x, y, z))})
            x = z
    root.mkdir(parents=True, exist_ok=True)
    path = root/"residuals.npz"
    np.savez(path, **tensors)
    verify_residuals(path)
    (root/"cpu.json").write_text(json.dumps(dict(source="CPU FP32", model=digest(model),
        index=digest(bundle/"encoder.idx"), audio=digest(audio), archive=digest(path)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "compile", "pair", "capture", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--channels", type=int, choices=(1, 8, 16, 32, 64), default=1)
    parser.add_argument("--compiler", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--audio", type=Path)
    args = parser.parse_args()
    if args.action == "stage":
        stage(args.root, args.channels)
    elif args.action == "capture":
        if not args.bundle or not args.audio:
            parser.error("capture requires --bundle and --audio")
        capture(args.root, args.bundle, args.audio)
    elif args.action == "verify":
        archive = args.root/"residuals.npz"
        check(json.loads((args.root/"cpu.json").read_text())["archive"] == digest(archive),
              "archive hash mismatch")
        verify_residuals(archive)
    else:
        if args.action == "compile" and not args.compiler:
            parser.error("compile requires --compiler")
        compiler_pair(args.root, args.channels, args.compiler if args.action == "compile" else None)
