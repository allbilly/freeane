#!/usr/bin/env python3
"""Offline C=2/D=2 Src1 broadcast classifier (bits 2/3). No device access.

Models (H=2, W=144, step 288), from recorded dumps in
docs/results/asahi-reg-631fbbd.md:
  expected: Src1 plane 0, Src2 plane p (broadcast semantics)
  freeze:   Src1 offset = plane*288 (row/x frozen at 0);
            Src2 offset = (plane+y)*288 + 2x
  control:  both sources plane p (flag 0)
Classifies a 16384-byte output dump by exact FP16 match counts.
"""
import struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from asahi_channel import descriptor_channel, validate_channel, DMA, GUARD, WIDTH, PLANE_OFF

def _v(kind, plane, y, x):
    return x + 32*y + PLANE_OFF*plane if kind == 1 else 256*y + 1 + (x % 17) + PLANE_OFF*plane

def _l2_value(kind, offset):
    """Value stored at L2 offset (row stride 288, plane stride 576)."""
    plane, rem = divmod(offset, 576); y, x2 = divmod(rem, 288)
    return _v(kind, plane, y, x2 // 2)

def predict(model, height=2, planes=2):
    out = bytearray([0xa5]) * (2*GUARD + planes*DMA*height)
    for p in range(planes):
        for y in range(height):
            for x in range(WIDTH):
                off = GUARD + p*DMA*height + y*DMA + 2*x
                if model == "expected":
                    a, b = _v(1, 0, y, x), _v(2, p, y, x)
                elif model == "control":
                    a, b = _v(1, p, y, x), _v(2, p, y, x)
                elif model == "freeze":
                    a = _l2_value(1, p*288)
                    b = _l2_value(2, (p+y)*288 + 2*x)
                else:
                    raise ValueError(model)
                struct.pack_into("<e", out, off, a + b)
    return out

def classify(dump, height=2, planes=2):
    scores = {}
    for model in ("expected", "freeze", "control"):
        want = predict(model, height, planes)
        scores[model] = sum(dump[GUARD+p*DMA*height+y*DMA+2*x:GUARD+p*DMA*height+y*DMA+2*x+2]
                            == want[GUARD+p*DMA*height+y*DMA+2*x:GUARD+p*DMA*height+y*DMA+2*x+2]
                            for p in range(planes) for y in range(height) for x in range(WIDTH))
    return scores

def run_selftest():
    # Recorded dump: plane 1 row 0 = 289+(x%17), row 1 = 545+(x%17)
    freeze = predict("freeze")
    for x in (0, 1, 16, 143):
        assert struct.unpack_from("<e", freeze, GUARD+2*DMA+2*x)[0] == 289 + (x % 17)
        assert struct.unpack_from("<e", freeze, GUARD+2*DMA+DMA+2*x)[0] == 545 + (x % 17)
    assert classify(freeze) == {"expected": 1, "freeze": 576, "control": 1}
    assert classify(predict("expected"))["expected"] == 576
    assert classify(predict("control"))["control"] == 576
    # Cross-check 'expected' against the shared host oracle.
    assert predict("expected")[:2*GUARD+2*DMA*2] == validate_channel(
        descriptor_channel(2, 288, 0x26, 8, "channel"), "channel", 8)[2][:2*GUARD+2*DMA*2]
    print("SELFTEST PASS: h13_cd_broadcast_probe.py")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--classify", type=str, default="")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    elif args.classify:
        with open(args.classify, "rb") as f:
            print(classify(f.read()))
    else:
        ap.print_help()
