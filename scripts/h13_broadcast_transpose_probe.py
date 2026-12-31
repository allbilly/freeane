#!/usr/bin/env python3
"""Offline ANE register probe: Src1 D/C broadcasts and transpose flags.

No device access. Never submits anything; any hardware use still needs the
baseline gate first (``FREEANE_CHAIN_SUBMIT_CONFIRM=1 build/chain_probe 1
--submit`` -> exactly ``output: 0 bad of 18432``) and AGENTS.md rule 0
(Python first).

Status -- candidate-only, do not promote:

  * Bits 2 (flag 4, Src1 D) and 3 (flag 8, Src1 C): candidate-only.
    The only fitted model is the Src1 *freeze* model from recorded dumps
    (see docs/results/asahi-reg-631fbbd.md): Src1 reads L2 offset
    ``plane * 288`` (row/x frozen at 0) while Src2 advances normally.
    A plain plane-0 broadcast is the ``expected`` oracle, not evidence.
    Bits 2 and 3 produce identical dumps in the channel and depth
    layouts, so a dump alone does not distinguish D from C; only the
    descriptor axis does.
  * Bits 8 (flag 256, Src1 transpose) and 9 (flag 512, Src2 transpose):
    candidate-only. The 16-byte-aligned square H=W=16 layout below is a
    host oracle only; earlier transposed-descriptor attempts wedged.
  * Bit 10 (flag 1024, out C-to-W): candidate-only. In a C=1 square
    layout an output-transpose reading coincides with both sources
    transposed, so it is *not* separable there (asserted below). The
    multi-plane ``out_c_to_w`` oracle swaps the plane and row indices
    and is separable only in the planes=H=2 geometry.
  * Bit 0 (flag 1, Src2 W): wedged, do-not-retry. Rejected everywhere
    in this probe.

Hardware-proven controls used as discriminators (in these layouts):

  * Bit 1 (flag 2, Src1 H) and bit 5 (flag 32, Src2 H): H broadcasts.
  * Bit 4 (flag 16, Src1 W): first-source W broadcast (dump-proven).
  * Bit 6 (flag 64, Src2 D) and bit 7 (flag 128, Src2 C): Src2 D/C
    broadcasts, modelled here as Src2 plane 0 for every output plane.
"""
import struct, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asahi_channel import DMA, GUARD, PLANE_OFF, WIDTH, descriptor_channel, validate_channel
from h13_cd_broadcast_probe import predict as _cd_predict, classify as _cd_classify
from h13_common_decode import decode_common_0030, make_packet, task_values
from h13_transpose_probe import build_layout as _transpose_layout, descriptor as _transpose_descriptor, predict as _transpose_predict

CANARY = 0xa5
BROADCAST_MODELS = ("control", "src1_broadcast_expected", "src1_freeze",
                   "src2_broadcast", "src1_and_src2_broadcast", "out_c_to_w")
TRANSPOSE_MODELS = ("normal", "src1_transpose", "src2_transpose",
                   "both_transpose", "out_c_to_w")
# High bits only: 256 (bit 8), 512 (bit 9), 1024 (bit 10), and combos.
TRANSPOSE_FLAGS = (0, 256, 512, 1024, 256 | 512, 256 | 1024, 512 | 1024,
                   256 | 512 | 1024)
# Canonical (flag, mode) pairs: Src1 D is depth, Src1 C is channel;
# Src2 D is depth, Src2 C is channel. Other pairings are size-1 no-ops.
_BROADCAST_PAIRS = {0: ("channel", "depth"), 4: ("depth",), 8: ("channel",),
                   64: ("depth",), 128: ("channel",)}


def _v(kind, plane, y, x):
    return x + 32 * y + PLANE_OFF * plane if kind == 1 else 256 * y + 1 + (x % 17) + PLANE_OFF * plane


def _l2_value(kind, offset):
    """Value at L2 offset (row stride 288, plane stride 576)."""
    plane, rem = divmod(offset, 576)
    y, x2 = divmod(rem, 288)
    return _v(kind, plane, y, x2 // 2)


def predict_broadcast(model, height=2, planes=2):
    """Host oracle for the H=2, W=144, planes=2 multi-plane layout.

    ``out_c_to_w`` (candidate bit 10) swaps plane and row indices:
    output (plane p, row y) holds the normal sum for (plane y, row p).
    Requires planes == height == 2, where the swap is a permutation.

    Note: ``src1_broadcast_expected`` and ``src2_broadcast`` are
    byte-identical here -- both sources add the same PLANE_OFF per
    plane, so a plane-0 sum cannot tell *which* source broadcast.
    The classifier ties them; what separates is freeze vs broadcast
    vs control, plus the descriptor axis (bit 2/3 vs proven 6/7).
    """
    if height != 2 or planes != 2 or model not in BROADCAST_MODELS:
        raise ValueError(f"unsupported broadcast model/geometry: {model!r} H={height} planes={planes}")
    out = bytearray([CANARY]) * (2 * GUARD + planes * DMA * height)
    for p in range(planes):
        for y in range(height):
            for x in range(WIDTH):
                off = GUARD + p * DMA * height + y * DMA + 2 * x
                if model == "control":
                    a, b = _v(1, p, y, x), _v(2, p, y, x)
                elif model == "src1_broadcast_expected":
                    a, b = _v(1, 0, y, x), _v(2, p, y, x)
                elif model == "src1_freeze":
                    a = _l2_value(1, p * 288)
                    b = _l2_value(2, (p + y) * 288 + 2 * x)
                elif model == "src2_broadcast":
                    a, b = _v(1, p, y, x), _v(2, 0, y, x)
                elif model == "src1_and_src2_broadcast":
                    a, b = _v(1, 0, y, x), _v(2, 0, y, x)
                elif model == "out_c_to_w":
                    a, b = _v(1, y, p, x), _v(2, y, p, x)
                struct.pack_into("<e", out, off, a + b)
    return out


def _scores(dump, predictions, positions):
    return {name: sum(dump[off:off + 2] == want[off:off + 2] for off in positions)
            for name, want in predictions.items()}


def classify_broadcast(dump, height=2, planes=2):
    """Score a dump-like buffer against every broadcast candidate model."""
    positions = [GUARD + p * DMA * height + y * DMA + 2 * x
                 for p in range(planes) for y in range(height) for x in range(WIDTH)]
    return _scores(dump, {m: predict_broadcast(m, height, planes) for m in BROADCAST_MODELS},
                   positions)


def _t_value(kind, sy, sx):
    return sx + 32 * sy if kind == 1 else 256 * sy + 1 + (sx % 17)


def predict_transpose(model, H=16, W=16):
    """Host oracle for the square H=W=16 layout (DMA pitch 64 B).

    Transpose swaps (y, x) for that source only. ``out_c_to_w`` is an
    output-transpose reading; in this C=1 layout it is byte-identical
    to ``both_transpose`` -- see run_selftest for the non-separability
    assertion, so do not claim bit 10 is proven by this family.
    """
    if H != W or H != 16 or model not in TRANSPOSE_MODELS:
        raise ValueError(f"unsupported transpose model/geometry: {model!r} H={H} W={W}")
    dma = (W * 2 + 63) & ~63
    out = bytearray([CANARY]) * (2 * GUARD + H * dma)
    for y in range(H):
        for x in range(W):
            sy1, sx1 = (x, y) if model in ("src1_transpose", "both_transpose", "out_c_to_w") else (y, x)
            sy2, sx2 = (x, y) if model in ("src2_transpose", "both_transpose", "out_c_to_w") else (y, x)
            struct.pack_into("<e", out, GUARD + y * dma + 2 * x,
                             _t_value(1, sy1, sx1) + _t_value(2, sy2, sx2))
    return out


def classify_transpose(dump, H=16, W=16):
    """Score a dump-like buffer against every transpose candidate model."""
    dma = (W * 2 + 63) & ~63
    positions = [GUARD + y * dma + 2 * x for y in range(H) for x in range(W)]
    return _scores(dump, {m: predict_transpose(m, H, W) for m in TRANSPOSE_MODELS}, positions)


def build_broadcast_descriptor(flag, mode="channel"):
    """Printable descriptor for a canonical broadcast pair; candidate-only."""
    if flag not in _BROADCAST_PAIRS or mode not in _BROADCAST_PAIRS[flag]:
        raise ValueError(f"BLOCKED: flag {flag:#x} mode {mode!r} is not a canonical pair")
    data = descriptor_channel(2, 288, 0x26, flag, mode)
    regs, _ = task_values(data, 0)
    if regs[0x30] != flag:
        raise ValueError("descriptor flag mismatch")
    return data


def build_transpose_descriptor(flag):
    """Printable H=W=16 descriptor mirroring h13_transpose_probe.

    Accepts only high bits 8/9/10 (candidate-only) and combos; any low
    broadcast bit (including wedged bit 0, flag 1) is rejected.
    """
    if flag not in TRANSPOSE_FLAGS:
        raise ValueError("BLOCKED: only control / bits 8, 9, 10 in this probe")
    H = W = 16
    pitch, dma = W * 2, (W * 2 + 63) & ~63
    dim = H << 16 | W
    region = pitch * H + 64
    header = struct.pack("<10I", 0x2400000, 0, 0x422, 0, 0xfff86a, 0,
                         0x30009800, 0, 0x26 | (0x25 << 6) | (0x24 << 12), 0)
    common = [dim, 1, 0x2a, 1, 1, dim, 1, 0x5000a021, 0x2041, 0x10001,
              H, 0x26, flag, 0x33, 0, 0]
    src = [0x33881, 0x33880, GUARD, dma, dma * H, dma * H, 0,
            GUARD, dma, dma * H, dma * H, 0, 0, 0, 0x1002031, 0x2030, 256] + [0] * 11
    l2 = [0, 0x1500172, 0, pitch, pitch, pitch * H, pitch * H,
          region, pitch, 288, 304 * H, 304 * H,
          0x50017a, 2 * region, 0, 0, 0, 0]
    return (header + make_packet(0x1f800, *([0] * 62))
            + struct.pack("<17I", 15 << 26, *common)
            + make_packet(0x13800, *src) + make_packet(0x4800, *l2)
            + make_packet(0x8800, 2 << 18, 0x3c000000, 0x3c000000, 0x3f800000)
            + make_packet(0xc800, 0, 0, 0, 0, 0)
            + make_packet(0x17800, 0x40000c1, GUARD, dma, dma * H, dma * H, 0, 0x1002031))


def _check_canary(buf, height, dma, pitch):
    assert buf[:GUARD] == bytes([CANARY]) * GUARD
    for y in range(height):
        row = buf[GUARD + y * dma:GUARD + y * dma + dma]
        assert row[pitch:] == bytes([CANARY]) * (dma - pitch)


def run_selftest():
    # Decode table: candidate bits 2/3, 8/9/10 vs proven 1, 4, 5, 6, 7.
    d = lambda flag: decode_common_0030({0x30: flag})
    assert d(4)["src1_bcast_axes"] == ["D"] and d(8)["src1_bcast_axes"] == ["C"]
    assert d(64)["src2_bcast_axes"] == ["D"] and d(128)["src2_bcast_axes"] == ["C"]
    assert d(2)["src1_bcast_axes"] == ["H"] and d(32)["src2_bcast_axes"] == ["H"]
    # Decoder candidate assignment labels flag 16 as Src2 W, but the
    # H=4 dump shows flag 16 broadcasts the *first* source's W (and
    # flag 1 wedges); see asahi_elementwise.validate. Do not use the
    # decoder label as proof for W bits.
    assert d(16)["src2_bcast_axes"] == ["W"] and d(1)["src1_bcast_axes"] == ["W"]
    assert d(256)["src1_transpose"] and not d(256)["src2_transpose"]
    assert d(512)["src2_transpose"] and not d(512)["src1_transpose"]
    assert d(1024)["out_c_to_w"]

    # Broadcast descriptors + proven Src2 / expected Src1 oracles.
    for flag, mode, model in ((0, "channel", "control"), (64, "depth", "src2_broadcast"),
                             (128, "channel", "src2_broadcast"),
                             (4, "depth", "src1_broadcast_expected"),
                             (8, "channel", "src1_broadcast_expected")):
        data = build_broadcast_descriptor(flag, mode)
        regs, _ = task_values(data, 0)
        assert regs[0x30] == flag and decode_common_0030(regs)["raw"] == flag
        assert validate_channel(data, mode, flag)[-1] == predict_broadcast(model)
    # Bits 2 and 3: distinct descriptor axes, identical freeze dump model.
    assert decode_common_0030(task_values(build_broadcast_descriptor(4, "depth"), 0)[0])["src1_bcast_axes"] == ["D"]
    assert decode_common_0030(task_values(build_broadcast_descriptor(8, "channel"), 0)[0])["src1_bcast_axes"] == ["C"]
    assert predict_broadcast("src1_freeze") != predict_broadcast("src1_broadcast_expected")

    # Cross-check the shared CD probe (expected/freeze/control) and the
    # recorded plane-1 pattern: row 0 = 289+(x%17), row 1 = 545+(x%17).
    assert predict_broadcast("control") == _cd_predict("control")
    assert predict_broadcast("src1_broadcast_expected") == _cd_predict("expected")
    assert predict_broadcast("src1_freeze") == _cd_predict("freeze")
    assert _cd_classify(predict_broadcast("src1_freeze")) == {"expected": 1, "freeze": 576, "control": 1}
    for x in (0, 1, 16, 143):
        assert struct.unpack_from("<e", predict_broadcast("src1_freeze"), GUARD + 2 * DMA + 2 * x)[0] == 289 + (x % 17)
        assert struct.unpack_from("<e", predict_broadcast("src1_freeze"), GUARD + 2 * DMA + DMA + 2 * x)[0] == 545 + (x % 17)
    _check_canary(predict_broadcast("control"), 2, DMA, WIDTH * 2)

    # Classifier separates freeze / broadcast / control / both-broadcast /
    # out_c_to_w. src1_broadcast_expected and src2_broadcast tie at 576
    # (byte-identical sums, see predict_broadcast docstring) -- the
    # descriptor axis, not the dump sum, distinguishes bits 2/3 from 6/7.
    assert predict_broadcast("src1_broadcast_expected") == predict_broadcast("src2_broadcast")
    for model in BROADCAST_MODELS:
        scores = classify_broadcast(predict_broadcast(model))
        assert scores[model] == 576, (model, scores)
        tied = {model, "src1_broadcast_expected", "src2_broadcast"} & set(scores)
        assert all(v < 576 for k, v in scores.items() if k not in tied), (model, scores)
    assert len({bytes(predict_broadcast(m)) for m in BROADCAST_MODELS}) == len(BROADCAST_MODELS) - 1
    print("broadcast classifier:", classify_broadcast(predict_broadcast("src1_freeze")))

    # Transpose descriptors: byte-identical to the existing probe for
    # control / bits 8 / 9, decode-checked for all high-bit combos.
    for flag in TRANSPOSE_FLAGS:
        data = build_transpose_descriptor(flag)
        regs, _ = task_values(data, 0)
        assert regs[0x30] == flag and regs[0x28] == 16
        assert decode_common_0030(regs)["raw"] == flag
        if flag in (0, 256, 512):
            assert data == _transpose_descriptor(_transpose_layout(16, 16, flag))
    assert predict_transpose("normal") == _transpose_predict(_transpose_layout(16, 16, 0), False)
    assert predict_transpose("both_transpose") == _transpose_predict(_transpose_layout(16, 16, 0), True)
    _check_canary(predict_transpose("normal"), 16, 64, 32)

    # Classifier separates normal vs Src1-only vs Src2-only vs both
    # transpose. out_c_to_w is NOT separable from both_transpose at C=1.
    for model in ("normal", "src1_transpose", "src2_transpose", "both_transpose"):
        scores = classify_transpose(predict_transpose(model))
        assert scores[model] == 256, (model, scores)
        assert all(v < 256 for k, v in scores.items() if k not in (model, "out_c_to_w")), (model, scores)
    assert predict_transpose("out_c_to_w") == predict_transpose("both_transpose")
    assert classify_transpose(predict_transpose("both_transpose"))["out_c_to_w"] == 256
    print("transpose classifier:", classify_transpose(predict_transpose("src1_transpose")))

    # Rejections: wedged bit 0, low broadcast bits in the transpose
    # family, and non-canonical / transpose flags in the broadcast family.
    for bad in ((1,), (16,), (8,), (256 | 1,)):
        try:
            build_transpose_descriptor(*bad); raise AssertionError(bad)
        except ValueError:
            pass
    for bad in ((1024, "channel"), (256, "channel"), (8, "depth"), (4, "channel")):
        try:
            build_broadcast_descriptor(*bad); raise AssertionError(bad)
        except ValueError:
            pass
    print("SELFTEST PASS: h13_broadcast_transpose_probe.py")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--classify-broadcast", type=str, default="")
    ap.add_argument("--classify-transpose", type=str, default="")
    ap.add_argument("--print-descriptors", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    elif args.classify_broadcast:
        with open(args.classify_broadcast, "rb") as f:
            print(classify_broadcast(f.read()))
    elif args.classify_transpose:
        with open(args.classify_transpose, "rb") as f:
            print(classify_transpose(f.read()))
    elif args.print_descriptors:
        for flag, mode in ((0, "channel"), (4, "depth"), (8, "channel"), (64, "depth"), (128, "channel")):
            data = build_broadcast_descriptor(flag, mode)
            regs, _ = task_values(data, 0)
            print(f"broadcast flag={flag:#x} mode={mode} len={len(data)} decode={decode_common_0030(regs)}")
        for flag in TRANSPOSE_FLAGS:
            data = build_transpose_descriptor(flag)
            regs, _ = task_values(data, 0)
            print(f"transpose flag={flag:#x} len={len(data)} decode={decode_common_0030(regs)}")
    else:
        ap.print_help()
