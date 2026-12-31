#!/usr/bin/env python3
"""Offline patch/tile geometry probe for H13 Common 0x0028 / 0x002c.

No device access: no /dev/accel/accel0, no ioctl, no subprocess, no
hardware submission. H=8 is offline-only (the earlier H=8 hardware add
returned 30 bad outputs and wedged the device); nothing here submits.

Corrections this probe encodes (see docs/results/asahi-reg-631fbbd.md
and docs/h13g-linear.md):

* Common 0x002c is the *patch* word only: patch_w_exp [3:0],
  patch_h_exp [7:4]; [31:8] is unwritten on M1. It is NOT padding.
* Common 0x0028 holds tile_height [14:0] plus, in the H16 candidate
  decoding, tile_overlap [20:16], pad_top [25:21] and
  pad_bottom [30:26]. On H13/M1 bits 16..31 are pad/unwritten, so
  overlap/pads are decode-only here. The one hardware PadTop=1
  attempt (0x0028 = 0x00200001) faulted with ENOSPC and wedged the
  device; it is reproduced below only as a synthetic packet decode.
* 0x26 = 64 x 4 = 256 elements, 0x36 = 64 x 8 = 512 elements.
  At H <= 4 neither patch ever reaches py > 0, so py-based models
  cannot separate them; at H=6/H=8 (W=64) a py>0 row-shift model
  separates them offline, while a patch-major L2 offset model does
  not (Pw == W). H=6 hardware already passed both patches
  (0 bad of 384, byte-identical dumps), rejecting the py-shift
  model at H=6; H=8 remains offline-only.

Self-test with synthetic descriptors only:
  .ci/whisper-venv/bin/python scripts/h13_patch_tile_probe.py --selftest
"""
import argparse
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h13_common_decode import (
    decode_common_0028,
    decode_common_002c,
    make_packet,
    packet_values,
    task_values,
)
import h13_patch_h6
from asahi_elementwise import descriptor as elementwise_descriptor
from asahi_elementwise import validate as elementwise_validate
from asahi_elementwise import DMA, GUARD, WIDTH


# ---------------------------------------------------------------------------
# Word encoders / decoders (synthetic packets, decode only)
# ---------------------------------------------------------------------------

def encode_patch(w_exp, h_exp):
    """Encode Common 0x002c from raw patch exponents."""
    if not (0 <= w_exp <= 15 and 0 <= h_exp <= 15):
        raise ValueError("patch exponents must be 4-bit")
    return w_exp | (h_exp << 4)


def patch_geometry(word):
    """Decode Common 0x002c via a synthetic packet; return patch sizes."""
    decoded = decode_common_002c(packet_values(make_packet(0x2c, word))[0])
    assert decoded is not None
    pw, ph = 1 << decoded["patch_w_exp"], 1 << decoded["patch_h_exp"]
    return {
        "raw": word,
        "w_exp": decoded["patch_w_exp"],
        "h_exp": decoded["patch_h_exp"],
        "pw": pw,
        "ph": ph,
        "elements": pw * ph,
        "other_bits": decoded["other_bits"],
    }


def encode_tile_0028(tile_height, overlap=0, pad_top=0, pad_bottom=0):
    """Encode Common 0x0028 (H16 candidate fields; decode-only on H13)."""
    if not (1 <= tile_height <= 0x7fff):
        raise ValueError("tile_height must be 1..0x7fff")
    if not (0 <= overlap <= 31 and 0 <= pad_top <= 31 and 0 <= pad_bottom <= 31):
        raise ValueError("overlap/pads must be 5-bit")
    if overlap >= tile_height:
        raise ValueError("overlap must be < tile_height")
    return (
        tile_height | (overlap << 16) | (pad_top << 21) | (pad_bottom << 26)
    )


def decode_tile_word(word):
    """Decode a synthetic Common 0x0028 packet (no descriptor built)."""
    decoded = decode_common_0028(packet_values(make_packet(0x28, word))[0])
    assert decoded is not None
    return decoded


# ---------------------------------------------------------------------------
# Oracle values and exact FP16 rounding
# ---------------------------------------------------------------------------

def add_inputs(H, W, b_coeff):
    """(y, x, a, b, a+b) for the two-source add oracle used in this repo."""
    return [
        (y, x, x + 32 * y, b_coeff * y + 1 + (x % 17), x + 32 * y + b_coeff * y + 1 + (x % 17))
        for y in range(H)
        for x in range(W)
    ]


def fp16_rne_int(n):
    """FP16 round-to-nearest-even of an integer (struct '<e' semantics)."""
    return struct.unpack("<e", struct.pack("<e", n))[0]


def rounding_predictions(n):
    """All candidate rounding models for an integer sum in [0, 4096).

    In [2048, 4096) FP16 spacing is 2, so odd sums are halfway ties.
    For positive sums half-away-from-zero coincides with upward
    rounding; the two are indistinguishable on positive-only data.
    """
    if not (0 <= n < 4096):
        raise ValueError("rounding probe supports sums in [0, 4096)")
    if n < 2048 or n % 2 == 0:
        return {
            name: n
            for name in ("nearest_even", "toward_zero", "upward", "ties_odd", "half_away")
        }
    lo, hi = n & ~1, (n & ~1) + 2
    even, odd = (lo, hi) if lo % 4 == 0 else (hi, lo)
    return {
        "nearest_even": even,
        "toward_zero": lo,
        "upward": hi,
        "ties_odd": odd,
        "half_away": hi,
    }


# ---------------------------------------------------------------------------
# Patch geometry predictions
# ---------------------------------------------------------------------------

def patch_indices(y, x, W, patch):
    """(py, px, ly, lx) for a logical output position under a patch."""
    pw, ph = patch_geometry(patch)["pw"], patch_geometry(patch)["ph"]
    return y // ph, x // pw, y % ph, x % pw


def row_major_offset(y, x, W):
    return y * W + x


def patch_major_offset(y, x, W, patch):
    """Candidate patch-by-patch L2 offset (patch-major order).

    Patches are visited in row-major patch order, rows inside a
    patch in row-major order. This is an L2-offset hypothesis, not a
    DMA-dump prediction: a patch-major L2 plane needs a patch-matched
    DMA plane (docs: patch 0x02 wrote only the first 4 elements per
    DMA row). When Pw == W it coincides with row-major for every
    position, so it cannot separate patches at W=64.
    """
    py, px, ly, lx = patch_indices(y, x, W, patch)
    pw, ph = patch_geometry(patch)["pw"], patch_geometry(patch)["ph"]
    n_px = (W + pw - 1) // pw
    return (py * n_px + px) * ph * pw + ly * pw + lx


def patch_offset_diff_count(H, W, patch_a, patch_b):
    """Positions whose patch-major offsets differ between two patches."""
    return sum(
        patch_major_offset(y, x, W, patch_a) != patch_major_offset(y, x, W, patch_b)
        for y in range(H)
        for x in range(W)
    )


def patch_rowmajor_vs_patchmajor_count(H, W, patch):
    return sum(
        patch_major_offset(y, x, W, patch) != row_major_offset(y, x, W)
        for y in range(H)
        for x in range(W)
    )


def predict_patch_values(H, W, patch, model, b_coeff=None):
    """Predicted DMA values {(y, x): integer sum or None}.

    Models: 'row_major' (oracle; matches H=2/4/6 hardware dumps),
    'py_shift' (candidate failure mode: rows with py > 0 receive the
    oracle value of row y - Ph, i.e. the same ly in the previous
    patch; py=0 rows are exact). H=8 uses the bounded b_coeff=128
    oracle from asahi_elementwise so geometry is not confounded by
    FP16 rounding.
    """
    if b_coeff is None:
        b_coeff = 128 if H == 8 else 256
    oracle = {(y, x): total for y, x, _a, _b, total in add_inputs(H, W, b_coeff)}
    if model == "row_major":
        return dict(oracle)
    if model == "py_shift":
        ph = patch_geometry(patch)["ph"]
        return {
            (y, x): oracle[(y - ph, x)] if y // ph > 0 else oracle[(y, x)]
            for y in range(H)
            for x in range(W)
        }
    raise ValueError(f"unknown patch model {model!r}")


def patch_value_diff_count(H, W, patch, model_a="row_major", model_b="py_shift"):
    a = predict_patch_values(H, W, patch, model_a)
    b = predict_patch_values(H, W, patch, model_b)
    return sum(a[k] != b[k] for k in a)


# ---------------------------------------------------------------------------
# Tile geometry predictions (Common 0x0028)
# ---------------------------------------------------------------------------

def tile_starts(H, tile_height, overlap):
    """Candidate tile starts advancing by tile_height - overlap."""
    if not (1 <= tile_height <= H and 0 <= overlap < tile_height):
        raise ValueError("unsupported tile geometry")
    starts, start = [], 0
    while start < H:
        starts.append(start)
        start += tile_height - overlap
    return starts


def predict_tile_values(H, W, tile_height, overlap, model, b_coeff=256):
    """Predicted DMA values {(y, x): integer sum or None (canary)}.

    Models: 'advance' (every tile writes its rows; final dump is the
    oracle -- matches the H=4 tile-height 2 / overlap 1 hardware run),
    'single_tile' (only the first tile_height rows written, remaining
    rows left as canary), 'overlap_repeat_next' (candidate failure
    mode: each tile after the first writes its first row into the
    overlapping row but computes it from the next source row).
    """
    oracle = {(y, x): total for y, x, _a, _b, total in add_inputs(H, W, b_coeff)}
    if model == "advance":
        return dict(oracle)
    if model == "single_tile":
        return {
            (y, x): oracle[(y, x)] if y < tile_height else None
            for y in range(H)
            for x in range(W)
        }
    if model == "overlap_repeat_next":
        repeat = {s for s in tile_starts(H, tile_height, overlap)[1:] if s + 1 < H}
        return {
            (y, x): oracle[(y + 1, x)] if y in repeat else oracle[(y, x)]
            for y in range(H)
            for x in range(W)
        }
    raise ValueError(f"unknown tile model {model!r}")


def tile_value_diff_count(H, W, tile_height, overlap, model_a, model_b):
    a = predict_tile_values(H, W, tile_height, overlap, model_a)
    b = predict_tile_values(H, W, tile_height, overlap, model_b)
    return sum(a[k] != b[k] for k in a)


# ---------------------------------------------------------------------------
# Padding predictions (Common 0x0028 high fields only; H16+)
# ---------------------------------------------------------------------------

def predict_pad_values(H, W, pad_top, pad_bottom, model, b_coeff=256):
    """Predicted DMA values {(y, x): integer sum or 0}.

    Models: 'ignore' (oracle), 'shift_top' (first pad_top rows zero,
    row y >= pad_top gets oracle of y - pad_top), 'zero_bottom_tail'
    (last pad_bottom rows zero, other rows exact). Padding fields are
    H16 candidates; on H13 they sit in 0x0028 pad bits and the
    PadTop=1 hardware attempt faulted, so these are decode-only
    predictions, never submission targets.
    """
    if pad_top < 0 or pad_bottom < 0 or pad_top + pad_bottom >= H:
        raise ValueError("unsupported padding geometry")
    oracle = {(y, x): total for y, x, _a, _b, total in add_inputs(H, W, b_coeff)}
    if model == "ignore":
        return dict(oracle)
    if model == "shift_top":
        return {
            (y, x): 0 if y < pad_top else oracle[(y - pad_top, x)]
            for y in range(H)
            for x in range(W)
        }
    if model == "zero_bottom_tail":
        return {
            (y, x): 0 if y >= H - pad_bottom else oracle[(y, x)]
            for y in range(H)
            for x in range(W)
        }
    raise ValueError(f"unknown pad model {model!r}")


def pad_value_diff_count(H, W, pad_top, pad_bottom, model):
    return sum(
        predict_pad_values(H, W, pad_top, pad_bottom, "ignore")[k]
        != predict_pad_values(H, W, pad_top, pad_bottom, model)[k]
        for k in predict_pad_values(H, W, pad_top, pad_bottom, "ignore")
    )


# ---------------------------------------------------------------------------
# Self-test (offline, synthetic descriptors only)
# ---------------------------------------------------------------------------

def run_selftest():
    # --- Patch decoding: 0x26 = 256 elements, 0x36 = 512 elements. ---
    assert patch_geometry(0x26) == {
        "raw": 0x26, "w_exp": 6, "h_exp": 2, "pw": 64, "ph": 4,
        "elements": 256, "other_bits": 0,
    }
    assert patch_geometry(0x36)["elements"] == 512
    assert patch_geometry(0x36)["ph"] == 8
    assert patch_geometry(0x16) == {
        "raw": 0x16, "w_exp": 6, "h_exp": 1, "pw": 64, "ph": 2,
        "elements": 128, "other_bits": 0,
    }
    assert patch_geometry(0x02)["pw"] == 4 and patch_geometry(0x02)["ph"] == 1
    assert patch_geometry(0x44)["pw"] == 16 and patch_geometry(0x44)["ph"] == 16
    assert patch_geometry(0x09)["pw"] == 512 and patch_geometry(0x09)["ph"] == 1
    for w_exp, h_exp in ((6, 2), (6, 3), (6, 1), (2, 0), (4, 4), (9, 0)):
        assert patch_geometry(encode_patch(w_exp, h_exp))["w_exp"] == w_exp
        assert patch_geometry(encode_patch(w_exp, h_exp))["h_exp"] == h_exp
    # 0x002c high bits are not padding: exponents unchanged, flagged
    # as other_bits only.
    decoded = decode_common_002c(packet_values(make_packet(0x2c, 0x126))[0])
    assert decoded["patch_w_exp"] == 6 and decoded["patch_h_exp"] == 2
    assert decoded["other_bits"] == 0x100
    print("patch decode: 0x26=64x4/256, 0x36=64x8/512, 0x16=64x2/128; "
          "0x002c high bits are other_bits, not padding")

    # --- Tile word decoding: low bits on H13, high fields decode-only. ---
    assert encode_tile_0028(6) == 6
    assert encode_tile_0028(2, overlap=1) == 2 | (1 << 16)
    assert decode_tile_word(encode_tile_0028(128, overlap=1, pad_top=2, pad_bottom=3)) == {
        "raw": encode_tile_0028(128, overlap=1, pad_top=2, pad_bottom=3),
        "tile_height": 128, "tile_overlap": 1, "pad_top": 2,
        "pad_bottom": 3, "other_bits": 0,
    }
    # The faulting PadTop=1 word decodes offline only; never build a
    # descriptor from it (asahi_elementwise has no pad parameter).
    assert encode_tile_0028(1, pad_top=1) == 0x00200001
    assert decode_tile_word(0x00200001)["pad_top"] == 1
    assert decode_tile_word(0x00200001)["tile_height"] == 1
    for bad in ((0,), (0x8000,), (2, 2)):
        try:
            encode_tile_0028(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"encode_tile_0028{bad} should reject")
    print("tile decode: 0x0028 low=height, high=overlap/pads (H16 candidate, "
          "decode-only); fault word 0x00200001 decodes, no descriptor built")

    # --- Synthetic descriptors: patch word only differs; oracle identical. ---
    d26, d36 = h13_patch_h6.descriptor(0x26), h13_patch_h6.descriptor(0x36)
    regs26, off26 = task_values(d26, 0)
    assert regs26[0x28] == 6 and regs26[0x2c] == 0x26
    assert [i for i in range(len(d26)) if d26[i] != d36[i]] == [off26[0x2c]]
    assert h13_patch_h6.validate(d26, 0x26)[2] == h13_patch_h6.validate(d36, 0x36)[2]
    print("H=6 W=64 descriptors: differ only at 0x002c; row-major oracle identical")

    # --- Patch boundary separation: py, patch-major, py_shift. ---
    assert [patch_indices(y, 0, 64, 0x26)[0] for y in range(6)] == [0, 0, 0, 0, 1, 1]
    assert [patch_indices(y, 0, 64, 0x36)[0] for y in range(6)] == [0] * 6
    assert [patch_indices(y, 0, 64, 0x26)[0] for y in range(8)] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert [patch_indices(y, 0, 144, 0x26)[0] for y in range(4)] == [0] * 4
    # Pw == W at W=64: patch-major coincides with row-major for both.
    assert patch_rowmajor_vs_patchmajor_count(6, 64, 0x26) == 0
    assert patch_rowmajor_vs_patchmajor_count(6, 64, 0x36) == 0
    assert patch_rowmajor_vs_patchmajor_count(8, 64, 0x26) == 0
    assert patch_offset_diff_count(6, 64, 0x26, 0x36) == 0
    assert patch_offset_diff_count(8, 64, 0x26, 0x36) == 0
    # At W=144, patch-major offsets separate 0x26/0x36 (320 positions)
    # and differ from row-major (512) -- but H=2/4 hardware passed the
    # row-major oracle for both, so patch-major is falsified as a DMA
    # dump model in that layout; it remains an L2-offset hypothesis.
    assert patch_rowmajor_vs_patchmajor_count(4, 144, 0x26) == 512
    assert patch_rowmajor_vs_patchmajor_count(4, 144, 0x36) == 512
    assert patch_offset_diff_count(4, 144, 0x26, 0x36) == 320
    # py_shift separates 0x26 from 0x36 at H=6/H=8 only.
    assert patch_value_diff_count(6, 64, 0x26) == 128  # rows 4..5
    assert patch_value_diff_count(6, 64, 0x36) == 0
    assert patch_value_diff_count(8, 64, 0x26) == 256  # rows 4..7
    assert patch_value_diff_count(8, 64, 0x36) == 0
    assert patch_value_diff_count(4, 144, 0x26) == 0  # no py > 0 at H<=4
    assert patch_value_diff_count(4, 144, 0x36) == 0
    # Elementwise H=8 (bounded oracle) also has identical row-major
    # banks for both patches; geometry separation is py_shift only.
    assert elementwise_validate(elementwise_descriptor(8, 288, 0x26))[2] == \
        elementwise_validate(elementwise_descriptor(8, 288, 0x36))[2]
    print("patch boundary: patch-major indistinguishable at W=64 (Pw==W); "
          "py_shift separates 0x26/0x36 at H=6 (128) and H=8 (256), "
          "not at H<=4")

    # --- Tile boundary: advance vs single-tile vs overlap_repeat_next. ---
    assert tile_value_diff_count(4, 144, 2, 0, "advance", "single_tile") == 288  # rows 2..3
    assert tile_value_diff_count(4, 144, 4, 0, "advance", "single_tile") == 0  # tile_height >= H
    assert tile_value_diff_count(6, 64, 6, 0, "advance", "single_tile") == 0
    assert tile_value_diff_count(4, 144, 2, 1, "advance", "overlap_repeat_next") == 288  # rows 1, 2
    assert tile_value_diff_count(4, 144, 2, 0, "advance", "overlap_repeat_next") == 144  # row 2
    assert tile_value_diff_count(6, 64, 4, 1, "advance", "overlap_repeat_next") == 64  # row 3
    assert tile_value_diff_count(4, 144, 4, 0, "advance", "overlap_repeat_next") == 0
    # asahi_elementwise tile_height=2 / overlap=1 keeps the row-major
    # oracle (matches the H=4 hardware control; overlap is scheduling
    # only in that layout).
    tile_desc = elementwise_descriptor(4, 288, 0x26, tile_height=2, tile_overlap=1)
    assert task_values(tile_desc, 0)[0][0x28] == 2 | (1 << 16)
    assert elementwise_validate(tile_desc, tile_height=2, tile_overlap=1)[2] == \
        elementwise_validate(elementwise_descriptor(4, 288, 0x26))[2]
    print("tile boundary: single_tile separates when tile_height < H; "
          "overlap_repeat_next separates at rows 1,2 (H=4, TH=2, ov=1); "
          "advance matches the H=4 hardware control")

    # --- Padding: 0x0028 high fields only, decode-only predictions. ---
    assert pad_value_diff_count(4, 144, 1, 0, "shift_top") == 576  # all rows shift
    assert pad_value_diff_count(4, 144, 0, 1, "zero_bottom_tail") == 144  # last row only
    assert pad_value_diff_count(4, 144, 0, 0, "shift_top") == 0
    print("padding: shift_top / zero_bottom_tail predictions separate "
          "pad=0 from pad>0 offline; H13 pad bits are decode-only")

    # --- FP16 rounding: exact rules, H=6/H=8 bounded vs original H=8. ---
    assert fp16_rne_int(2049) == 2048.0 and fp16_rne_int(2051) == 2052.0
    assert fp16_rne_int(2053) == 2052.0
    assert rounding_predictions(2049) == {
        "nearest_even": 2048, "toward_zero": 2048, "upward": 2050,
        "ties_odd": 2050, "half_away": 2050,
    }
    assert rounding_predictions(2051)["nearest_even"] == 2052
    assert rounding_predictions(2051)["ties_odd"] == 2050
    for n in range(0, 4096):
        assert rounding_predictions(n)["nearest_even"] == fp16_rne_int(n)
    # H=6 W=64: maximum sum 1516 < 2048, all sums exact -- rounding
    # mode is indistinguishable and cannot explain any H=6 mismatch.
    h6 = add_inputs(6, 64, 256)
    assert max(total for *_rest, total in h6) == 1516
    assert all(fp16_rne_int(total) == total for *_rest, total in h6)
    # Bounded H=8 (asahi_elementwise b_coeff=128): maximum 1272, exact.
    h8_bounded = add_inputs(8, 144, 128)
    assert max(total for *_rest, total in h8_bounded) == 1272
    assert all(fp16_rne_int(total) == total for *_rest, total in h8_bounded)
    assert all(len({rounding_predictions(total)[k] for k in rounding_predictions(total)}) == 1
               for *_rest, total in h8_bounded)
    # Original H=8 (b_coeff=256): 60 inexact sums, all in row 7.
    # nearest_even disagrees with toward_zero/upward at 30 positions
    # each (different sets) and with ties_odd at 60; half_away ==
    # upward everywhere on positive-only data.
    misses = {name: 0 for name in ("nearest_even", "toward_zero", "upward", "ties_odd", "half_away")}
    inexact_rows, inexact_count = set(), 0
    for y, x, _a, _b, total in add_inputs(8, 144, 256):
        if fp16_rne_int(total) != total:
            inexact_rows.add(y)
            inexact_count += 1
        for name, pred in rounding_predictions(total).items():
            misses[name] += pred != fp16_rne_int(total)
    assert inexact_count == 60 and inexact_rows == {7}
    assert misses == {
        "nearest_even": 0, "toward_zero": 30, "upward": 30,
        "ties_odd": 60, "half_away": 30,
    }
    print("FP16 rounding: H=6 max 1516 and bounded H=8 max 1272 are "
          "exact (all models agree); original H=8 has 60 ties in row 7 "
          "only, toward_zero/upward disagree with RNE at 30 each, "
          "ties_odd at 60, half_away == upward on positive data")
    print("SELFTEST PASS: h13_patch_tile_probe.py")


def print_predictions():
    """Print the offline prediction tables (no hardware)."""
    print("patch geometry (Common 0x002c):")
    for word in (0x02, 0x16, 0x26, 0x36, 0x44, 0x09):
        g = patch_geometry(word)
        print(f"  {word:#04x}: Pw={g['pw']} Ph={g['ph']} elements={g['elements']}")
    print("py_shift vs row_major differing positions (W=64):")
    for H in (4, 6, 8):
        for patch in (0x26, 0x36):
            print(f"  H={H} patch={patch:#x}: "
                  f"{patch_value_diff_count(H, 64, patch)} differing")
    print("patch-major offset diff 0x26 vs 0x36: "
          f"H=4 W=144: {patch_offset_diff_count(4, 144, 0x26, 0x36)}, "
          f"H=6 W=64: {patch_offset_diff_count(6, 64, 0x26, 0x36)}")
    print("tile advance vs single_tile differing positions:")
    for H, th, ov in ((4, 2, 1), (4, 4, 0), (6, 4, 1)):
        print(f"  H={H} tile_height={th} overlap={ov}: "
              f"{tile_value_diff_count(H, 144 if H == 4 else 64, th, ov, 'advance', 'single_tile')}")
    print("pad predictions are Common 0x0028 high fields only (H16 "
          "candidate, decode-only on H13); 0x002c is patch, not padding.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true", help="run offline self-test")
    parser.add_argument("--predict", action="store_true", help="print prediction tables only")
    args = parser.parse_args()
    if args.predict and not args.selftest:
        print_predictions()
        return
    run_selftest()
    if args.predict:
        print_predictions()


if __name__ == "__main__":
    main()
