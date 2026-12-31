"""Offline Python-first probe for ANE compiler cross-swaps. No device access.

Generates printable H=2 / H=4 two-source add descriptors (width 144,
first-source pitch 0x480c = 288) whose second-source row strides differ
(H=2: +288, H=4: +304), then applies the existing ``cross_swap`` to make
the two 0x4824-only swapped descriptors (C: H=2 with +304, D: H=4 with
+288). Every case is decoded with ``task_values`` / ``decode_l2_4824`` and
checked with the existing host oracle ``asahi_elementwise.validate``
(L2 bounds, DMA guards, exact FP16 sums).

Predictions use a *fixed-producer* oracle in the style of
``asahi_fixed_stride`` / ``asahi_add_oracle.stride_outputs``: the L2
producer is laid out at natural pitch (PITCH = 288 bytes/row) with a
distinguishable value per physical row, independently of 0x4824. A
descriptor's prediction reads Src1 at ``0x4808 + y*0x4810`` and Src2 at
``0x481c + y*step_signed`` (step decoded signed from 0x4824). Swapping
only 0x4824 therefore changes only the Src2 read window, so the
original and swapped predictions must differ exactly where the two read
windows pick up different producer values. This is a discriminator
model for the PE read stride, not the DMA-loaded ``validate`` oracle:
``validate`` models the DMA load placing logical row ``y`` at
``base + y*step`` for the descriptor's own step, so its expected output
is the logical row order for every step.

A signed control (H=2, step -288, encoded ``0x1ffee0``) mirrors the
hardware-proved case from ``docs/results/asahi-reg-631fbbd.md``
(``output: 0 bad of 288``) and checks the signed decode and prediction.

Synthetic only: these are generated descriptors, not genuine macOS
compiler exports. A genuine H=2/H=4 compiler pair with matching width
and different second-source row strides still requires a macOS
``h13g`` export (see ``scripts/macos_pe_capture.py``); this probe does
not claim compiler or hardware validation of the swaps.

Run offline only: ``.ci/whisper-venv/bin/python scripts/compiler_crossswap_probe.py``
"""
import hashlib
import struct

from asahi_elementwise import DMA, GUARD, PITCH, WIDTH, descriptor, validate
from asahi_pe_audit import cross_swap
from h13_common_decode import decode_l2_4824, task_values

PATCH = 0x26
# Fixed producer: enough natural-pitch rows for the largest read window
# (H=4, +304: last read ends at offset 3*304 + PITCH = 1200 < 5*PITCH).
PRODUCER_ROWS = 5


def _fp16_exact(value):
    return struct.unpack("<e", struct.pack("<e", value))[0] == value


def _src1_value(p, x):
    return x + 32 * p


def _src2_value(p, x):
    return 256 * p + 1 + (x % 17)


def _producer(value_fn):
    buf = bytearray(PRODUCER_ROWS * PITCH)
    for p in range(PRODUCER_ROWS):
        for x in range(WIDTH):
            v = value_fn(p, x)
            if not _fp16_exact(v):
                raise ValueError("producer value is not exact FP16")
            struct.pack_into("<e", buf, p * PITCH + 2 * x, v)
    return buf


SRC1_PRODUCER = _producer(_src1_value)
SRC2_PRODUCER = _producer(_src2_value)


def _region(height):
    return 304 * height + 64


def _decode(data):
    regs, offsets = task_values(data, 0)
    height = regs[0] >> 16
    width = regs[0] & 0x7FFF
    if height not in (2, 4) or width != WIDTH or regs[0x14] != regs[0]:
        raise ValueError("inconsistent dimensions")
    if regs[0x480c] != PITCH or regs[0x4810] != PITCH:
        raise ValueError("expected first-source pitch 288")
    if regs[0x4834] != 2 * _region(height):
        raise ValueError("unexpected result base")
    decoded = decode_l2_4824(regs)
    if decoded is None or decoded["other_bits"] != 0:
        raise ValueError("unexpected 0x4824 encoding")
    if regs[0x4824] != (decoded["stride_bytes"] & 0x1FFFF0):
        raise ValueError("0x4824 encoding does not round-trip")
    return regs, offsets, height, decoded["stride_bytes"]


def predict(data):
    """Fixed-producer prediction for one descriptor.

    Returns ``(predicted FP16 bytes, regs, offsets, signed step)``.
    Raises ValueError if any read leaves its L2 region, the fixed
    producer, or produces a non-exact FP16 sum.
    """
    regs, offsets, height, step = _decode(data)
    region = _region(height)
    values = []
    for y in range(height):
        a_addr = regs[0x4808] + y * regs[0x4810]
        b_addr = regs[0x481c] + y * step
        if a_addr % 16 or b_addr % 16:
            raise ValueError("unaligned L2 read")
        if not (0 <= a_addr and a_addr + PITCH <= region):
            raise ValueError("Src1 read outside its L2 region")
        if not (region <= b_addr and b_addr + PITCH <= 2 * region):
            raise ValueError("Src2 read outside its L2 region")
        if a_addr + PITCH > len(SRC1_PRODUCER) or b_addr - region + PITCH > len(SRC2_PRODUCER):
            raise ValueError("read outside fixed producer")
        for x in range(WIDTH):
            a = struct.unpack_from("<e", SRC1_PRODUCER, a_addr + 2 * x)[0]
            b = struct.unpack_from("<e", SRC2_PRODUCER, b_addr - region + 2 * x)[0]
            total = a + b
            if not _fp16_exact(total):
                raise ValueError("predicted sum is not exact FP16")
            values.append(total)
    return struct.pack(f"<{len(values)}e", *values), regs, offsets, step


def _producer_read(buf, offset, x):
    return struct.unpack_from("<e", buf, offset + 2 * x)[0]


def _expected_diff_indices(orig, swapped):
    """Differing output indices from producer windows, without predictions.

    Src1 reads are identical (same base/step), so an output element
    differs iff the Src2 producer values at the two read windows differ.
    """
    orig_regs, _, _, orig_step = _decode(orig)
    swap_regs, _, _, swap_step = _decode(swapped)
    if orig_regs[0x4808] != swap_regs[0x4808] or orig_regs[0x481c] != swap_regs[0x481c]:
        raise ValueError("cross-swap changed a read base")
    height = orig_regs[0] >> 16
    region = _region(height)
    diff = []
    for y in range(height):
        for x in range(WIDTH):
            a = _producer_read(SRC2_PRODUCER, orig_regs[0x481c] + y * orig_step - region, x)
            b = _producer_read(SRC2_PRODUCER, swap_regs[0x481c] + y * swap_step - region, x)
            if a != b:
                diff.append(y * WIDTH + x)
    return diff


def _prediction_diff_indices(orig_pred, swapped_pred):
    return [i for i in range(len(orig_pred) // 2)
            if orig_pred[2 * i:2 * i + 2] != swapped_pred[2 * i:2 * i + 2]]


def _check_swap(orig, swapped, label):
    orig_regs, orig_offsets, _, _ = _decode(orig)
    swap_regs, swap_offsets, _, _ = _decode(swapped)
    if orig_offsets != swap_offsets:
        raise ValueError(f"{label}: cross-swap moved register packets")
    differing = [i for i in range(0, len(orig), 4) if orig[i:i + 4] != swapped[i:i + 4]]
    if differing != [orig_offsets[0x4824]]:
        raise ValueError(f"{label}: cross-swap changed more than 0x4824")
    if swap_regs != {**orig_regs, 0x4824: swap_regs[0x4824]}:
        raise ValueError(f"{label}: decoded registers differ beyond 0x4824")
    validate(swapped)  # existing host oracle + guard checks for the swap
    return swap_regs


def run_selftest():
    a = descriptor(2, 288, PATCH)
    b = descriptor(4, 304, PATCH)
    c, d = cross_swap(a, b)

    for label, data in zip("ABCD", (a, b, c, d)):
        validate(data)  # DMA-loaded host oracle + guard checks
        regs, _, height, step = _decode(data)
        print(f"{label} H={height} W={WIDTH} patch={PATCH:#x} 0x480c={regs[0x480c]} "
              f"0x4824={regs[0x4824]:#x} step={step} sha256={hashlib.sha256(data).hexdigest()[:16]} "
              f"host guards OK")

    _check_swap(a, c, "A->C")
    _check_swap(b, d, "B->D")
    print("cross-swaps change exactly one word (0x4824) and decode identically otherwise")

    a_pred, _, _, _ = predict(a)
    b_pred, _, _, _ = predict(b)
    c_pred, _, _, _ = predict(c)
    d_pred, _, _, _ = predict(d)
    for label, orig, orig_pred, swapped, swapped_pred in (
            ("A->C", a, a_pred, c, c_pred), ("B->D", b, b_pred, d, d_pred)):
        if orig_pred == swapped_pred:
            raise ValueError(f"{label}: predictions do not distinguish the stride variants")
        expected = _expected_diff_indices(orig, swapped)
        actual = _prediction_diff_indices(orig_pred, swapped_pred)
        if actual != expected or not expected:
            raise ValueError(f"{label}: differing elements do not match the producer-window prediction")
        if any(i < WIDTH for i in actual):
            raise ValueError(f"{label}: row 0 differs, but row 0 reads the same base")
        print(f"{label}: predictions distinguish stride variants, "
              f"{len(actual)} differing FP16 elements (row 0 identical, rows >=1 only)")

    # Signed control: H=2, step -288, encoding 0x1ffee0.
    signed = descriptor(2, -288, PATCH)
    validate(signed)
    s_regs, _, s_height, s_step = _decode(signed)
    if (s_height, s_step, s_regs[0x4824]) != (2, -288, 0x1ffee0):
        raise ValueError("signed 0x4824 control did not decode as -288 / 0x1ffee0")
    s_pred, _, _, _ = predict(signed)
    diff = _prediction_diff_indices(a_pred, s_pred)
    if diff != list(range(2 * WIDTH)):
        raise ValueError("signed -288 prediction should differ from +288 in every element")
    print(f"S H=2 step=-288 0x4824={s_regs[0x4824]:#x} signed decode OK, "
          f"prediction differs from +288 in exactly {len(diff)} elements (both rows read swapped windows)")

    print("SELFTEST PASS: compiler_crossswap_probe.py")


if __name__ == "__main__":
    run_selftest()
