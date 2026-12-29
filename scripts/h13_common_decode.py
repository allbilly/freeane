"""H13 (ZinAneTd<7u>) Common-block compiler-field decoder.

Decodes Common 0x0028, 0x002c, and 0x0030, and L2 0x4824, from HWX
register-write packets rather than fixed task byte offsets. Not a
descriptor generator or planner.

Examples:
  python3 h13_common_decode.py capture.hwx 0x400
  python3 h13_common_decode.py --test
  python3 h13_common_decode.py --test /path/to/pinned/ane

Fixture tests expect public H13 HWX captures from
allbilly/ane@388a6e689c13ac64e3b7ce9c60b2bb941270c252.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import unittest

COMMON_0028_ADDR = 0x0028
COMMON_002C_ADDR = 0x002C
COMMON_0030_ADDR = 0x0030
L2_4824_ADDR = 0x4824

# L2 0x4824: Src2 row stride, 17-bit signed value in [20:4], 16 B units.
H13_L2_STRIDE_SHIFT = 4
H13_L2_STRIDE_MASK = 0x001FFFF0
H13_L2_STRIDE_OTHER_MASK = 0xFFE0000F

# Common 0x0028 (ZinAneTd<7u> +0x1fc)
H13_0028_TILE_HEIGHT_MASK = 0x00007FFF
H13_0028_TILE_OVERLAP_SHIFT = 16
H13_0028_TILE_OVERLAP_MASK = 0x001F0000
H13_0028_PAD_TOP_SHIFT = 21
H13_0028_PAD_TOP_MASK = 0x03E00000
H13_0028_PAD_BOTTOM_SHIFT = 26
H13_0028_PAD_BOTTOM_MASK = 0x7C000000
H13_0028_UNWRITTEN_M1_MASK = 0x80008000  # [15], [31] unwritten in M1 build

# Common 0x002c (ZinAneTd<7u> +0x200)
H13_002C_PATCH_W_EXP_SHIFT = 0
H13_002C_PATCH_W_EXP_MASK = 0x0000000F
H13_002C_PATCH_H_EXP_SHIFT = 4
H13_002C_PATCH_H_EXP_MASK = 0x000000F0
H13_002C_UNWRITTEN_M1_MASK = 0xFFFFFF00  # [31:8] unwritten in M1 build (0/969)

# Common 0x0030 (ZinAneTd<7u> +0x204)
# M1 Src1 LUT dword_1A75D1BE0[0..3] = {0x4, 0x8, 0x2, 0x1}
H13_0030_SRC1_BCAST_SHIFT = 0
H13_0030_SRC1_BCAST_MASK = 0x0000000F
H13_0030_SRC2_BCAST_SHIFT = 4
H13_0030_SRC2_BCAST_MASK = 0x000000F0
H13_0030_SRC1_TRANSPOSE = 1 << 8   # 0x100
H13_0030_SRC2_TRANSPOSE = 1 << 9   # 0x200
H13_0030_OUT_C_TO_W = 1 << 10      # 0x400
H13_0030_UNWRITTEN_M1_MASK = 0xFFFFF800  # [31:11] unwritten in M1 build (0/969)

BCAST_AXIS_BITS = (
    (1 << 0, "W"),  # axis 4
    (1 << 1, "H"),  # axis 3
    (1 << 2, "D"),  # axis 1
    (1 << 3, "C"),  # axis 2
)


def _decode_bcast_axes(nibble: int) -> list[str]:
    return [name for bit, name in BCAST_AXIS_BITS if nibble & bit]


def decode_common_0028(regs: dict[int, int]) -> dict | None:
    """Decode Common 0x0028; returns None if absent, preserving explicit 0 writes."""
    if COMMON_0028_ADDR not in regs:
        return None
    v = regs[COMMON_0028_ADDR] & 0xFFFFFFFF
    return {
        "raw": v,
        "tile_height": v & H13_0028_TILE_HEIGHT_MASK,
        "tile_overlap": (v & H13_0028_TILE_OVERLAP_MASK) >> H13_0028_TILE_OVERLAP_SHIFT,
        "pad_top": (v & H13_0028_PAD_TOP_MASK) >> H13_0028_PAD_TOP_SHIFT,
        "pad_bottom": (v & H13_0028_PAD_BOTTOM_MASK) >> H13_0028_PAD_BOTTOM_SHIFT,
        "other_bits": v & H13_0028_UNWRITTEN_M1_MASK,
    }


def decode_common_002c(regs: dict[int, int]) -> dict | None:
    """Decode Common 0x002c raw patch exponents; returns None if absent."""
    if COMMON_002C_ADDR not in regs:
        return None
    v = regs[COMMON_002C_ADDR] & 0xFFFFFFFF
    return {
        "raw": v,
        "patch_w_exp": (v & H13_002C_PATCH_W_EXP_MASK) >> H13_002C_PATCH_W_EXP_SHIFT,
        "patch_h_exp": (v & H13_002C_PATCH_H_EXP_MASK) >> H13_002C_PATCH_H_EXP_SHIFT,
        "other_bits": v & H13_002C_UNWRITTEN_M1_MASK,
    }


def decode_common_0030(regs: dict[int, int]) -> dict | None:
    """Decode Common 0x0030 PE broadcast/transpose flags; returns None if absent."""
    if COMMON_0030_ADDR not in regs:
        return None
    v = regs[COMMON_0030_ADDR] & 0xFFFFFFFF
    src1_bcast = (v & H13_0030_SRC1_BCAST_MASK) >> H13_0030_SRC1_BCAST_SHIFT
    src2_bcast = (v & H13_0030_SRC2_BCAST_MASK) >> H13_0030_SRC2_BCAST_SHIFT
    return {
        "raw": v,
        "src1_bcast": src1_bcast,
        "src1_bcast_axes": _decode_bcast_axes(src1_bcast),
        "src2_bcast": src2_bcast,
        "src2_bcast_axes": _decode_bcast_axes(src2_bcast),
        "src1_transpose": bool(v & H13_0030_SRC1_TRANSPOSE),
        "src2_transpose": bool(v & H13_0030_SRC2_TRANSPOSE),
        "out_c_to_w": bool(v & H13_0030_OUT_C_TO_W),
        "other_bits": v & H13_0030_UNWRITTEN_M1_MASK,
    }


def decode_l2_4824(regs: dict[int, int]) -> dict | None:
    """Decode L2 0x4824 (Src2 row stride, 17-bit signed value in [20:4], 16 B units).

    Returns None if absent, preserving explicit 0 writes. The sign bit is
    field bit 16 (word bit 20); only the value setter writes [20:4].
    """
    if L2_4824_ADDR not in regs:
        return None
    v = regs[L2_4824_ADDR] & 0xFFFFFFFF
    u17 = (v & H13_L2_STRIDE_MASK) >> H13_L2_STRIDE_SHIFT
    s17 = u17 - (1 << 17) if (u17 & (1 << 16)) else u17
    return {
        "raw": v,
        "stride_units_16b": s17,
        "stride_bytes": s17 * 16,
        "other_bits": v & H13_L2_STRIDE_OTHER_MASK,
    }


def u32(buf: bytes, offset: int) -> int:
    return struct.unpack_from("<I", buf, offset)[0]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def hwx_text(buf: bytes) -> bytes:
    """Extract the __text section from a subtype-4 (H13/H13G) HWX Mach-O image."""
    require(len(buf) >= 32 and u32(buf, 0) == 0xBEEFFACE and u32(buf, 8) == 4,
            "expected subtype-4 H13 HWX")
    pos = 32
    for _ in range(u32(buf, 16)):
        require(pos + 8 <= len(buf), "truncated load command")
        cmd, size = struct.unpack_from("<II", buf, pos)
        require(8 <= size <= len(buf) - pos, "invalid load command size")
        if cmd == 0x19:  # LC_SEGMENT_64
            require(size >= 72, "truncated segment")
            for j in range(u32(buf, pos + 64)):
                sec = pos + 72 + 80 * j
                require(sec + 80 <= pos + size, "truncated section")
                if buf[sec:sec + 16].rstrip(b"\0") == b"__text":
                    sec_size = struct.unpack_from("<Q", buf, sec + 40)[0]
                    sec_off = u32(buf, sec + 48)
                    require(sec_size >= 40 and 0 < sec_off <= len(buf) - sec_size,
                            "invalid __text")
                    return buf[sec_off:sec_off + sec_size]
        pos += size
    raise ValueError("missing __text")


def packet_values(
    buf: bytes, start: int = 0, end: int | None = None
) -> tuple[dict[int, int], dict[int, int]]:
    """Parse H13 register-write packets; return (last_values, last_byte_offsets)."""
    end = len(buf) if end is None else end
    require(0 <= start <= end <= len(buf) and (end - start) % 4 == 0,
            "invalid packet range")
    values: dict[int, int] = {}
    offsets: dict[int, int] = {}
    pos = start
    while pos < end:
        hdr = u32(buf, pos)
        pos += 4
        if hdr == 0:  # zero-word padding convention in H13 HWX captures
            continue
        addr = hdr & 0x03FFFFFF
        count = (hdr >> 26) + 1
        require(addr % 4 == 0 and pos + 4 * count <= end, "invalid register packet")
        for i in range(count):
            reg = addr + 4 * i
            values[reg] = u32(buf, pos)
            offsets[reg] = pos
            pos += 4
    return values, offsets


def task_values(text: bytes, task: int) -> tuple[dict[int, int], dict[int, int]]:
    """Walk the H13 task chain (+0x1c next-task link) and decode one task's packets."""
    pos = 0
    while True:
        require(pos + 40 <= len(text), "truncated task")
        nxt = u32(text, pos + 28)
        require(nxt == 0 or pos + 40 <= nxt <= len(text), "invalid task link")
        if pos == task:
            header_size = 44 if u32(text, pos + 24) & (1 << 24) else 40
            return packet_values(text, pos + header_size, nxt or len(text))
        require(nxt != 0 and nxt <= task, "task offset not on H13 chain")
        pos = nxt


def make_packet(addr: int, *words: int) -> bytes:
    """Encode an H13 register-write packet: ((word_count - 1) << 26) | byte_addr."""
    require(addr % 4 == 0 and 0 < addr < (1 << 26) and 1 <= len(words) <= 64,
            "packet address or length out of range")
    header = ((len(words) - 1) << 26) | addr
    return struct.pack(f"<{len(words) + 1}I", header, *words)


class DecoderTests(unittest.TestCase):
    fixture_root: Path | None = None

    def test_absent_and_zero_through_packets(self):
        decoders = (
            (COMMON_0028_ADDR, decode_common_0028),
            (COMMON_002C_ADDR, decode_common_002c),
            (COMMON_0030_ADDR, decode_common_0030),
        )
        for addr, decode in decoders:
            with self.subTest(addr=hex(addr)):
                absent_vals, _ = packet_values(make_packet(0x40, 0))
                zero_vals, _ = packet_values(make_packet(addr, 0))
                self.assertIsNone(decode(absent_vals))
                decoded_zero = decode(zero_vals)
                self.assertIsNotNone(decoded_zero)
                self.assertEqual(decoded_zero["raw"], 0)

    def test_common_0028_fields_and_unwritten_bits(self):
        v = 0x80008000 | (3 << 26) | (2 << 21) | (1 << 16) | 128
        vals, _ = packet_values(make_packet(COMMON_0028_ADDR, v))
        self.assertEqual(
            decode_common_0028(vals),
            {
                "raw": v,
                "tile_height": 128,
                "tile_overlap": 1,
                "pad_top": 2,
                "pad_bottom": 3,
                "other_bits": 0x80008000,
            },
        )

    def test_common_002c_exponents_and_unwritten_bits(self):
        for word, w_exp, h_exp, other in (
            (0x44, 4, 4, 0),
            (0x09, 9, 0, 0),
            (0x144, 4, 4, 0x100),
        ):
            with self.subTest(word=hex(word)):
                vals, _ = packet_values(make_packet(COMMON_002C_ADDR, word))
                self.assertEqual(
                    decode_common_002c(vals),
                    {
                        "raw": word,
                        "patch_w_exp": w_exp,
                        "patch_h_exp": h_exp,
                        "other_bits": other,
                    },
                )

    def test_common_0030_flags_axes_and_unwritten_bits(self):
        vals_501, _ = packet_values(make_packet(COMMON_0030_ADDR, 0x501))
        self.assertEqual(
            decode_common_0030(vals_501),
            {
                "raw": 0x501,
                "src1_bcast": 0x1,
                "src1_bcast_axes": ["W"],
                "src2_bcast": 0x0,
                "src2_bcast_axes": [],
                "src1_transpose": True,
                "src2_transpose": False,
                "out_c_to_w": True,
                "other_bits": 0,
            },
        )
        vals_008, _ = packet_values(make_packet(COMMON_0030_ADDR, 0x008))
        self.assertEqual(decode_common_0030(vals_008)["src1_bcast_axes"], ["C"])

        vals_800, _ = packet_values(make_packet(COMMON_0030_ADDR, 0x800))
        decoded_800 = decode_common_0030(vals_800)
        self.assertEqual(decoded_800["other_bits"], 0x800)
        self.assertFalse(decoded_800["out_c_to_w"])

    def test_offset_independent_synthetic_packets(self):
        for target in (0xD8, 0x154):
            with self.subTest(target=hex(target)):
                # 40-byte zero task header + zero padding so 0x002c (2nd word) lands at target.
                text = bytes(target - 8) + make_packet(COMMON_0028_ADDR, 0x20, 0x44, 0x501)
                values, offsets = task_values(text, 0)
                self.assertEqual(offsets[COMMON_002C_ADDR], target)
                self.assertEqual(decode_common_002c(values)["patch_w_exp"], 4)
                self.assertEqual(decode_common_0030(values)["src1_bcast_axes"], ["W"])

    def test_l2_4824_signed_stride(self):
        # 0x1820: field (0x1820 >> 4) = 0x182 = 386 units -> 6176 bytes.
        vals, _ = packet_values(make_packet(L2_4824_ADDR, 0x1820))
        self.assertEqual(
            decode_l2_4824(vals),
            {"raw": 0x1820, "stride_units_16b": 386, "stride_bytes": 6176,
             "other_bits": 0},
        )
        # Sign bit (field bit 16 / word bit 20): field 0x1FFFF -> -1 unit.
        vals, _ = packet_values(make_packet(L2_4824_ADDR, 0x1FFFF0))
        self.assertEqual(decode_l2_4824(vals)["stride_units_16b"], -1)
        self.assertEqual(decode_l2_4824(vals)["stride_bytes"], -16)
        vals, _ = packet_values(make_packet(L2_4824_ADDR, 0xFFE0000F))
        self.assertEqual(decode_l2_4824(vals)["other_bits"], 0xFFE0000F)
        self.assertIsNone(decode_l2_4824({}))

    def test_truncated_packet_and_max_word_count(self):
        raw = make_packet(0x100, *range(64))
        vals, _ = packet_values(raw)
        self.assertEqual(vals[0x1FC], 63)
        with self.assertRaises(ValueError):
            packet_values(raw[:-4])

    def test_real_hwx_offsets(self):
        if self.fixture_root is None:
            self.skipTest("pass a pinned fixture checkout root")
        gelu_candidates = (
            "gpt2/training/orion/kernels/gelu_32_3072_forward/hwx/model.hwx",
            "gpt2/training/aneforge/kernels/gelu_32_3072_forward/hwx/model.hwx",
        )
        gelu_rel = next(
            (p for p in gelu_candidates if (self.fixture_root / p).is_file()),
            gelu_candidates[0],
        )
        cases = (
            ("hwx/tinygrad/sum.hwx", 0, 0x154, 0x04),
            (gelu_rel, 0x400, 0xD8, 0x44),
            (gelu_rel, 0xB00, 0xD8, 0x09),
        )
        for rel_path, task, expected_off, expected_word in cases:
            with self.subTest(filename=rel_path, task=hex(task)):
                text = hwx_text((self.fixture_root / rel_path).read_bytes())
                values, offsets = task_values(text, task)
                self.assertEqual(offsets[COMMON_002C_ADDR] - task, expected_off)
                self.assertEqual(u32(text, task + expected_off), expected_word)
                self.assertEqual(decode_common_002c(values)["raw"], expected_word)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="run unit/fixture tests")
    parser.add_argument("input", nargs="?", type=Path, help="HWX file or fixture root")
    parser.add_argument("task", nargs="?", default=0, type=lambda n: int(n, 0),
                        help="task byte offset inside __text (default: 0)")
    args = parser.parse_args()
    if args.test:
        DecoderTests.fixture_root = args.input
        unittest.main(argv=[__file__], verbosity=2)
    if args.input is None:
        parser.error("provide an H13 HWX file or use --test")
    values, offsets = task_values(hwx_text(args.input.read_bytes()), args.task)
    decoders = (
        (COMMON_0028_ADDR, decode_common_0028),
        (COMMON_002C_ADDR, decode_common_002c),
        (COMMON_0030_ADDR, decode_common_0030),
        (L2_4824_ADDR, decode_l2_4824),
    )
    out = {
        f"0x{addr:04x}": {
            "task_byte_offset": offsets[addr] - args.task if addr in offsets else None,
            "fields": decode(values),
        }
        for addr, decode in decoders
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
