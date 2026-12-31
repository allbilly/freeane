"""Synthetic packet tests only. These buffers cannot run on hardware."""
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from asahi_pe_audit import audit, cross_swap
from asahi_elementwise import descriptor, validate
from asahi_add_probe import prepare, check, SIZE, GUARD, SUBMIT
from asahi_add_oracle import bounded_max, rounding, stride_outputs
from h13_common_decode import make_packet, task_values


def fixture(height, stride, width=144, pitch=288, mode=0x30):
    common = [height << 16 | width] + [0] * 9 + [height, 0x26, 0, mode]
    return (bytes(40) + struct.pack("<15I", 13 << 26, *common)
            + make_packet(0x480c, pitch, 0, 0, 0, 0, 0, stride))


class CrossSwap(unittest.TestCase):
    def test_rounding(self):
        misses = rounding()
        self.assertEqual([len(v) for v in misses.values()], [0, 30, 30, 60])
        self.assertFalse(set(misses["toward_zero"]) & set(misses["upward"]))
        self.assertEqual({y for y, x in misses["ties_odd"]}, {7})
        self.assertLessEqual(bounded_max(), 2048)

    def test_fixed_producer(self):
        for h in (2, 4):
            outputs = stride_outputs(h)
            for word, direction in ((0x1ffee0, -1), (0, 0), (0x120, 1)):
                expected = [x+32*y+128*(h-1+direction*y)+1+x%17
                            for y in range(h) for x in range(144)]
                self.assertEqual(outputs[word], struct.pack(f"<{len(expected)}e", *expected))
            self.assertEqual(len(set(outputs.values())), 3)

    def test_hardware_oracle(self):
        self.assertEqual(SUBMIT.size, 152)
        for h in (2, 4, 8):
            for step in (-288, 288, 304):
                for patch in (0x26, 0x36):
                    cmd = descriptor(h, step, patch)
                    expected = prepare(cmd, h, step, patch)
                    actual = [bytearray(b) for b in expected]
                    check(expected, actual, h)
                    for bank, offset in ((0, GUARD), (1, GUARD), (2, GUARD),
                                         (2, GUARD-1), (2, SIZE-1)):
                        actual[bank][offset] ^= 1
                        with self.assertRaises(ValueError):
                            check(expected, actual, h)
                        actual[bank][offset] ^= 1
                    with self.assertRaises(ValueError):
                        prepare(cmd[:-4], h, step, patch)

    def test_guarded_geometry(self):
        for patch in (0x26, 0x36):
            a, b = descriptor(2, 288, patch), descriptor(4, 304, patch)
            for task in [a, b] + cross_swap(a, b):
                validate(task)
                _, offsets = task_values(task, 0)
                for reg in (0x13808, 0x1381c, 0x17804, 0x481c, 0x4834):
                    bad = bytearray(task)
                    struct.pack_into("<I", bad, offsets[reg], 0)
                    with self.assertRaises(ValueError):
                        validate(bad)

    def test_elementwise_layout(self):
        # ~/ane/examples/elementwise.py: reproduce the relevant packets
        # without importing the example (opens accel0 at module scope).
        common = [0x10001, 1, 0x2a, 64, 64, 0x10001, 1, 0x5000a021,
                  0x2041, 0x10001, 1, 4, 0, 0x33, 0, 0]
        l2 = [0, 0x1500172, 0, 16, 1056, 1024, 1024, 1088,
              16, 1056, 1024, 1024, 0x50017a, 2144, 0, 0, 0, 0]
        data = (bytes(0x124) + struct.pack("<17I", 15 << 26, *common)
                + make_packet(0x13800, 0x33881, 0x33880, *([0] * 26))
                + make_packet(0x4800, *l2)
                + make_packet(0x8800, 2 << 18, 0x3c000000, 0x3c000000, 0x3f800000))
        regs, offsets = task_values(data, 0)
        for addr, offset in ((0x2c, 0x154), (0x30, 0x158), (0x4824, 0x204)):
            self.assertEqual(offsets[addr], offset)
        self.assertEqual(regs[0x4824], 1056)
        self.assertEqual(audit("elementwise-layout", data), 1)
        with self.assertRaises(ValueError):
            cross_swap(data, fixture(4, 304))

    def test_one_word(self):
        a, b = fixture(2, 288), fixture(4, 304)
        c, d = cross_swap(a, b)
        self.assertEqual(c, fixture(2, 304))
        self.assertEqual(d, fixture(4, 288))
        self.assertEqual(task_values(c, 0)[0][0x2c], 0x26)

    def test_reject(self):
        for b in (fixture(2, 304), fixture(4, 288), fixture(4, 304, width=128),
                  fixture(4, 304, pitch=256), fixture(4, 304, mode=0)):
            with self.assertRaises(ValueError):
                cross_swap(fixture(2, 288), b)


if __name__ == "__main__":
    unittest.main()
