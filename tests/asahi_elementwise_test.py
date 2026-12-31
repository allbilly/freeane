"""Offline width-broadcast oracles for 0x0030 bits 0 and 4."""
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from asahi_elementwise import descriptor, validate, DMA, GUARD, WIDTH
from h13_common_decode import task_values


def expected_bank(h, flag):
    banks = validate(descriptor(h, 288, 0x26, flag), flag)
    return banks[2]


class ElementwiseWidthBroadcast(unittest.TestCase):
    def test_one_word_mutation(self):
        base = descriptor(2, 288, 0x26)
        off = task_values(base, 0)[1][0x30]
        for flag in (1, 16):
            changed = descriptor(2, 288, 0x26, flag)
            self.assertEqual([i for i in range(len(base)) if base[i] != changed[i]], [off])
            self.assertEqual(task_values(changed, 0)[0][0x30], flag)

    def test_predictions_differ(self):
        control = expected_bank(2, 0)
        for flag, differing in ((1, 270), (16, 286)):
            got = expected_bank(2, flag)
            self.assertNotEqual(got, control)
            count = sum(got[GUARD + y * DMA + 2 * x: GUARD + y * DMA + 2 * x + 2]
                        != control[GUARD + y * DMA + 2 * x: GUARD + y * DMA + 2 * x + 2]
                        for y in range(2) for x in range(WIDTH))
            self.assertEqual(count, differing)
            # Spot-check x=0 (unchanged) and x=1 (broadcasted source).
            for y in range(2):
                self.assertEqual(struct.unpack_from("<e", got, GUARD + y * DMA)[0],
                                 struct.unpack_from("<e", control, GUARD + y * DMA)[0])
                self.assertNotEqual(struct.unpack_from("<e", got, GUARD + y * DMA + 2)[0],
                                    struct.unpack_from("<e", control, GUARD + y * DMA + 2)[0])

    def test_dc_bits_noop_at_size_one(self):
        # D and C axes are size 1 in this layout, so their broadcasts
        # predict the control output exactly.
        control = expected_bank(2, 0)
        for flag in (4, 8, 64, 128):
            self.assertEqual(expected_bank(2, flag), control)

    def test_tile_geometry(self):
        base = descriptor(4, 288, 0x26)
        changed = descriptor(4, 288, 0x26, tile_height=2, tile_overlap=1)
        off = task_values(base, 0)[1][0x28]
        self.assertEqual([i for i in range(len(base)) if base[i] != changed[i]], [off, off + 2])
        self.assertEqual(task_values(changed, 0)[0][0x28], 2 | (1 << 16))
        self.assertEqual(validate(changed, tile_height=2, tile_overlap=1)[2],
                         expected_bank(4, 0))
        with self.assertRaises(ValueError):
            descriptor(4, 288, 0x26, tile_height=2, tile_overlap=2)

    def test_flag_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            validate(descriptor(2, 288, 0x26, 1), 0)
        with self.assertRaises(ValueError):
            descriptor(2, 288, 0x26, 2)


if __name__ == "__main__":
    unittest.main()
