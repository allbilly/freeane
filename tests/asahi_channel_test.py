"""Offline discriminating oracles for 0x0030 D/C broadcast bits."""
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from asahi_channel import descriptor_channel, validate_channel, DMA, GUARD, WIDTH
from h13_common_decode import task_values


def expected_bank(mode, flag, height=2):
    return validate_channel(descriptor_channel(height, 288, 0x26, flag, mode), mode, flag)[2]


class ChannelDepthBroadcast(unittest.TestCase):
    def test_dimensions(self):
        for mode, din, cin in (("channel", 1, 2), ("depth", 2, 1)):
            regs, _ = task_values(descriptor_channel(2, 288, 0x26, 0, mode), 0)
            self.assertEqual((regs[0x04], regs[0x18], regs[0x0c], regs[0x10]), (din, din, cin, cin))

    def test_one_word_mutation(self):
        base = descriptor_channel(2, 288, 0x26, 0, "channel")
        off = task_values(base, 0)[1][0x30]
        for flag in (4, 8, 64, 128):
            changed = descriptor_channel(2, 288, 0x26, flag, "channel")
            self.assertEqual([i for i in range(len(base)) if base[i] != changed[i]], [off])

    def test_channel_discriminates(self):
        control = expected_bank("channel", 0)
        for flag in (8, 128):
            got = expected_bank("channel", flag)
            self.assertNotEqual(got, control)
            # Plane 0 is unchanged; plane 1 must differ in every element.
            self.assertEqual(got[GUARD:GUARD + 2 * DMA], control[GUARD:GUARD + 2 * DMA])
            self.assertNotEqual(got[GUARD + 2 * DMA:GUARD + 4 * DMA],
                                control[GUARD + 2 * DMA:GUARD + 4 * DMA])
        # D bits are no-ops when D=1.
        for flag in (4, 64):
            self.assertEqual(expected_bank("channel", flag), control)

    def test_depth_discriminates(self):
        control = expected_bank("depth", 0)
        for flag in (4, 64):
            got = expected_bank("depth", flag)
            self.assertNotEqual(got, control)
            self.assertNotEqual(got[GUARD + 2 * DMA:GUARD + 4 * DMA],
                                control[GUARD + 2 * DMA:GUARD + 4 * DMA])
        # C bits are no-ops when C=1.
        for flag in (8, 128):
            self.assertEqual(expected_bank("depth", flag), control)

    def test_h4_and_flag_mismatch(self):
        self.assertNotEqual(expected_bank("channel", 8, height=4), expected_bank("channel", 0, height=4))
        with self.assertRaises(ValueError):
            validate_channel(descriptor_channel(2, 288, 0x26, 8, "channel"), "channel", 0)


if __name__ == "__main__":
    unittest.main()
