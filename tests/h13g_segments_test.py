import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.h13g_decode import decode
from scripts.h13g_ffn import coefficients, generate, table
from scripts.h13g_segments import fitted_knots, programs


class Segments(unittest.TestCase):
    def test_fitted_knots(self):
        grid = np.arange(-16, 17)/4
        x = np.linspace(-4, 4, 8193)
        def gelu(t):
            return .5*t*(1+np.tanh(np.sqrt(2/np.pi)*t*(1+.044715*t*t)))
        fitted = np.interp(x, grid, fitted_knots())
        sampled = np.interp(x, grid, gelu(grid).astype("<f2"))
        self.assertLess(np.linalg.norm(fitted-gelu(x)), .6*np.linalg.norm(sampled-gelu(x)))

    def test_programs(self):
        # Independent H13G compiler probes after remapping the static kernel to BAR 1.
        references = {
            "qkv384": (4, "d22092596e1cda320bc8b9f19d9cda0bc6d52085eb9bc8c75012ed461cf38337"),
            "qkv512": (4, "3b8fc5487086cae7151900986a09d7edd862167007028c6ad2a617c658919c16"),
            "ffn384": (5, "7f00dc8f031e9059315a84a8ed7f1492875c21a5bf739e02e62b27295b39a841"),
            "ffn512": (6, "eea4baa546fa6365b2a1236f729b51b0b9d020693d34d6ca815ff9c862ce4446"),
            "head": (23, "c0ddc161bb6acdccdadefa6e6db6d854d86d5ee1f7b87e74727174140d84211c"),
        }
        for name, (cmd, data) in programs():
            count, digest = references.pop(name)
            self.assertEqual(hashlib.sha256(cmd).hexdigest(), digest)
            tasks = list(decode(cmd))
            self.assertEqual(len(tasks), count)
            for i, task in enumerate(tasks):
                self.assertEqual(task["header"][0]["fields"]["tid"], i)
                bank = task["header"][9]["raw"] & 31
                if not bank:
                    continue
                self.assertIn(bank, (1, 3))
                r = task["registers"]
                for j in range(16):
                    if r[hex(0x1f808+4*j)]["raw"] & 1:
                        end = r[hex(0x1f848+4*j)]["raw"] + r[hex(0x1f888+4*j)]["raw"]
                        self.assertLessEqual(end, len(data) if bank == 1 else 1696000)
        self.assertFalse(references)

    def test_lut(self):
        w = np.zeros((1536, 384), dtype="<f2")
        b = np.zeros(1536)
        cmd, before = generate(w, b, w.T, np.zeros(33))
        other, after = generate(w, b, w.T, np.ones(33))
        self.assertEqual(cmd, other)
        expected = bytearray(before)
        for task in list(decode(cmd))[1:3]:
            for j in range(16):
                start = task["registers"][hex(0x1f848+4*j)]["raw"]+8
                expected[start:start+66] = np.ones(33, dtype="<f2").tobytes()
        self.assertEqual(bytes(expected), after)
        for bad in (np.zeros(32), np.full(33, np.nan)):
            with self.assertRaises(ValueError):
                table(bad)

    def test_lane_tail(self):
        bias = np.arange(384)
        matrix = np.broadcast_to(bias[:, None], (384, 384))
        lanes = np.frombuffer(coefficients(matrix, bias, b""), "<f2").reshape(16, -1)
        for i, lane in enumerate(lanes):
            np.testing.assert_array_equal(lane[:16], i*16+np.arange(16))
            np.testing.assert_array_equal(lane[385*16:385*16+8], 256+i*8+np.arange(8))


if __name__ == "__main__":
    unittest.main()
