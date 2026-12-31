"""Offline patch predictions: H=4, patch 0x16 (Ph=2) vs 0x26 (Ph=4).

Prediction (Gemini patch formula): rows 0..1 use py=0 and match the
row-major oracle; rows 2..3 use py=1 and either match (TileDmaDst
handles multi-py output) or show a measurable offset jump revealing
S_py. 0x26 and 0x36 at H<=4 never exercise py=1, so they are
indistinguishable here. Offline only; no hardware submission.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from asahi_elementwise import descriptor, validate, DMA, GUARD, WIDTH
from h13_common_decode import task_values


class PatchPrediction(unittest.TestCase):
    def test_patch_word_only(self):
        base = descriptor(4, 288, 0x26)
        changed = descriptor(4, 288, 0x16)
        off = task_values(base, 0)[1][0x2c]
        self.assertEqual([i for i in range(len(base)) if base[i] != changed[i]], [off])
        self.assertEqual(task_values(changed, 0)[0][0x2c], 0x16)

    def test_py0_rows_match_oracle(self):
        banks = validate(descriptor(4, 288, 0x16), 0)
        for y in (0, 1):
            self.assertEqual(banks[2][GUARD + y * DMA:GUARD + y * DMA + WIDTH * 2],
                             validate(descriptor(4, 288, 0x26), 0)[2][GUARD + y * DMA:GUARD + y * DMA + WIDTH * 2])

    def test_026_vs_036_indistinguishable_at_h4(self):
        self.assertEqual(validate(descriptor(4, 288, 0x26), 0)[2],
                         validate(descriptor(4, 288, 0x36), 0)[2])


if __name__ == "__main__":
    unittest.main()
