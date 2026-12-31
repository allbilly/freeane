import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from whisper_pe import reference, signatures


class WhisperPE(unittest.TestCase):
    def test_mil_pair(self):
        from macos_pe_capture import fixture, validate_pair
        from asahi_elementwise import descriptor
        import numpy as np
        a = descriptor(2, 288, 0x26)
        b = descriptor(4, 304, 0x36)
        self.assertEqual(len(set(validate_pair([a, b], 1))), 4)
        for pair in ([b, a], [a, descriptor(4, 288, 0x26)]):
            with self.assertRaises(ValueError):
                validate_pair(pair, 1)
        for c in (1, 8, 16, 32, 64):
            for h in (2, 4):
                refs = fixture(c, h)
                self.assertEqual(refs["z"].shape, (1, c, h, 144))
                np.testing.assert_array_equal(refs["x"]+refs["y"], refs["z"])

    def test_rectangular(self):
        import numpy as np
        shape = (3, 2, 4, 5)
        outputs = signatures(shape)
        self.assertEqual(outputs[10].shape, (5, 2, 4, 3))
        for coord in np.ndindex(shape):
            c, d, h, w = coord
            normal = ((c*2+d)*4+h)*5+w
            transposed = ((w*2+d)*4+h)*3+c
            for bit, result in outputs.items():
                a = b = normal
                if 0 <= bit < 8:
                    offset = (w, 5*h, 20*d, 40*c)[bit%4]
                    if bit < 4:
                        a -= offset
                    else:
                        b -= offset
                elif bit == 8:
                    a = transposed
                elif bit == 9:
                    b = transposed
                index = (w, d, h, c) if bit == 10 else coord
                self.assertEqual(result[index], a+(13*b+7)%257)
        for bad in ((1, 2, 3, 4), (4, 4, 4, 5)):
            with self.assertRaises(ValueError):
                signatures(bad)

    def test_layouts(self):
        for last in (False, True):
            self.assertEqual(reference(last), 576000)

    def test_coordinates(self):
        def address(coords):
            c, d, h, w = coords
            return 64*c+16*d+4*h+w

        for bit, result in signatures().items():
            for i in range(256):
                coords = [(i >> n) & 3 for n in (6, 4, 2, 0)]
                left, right = coords.copy(), coords.copy()
                if 0 <= bit < 8:
                    (left if bit < 4 else right)[3-bit%4] = 0
                if bit in (8, 10):
                    left[0], left[3] = left[3], left[0]
                if bit in (9, 10):
                    right[0], right[3] = right[3], right[0]
                self.assertEqual(result[tuple(coords)], address(left)+(13*address(right)+7)%257)


if __name__ == "__main__":
    unittest.main()
