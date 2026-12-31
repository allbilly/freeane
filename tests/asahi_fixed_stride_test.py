"""Check predicted results independently of the packet decoder's stride math."""
import struct
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from asahi_fixed_stride import cases, classify, oracle, START, END, ROW, WIDTH, ROWS
from asahi_fixed_stride import bounds, guarded_pair, compare_pair
from asahi_fixed_stride import minimum_span, L2_BUDGET
from h13_common_decode import task_values, u32


class FixedStride(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        program = subprocess.check_output([sys.argv[1], "exact-dot"])
        cls.program = program
        cls.variants = cases(program)
        cls.pos = 0
        for _ in range(3):
            cls.pos = u32(program, cls.pos+28)
        cls.regs, cls.offsets = task_values(cls.variants[0][0], cls.pos)

    def test_consumer_only(self):
        base = self.variants[0][0]
        for step in (-288, 288):
            other = self.variants[step][0]
            self.assertEqual([i for i in range(0, len(base), 4)
                              if base[i:i+4] != other[i:i+4]], [self.offsets[0x4824]])

    def test_interpretations(self):
        for step, (data, _) in self.variants.items():
            spans = bounds(data)
            self.assertTrue(spans["signed"][2])
            self.assertEqual(spans["unsigned"][2], step >= 0)
            self.assertFalse(spans["ignored-natural"][2])
            self.assertTrue(spans["ignored-repeat"][2])
        with self.assertRaises(ValueError):
            guarded_pair(self.variants[-288][0])
        for data, _ in guarded_pair(self.program).values():
            self.assertTrue(all(ok for _, _, ok in bounds(data).values()))

    def test_negative_encoding_span(self):
        # Every negative 17-bit field, including the smallest absolute step.
        spans = {minimum_span(word, 2, 2) for word in range(0x100000, 0x200000, 16)}
        self.assertEqual(spans, {L2_BUDGET+2})
        self.assertEqual(minimum_span(0x1ffee0, ROWS, ROW), 31*L2_BUDGET+ROW)
        with self.assertRaises(ValueError):
            minimum_span(0x120, 2, 2)

    def test_pair(self):
        pair = guarded_pair(self.program)
        calls = []

        def capture(data):
            step = task_values(data, self.pos)[0][0x4824]
            calls.append(step)
            values = [576+2*y+2*((x+y*(step//2))//WIDTH)
                      for y in range(ROWS) for x in range(WIDTH)]
            return struct.pack(f"<{len(values)}e", *values), True

        compare_pair(self.program, lambda: True, capture)
        self.assertEqual(calls, [0, 288])
        with self.assertRaisesRegex(ValueError, "step 288"):
            compare_pair(self.program, lambda: True, lambda data: (pair[0][1], True))

    def test_broadcast(self):
        from asahi_fixed_stride import broadcast_pair
        pair = broadcast_pair(self.program)
        a, b = pair[0][0], pair[32][0]
        self.assertEqual([i for i in range(len(a)) if a[i]!=b[i]], [self.offsets[48]])
        self.assertEqual(task_values(b, self.pos)[0][0x4824], 288)
        self.assertEqual(pair[32][1], guarded_pair(self.program)[0][1])
        with self.assertRaises(ValueError):
            compare_pair(self.program, lambda: True, lambda _: (pair[0][1], True), 32)
        first = broadcast_pair(self.program, 2)
        for y in range(ROWS):
            row = struct.unpack_from("<576e", first[2][1], y*ROW)
            control = struct.unpack_from("<576e", pair[0][1], y*ROW)
            self.assertEqual(row, tuple(v-2*y for v in control))

    def test_first_fault(self):
        from unittest.mock import Mock
        for result in (OSError("submit"), (b"", True), (bytes(ROW*ROWS), True),
                       (bytes(ROW*ROWS), False)):
            gate = Mock(return_value=True)
            capture = Mock(side_effect=[result])
            with self.assertRaises((OSError, ValueError)):
                compare_pair(self.program, gate, capture)
            self.assertEqual((gate.call_count, capture.call_count), (1, 1))
        capture = Mock()
        with self.assertRaisesRegex(ValueError, "baseline"):
            compare_pair(self.program, lambda: False, capture)
        capture.assert_not_called()

    @unittest.skipUnless(sys.platform == "linux", "Linux ioctl adapter")
    def test_mock_capture(self):
        import asahi_fixed_capture as adapter
        from unittest.mock import patch
        from contextlib import nullcontext
        buffers = {}
        submitted = []

        def ioctl(fd, op, req):
            if op == 0xc0186441:
                handle = len(buffers)+1
                size = adapter.BO.unpack(req)[2]
                buffers[handle] = bytearray(size)
                adapter.BO.pack_into(req, 0, handle, 0, size, handle*16384)
                return
            self.assertEqual(op, 0xc0986443)
            fields = adapter.SUBMIT.unpack(req)
            self.assertEqual(fields[:3], (2304, 4, 504))
            cmd, _, _, _, x, w, bias, out = fields[3:11]
            self.assertEqual(buffers[fields[-2]][2], 0x40)
            self.assertFalse(any(buffers[bias]))
            self.assertEqual(struct.unpack_from("<e", buffers[w])[0], .5)
            step = task_values(buffers[cmd][:2304], self.pos)[0][0x4824]
            submitted.append(step)
            rows = [sum(struct.unpack_from("<576e", buffers[x], i*ROW))/2 for i in range(ROWS)]
            values = [rows[y]+rows[(xcol+y*(step//2))//WIDTH]
                      for y in range(ROWS) for xcol in range(WIDTH)]
            struct.pack_into(f"<{len(values)}e", buffers[out], 0, *values)

        with patch.dict(adapter.os.environ, FREEANE_CHAIN_SUBMIT_CONFIRM="1"), \
             patch.object(adapter, "baseline", return_value=True) as gate, \
             patch.object(adapter.subprocess, "run"), patch.object(adapter.os, "open", return_value=42), \
             patch.object(adapter.os, "close"), patch.object(adapter.signal, "alarm"), \
             patch.object(adapter.fcntl, "ioctl", ioctl), patch.object(adapter.mmap, "PAGESIZE", 16384), \
             patch.object(adapter.mmap, "mmap", lambda fd, size, offset: nullcontext(buffers[offset//16384])):
            adapter.run(self.program)
        self.assertEqual(submitted, [0, 288])
        self.assertEqual(gate.call_count, 2)

    def test_signatures(self):
        predicted = {}
        for step in (0, 288, -288):
            # A step advances one quarter of a matrix row. Use integer
            # indices rather than byte addresses or decoded fields.
            values = [576 + 2*y + 2*(15+(x//144+y*(step//288))//4)
                      for y in range(ROWS) for x in range(WIDTH)]
            predicted[step] = struct.pack(f"<{len(values)}e", *values)
        self.assertEqual(classify(self.variants, predicted), "signed")
        ignored = dict.fromkeys(predicted, predicted[288])
        self.assertEqual(classify(self.variants, ignored), "invariant")
        predicted[-288] = predicted[288]
        self.assertEqual(classify(self.variants, predicted), "unexplained")

    def test_bounds(self):
        for base, word in ((START, 0x1ffee0), (END-ROW, 288), (START+1, 0)):
            with self.assertRaises(ValueError):
                oracle({**self.regs, 0x481c: base, 0x4824: word})


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
