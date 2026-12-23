import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ci_perf as perf


class PerformanceGate(unittest.TestCase):
    rows = [f"{key} 100" for key in perf.KEYS for _ in range(3)]

    def test_coverage(self):
        self.assertEqual(len(perf.medians(self.rows)), 12)
        for rows in [self.rows[:-1], self.rows + self.rows[:1],
                     *[[f"prepared:32x576x576 {v}"] + self.rows[1:] for v in ("nan", "inf", "0", "-1")]]:
            with self.assertRaises(ValueError):
                perf.medians(rows)

    def test_gate(self):
        key = perf.KEYS[0]
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(perf, "RESULTS", Path(directory)), patch.object(perf, "measure") as measure, \
                patch.object(perf, "fingerprint", return_value={"host": "M1"}) as fingerprint, \
                patch.object(perf.time, "sleep"), patch.object(sys, "argv", ["perf", directory + "/base"]):
            base = Path(sys.argv[1])
            with self.assertRaisesRegex(SystemExit, "Missing"):
                perf.main()
            measure.return_value = self.rows
            with patch.object(sys, "argv", sys.argv + ["--candidate", str(base)]):
                perf.main()
            self.assertEqual(json.loads(base.read_text())["trials"], self.rows)
            fingerprint.return_value = {"host": "other"}
            with self.assertRaisesRegex(SystemExit, "host changed"):
                perf.main()
            fingerprint.return_value = {"host": "M1"}
            measure.return_value = [f"{key} 500", f"{key} 110", *self.rows[2:]]
            perf.main()
            slow = [f"{key} 111"] * 3
            measure.side_effect = [slow + self.rows[3:], self.rows[:3]]
            perf.main()
            measure.assert_called_with("retry.txt", [key])
            measure.side_effect = [slow + self.rows[3:], slow]
            with self.assertRaisesRegex(SystemExit, "regression"):
                perf.main()
            measure.side_effect = [slow + self.rows[3:], slow[:2]]
            with self.assertRaises(ValueError):
                perf.main()


if __name__ == "__main__":
    unittest.main()
