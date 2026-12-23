import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class PerformanceGate(unittest.TestCase):
    def test_gate(self):
        rows = [f"{m}x{n}x{k} 100\n" for m in (32, 512)
                for n, k in ((576, 576), (1536, 576), (576, 1536)) for _ in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            samples = Path(directory) / "samples"
            baseline = Path(directory) / "baseline"
            script = Path(__file__).resolve().parents[1] / "scripts/ci_perf.py"

            def check(data, expected, *args, runner="local"):
                samples.write_text("".join(data))
                result = subprocess.run([sys.executable, script, samples, baseline, *args],
                                        capture_output=True, text=True,
                                        env=dict(os.environ, RUNNER_NAME=runner))
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

            check(rows, 1)
            check(rows, 0, "--candidate", baseline)
            check(rows, 0, runner="github-asahi")
            check(rows[:-1], 1)
            check(rows + rows[:1], 1)
            for value, expected in (("nan", 1), ("0", 1), ("110", 0), ("111", 1)):
                changed = [row.replace("100", value) for row in rows[:2]]
                check(changed + rows[2:], expected)
            check(["32x576x576 500\n"] + rows[1:], 0)


if __name__ == "__main__":
    unittest.main()
