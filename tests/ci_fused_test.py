import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ci_fused as bench


class WhisperGate(unittest.TestCase):
    def test_projection_execution(self):
        log = "FreeANE projections: 28 completed blocks\n"
        bench.check_attention(log, 4, 7, True, "projections")
        for bad in ("", log.replace("28", "21"), log + "FreeANE attention: 28 completed blocks"):
            with self.assertRaises(RuntimeError):
                bench.check_attention(bad, 4, 7, True, "projections")

    def test_split_execution(self):
        for name, count in (("hybrid-split", 3), ("late-split", 2), ("last-split", 1)):
            log = f"FreeANE attention: {count*7} completed blocks\n"
            bench.check_attention(log, 4, 7, True, name)
            for bad in ("", log + "FreeANE segment FFN: 14 completed blocks\n"):
                with self.assertRaises(RuntimeError):
                    bench.check_attention(bad, 4, 7, True, name)
        bench.check_attention("FreeANE segment FFN: 14 completed blocks", 4, 7, True, "split")

    def test_histories(self):
        log = "history 0\nhistory 1 42\nhistory 2 42 23\n"
        self.assertEqual(bench.histories(log, 3), [[], [42], [42, 23]])
        for bad in ("", log[:-14], log.replace("1 42", "2 42")):
            with self.assertRaises(RuntimeError):
                bench.histories(bad, 3)

    def test_reject_invalid_comparisons(self):
        ref = np.array([[2., 1.]])
        for a, history in [(ref, [[7]]), (ref[:, ::-1], [[]]),
                           (ref[:, :1], [[]]), (ref * np.nan, [[]])]:
            with self.assertRaises(RuntimeError):
                bench.compare_logits(a, ref, history, [[]])
        with self.assertRaises(RuntimeError):
            bench.compare_logits(ref, np.zeros_like(ref), [[]], [[]])

    def test_row_limit(self):
        ref = np.array([[200., 0.], [200., 0.]])
        a = ref.copy()
        a[1, 1] = 1
        err = bench.compare_logits(a, ref, [[], [7]], [[], [7]])
        self.assertEqual(max(err), bench.LIMIT)
        self.assertLess(np.mean(err), bench.LIMIT)

    def test_graph_selection(self):
        p = Path(__file__).resolve()
        args = SimpleNamespace(graph_index=p.parent, graph_dispatch=p,
                               encoder=p.parent.parent, dispatch=p)
        for mode, value in (("native", None), ("graph", "1"), ("reference", "1"),
                            ("selective", "selective"), ("attention", "attention"), ("blocks", "blocks")):
            env = {}
            bench.graph_env(args, mode, env)
            self.assertEqual(env.get("FREEANE_NATIVE_GRAPH"), value)
            self.assertEqual(env["ANEFORGE_ENCODER"], str(args.graph_index if mode == "graph" else args.encoder))
        for component in ("attention", "ffn", "hybrid"):
            args.register_component = component
            env = {}
            bench.graph_env(args, "registers", env)
            self.assertEqual(env["FREEANE_NATIVE_GRAPH"], "register-"+component)

    def test_speed_budget(self):
        ref = [(100, 20)] * 3
        self.assertTrue(bench.within_budget([(105, 21)] * 3, ref))
        self.assertFalse(bench.within_budget([(100, 22)] * 3, ref))
        self.assertFalse(bench.within_budget([(106, 20)] * 3, ref))

    def test_block_count(self):
        log = "FreeANE attention: 28 completed blocks\n"
        bench.check_attention(log, 4, 7)
        with self.assertRaises(RuntimeError):
            bench.check_attention(log, 6, 7)
        with self.assertRaises(RuntimeError):
            bench.check_attention(log, 4, 7, True)
        bench.check_attention(log+"FreeANE segment FFN: 14 completed blocks\n", 4, 7, True)
        ffn = "FreeANE segment FFN: 14 completed blocks\n"
        bench.check_attention(log, 4, 7, True, "attention")
        bench.check_attention(ffn, 4, 7, True, "ffn")
        bench.check_attention("FreeANE attention: 21 completed blocks\n"+ffn, 4, 7, True, "hybrid")
        with self.assertRaises(RuntimeError):
            bench.check_attention(log+ffn, 4, 7, True, "hybrid")
        for component in ("attention", "ffn"):
            with self.assertRaises(RuntimeError):
                bench.check_attention(log+ffn, 4, 7, True, component)


if __name__ == "__main__":
    unittest.main()
