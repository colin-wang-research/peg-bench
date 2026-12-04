"""Accounting and inference tests for the standalone profiling workload."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("profile_pipeline", Path(__file__).with_name("profile_pipeline.py"))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


class ProfilingTests(unittest.TestCase):
    def test_scalar_chunk_future_terminal_independence(self):
        self.assertTrue(p.accounting_checks()["passed"])

    def test_no_forecasts_in_source_input_and_real_model_use(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            p.prepare(out)
            path = p.ensure_input(out, 2000, 16)
            with np.load(path) as source:
                self.assertEqual(set(source.files), {"observations", "subsequent_outcomes", "entity_offsets"})
                x = source["observations"]
            import json
            models = json.loads((out / "frozen_models.json").read_text())["models"]
            prediction = p.infer(x, models)
            self.assertEqual(prediction.shape, (2000, 2))
            altered = [{**m, "coef": [0.] * 8} for m in models]
            np.testing.assert_array_equal(p.infer(x, altered), np.zeros((2000, 2)))
            self.assertGreater(np.abs(prediction).sum(), 0)

    def test_bootstrap_pairing_and_seed_reproducibility(self):
        data = np.column_stack([np.arange(64), np.arange(64) - 2.])
        a, b = p.paired_bootstrap(data), p.paired_bootstrap(data)
        self.assertEqual(a, b)
        self.assertEqual(a["point"], 2.)
        self.assertEqual(a["percentile_95"], [2., 2.])

    def test_42_runs_and_no_impossible_entity_parallelism(self):
        grid = [(n,e,w,r) for n in p.PROTOCOL["sizes"] for e in p.PROTOCOL["entities"]
                for w in p.PROTOCOL["workers"] if w <= e for r in range(p.PROTOCOL["repeats"])]
        self.assertEqual(len(grid), 42)

    def test_subprocess_end_to_end_and_entity_parallel_equivalence(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            p.prepare(out)
            p.ensure_input(out, 2048, 16)
            results = [p.supervise(out, 2048, 16, w, 0, "test") for w in (1, 2)]
            arrays = [np.load(out / "runs" / f"test_n2048_e16_w{w}_r0" /
                              "paired_pseudo_date_means.npy") for w in (1, 2)]
            np.testing.assert_allclose(arrays[0], arrays[1], rtol=1e-12, atol=1e-12)
            for r in results:
                self.assertGreater(r["wall_seconds"], 0.)
                self.assertGreater(r["cpu_seconds"], 0.)
                self.assertGreater(r["aggregate_peak_rss_bytes_sampled"], 0)
                self.assertEqual(r["candidate_event_updates"], 4096)
                self.assertTrue(all(name in r["stages"] for name in
                    ["input_decompression", "preprocessing", "model_load", "inference",
                     "state_ledger", "outputs", "bootstrap", "hashing"]))


if __name__ == "__main__":
    unittest.main()
