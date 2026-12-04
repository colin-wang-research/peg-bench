"""Paired contrasts and common-date rejection checks, all synthetic."""

from copy import deepcopy
from datetime import date, timedelta
import hashlib
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_inference import analyze, bootstrap_indices
from recorded_replay import DAY_NS


def fixture():
    rows = []
    base = (date(2026, 1, 1)-date(1970, 1, 1)).days*DAY_NS
    for d in range(12):
        for entity in ("x", "y"):
            for candidate in ("A", "B"):
                value = (-100 if d % 2 else 100) + (candidate == "B")
                rows.append(dict(candidate_id=candidate, model_id=candidate, horizon_id="h20", session_id="one",
                                 entity_id=entity, date=(date(2026, 1, 1)+timedelta(days=d)).isoformat(),
                                 fee_bps=3, policy_fee_bps=3, mapping_family="sign",
                                 start_timestamp_ns=base+d*DAY_NS, end_timestamp_ns=base+(d+1)*DAY_NS,
                                 elapsed_ns=DAY_NS, active_ns=DAY_NS, intervals=10,
                                 terminal_closes=int(d == 11),
                                 market_sha256=hashlib.sha256(f"{entity}/{d}".encode()).hexdigest(),
                                 net_pnl=value, gross_pnl=value+1, fees=1,
                                 traded_notional=100, turnover_units=1, nonzero_trades=1))
    plan = dict(entity_weights={"x": .25, "y": .75}, numeraire="synthetic currency",
                horizon_id="h20", fee_bps=3, start_date="2026-01-01", end_date="2026-01-12",
                comparisons=[dict(id="B-A", candidate="B", reference="A", status="planned")],
                alpha=.05, hypothesis_family_size=1, bootstrap_repeats=1000, seed=7,
                block_lengths=[1, 3])
    return rows, plan


class PairedTests(unittest.TestCase):
    def test_common_shock_cancels_in_paired_difference_but_not_own_ci(self):
        rows, plan = fixture()
        result = analyze(rows, plan)
        self.assertEqual(result["contrasts"]["B-A"]["difference"], 1)
        self.assertEqual(result["daily_paired_differences"]["B-A"], [1]*12)
        for block in result["bootstrap"]:
            self.assertEqual(block["difference_intervals"]["B-A"], [1, 1])
            lo, hi = block["own_mean_intervals_pointwise"]["A"]
            self.assertLess(lo, 0)
            self.assertGreater(hi, 0)
        self.assertEqual(result, analyze(rows, plan))

    def test_missing_day_or_entity_and_duplicate_are_rejected(self):
        rows, plan = fixture()
        variants = [rows[1:], rows + [rows[0]], [r for r in rows if r["date"] != "2026-01-12"],
                    [r for r in rows if r["entity_id"] != "y"]]
        for variant in variants:
            with self.subTest(size=len(variant)), self.assertRaises(ValueError):
                analyze(variant, plan)

    def test_different_market_prices_boundaries_and_changed_policy_are_rejected(self):
        original, plan = fixture()
        for key, value in (("market_sha256", "0"*64), ("terminal_closes", 1),
                           ("mapping_family", "threshold"), ("net_pnl", -200)):
            rows = deepcopy(original)
            rows[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                analyze(rows, plan)

    def test_block_bootstrap_keeps_adjacent_observations_in_each_block(self):
        indices = bootstrap_indices(10, 3, random.Random(1))
        self.assertEqual(len(indices), 10)
        for i in (0, 3, 6):
            self.assertEqual(indices[i+1], (indices[i]+1) % 10)
            self.assertEqual(indices[i+2], (indices[i]+2) % 10)

    def test_family_adjustment_and_reversed_contrast(self):
        rows, plan = fixture()
        plan["comparisons"].append(dict(id="A-B", candidate="A", reference="B", status="exploratory"))
        plan["hypothesis_family_size"] = 6
        result = analyze(rows, plan)
        self.assertEqual(result["contrasts"]["A-B"]["difference"], -1)
        for block in result["bootstrap"]:
            self.assertEqual(block["family_size"], 6)
            self.assertAlmostEqual(block["difference_nominal_coverage"], 1-.05/6)
            self.assertEqual(block["difference_intervals"]["A-B"], [-1, -1])

    def test_invalid_inference_plan_is_rejected(self):
        rows, original = fixture()
        for patch in (dict(block_lengths=[7]), dict(hypothesis_family_size=0),
                      dict(alpha=0), dict(entity_weights={"x": -1, "y": 1}),
                      dict(comparisons=[dict(id="test", candidate="A", reference="B", status="winner")])):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                analyze(rows, {**original, **patch})


if __name__ == "__main__":
    unittest.main()
