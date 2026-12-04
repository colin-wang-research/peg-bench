"""Accounting invariants and input/timing checks for the new prototype."""

from dataclasses import asdict
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_replay import Decision, Mapping, MarketStep, replay


def row(t, price, next_price, forecast, entity="asset", available=None):
    return MarketStep(Decision(entity, t, t if available is None else available, price, forecast), t + 1, next_price)


class LedgerTests(unittest.TestCase):
    def test_hand_calculated_long_short_and_terminal_close(self):
        # Buy 1@100 (fee 1), sell 2@110 (fee 2.2), buy 1@100 (fee 1).
        # Trading cash flow = -100 + 220 - 100; total fees = 4.2.
        s = replay([row(0, 100, 110, 1), row(1, 110, 100, -1)], fee_bps=100)
        self.assertAlmostEqual(s.cash, 15.8)
        self.assertAlmostEqual(s.gross_pnl, 20)
        self.assertAlmostEqual(s.fees, 4.2)
        self.assertAlmostEqual(s.traded_notional, 420)
        self.assertAlmostEqual(s.turnover_units, 4)
        self.assertAlmostEqual(s.max_drawdown, 2.2)
        self.assertEqual(s.position_units, 0)
        self.assertEqual(s.nonzero_trades, 3)

    def test_zero_price_change_loses_exact_open_and_close_fees(self):
        s = replay([row(0, 100, 100, 1)], fee_bps=3)
        self.assertAlmostEqual(s.equity, -0.06)
        self.assertAlmostEqual(s.max_drawdown, 0.06)

    def test_inactivity_has_no_cost_or_activity(self):
        s = replay([row(0, 100, 110, 0)], fee_bps=10)
        self.assertEqual(s.equity, 0)
        self.assertEqual(s.active_ns, 0)
        self.assertEqual(s.nonzero_trades, 0)

    def test_all_mapping_families_preserve_state_at_chunk_boundary(self):
        rows = [row(i, 100 + i, 101 + i, (-1)**i / 100) for i in range(6)]
        for family in ("sign", "threshold", "smoothing", "combined"):
            with self.subTest(family=family):
                config = Mapping(family=family, rho=0.6, threshold=0.001)
                full = replay(rows, mapping=config)
                chunk = replay(rows[:2], mapping=config, close=False)
                chunk = replay(rows[2:4], mapping=config, state=chunk, close=False)
                chunk = replay(rows[4:], mapping=config, state=chunk)
                self.assertEqual(asdict(full), asdict(chunk))
                self.assertAlmostEqual(full.equity, full.gross_pnl - full.fees)

    def test_fixed_action_fee_scan_obeys_affine_cash_identity(self):
        rows = [row(0, 100, 101, 0.0002)]
        mapping = Mapping(family="threshold", threshold=0.0, fee_threshold_multiplier=1)
        scans = [replay(rows, mapping=mapping, fee_bps=c, policy_fee_bps=1) for c in (0, 1, 3, 5, 10)]
        for c, s in zip((0, 1, 3, 5, 10), scans):
            self.assertAlmostEqual(s.equity, 1 - c * 201 / 10_000)
            self.assertAlmostEqual(s.traded_notional, 201)
        adaptive = replay(rows, mapping=mapping, fee_bps=3)
        self.assertEqual(adaptive.traded_notional, 0)

    def test_first_action_does_not_depend_on_future_price(self):
        a = replay([row(0, 100, 110, 0.01)], close=False)
        b = replay([row(0, 100, 90, 0.01)], close=False)
        self.assertEqual(a.position_units, b.position_units)
        self.assertEqual(a.cash, b.cash)

    def test_future_prediction_and_nonfinite_values_are_rejected(self):
        for bad in (row(0, 100, 110, 1, available=1), row(0, 100, 110, math.nan), row(0, 100, -1, 1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replay([bad])

    def test_gaps_overlap_price_discontinuities_and_cross_entity_are_rejected(self):
        first = row(0, 100, 101, 1)
        for bad in (row(0, 101, 102, 1), row(2, 101, 102, 1), row(1, 102, 103, 1), row(1, 101, 102, 1, entity="other")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replay([first, bad])

    def test_closed_sessions_cannot_be_extended(self):
        s = replay([row(0, 100, 101, 1)])
        with self.assertRaises(ValueError):
            replay([row(1, 101, 102, 1)], state=s)

    def test_mapping_or_fees_cannot_change_mid_session(self):
        for change in ({"fee_bps": 5}, {"mapping": Mapping(family="smoothing")}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                s = replay([row(0, 100, 101, 1)], close=False)
                replay([row(1, 101, 102, 1)], state=s, **change)

    def test_empty_input(self):
        s = replay([])
        self.assertEqual(s.equity, 0)
        self.assertEqual(s.decisions, 0)


if __name__ == "__main__":
    unittest.main()
