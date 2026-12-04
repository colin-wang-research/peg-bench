"""Numerical experiment checks independent of model performance."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from financial_empirical import ledger, positions, reference_check
from cloud_empirical import simulate as cloud_simulate, all_features
from retail_empirical import simulate as retail_simulate, features


class FinancialTests(unittest.TestCase):
    def test_cash_costs_and_terminal_half_spread(self):
        d = dict(date="example", ts=np.arange(5, dtype=np.int64) * 10**6,
                 mid=np.array([99., 100., 101., 98., 99.]), spread=np.full(5, 2.))
        ix, pred = np.array([1, 2]), np.array([1., -1.])
        st, a = ledger(d, ix, pred, 1, "sign", 0, 0, 3)
        self.assertAlmostEqual(st["gross_pnl"], 4)
        self.assertAlmostEqual(st["linear_fees"], .12)
        self.assertAlmostEqual(st["spread_cost"], .04)
        self.assertAlmostEqual(st["net_pnl"], 3.84)
        self.assertAlmostEqual(st["turnover_btc"], 4)
        reference_check(d, ix, pred, 1, "sign", 0, 0, st)

    def test_smoothing_known_inventory(self):
        np.testing.assert_allclose(positions(np.array([1., -1., 0.]), "smoothing", 0, .5), [.5, -.25, -.125])

    def test_cost_scan_freezes_actions(self):
        d = dict(date="example", ts=np.arange(5, dtype=np.int64), mid=np.arange(100., 105.), spread=np.ones(5))
        s0, a0 = ledger(d, np.array([1, 2]), np.array([1., -1.]), 1, "combined", .1, .9, 0)
        s5, a5 = ledger(d, np.array([1, 2]), np.array([1., -1.]), 1, "combined", .1, .9, 5)
        np.testing.assert_array_equal(a0["position"], a5["position"])
        self.assertAlmostEqual(s0["net_pnl"] - s5["net_pnl"], s5["traded_notional"] * .0005)


class CloudTests(unittest.TestCase):
    def test_full_bin_delay(self):
        load = np.array([[.9, .9, .9]])
        rows = cloud_simulate(load, np.ones_like(load, bool), np.full_like(load, .8), np.array([.2]), 0, 3, 0, 0, .1)
        self.assertAlmostEqual(rows[0]["active"][0], .2)
        self.assertAlmostEqual(rows[1]["active"][0], .8)
        self.assertAlmostEqual(rows[0]["cost"][0], 7.2)
        self.assertAlmostEqual(rows[1]["cost"][0], 1.86)

    def test_current_and_future_load_not_in_current_features(self):
        x = np.zeros((2, 384)); ok = np.ones_like(x, bool)
        y = x.copy(); y[:, 300:] = 99
        np.testing.assert_array_equal(all_features(x, ok)[:, 300 - 12], all_features(y, ok)[:, 300 - 12])


class RetailTests(unittest.TestCase):
    def test_order_cannot_satisfy_same_day_sales(self):
        actual = np.full((2, 1), 3.)
        rows = retail_simulate(actual, np.full_like(actual, 8.), np.ones(1), 0, 2, 1, .1)
        self.assertEqual(rows[0]["before"][0], 2)
        self.assertEqual(rows[0]["order"][0], 6)
        self.assertEqual(rows[0]["shortage"][0], 1)
        self.assertAlmostEqual(rows[0]["cost"][0], 1.1)
        self.assertEqual(rows[1]["before"][0], 6)
        self.assertEqual(rows[1]["inventory"][0], 3)
        self.assertEqual(rows[1]["pending"][0], 2)

    def test_forecast_uses_only_completed_days(self):
        a = np.zeros((40, 2)); b = a.copy(); b[28:] = 50
        np.testing.assert_array_equal(features(a, 28), features(b, 28))

    def test_fixed_action_order_cost_scan(self):
        actual = np.full((5, 2), .8); forecasts = np.full_like(actual, 3.)
        a = retail_simulate(actual, forecasts, np.ones(2), 0, 5, 1, 0)
        b = retail_simulate(actual, forecasts, np.ones(2), 0, 5, 1, 1)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x["order"], y["order"])
            np.testing.assert_allclose(y["cost"] - x["cost"], x["order"] > 0)


if __name__ == "__main__":
    unittest.main()
