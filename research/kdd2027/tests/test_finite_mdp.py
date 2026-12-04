"""Exact DP, policy decomposition and continuous frontier oracle checks."""

from fractions import Fraction as F
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finite_mdp import FiniteMDP, Outcome, endpoint_counterexample, evaluate_policy, exact_frontier, solve


class ExactMDPTests(unittest.TestCase):
    def test_same_endpoint_action_hides_interior_switch(self):
        mdp = endpoint_counterexample()
        self.assertEqual([solve(mdp, F(c))["policy"][0, "root"] for c in (0, 1, 3)], ["A", "B", "A"])
        frontier = exact_frontier(mdp, "root", F(0), F(3))
        self.assertEqual([(s["lower"], s["upper"]) for s in frontier["segments"]],
                         [(F(0), F(1, 2)), (F(1, 2), F(2)), (F(2), F(3))])
        for p in frontier["breakpoints"]:
            exact = solve(mdp, p["cost"])
            self.assertEqual(p["value"], exact["values"][0, "root"])
            self.assertEqual(p["optimal_start_actions"], list(exact["optimal_actions"][0, "root"]))

    def test_stochastic_discounted_fixed_policy_value_is_affine(self):
        mdp = FiniteMDP(3, {
            "s": {"a": (Outcome(F(1, 2), "s", F(4), F(2)), Outcome(F(1, 2), "z", F(0), F(0)))},
            "z": {"a": (Outcome(F(1), "z", F(0), F(0)),)},
        }, discount=F(1, 2))
        result = solve(mdp, F(3, 2))
        g, d = evaluate_policy(mdp, result["policy"])[0, "s"]
        self.assertEqual(g, F(21, 8))
        self.assertEqual(d, F(21, 16))
        self.assertEqual(result["values"][0, "s"], g-F(3, 2)*d)

    def test_random_small_enumerated_envelopes_match_dense_dp_exactly(self):
        for seed in range(10):
            rng = random.Random(seed)
            kernel = {s: {a: (Outcome(F(1), rng.choice(["s", "z"]), F(rng.randrange(-2, 7)), F(rng.randrange(4))),)
                          for a in ("a", "b")} for s in ("s", "z")}
            mdp = FiniteMDP(2, kernel)
            frontier = exact_frontier(mdp, "s", F(0), F(3))
            for i in range(31):
                cost = F(i, 10)
                segments = [s for s in frontier["segments"] if s["lower"] <= cost <= s["upper"]]
                self.assertTrue(segments)
                envelope = max(s["gross"]-cost*s["cost"] for s in segments)
                solution = solve(mdp, cost)
                self.assertEqual(envelope, solution["values"][0, "s"])
                g, d = evaluate_policy(mdp, solution["policy"])[0, "s"]
                self.assertEqual(g-cost*d, envelope)

    def test_enumeration_cap_and_nonexact_input_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "exceeds cap"):
            exact_frontier(endpoint_counterexample(), "root", F(0), F(3), max_policies=1)
        with self.assertRaises(ValueError):
            solve(endpoint_counterexample(), 0.1)
        with self.assertRaises(ValueError):
            FiniteMDP(1, {"s": {"a": (Outcome(F(1, 2), "s"),)}})


if __name__ == "__main__":
    unittest.main()
