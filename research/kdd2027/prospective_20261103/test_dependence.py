"""Independent analytical and boundary checks for dependent-path calibration."""
import itertools
import unittest
import numpy as np
from dependence import SIGNALS, actions, daily_values, exact_values, paired_bootstrap, rollout, sample_paths, transition, wilson


class DependenceTests(unittest.TestCase):
    def test_forward_expectation_matches_enumerated_paths(self):
        for rho in (0., .8, .98):
            p = transition(rho)
            for horizon in (1, 2, 3):
                expectation = np.zeros(3)
                for path in itertools.product(range(4), repeat=horizon+1):
                    probability = .25
                    for z, znext in zip(path, path[1:]):
                        probability *= p[z, znext]
                    q = [0, 0, 0]
                    total = np.zeros(3)
                    for z, znext in zip(path, path[1:]):
                        a = [1, -1, -1 if z < 2 else 1]
                        for k in range(3):
                            total[k] += a[k]*SIGNALS[znext]-.2*abs(a[k]-q[k])
                        q = a
                    total -= .2*np.abs(q)
                    expectation += probability*total
                np.testing.assert_allclose(exact_values(rho, [horizon])[horizon]["utility"], expectation, atol=1e-11)

    def test_constant_policy_analytic_and_symmetric_null(self):
        for rho in (0., .8, .98):
            vals = exact_values(rho, [192, 768])
            for h, result in vals.items():
                np.testing.assert_allclose(result["utility"][:2], [-.4, -.4], atol=1e-10)
                # Under stationarity, E[sign(z_t)*z_{t+1}]=2*rho/3.
                follow = h*(2*rho/3) - .2*(h-1)*(1-rho)-.4
                self.assertAlmostEqual(result["utility"][2], follow, places=9)

    def test_chunk_carry_matches_whole_path(self):
        states = np.array([[0, 3, 3, 1, 2, 0, 3]])
        whole = rollout(states)
        first = rollout(states[:, :4])
        second = rollout(states[:, 3:], initial_q=first["last_q"])
        np.testing.assert_array_equal(np.concatenate((first["reward_preclose"], second["reward_preclose"]), axis=1), whole["reward_preclose"])

    def test_prefix_settlement_does_not_reset_longer_path(self):
        trace = rollout(np.full((1, 25), 3))
        original = trace["reward_preclose"].copy()
        short = daily_values(trace, 1)
        longer = daily_values(trace, 2)
        self.assertAlmostEqual(short[0, 0, 0], 11.6)
        np.testing.assert_allclose(longer[0, :, 0], [11.8, 11.8])
        self.assertAlmostEqual(longer[0, :, 0].sum(), 23.6)
        np.testing.assert_array_equal(original, trace["reward_preclose"])

    def test_future_signal_does_not_affect_current_action(self):
        x = np.array([[0, 1, 2, 3]])
        y = x.copy()
        y[:, 2:] = 0
        np.testing.assert_array_equal(rollout(x)["action"][:, :2], rollout(y)["action"][:, :2])

    def test_shared_circular_indices_preserve_pairing(self):
        x = np.arange(16.)
        y = paired_bootstrap(np.stack((x, 2*x+3), axis=1), 4, 40, np.random.default_rng(12))
        np.testing.assert_allclose(y[:, 1], 2*y[:, 0]+3)
        # A full-length block has the exact original mean for every starting index.
        exact = paired_bootstrap(x, 16, 40, np.random.default_rng(12))
        np.testing.assert_allclose(exact, np.mean(x))

    def test_seeded_paths_are_reproducible_and_null_nondegenerate(self):
        x, seeds = sample_paths(.8, 30, 192, 99)
        y, same = sample_paths(.8, 30, 192, 99)
        np.testing.assert_array_equal(x, y)
        self.assertEqual(seeds, same)
        self.assertEqual(len(set(seeds)), 30)
        d = daily_values(rollout(x), 16)
        null = (d[:, :, 0]-d[:, :, 1]).mean(axis=1)
        self.assertGreater(float(np.var(null)), .01)

    def test_wilson_and_invalid_blocks(self):
        lo, hi = wilson(460, 500)
        self.assertAlmostEqual(lo, .8929, places=4)
        self.assertAlmostEqual(hi, .9407, places=4)
        with self.assertRaises(ValueError):
            paired_bootstrap(np.arange(17.), 4, 20, np.random.default_rng(1))


if __name__ == "__main__":
    unittest.main()
