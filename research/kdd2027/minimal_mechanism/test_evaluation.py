"""Independent checks for accounting, stateful DP, pairing and frozen selection."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("mechanism_evaluation", Path(__file__).with_name("evaluation.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads(ev.DEFAULT_PROTOCOL.read_text())
        self.shape = (12, 4, 4, 3)

    def test_zero_policy_has_exact_zero_components(self):
        result = ev.exact_policy_components(np.zeros(self.shape, np.int8), .2, self.protocol)
        self.assertTrue(all(v == 0 for v in result.values()))

    def test_constant_long_charges_entry_and_terminal_once(self):
        result = ev.exact_policy_components(np.ones(self.shape, np.int8), .2, self.protocol)
        self.assertAlmostEqual(result["gross"], 0, places=12)
        self.assertAlmostEqual(result["switching_cost"], .2, places=12)
        self.assertAlmostEqual(result["terminal_cost"], .2, places=12)
        self.assertAlmostEqual(result["utility"], -.4, places=12)
        self.assertAlmostEqual(result["turnover"], 2, places=12)
        self.assertAlmostEqual(result["absolute_exposure"], 12, places=12)

    def test_zero_cost_optimum_known_analytically(self):
        optimum, actions = ev.optimal_policy(0, self.protocol)
        # Under uniform stationary z, optimal a=sign(z); E[a*z_next]=.8 E|z|.
        self.assertAlmostEqual(optimum, 12 * .8 * (2 / 3), places=12)
        self.assertAlmostEqual(ev.exact_policy_components(actions, 0, self.protocol)["utility"], optimum, places=12)

    def test_terminal_cost_changes_one_step_optimal_choice(self):
        protocol = copy.deepcopy(self.protocol)
        protocol["environment"]["horizon"] = 1
        value, actions = ev.optimal_policy(.5, protocol)
        self.assertAlmostEqual(value, 0, places=12)
        np.testing.assert_array_equal(actions[0, :, :, 1], 0)

    def test_nuisance_dependent_policy_is_integrated_not_dropped(self):
        actions = np.zeros(self.shape, np.int8)
        actions[:, :, 0, :] = 1
        result = ev.exact_policy_components(actions, .2, self.protocol)
        # Independent Bernoulli(1/4) positions: first turnover 1/4,
        # subsequent expected turnover 2*(1/4)*(3/4), final closure 1/4.
        self.assertAlmostEqual(result["turnover"], .25 + 11 * .375 + .25, places=12)
        self.assertAlmostEqual(result["utility"], -.2 * result["turnover"], places=12)

    def test_exact_dp_matches_independent_enumeration_short_horizon(self):
        protocol = copy.deepcopy(self.protocol)
        protocol["environment"]["horizon"] = 2
        policy = np.empty((2, 4, 4, 3), np.int8)
        for t in range(2):
            for z in range(4):
                for n in range(4):
                    for qi in range(3):
                        policy[t, z, n, qi] = [-1, 0, 1][(z+n+qi+t) % 3]
        cost = .4
        p = ev.transition_matrix(protocol)
        signals = protocol["environment"]["signal_values"]
        enumerated = 0.0
        for z0 in range(4):
            for n0 in range(4):
                a0 = int(policy[0, z0, n0, 1])
                for z1 in range(4):
                    for n1 in range(4):
                        a1 = int(policy[1, z1, n1, a0+1])
                        for z2 in range(4):
                            probability = p[z0,z1]*p[z1,z2]/64
                            reward = a0*signals[z1]-cost*abs(a0)+a1*signals[z2]-cost*abs(a1-a0)-cost*abs(a1)
                            enumerated += probability*reward
        self.assertAlmostEqual(ev.exact_policy_components(policy, cost, protocol)["utility"], enumerated, places=11)

    def test_rollout_terminal_and_cash_component_storage(self):
        protocol = copy.deepcopy(self.protocol)
        protocol["costs"] = [.2]
        library = {"pairs": [("always_long", 11)], "actions": np.ones((1,1)+self.shape, np.int8)}
        z = np.zeros((2,13), np.int8)
        nuisance = np.zeros((2,12), np.int8)
        expected = -12 - .4
        np.testing.assert_allclose(ev.rollout_library(library,z,nuisance,protocol), expected)
        with tempfile.TemporaryDirectory() as temp:
            returns = ev.save_fit_trajectories(Path(temp)/"paths", library,z,nuisance,protocol)
            data = np.load(Path(temp)/"paths/always_long_seed11.npz")
            np.testing.assert_allclose(data["reward"].sum(axis=-1).T, returns[:,0])
            np.testing.assert_allclose(returns, expected)
            np.testing.assert_allclose(data["terminal_cost"][:,:,-1], .2)
            self.assertEqual(np.count_nonzero(data["terminal_cost"][:,:,:-1]),0)

    def test_seed_averaging_does_not_expand_episode_count(self):
        returns=np.arange(5*24*6,dtype=float).reshape(5,24,6)
        averaged=ev.seed_average_returns(returns,self.protocol)
        self.assertEqual(averaged.shape,(5,8,6))
        np.testing.assert_allclose(averaged[:,0],returns[:,:3].mean(axis=1))
        self.assertEqual(ev.contrast_values(averaged,self.protocol).shape,(5,6,4))

    def test_shared_bootstrap_preserves_exact_pairing(self):
        values=np.column_stack((np.arange(16),np.arange(16),np.ones(16)*3))
        result=ev.bootstrap_means(values,999,np.random.default_rng(5))
        np.testing.assert_array_equal(result[:,0],result[:,1])
        np.testing.assert_array_equal(result[:,2],3)

    def test_clone_null_not_a_calibration_estimate(self):
        result=ev.bootstrap_means(np.zeros((64,1)),999,np.random.default_rng(8))
        self.assertEqual(np.count_nonzero(result),0)
        self.assertIn("not evidence",self.protocol["coverage"]["null"])

    def test_wilson_mc_interval_nonzero_at_full_coverage(self):
        lo,hi=ev.wilson_interval(500,500)
        self.assertLess(lo,1)
        self.assertAlmostEqual(hi,1)
        lo,hi=ev.wilson_interval(0,500)
        self.assertAlmostEqual(lo,0)
        self.assertGreater(hi,0)


if __name__ == "__main__":
    unittest.main()
