"""Scientific accounting, information and attribution checks (no tuning)."""
import copy
import unittest

import numpy as np
import torch

from environment import (ACTIONS, HORIZON, TRANSITION, Z_VALUES, choose_action, episodes,
                         exact_policy_value, exact_teacher, observation, rollout_returns, transitions)
from models import Model, clone, freeze_except
from train import weights_hash


class ScientificTests(unittest.TestCase):
    def test_bellman_and_terminal_accounting(self):
        for cost in (0, .2, .9):
            q_values, values = exact_teacher(cost)
            for z in range(4):
                for qi, q in enumerate(ACTIONS):
                    for ai, a in enumerate(ACTIONS):
                        terminal = .8 * a * Z_VALUES[z] - cost * abs(a - q) - cost * abs(a)
                        self.assertAlmostEqual(q_values[-1, z, qi, ai], terminal)
                        expected = TRANSITION[z] @ (a * Z_VALUES + values[1, :, ai]) - cost * abs(a - q)
                        self.assertAlmostEqual(q_values[0, z, qi, ai], expected)
            self.assertTrue(np.all(values[-1] == 0))

    def test_optimal_policy_exact_and_monte_carlo(self):
        cost = .2
        q_values, values = exact_teacher(cost)
        indices = choose_action(q_values)
        table = np.repeat(indices[:, :, None, :], 4, axis=2)
        exact, _ = exact_policy_value(table, cost)
        self.assertAlmostEqual(exact, values[0, :, 1].mean())
        states, nuisance = episodes(310019, 50000)
        observed = rollout_returns(table, cost, states, nuisance)
        self.assertLess(abs(observed.mean() - exact), 5 * observed.std(ddof=1) / np.sqrt(len(observed)))
        self.assertTrue(np.all(rollout_returns(np.ones_like(table), cost, states, nuisance) == 0))

    def test_headonly_freezes_representation_and_prediction(self):
        torch.manual_seed(11)
        model = Model(True)
        before = weights_hash(model.representation)
        predictor = weights_hash(model.predictor)
        freeze_except(model, "headonly")
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.002)
        data = transitions(123, 32)
        x = torch.as_tensor(data["x"])
        context = torch.zeros(32, 3)
        for _ in range(5):
            loss = model(x, context)["logits"].square().mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        self.assertEqual(before, weights_hash(model.representation))
        self.assertEqual(predictor, weights_hash(model.predictor))

    def test_branch_initialization_is_identical(self):
        torch.manual_seed(22)
        parent = Model(True)
        recon, predicted = clone(parent), clone(parent)
        self.assertEqual(weights_hash(recon), weights_hash(predicted))
        decision, headonly = clone(predicted), clone(predicted)
        self.assertEqual(weights_hash(decision), weights_hash(headonly))
        self.assertEqual(weights_hash(decision.policy), weights_hash(headonly.policy))

    def test_seeds_and_features_do_not_contain_future(self):
        a, b = transitions(104729, 1024), transitions(130363, 1024)
        self.assertFalse(np.array_equal(a["next_z"], b["next_z"]))
        np.testing.assert_array_equal(a["x"], observation(a["z"], a["nuisance"]))
        # Multiple next outcomes occur at the exact same current observation.
        one_state = (a["z"] == 1) & (a["nuisance"] == 2)
        self.assertGreater(len(np.unique(a["next_z"][one_state])), 1)
        duplicate = transitions(104729, 1024)
        np.testing.assert_array_equal(a["y"], duplicate["y"])
        # Teacher has no signature argument for realized next state or nuisance.
        self.assertEqual(exact_teacher(.2)[0].shape, (12, 4, 3, 3))

    def test_fixed_action_ties_prefer_zero(self):
        np.testing.assert_array_equal(choose_action(np.zeros((4, 3))), np.ones(4, dtype=int))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
