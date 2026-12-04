"""Finite synthetic MDP; exact teacher sees the law, never future draws."""
from __future__ import annotations

import numpy as np

Z_VALUES = np.array([-1.0, -1 / 3, 1 / 3, 1.0], dtype=np.float64)
ACTIONS = np.array([-1, 0, 1], dtype=np.int64)
TRANSITION = 0.8 * np.eye(4) + 0.2 * np.ones((4, 4)) / 4
HORIZON = 12
TRAIN_COSTS = (0.0, 0.2, 0.6)
EVAL_COSTS = (0.0, 0.1, 0.2, 0.4, 0.6, 0.9)


def observation(z, nuisance):
    return np.concatenate((0.25 * np.eye(4)[z], 2 * np.eye(4)[nuisance]), axis=-1).astype(np.float32)


def exact_teacher(cost: float, horizon: int = HORIZON):
    """Q[t,z,q_index,a_index], V[t,z,q_index]; terminal liquidation included."""
    q_values = np.zeros((horizon, 4, 3, 3), dtype=np.float64)
    values = np.zeros((horizon + 1, 4, 3), dtype=np.float64)
    for t in range(horizon - 1, -1, -1):
        for z in range(4):
            for qi, q in enumerate(ACTIONS):
                for ai, a in enumerate(ACTIONS):
                    continuation = values[t + 1, :, ai]
                    q_values[t, z, qi, ai] = TRANSITION[z] @ (a * Z_VALUES + continuation) - cost * abs(a - q)
                    if t == horizon - 1:
                        q_values[t, z, qi, ai] -= cost * abs(a)
                values[t, z, qi] = q_values[t, z, qi].max()
    return q_values, values


def choose_action(scores):
    """Exact ties prefer inactivity, then short, then long; return action indices."""
    preference = np.array([1, 0, 2])
    return preference[np.argmax(np.asarray(scores)[..., preference], axis=-1)]


def transitions(seed: int, count: int):
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 4, count)
    nuisance = rng.integers(0, 4, count)
    nxt = np.sum(rng.random(count)[:, None] > np.cumsum(TRANSITION[z], axis=1), axis=1)
    return {"x": observation(z, nuisance), "y": Z_VALUES[nxt].astype(np.float32), "z": z, "nuisance": nuisance, "next_z": nxt}


def episodes(seed: int, count: int, horizon: int = HORIZON):
    rng = np.random.default_rng(seed)
    states = np.zeros((count, horizon + 1), dtype=np.int64)
    states[:, 0] = rng.integers(0, 4, count)
    nuisance = rng.integers(0, 4, (count, horizon))
    for t in range(horizon):
        states[:, t + 1] = np.sum(rng.random(count)[:, None] > np.cumsum(TRANSITION[states[:, t]], axis=1), axis=1)
    return states, nuisance


def state_grid(costs=TRAIN_COSTS, horizon=HORIZON):
    """Uniform diagnostic support; rows include no next outcome."""
    rows = np.array([(c, t, z, n, q) for c in costs for t in range(horizon) for z in range(4) for n in range(4) for q in ACTIONS])
    cost, t, z, n, q = rows.T
    z, n, t = z.astype(int), n.astype(int), t.astype(int)
    return {"cost": cost, "t": t, "z": z, "nuisance": n, "q": q,
            "x": observation(z, n), "context": np.column_stack((q, t / (horizon - 1), cost)).astype(np.float32)}


def action_array(grid, action_indices, costs=EVAL_COSTS):
    array = np.empty((len(costs), HORIZON, 4, 4, 3), dtype=np.int64)
    for cidx, cost in enumerate(costs):
        mask = np.isclose(grid["cost"], cost)
        array[cidx] = np.asarray(action_indices)[mask].reshape(HORIZON, 4, 4, 3)
    return array


def exact_policy_value(action_indices, cost: float):
    """Deterministic table [t,z,n,q_index]; nuisance integrated independently."""
    values = np.zeros((HORIZON + 1, 4, 3), dtype=np.float64)
    for t in range(HORIZON - 1, -1, -1):
        for z in range(4):
            for qi, q in enumerate(ACTIONS):
                terms = []
                for n in range(4):
                    ai = int(action_indices[t, z, n, qi])
                    a = ACTIONS[ai]
                    val = TRANSITION[z] @ (a * Z_VALUES + values[t + 1, :, ai]) - cost * abs(a - q)
                    if t == HORIZON - 1:
                        val -= cost * abs(a)
                    terms.append(val)
                values[t, z, qi] = np.mean(terms)
    return float(values[0, :, 1].mean()), values


def rollout_returns(action_indices, cost: float, states, nuisance):
    count = len(states)
    qi = np.ones(count, dtype=int)
    returns = np.zeros(count)
    for t in range(HORIZON):
        ai = action_indices[t, states[:, t], nuisance[:, t], qi]
        a, q = ACTIONS[ai], ACTIONS[qi]
        returns += a * Z_VALUES[states[:, t + 1]] - cost * abs(a - q)
        if t == HORIZON - 1:
            returns -= cost * abs(a)
        qi = ai
    return returns


def mapped_actions(prediction, grid, alpha):
    cost, q, t = grid["cost"], grid["q"], grid["t"]
    scores = prediction[:, None] * ACTIONS - alpha * cost[:, None] * abs(ACTIONS - q[:, None])
    scores -= (t == HORIZON - 1)[:, None] * alpha * cost[:, None] * abs(ACTIONS)
    return choose_action(scores)
