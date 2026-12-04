#!/usr/bin/env python3
"""Independent exact/Monte Carlo evaluation of the frozen minimal MDP library.

Does not import training code, fit a model, tune a mapping, or choose a checkpoint.
The estimand averages the utilities of three fixed fitted policies; it is not an
action ensemble or inference over a population of neural initializations.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np


DEFAULT_PROTOCOL = Path(__file__).with_name("PROTOCOL_EVALUATION.json")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Cannot write an empty result table")
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def transition_matrix(protocol):
    env = protocol["environment"]
    z_count = len(env["signal_values"])
    matrix = np.full((z_count, z_count), env["transition_off_diagonal"], dtype=float)
    np.fill_diagonal(matrix, env["transition_diagonal"])
    if not np.allclose(matrix.sum(axis=1), 1):
        raise ValueError("Transition rows must sum to one")
    return matrix


def sample_episodes(count, rng, protocol):
    """Draw complete exogenous episodes; policies cannot modify their states."""
    env = protocol["environment"]
    horizon = env["horizon"]
    z_count = len(env["signal_values"])
    transition = transition_matrix(protocol)
    z = np.empty((count, horizon + 1), dtype=np.int8)
    z[:, 0] = rng.integers(z_count, size=count)
    for t in range(horizon):
        u = rng.random(count)
        z[:, t + 1] = (u[:, None] > np.cumsum(transition[z[:, t]], axis=1)).sum(axis=1)
    nuisance = rng.integers(env["nuisance_states"], size=(count, horizon), dtype=np.int8)
    return z, nuisance


def exact_policy_components(action_table, cost, protocol):
    """Finite-state DP, averaged over fresh nuisance and signal transitions.

    action_table has shape [time, signal, nuisance, previous inventory index].
    Returns expected cumulative quantities from uniform z/n and flat inventory.
    Double-precision DP is exact up to arithmetic rounding, not a MC estimate.
    """
    env = protocol["environment"]
    horizon = env["horizon"]
    signals = np.asarray(env["signal_values"], float)
    actions = np.asarray(env["actions"], int)
    p = transition_matrix(protocol)
    expected_next_signal = p @ signals
    shape = (len(signals), env["nuisance_states"], len(actions))
    if action_table.shape != (horizon,) + shape:
        raise ValueError("Invalid action-table shape")
    names = ("utility", "gross", "switching_cost", "terminal_cost", "absolute_exposure", "turnover", "nonzero_steps", "trade_count")
    values = np.zeros(shape + (len(names),), float)
    zz, nn, qq = np.indices(shape)
    prior = actions[qq]
    for t in reversed(range(horizon)):
        a = action_table[t]
        if not np.isin(a, actions).all():
            raise ValueError("Action outside the feasible set")
        ai = a + 1
        next_mean = values.mean(axis=1)  # [next signal, next inventory, component]
        continuation = np.einsum("zk,kac->zac", p, next_mean)[zz, ai]
        gross = a * expected_next_signal[zz]
        switching = cost * np.abs(a - prior)
        terminal = cost * np.abs(a) if t == horizon - 1 else np.zeros_like(gross)
        change = np.abs(a - prior)
        immediate = np.stack((gross - switching - terminal, gross, switching, terminal,
                              np.abs(a), change + (np.abs(a) if t == horizon - 1 else 0),
                              a != 0, (change != 0) + ((a != 0).astype(int) if t == horizon - 1 else 0)), axis=-1)
        values = immediate + continuation
    initial_q = int(env["initial_inventory"]) + 1
    result = values[:, :, initial_q].mean(axis=(0, 1))
    return dict(zip(names, map(float, result)))


def optimal_policy(cost, protocol):
    """Independent same-information optimal policy for the finite task."""
    env = protocol["environment"]
    horizon = env["horizon"]
    signals = np.asarray(env["signal_values"], float)
    p = transition_matrix(protocol)
    actions = np.asarray(env["actions"], int)
    value = np.zeros((len(signals), len(actions)), float)
    policy = np.empty((horizon, len(signals), env["nuisance_states"], len(actions)), np.int8)
    # Ties: flat, short, long. Nuisance is visible, but independent and valueless.
    order = [1, 0, 2]
    for t in reversed(range(horizon)):
        next_value = p @ value
        scores = np.empty((len(signals), len(actions), len(actions)))
        for qi, q in enumerate(actions):
            for ai, a in enumerate(actions):
                scores[:, qi, ai] = a * (p @ signals) - cost * abs(a - q) + next_value[:, ai]
                if t == horizon - 1:
                    scores[:, qi, ai] -= cost * abs(a)
        selected = np.asarray(order)[np.argmax(scores[:, :, order], axis=-1)]
        value = np.take_along_axis(scores, selected[..., None], axis=-1)[..., 0]
        policy[t] = np.repeat(actions[selected][:, None, :], env["nuisance_states"], axis=1)
    return float(value[:, int(env["initial_inventory"]) + 1].mean()), policy


def load_library(path, protocol):
    """Require one complete deterministic policy table for each frozen fit."""
    env = protocol["environment"]
    pairs = [(method, seed) for method in protocol["methods"] for seed in protocol["model_seeds"]]
    pair_index = {pair: i for i, pair in enumerate(pairs)}
    costs = protocol["costs"]
    shape = (len(pairs), len(costs), env["horizon"], len(env["signal_values"]), env["nuisance_states"], len(env["actions"]))
    table = np.full(shape, 7, np.int8)
    predictions = np.full((len(pairs), len(env["signal_values"]), env["nuisance_states"]), np.nan)
    prediction_methods = set(protocol["selection"]["candidate_methods"])
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            pair = (row["method"], int(row["model_seed"]))
            if pair not in pair_index:
                raise ValueError(f"Undeclared fitted model: {pair}")
            mi = pair_index[pair]
            ci = next((i for i, cost in enumerate(costs) if abs(cost - float(row["cost"])) < 1e-10), None)
            if ci is None:
                raise ValueError("Undeclared evaluation cost")
            t, z, n, q = (int(row[k]) for k in ("t", "z", "nuisance", "q"))
            if not (0 <= t < env["horizon"] and 0 <= z < len(env["signal_values"]) and 0 <= n < env["nuisance_states"] and q in env["actions"]):
                raise ValueError("Invalid policy state")
            index = (mi, ci, t, z, n, q + 1)
            if table[index] != 7:
                raise ValueError(f"Duplicated state {index}")
            action_float = float(row["action"])
            if action_float not in env["actions"]:
                raise ValueError("Policy must export an admissible deterministic action")
            table[index] = int(action_float)
            pred = float(row["prediction"])
            if pair[0] in prediction_methods:
                if not np.isfinite(pred):
                    raise ValueError("Predictor table contains nonfinite forecasts")
                old = predictions[mi, z, n]
                if np.isfinite(old) and not np.isclose(pred, old, atol=1e-7, rtol=1e-6):
                    raise ValueError("Predictive selection assumes predictions do not depend on time, inventory or cost")
                predictions[mi, z, n] = pred
    if np.any(table == 7):
        raise ValueError(f"Incomplete library: {np.sum(table == 7)} states absent")
    return {"pairs": pairs, "actions": table, "predictions": predictions}


def rollout_library(library, z, nuisance, protocol):
    """Actual sequential rollouts for all fits/costs on common episodes."""
    tables = library["actions"]
    count = len(z)
    fits, cost_count = tables.shape[:2]
    q = np.full((count, fits, cost_count), protocol["environment"]["initial_inventory"], np.int8)
    totals = np.zeros_like(q, dtype=float)
    signals = np.asarray(protocol["environment"]["signal_values"], float)
    costs = np.asarray(protocol["costs"])[None, None, :]
    mi = np.arange(fits)[None, :, None]
    ci = np.arange(cost_count)[None, None, :]
    horizon = protocol["environment"]["horizon"]
    for t in range(horizon):
        a = tables[mi, ci, t, z[:, t, None, None], nuisance[:, t, None, None], q + 1]
        totals += a * signals[z[:, t + 1, None, None]] - costs * np.abs(a - q)
        if t == horizon - 1:
            totals -= costs * np.abs(a)
        q = a
    return totals


def save_fit_trajectories(directory, library, z, nuisance, protocol):
    directory.mkdir()
    signals = np.asarray(protocol["environment"]["signal_values"], float)
    costs = np.asarray(protocol["costs"], float)
    horizon = protocol["environment"]["horizon"]
    all_returns = np.zeros((len(z), len(library["pairs"]), len(costs)))
    for fit, (method, seed) in enumerate(library["pairs"]):
        shape = (len(costs), len(z), horizon)
        prior = np.empty(shape, np.int8)
        actions = np.empty(shape, np.int8)
        gross = np.zeros(shape)
        switching = np.zeros(shape)
        terminal = np.zeros(shape)
        q = np.zeros((len(costs), len(z)), np.int8)
        for t in range(horizon):
            a = library["actions"][fit, np.arange(len(costs))[:, None], t, z[None, :, t], nuisance[None, :, t], q + 1]
            prior[:, :, t] = q
            actions[:, :, t] = a
            gross[:, :, t] = a * signals[z[None, :, t + 1]]
            switching[:, :, t] = costs[:, None] * np.abs(a - q)
            if t == horizon - 1:
                terminal[:, :, t] = costs[:, None] * np.abs(a)
            q = a
        rewards = gross - switching - terminal
        returns = rewards.sum(axis=-1)
        all_returns[:, fit] = returns.T
        np.savez_compressed(directory / f"{method}_seed{seed}.npz", z=z, nuisance=nuisance,
                            costs=costs, prior_inventory=prior, action=actions, gross=gross,
                            switching_cost=switching, terminal_cost=terminal, reward=rewards,
                            episode_return=returns, terminal_inventory=np.zeros_like(q))
    return all_returns


def seed_average_returns(returns, protocol):
    return returns.reshape(len(returns), len(protocol["methods"]), len(protocol["model_seeds"]), len(protocol["costs"])).mean(axis=2)


def contrast_values(averaged, protocol):
    index = {method: i for i, method in enumerate(protocol["methods"])}
    return np.stack([averaged[:, index[c["candidate"]]] - averaged[:, index[c["reference"]]]
                     for c in protocol["primary_contrasts"]], axis=-1)  # [episode,cost,contrast]


def bootstrap_means(values, repetitions, rng, chunk_size=100):
    """Shared episode weights, avoiding sample-size inflation across columns."""
    values = np.asarray(values, float)
    if values.ndim == 1:
        values = values[:, None]
    n = len(values)
    result = np.empty((repetitions, values.shape[1]))
    probabilities = np.full(n, 1.0 / n)
    for start in range(0, repetitions, chunk_size):
        size = min(chunk_size, repetitions - start)
        counts = rng.multinomial(n, probabilities, size=size)
        result[start:start + size] = counts @ values / n
    return result


def wilson_interval(successes, count, level=0.95):
    if level != 0.95 or count < 1:
        raise ValueError("This implementation uses the 95% Wilson interval")
    z = 1.959963984540054
    rate = successes / count
    denominator = 1 + z * z / count
    center = (rate + z * z / (2 * count)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / count + z * z / (4 * count * count)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_test(library, exact, output, protocol):
    plan = protocol["test"]
    z, nuisance = sample_episodes(plan["episodes"], np.random.default_rng(plan["episode_rng_seed"]), protocol)
    returns = save_fit_trajectories(output / "test_trajectories", library, z, nuisance, protocol)
    check = rollout_library(library, z, nuisance, protocol)
    if not np.allclose(returns, check, atol=1e-12, rtol=1e-12):
        raise AssertionError("Saved trajectory rewards disagree with vectorized replay")
    rows = []
    for fit, (method, seed) in enumerate(library["pairs"]):
        for ci, cost in enumerate(protocol["costs"]):
            for episode, value in enumerate(returns[:, fit, ci]):
                rows.append({"method": method, "model_seed": seed, "cost": cost, "episode": episode, "utility": float(value)})
    write_csv(output / "test_episode_returns.csv.gz", rows)
    np.savez_compressed(output / "test_returns.npz", returns=returns, z=z, nuisance=nuisance)
    averaged = seed_average_returns(returns, protocol)
    differences = contrast_values(averaged, protocol)
    samples = bootstrap_means(differences.reshape(len(returns), -1), plan["bootstrap_repetitions"],
                              np.random.default_rng(plan["bootstrap_rng_seed"])).reshape(-1, len(protocol["costs"]), len(protocol["primary_contrasts"]))
    quantiles = np.quantile(samples, [0.025, 0.975, 0.05 / 8, 1 - 0.05 / 8], axis=0)
    exact_avg = exact.reshape(len(protocol["methods"]), len(protocol["model_seeds"]), len(protocol["costs"])).mean(axis=1)
    truth = contrast_values(exact_avg[None], protocol)[0]
    results = []
    for ci, cost in enumerate(protocol["costs"]):
        for ki, contrast in enumerate(protocol["primary_contrasts"]):
            primary = cost == protocol["primary_cost"]
            results.append({"contrast": contrast["id"], "cost": cost, "cost_role": protocol["cost_roles"][str(cost)],
                            "mean_paired_difference": float(differences[:, ci, ki].mean()), "exact_difference": float(truth[ci, ki]),
                            "pointwise_95_lower": float(quantiles[0, ci, ki]), "pointwise_95_upper": float(quantiles[1, ci, ki]),
                            "primary_family_bonferroni_lower": float(quantiles[2, ci, ki]) if primary else "",
                            "primary_family_bonferroni_upper": float(quantiles[3, ci, ki]) if primary else "",
                            "independent_episodes": len(returns), "fixed_training_seeds_averaged": len(protocol["model_seeds"])})
    write_csv(output / "paired_test_contrasts.csv", results)
    write_json(output / "paired_test_contrasts.json", results)
    return returns, truth


def evaluate_coverage(library, truth, output, protocol):
    plan = protocol["coverage"]
    max_n = max(plan["sample_sizes"])
    reps = plan["replications"]
    z, nuisance = sample_episodes(reps * max_n, np.random.default_rng(plan["episode_rng_seed"]), protocol)
    np.savez_compressed(output / "coverage_exogenous_episodes.npz", z=z, nuisance=nuisance, max_n=max_n, replications=reps)
    rng = np.random.default_rng(plan["bootstrap_rng_seed"])
    detailed = []
    started = time.perf_counter()
    for rep in range(reps):
        start = rep * max_n
        returns = rollout_library(library, z[start:start + max_n], nuisance[start:start + max_n], protocol)
        diff = contrast_values(seed_average_returns(returns, protocol), protocol)
        for n in plan["sample_sizes"]:
            d = diff[:n].reshape(n, -1)
            samples = bootstrap_means(d, plan["bootstrap_repetitions"], rng, chunk_size=plan["bootstrap_repetitions"])
            bounds = np.quantile(samples, [0.025, 0.975], axis=0).reshape(2, len(protocol["costs"]), -1)
            estimate = diff[:n].mean(axis=0)
            for ci, cost in enumerate(protocol["costs"]):
                for ki, contrast in enumerate(protocol["primary_contrasts"]):
                    lo, hi = bounds[:, ci, ki]
                    target = truth[ci, ki]
                    detailed.append({"replication": rep, "n": n, "cost": cost, "contrast": contrast["id"],
                                     "estimate": float(estimate[ci, ki]), "exact_difference": float(target),
                                     "lower": float(lo), "upper": float(hi), "covered": int(lo - 1e-12 <= target <= hi + 1e-12),
                                     "excludes_zero": int(lo > 0 or hi < 0)})
        if (rep + 1) % 50 == 0:
            print(f"coverage {rep + 1}/{reps}, elapsed {time.perf_counter() - started:.1f}s", flush=True)
    write_csv(output / "coverage_replications.csv.gz", detailed)
    summaries = []
    for n in plan["sample_sizes"]:
        for cost in protocol["costs"]:
            for contrast in protocol["primary_contrasts"]:
                selected = [row for row in detailed if row["n"] == n and row["cost"] == cost and row["contrast"] == contrast["id"]]
                hits = sum(row["covered"] for row in selected)
                lo, hi = wilson_interval(hits, reps)
                summaries.append({"n": n, "cost": cost, "contrast": contrast["id"], "replications": reps,
                                  "coverage": hits / reps, "coverage_mc_95_lower": lo, "coverage_mc_95_upper": hi,
                                  "coverage_failures": reps - hits,
                                  "mean_interval_width": float(np.mean([row["upper"] - row["lower"] for row in selected])),
                                  "empirical_bias": float(np.mean([row["estimate"] - row["exact_difference"] for row in selected])),
                                  "zero_exclusion_rate": sum(row["excludes_zero"] for row in selected) / reps,
                                  "exact_difference": selected[0]["exact_difference"],
                                  "scope": "one task; frozen fitted library; conditional pointwise coverage"})
    write_csv(output / "coverage_summary.csv", summaries)
    write_json(output / "coverage_summary.json", summaries)
    clone = np.zeros((max_n, 1))
    cloned_interval = np.quantile(bootstrap_means(clone, 999, np.random.default_rng(914020)), [0.025, 0.975], axis=0).ravel()
    assert np.array_equal(cloned_interval, [0, 0])
    write_json(output / "clone_null_check.json", {"difference": 0, "interval": cloned_interval.tolist(),
               "interpretation": "Deterministic identical-policy algebra check only; not an empirical null calibration."})


def forecast_mse_by_episode(library, z, nuisance, protocol):
    signals = np.asarray(protocol["environment"]["signal_values"])
    result = np.zeros((len(z), len(library["pairs"])))
    for t in range(protocol["environment"]["horizon"]):
        pred = library["predictions"][:, z[:, t], nuisance[:, t]].T
        result += (pred - signals[z[:, t + 1, None]]) ** 2
    return result / protocol["environment"]["horizon"]


def evaluate_selection(library, exact, test_returns, output, protocol):
    plan = protocol["selection"]
    n = plan["validation_episodes"]
    reps = plan["replications"]
    rng = np.random.default_rng(plan["validation_rng_seed"])
    z, nuisance = sample_episodes(reps * n, rng, protocol)
    np.savez_compressed(output / "selection_validation_episodes.npz", z=z, nuisance=nuisance, n=n, replications=reps)
    pair_index = {pair: i for i, pair in enumerate(library["pairs"])}
    per_seed_indices = {seed: np.array([pair_index[method, seed] for method in plan["candidate_methods"]]) for seed in protocol["model_seeds"]}
    test_means = test_returns.mean(axis=0)
    decisions = []
    validations = []
    for rep in range(reps):
        start = rep * n
        zz, nn = z[start:start+n], nuisance[start:start+n]
        returns = rollout_library(library, zz, nn, protocol)
        mse = forecast_mse_by_episode(library, zz, nn, protocol).mean(axis=0)
        utilities = returns.mean(axis=0)
        for seed, indices in per_seed_indices.items():
            pred_winner = int(np.argmin(mse[indices]))
            for ci, cost in enumerate(protocol["costs"]):
                utility_winner = int(np.argmax(utilities[indices, ci]))
                pi, ui = int(indices[pred_winner]), int(indices[utility_winner])
                best_value = float(exact[indices, ci].max())
                decisions.append({"replication": rep, "model_seed": seed, "cost": cost,
                                  "prediction_selected_method": library["pairs"][pi][0],
                                  "utility_selected_method": library["pairs"][ui][0],
                                  "prediction_selected_exact_value": float(exact[pi, ci]),
                                  "utility_selected_exact_value": float(exact[ui, ci]),
                                  "prediction_selection_expected_regret": best_value - float(exact[pi, ci]),
                                  "utility_selection_expected_regret": best_value - float(exact[ui, ci]),
                                  "exact_selected_utility_difference": float(exact[ui, ci] - exact[pi, ci]),
                                  "independent_test_selected_utility_difference": float(test_means[ui, ci] - test_means[pi, ci])})
                for candidate, fit in zip(plan["candidate_methods"], indices):
                    validations.append({"replication": rep, "model_seed": seed, "cost": cost, "candidate": candidate,
                                        "validation_mse": float(mse[fit]), "validation_episode_utility": float(utilities[fit, ci])})
    write_csv(output / "selection_replications.csv.gz", decisions)
    write_csv(output / "selection_validation_metrics.csv.gz", validations)
    summaries = []
    for seed in protocol["model_seeds"]:
        for cost in protocol["costs"]:
            selected = [row for row in decisions if row["model_seed"] == seed and row["cost"] == cost]
            exact_diffs = np.array([row["exact_selected_utility_difference"] for row in selected])
            summaries.append({"model_seed": seed, "cost": cost, "validation_episodes": n, "validation_replications": reps,
                              "prediction_selection_mean_expected_regret": float(np.mean([row["prediction_selection_expected_regret"] for row in selected])),
                              "utility_selection_mean_expected_regret": float(np.mean([row["utility_selection_expected_regret"] for row in selected])),
                              "mean_exact_selected_utility_difference": float(exact_diffs.mean()),
                              "mc_standard_error_over_validation_windows": float(exact_diffs.std(ddof=1) / math.sqrt(reps)),
                              "mean_independent_test_selected_utility_difference": float(np.mean([row["independent_test_selected_utility_difference"] for row in selected])),
                              "fraction_utility_selection_strictly_better": float(np.mean(exact_diffs > 1e-12)),
                              "fraction_utility_selection_strictly_worse": float(np.mean(exact_diffs < -1e-12)),
                              "test_note": "One independent 4096-episode test bank reused; validation repetitions are not independent test banks."})
    write_csv(output / "selection_summary.csv", summaries)
    write_json(output / "selection_summary.json", summaries)
    frequencies = []
    for seed in protocol["model_seeds"]:
        for cost in protocol["costs"]:
            selected = [row for row in decisions if row["model_seed"] == seed and row["cost"] == cost]
            for rule, column in [("prediction", "prediction_selected_method"), ("utility", "utility_selected_method")]:
                for method in plan["candidate_methods"]:
                    frequencies.append({"model_seed": seed, "cost": cost, "rule": rule, "method": method,
                                        "count": sum(row[column] == method for row in selected), "replications": reps})
    write_csv(output / "selection_frequencies.csv", frequencies)


def run(action_path, protocol_path, output):
    if output.exists():
        raise ValueError("Output directory must not exist; preserve frozen evaluation results")
    protocol = json.loads(protocol_path.read_text())
    library = load_library(action_path, protocol)
    output.mkdir(parents=True)
    write_json(output / "PROTOCOL_EVALUATION.json", protocol)
    started = time.perf_counter()
    exact = np.empty((len(library["pairs"]), len(protocol["costs"])))
    exact_rows = []
    teacher_path = action_path.parent / "teacher_reference.npz"
    teacher = np.load(teacher_path) if teacher_path.exists() else None
    reference_checks = []
    for ci, cost in enumerate(protocol["costs"]):
        optimum, optimal_actions = optimal_policy(cost, protocol)
        optimum_check = exact_policy_components(optimal_actions, cost, protocol)["utility"]
        if abs(optimum - optimum_check) > 1e-10:
            raise AssertionError("Optimal DP disagrees with independent fixed-policy evaluator")
        if teacher is not None:
            teacher_cost_index = np.flatnonzero(np.isclose(teacher["costs"], cost, atol=1e-12))
            if len(teacher_cost_index) != 1:
                raise AssertionError("Training-side reference omits or duplicates an evaluation cost")
            teacher_value = float(teacher["values"][teacher_cost_index[0], 0, :, 1].mean())
            if not np.isclose(optimum, teacher_value, atol=1e-10, rtol=1e-10):
                raise AssertionError("Independent optimal DP disagrees with training-side reference")
            reference_checks.append({"cost": cost, "independent_optimal_value": optimum,
                                     "training_reference_value": teacher_value,
                                     "absolute_difference": abs(optimum-teacher_value)})
        for fit, (method, seed) in enumerate(library["pairs"]):
            components = exact_policy_components(library["actions"][fit, ci], cost, protocol)
            exact[fit, ci] = components["utility"]
            if optimum - components["utility"] < -1e-10:
                raise AssertionError("Fitted policy value exceeds same-information optimum")
            exact_rows.append({"method": method, "model_seed": seed, "cost": cost, **components,
                               "optimal_value": optimum, "policy_expected_regret": max(0.0, optimum-components["utility"])})
    write_csv(output / "exact_policy_values.csv", exact_rows)
    write_json(output / "independent_dp_crosscheck.json", {
        "teacher_reference_sha256": sha256(teacher_path) if teacher is not None else None,
        "checks": reference_checks,
        "scope": "Independent expected-value recursions including final liquidation; no future realized trajectory supplied to policies."})
    print("Exact policy values complete; evaluating independent test bank.", flush=True)
    test_returns, truth = evaluate_test(library, exact, output, protocol)
    seed_rows = []
    for method_index, method in enumerate(protocol["methods"]):
        for ci, cost in enumerate(protocol["costs"]):
            ix = slice(method_index * len(protocol["model_seeds"]), (method_index+1) * len(protocol["model_seeds"]))
            vals = exact[ix, ci]
            seed_rows.append({"method": method, "cost": cost, "exact_seed_average": float(vals.mean()),
                              "exact_seed_sd": float(vals.std(ddof=1)), "exact_seed_min": float(vals.min()),
                              "exact_seed_max": float(vals.max()), "test_seed_average": float(test_returns[:, ix, ci].mean()),
                              "fixed_seed_count": len(vals), "note": "Descriptive optimization dispersion, not extra independent episodes."})
    write_csv(output / "seed_dispersion.csv", seed_rows)
    print("Independent test complete; evaluating conditional coverage.", flush=True)
    evaluate_coverage(library, truth, output, protocol)
    print("Conditional coverage complete; evaluating frozen selection rules.", flush=True)
    evaluate_selection(library, exact, test_returns, output, protocol)
    files = {str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(output / "MANIFEST.json", {"completed_at_utc": datetime.now(timezone.utc).isoformat(),
               "protocol_sha256": sha256(protocol_path), "action_table_sha256": sha256(action_path),
               "evaluation_source_sha256": sha256(Path(__file__)), "elapsed_seconds": time.perf_counter()-started,
               "numpy_version": np.__version__, "fitted_policies": len(library["pairs"]), "costs": protocol["costs"],
               "test_episodes": protocol["test"]["episodes"], "coverage_replications": protocol["coverage"]["replications"],
               "selection_replications": protocol["selection"]["replications"], "files": files})
    print(f"Completed evaluation: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        from threadpoolctl import threadpool_limits
        context = threadpool_limits(limits=2)
    except ImportError:
        context = nullcontext()
    with context:
        run(args.actions, args.protocol, args.output)


if __name__ == "__main__":
    main()
