#!/usr/bin/env python3
"""Exact finite-horizon cost-conditioned MDP reference, using rational arithmetic.

Dynamics, feasible actions and horizon are fixed across episode cost lambda.
Rewards are gross - lambda * cost. Enumeration is deliberately size-capped:
this is a correctness oracle for small problems, not a scalable CoFT method.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Outcome:
    probability: F
    next_state: str
    gross: F = F(0)
    cost: F = F(0)


@dataclass(frozen=True)
class FiniteMDP:
    horizon: int
    kernel: dict[str, dict[str, tuple[Outcome, ...]]]
    discount: F = F(1)

    def __post_init__(self):
        if type(self.horizon) is not int or self.horizon < 1 or not self.kernel:
            raise ValueError("finite nonempty MDP and positive horizon required")
        if not isinstance(self.discount, F) or not 0 <= self.discount <= 1:
            raise ValueError("discount must be an exact Fraction in [0,1]")
        for actions in self.kernel.values():
            if not actions:
                raise ValueError("every state requires a feasible action")
            for outcomes in actions.values():
                if not outcomes or sum(o.probability for o in outcomes) != 1:
                    raise ValueError("transition probabilities must sum exactly to one")
                for o in outcomes:
                    if any(not isinstance(v, F) for v in (o.probability, o.gross, o.cost)):
                        raise ValueError("use Fraction for exact probabilities/rewards/costs")
                    if o.probability < 0 or o.cost < 0 or o.next_state not in self.kernel:
                        raise ValueError("invalid transition or nonnegative cost")


def solve(mdp: FiniteMDP, cost: F) -> dict:
    """Exact backward induction at one episode cost; tie-break by action name."""
    if not isinstance(cost, F) or cost < 0:
        raise ValueError("cost must be a nonnegative Fraction")
    values = {(mdp.horizon, s): F(0) for s in mdp.kernel}
    q_values, policy, ties = {}, {}, {}
    for t in reversed(range(mdp.horizon)):
        for state, actions in mdp.kernel.items():
            q = {a: sum(o.probability * (o.gross - cost * o.cost + mdp.discount * values[t+1, o.next_state])
                        for o in outcomes) for a, outcomes in actions.items()}
            best = max(q.values())
            optimal = tuple(sorted(a for a in q if q[a] == best))
            values[t, state], policy[t, state], ties[t, state] = best, optimal[0], optimal
            for action, value in q.items():
                q_values[t, state, action] = value
    return {"values": values, "q_values": q_values, "policy": policy, "optimal_actions": ties}


def evaluate_policy(mdp: FiniteMDP, policy: dict[tuple[int, str], str]) -> dict:
    """Return exact (G,D), so fixed-policy value is G - lambda D."""
    values = {(mdp.horizon, s): (F(0), F(0)) for s in mdp.kernel}
    for t in reversed(range(mdp.horizon)):
        for state in mdp.kernel:
            action = policy[t, state]
            outcomes = mdp.kernel[state][action]
            gross = sum(o.probability * (o.gross + mdp.discount * values[t+1, o.next_state][0]) for o in outcomes)
            cost = sum(o.probability * (o.cost + mdp.discount * values[t+1, o.next_state][1]) for o in outcomes)
            values[t, state] = (gross, cost)
    return values


def exact_frontier(mdp: FiniteMDP, start: str, lower: F, upper: F, max_policies: int = 4096) -> dict:
    """Enumerate Markov policies, then construct their exact upper envelope.

    Finite-horizon fully observed MDPs admit an optimal deterministic Markov
    policy. Unreachable choices can duplicate value lines; duplicates are
    merged. Policies and breakpoints can grow rapidly; the explicit cap fails
    before enumeration. No claim about sparse real-task frontiers follows.
    """
    if start not in mdp.kernel or not isinstance(lower, F) or not isinstance(upper, F) or not 0 <= lower < upper:
        raise ValueError("valid start state and exact finite interval 0 <= lower < upper required")
    keys = [(t, s) for t in range(mdp.horizon) for s in sorted(mdp.kernel)]
    options = [sorted(mdp.kernel[s]) for _, s in keys]
    count = math.prod(len(choices) for choices in options)
    if count > max_policies:
        raise ValueError(f"exact policy count {count} exceeds cap {max_policies}; oracle is for small MDPs")
    lines: dict[tuple[F, F], set[str]] = {}
    for choices in product(*options):
        policy = dict(zip(keys, choices))
        line = evaluate_policy(mdp, policy)[0, start]
        lines.setdefault(line, set()).add(policy[0, start])
    # For duplicate slopes only the largest intercept can appear on the envelope.
    by_slope = {}
    for (gross, cost), actions in lines.items():
        slope = -cost
        if slope not in by_slope or gross > by_slope[slope][0]:
            by_slope[slope] = (gross, actions)
    hull: list[tuple[F, F, F | None]] = []  # slope, intercept, left breakpoint; None = -infinity
    for slope in sorted(by_slope):
        gross, _ = by_slope[slope]
        left = None
        while hull:
            old_slope, old_gross, old_left = hull[-1]
            left = (old_gross - gross) / (slope - old_slope)
            if old_left is None or left > old_left:
                break
            hull.pop()
        if not hull:
            left = None
        hull.append((slope, gross, left))
    segments = []
    boundaries = {lower, upper}
    for index, (slope, gross, left) in enumerate(hull):
        right = hull[index+1][2] if index+1 < len(hull) else None
        lo = lower if left is None else max(lower, left)
        hi = upper if right is None else min(upper, right)
        if lo < hi:
            segments.append({"lower": lo, "upper": hi, "gross": gross, "cost": -slope,
                             "start_actions_interior": sorted(lines[gross, -slope])})
            boundaries.update((lo, hi))
    breakpoints = []
    for value in sorted(boundaries):
        optimum = max(g - value*d for g, d in lines)
        actions = sorted({a for (g, d), aa in lines.items() if g-value*d == optimum for a in aa})
        breakpoints.append({"cost": value, "value": optimum, "optimal_start_actions": actions})
    return {"policies_enumerated": count, "distinct_value_lines": len(lines),
            "segments": segments, "breakpoints": breakpoints}


def endpoint_counterexample() -> FiniteMDP:
    def deterministic(next_state, gross=0, cost=0):
        return (Outcome(F(1), next_state, F(gross), F(cost)),)
    return FiniteMDP(2, {
        "root": {"A": deterministic("after_A"), "B": deterministic("after_B")},
        "after_A": {"high": deterministic("done", 6, 6), "zero": deterministic("done")},
        "after_B": {"constant": deterministic("done", 4, 2)},
        "done": {"hold": deterministic("done")},
    })


def _json_ready(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--grid-intervals", type=int, default=60)
    args = parser.parse_args()
    if args.grid_intervals < 1:
        parser.error("grid intervals must be positive")
    mdp = endpoint_counterexample()
    frontier = exact_frontier(mdp, "root", F(0), F(3))
    grid = []
    for i in range(args.grid_intervals + 1):
        cost = F(3*i, args.grid_intervals)
        result = solve(mdp, cost)
        grid.append({"cost": cost, "value": result["values"][0, "root"],
                     "optimal_start_actions": result["optimal_actions"][0, "root"]})
    result = {"status": "exact small-MDP reference; no trained tokenizer or real-task result",
              "assumptions": "finite horizon; fixed dynamics/actions; gross-lambda*cost; exact rationals",
              "counterexample": "optimal start A at 0, B at 1, A at 3; equal endpoint actions cannot prune the interior",
              "frontier": frontier, "dense_grid": grid}
    rendered = json.dumps(_json_ready(result), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
