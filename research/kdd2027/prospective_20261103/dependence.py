#!/usr/bin/env python3
"""Frozen-protocol calibration on dependent exogenous paths, with exact truth."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import resource
import shutil
import sys
import time
from datetime import datetime, timezone

import numpy as np

SIGNALS = np.array([-1., -1/3, 1/3, 1.])
POLICIES = ("L", "S", "F")
DEFAULT_PROTOCOL = Path(__file__).with_name("dependence_protocol.json")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def transition(rho):
    if not 0 <= rho < 1:
        raise ValueError("rho must be in [0,1)")
    return rho * np.eye(4) + (1-rho) * np.ones((4, 4)) / 4


def actions(z):
    z = np.asarray(z, dtype=int)
    return np.stack((np.ones_like(z), -np.ones_like(z), np.sign(SIGNALS[z]).astype(int)), axis=-1)


def exact_values(rho, horizons, cost=.2):
    """Propagate probability over (signal, own inventory) for every policy.

    Inventory index is q+1. Record each requested horizon with its own
    liquidation, without altering the pre-close continuing distribution.
    """
    p = transition(rho)
    horizons = set(map(int, horizons))
    dist = np.zeros((3, 4, 3))
    dist[:, :, 1] = .25
    gross = np.zeros(3)
    switching = np.zeros(3)
    result = {}
    aa = actions(np.arange(4))
    for t in range(1, max(horizons)+1):
        nxt = np.zeros_like(dist)
        for k in range(3):
            for z in range(4):
                a = int(aa[z, k])
                mass = dist[k, z].sum()
                gross[k] += mass * a * (p[z] @ SIGNALS)
                switching[k] += np.sum(dist[k, z] * cost * np.abs(a-np.array([-1, 0, 1])))
                nxt[k, :, a+1] += mass * p[z]
        dist = nxt
        if t in horizons:
            terminal = cost * np.sum(dist * np.array([1, 0, 1])[None, None, :], axis=(1, 2))
            result[t] = {"utility": gross-switching-terminal,
                         "gross": gross.copy(), "switching": switching.copy(),
                         "terminal": terminal.copy()}
    return result


def sample_paths(rho, count, horizon, seed):
    """Distinct recorded seed per independent longest path; nested prefixes."""
    seed_nodes = np.random.SeedSequence(seed).spawn(count)
    seeds = [int(s.generate_state(1, dtype=np.uint64)[0]) for s in seed_nodes]
    states = np.empty((count, horizon+1), dtype=np.int8)
    keep = np.empty((count, horizon), bool)
    draws = np.empty((count, horizon), np.int8)
    for i, s in enumerate(seeds):
        rng = np.random.default_rng(s)
        states[i, 0] = rng.integers(4)
        keep[i] = rng.random(horizon) < rho
        draws[i] = rng.integers(4, size=horizon, dtype=np.int8)
    for t in range(horizon):
        states[:, t+1] = np.where(keep[:, t], states[:, t], draws[:, t])
    return states, seeds


def rollout(states, cost=.2, initial_q=None):
    """Pre-close rewards; action depends only on current signal.

    Separating terminal settlement permits true state carry across chunks.
    """
    states = np.asarray(states, int)
    if states.ndim != 2 or states.shape[1] < 2:
        raise ValueError("states must be [path, horizon+1]")
    aa = actions(states[:, :-1])
    prior = np.empty_like(aa)
    prior[:, 0] = 0 if initial_q is None else np.asarray(initial_q)
    prior[:, 1:] = aa[:, :-1]
    gross = aa * SIGNALS[states[:, 1:, None]]
    switching = cost * np.abs(aa-prior)
    return {"action": aa, "prior": prior, "gross": gross,
            "switching": switching, "reward_preclose": gross-switching,
            "last_q": aa[:, -1]}


def daily_values(trace, days, steps_per_day=12, cost=.2):
    end = days * steps_per_day
    rewards = trace["reward_preclose"][:, :end]
    if rewards.shape[1] != end:
        raise ValueError("prefix exceeds path")
    daily = rewards.reshape(len(rewards), days, steps_per_day, 3).sum(axis=2)
    daily[:, -1] -= cost * np.abs(trace["action"][:, end-1])
    return daily


def paired_bootstrap(values, block_length, repetitions, rng, batch=256):
    """Common circular moving blocks; sum block values without storing paths."""
    values = np.asarray(values, float)
    if values.ndim == 1:
        values = values[:, None]
    n = len(values)
    if n % block_length or not 1 <= block_length <= n:
        raise ValueError("declared study sizes must be divisible by block length")
    offsets = np.arange(block_length)
    block_sum = values[(np.arange(n)[:, None]+offsets) % n].sum(axis=1)
    samples = np.empty((repetitions, values.shape[1]))
    for start in range(0, repetitions, batch):
        b = min(batch, repetitions-start)
        indices = rng.integers(n, size=(b, n//block_length))
        samples[start:start+b] = block_sum[indices].sum(axis=1)/n
    return samples


def wilson(hits, n):
    z = 1.959963984540054
    p = hits/n
    denom = 1+z*z/n
    center = (p+z*z/(2*n))/denom
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return max(0., center-half), min(1., center+half)


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("rho", "days", "block_days", "contrast", "interval"))
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, records in groups.items():
        n = len(records)
        hits = sum(x["covered"] for x in records)
        excludes = sum(x["excludes_zero"] for x in records)
        lo, hi = wilson(hits, n)
        flo, fhi = wilson(excludes, n)
        summaries.append(dict(zip(("rho", "days", "block_days", "contrast", "interval"), key)) | {
            "replications": n, "coverage": hits/n,
            "coverage_mc_lower": lo, "coverage_mc_upper": hi,
            "zero_exclusion_rate": excludes/n,
            "zero_exclusion_mc_lower": flo, "zero_exclusion_mc_upper": fhi,
            "zero_exclusion_interpretation": "false_positive_rate" if key[3].startswith("null") else "power_for_this_alternative",
            "mean_interval_width": float(np.mean([x["upper"]-x["lower"] for x in records])),
            "estimate_mean": float(np.mean([x["estimate"] for x in records])),
            "exact_difference": records[0]["exact_difference"],
            "empirical_sd_of_estimate": float(np.std([x["estimate"] for x in records], ddof=1)),
            "scope": "one fixed process/policy family; nested prefixes and block choices share paths"})
    return summaries


def run(protocol_path, output, pilot=False):
    if output.exists():
        raise ValueError("Output exists; preserve prior results")
    protocol = json.loads(protocol_path.read_text())
    output.mkdir(parents=True)
    # The protocol and source identity are sealed before random outcomes are generated.
    write_json(output/"PROTOCOL.json", protocol)
    sealed = {"started_utc": datetime.now(timezone.utc).isoformat(), "pilot": pilot,
              "protocol_sha256": digest(protocol_path), "source_sha256": digest(Path(__file__)),
              "python": sys.version, "numpy": np.__version__, "argv": sys.argv}
    write_json(output/"FROZEN_RUN.json", sealed)
    started = time.perf_counter()
    count = protocol["pilot_paths_per_rho"] if pilot else protocol["independent_long_paths_per_rho"]
    boots = protocol["pilot_bootstrap_repetitions"] if pilot else protocol["bootstrap_repetitions"]
    seed_root = protocol["pilot_path_seed_root"] if pilot else protocol["path_seed_root"]
    boot_root = protocol["pilot_bootstrap_seed_root"] if pilot else protocol["bootstrap_seed_root"]
    step = protocol["steps_per_day"]
    cost = protocol["cost"]
    days = protocol["sample_days"]
    intervals = protocol["intervals"]
    rows, exact_rows, seed_records = [], [], []
    jobs = 0
    for ri, rho in enumerate(protocol["rhos"]):
        truth = exact_values(rho, [d*step for d in days], cost)
        for n in days:
            for k, name in enumerate(POLICIES):
                exact_rows.append({"rho": rho, "days": n, "policy": name,
                                   **{key: float(value[k]) for key, value in truth[n*step].items()}})
        states, seeds = sample_paths(rho, count, max(days)*step, [seed_root, ri])
        seed_records.extend({"rho": rho, "replication": i, "path_seed": seed} for i, seed in enumerate(seeds))
        np.savez_compressed(output/f"exogenous_rho_{rho}.npz", states=states, seeds=np.array(seeds, dtype=np.uint64))
        for rep in range(count):
            trace = rollout(states[rep:rep+1], cost)
            if rep in protocol["saved_full_trace_replicates_per_rho"]:
                np.savez_compressed(output/f"trace_rho_{rho}_rep_{rep}.npz", states=states[rep:rep+1], **trace)
            for n in days:
                v = daily_values(trace, n, step, cost)[0]
                delta = np.stack((v[:, 0]-v[:, 1], v[:, 2]-v[:, 0]), axis=1)
                u = truth[n*step]["utility"]
                target = np.array([u[0]-u[1], u[2]-u[0]])/n
                if abs(target[0]) > 1e-10:
                    raise AssertionError("symmetric null exact expectation must be zero")
                for block in protocol["block_lengths_days"]:
                    rng = np.random.default_rng(np.random.SeedSequence([boot_root, ri, rep, n, block]))
                    boot = paired_bootstrap(delta, block, boots, rng)
                    for kind, quantiles in intervals.items():
                        bounds = np.quantile(boot, quantiles, axis=0)
                        for j, contrast in enumerate(protocol["contrasts"]):
                            lo, hi = bounds[:, j]
                            rows.append({"rho": rho, "replication": rep, "days": n,
                                         "block_days": block, "contrast": contrast["id"], "interval": kind,
                                         "estimate": float(delta[:, j].mean()), "exact_difference": float(target[j]),
                                         "lower": float(lo), "upper": float(hi),
                                         "covered": int(lo-1e-12 <= target[j] <= hi+1e-12),
                                         "excludes_zero": int(lo > 1e-12 or hi < -1e-12)})
                    jobs += 1
            if (rep+1) % (4 if pilot else 25) == 0:
                elapsed = time.perf_counter()-started
                print(f"rho={rho} paths={rep+1}/{count} jobs={jobs} wall={elapsed:.1f}s", flush=True)
                if elapsed > protocol["limits"]["wall_seconds"]:
                    raise RuntimeError("Frozen wall-time cap exceeded")
                if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > protocol["limits"]["memory_gib"] * 2**30:
                    raise RuntimeError("Memory cap exceeded")
                if shutil.disk_usage(output).free < protocol["limits"]["minimum_data_disk_free_gib"] * 2**30:
                    raise RuntimeError("Data-disk free-space guard")
    summaries = summarize(rows)
    write_csv(output/"exact_values.csv", exact_rows)
    write_csv(output/"path_seeds.csv", seed_records)
    write_csv(output/"replications.csv.gz", rows)
    write_csv(output/"summary.csv", summaries)
    write_json(output/"summary.json", summaries)
    files = {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()}
    usage = resource.getrusage(resource.RUSAGE_SELF)
    manifest = sealed | {"completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter()-started, "bootstrap_jobs": jobs,
        "bootstrap_repetitions": boots, "independent_long_paths": count*len(protocol["rhos"]),
        "transitions": count*len(protocol["rhos"])*max(days)*step,
        "peak_rss_bytes": usage.ru_maxrss*1024, "user_cpu_seconds": usage.ru_utime,
        "system_cpu_seconds": usage.ru_stime, "files": files}
    write_json(output/"MANIFEST.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("pilot", "elapsed_seconds", "bootstrap_jobs", "peak_rss_bytes")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.protocol, args.output, args.pilot)
