#!/usr/bin/env python3
"""Frozen synthetic execution benchmark; these are not market throughput claims.

Run ``prepare``, ``pilot``, then ``full``.  A coordinator must schedule the full
grid alone.  Inputs, fitted models, protocol, and all results live under --out.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import psutil

DEFAULT_OUT = Path("/data-hk/active/peg_public_datasets/experiments/peg_bench_continuation_20261103/profile")
PROTOCOL = {
    "version": "20261103-v1", "scope": "synthetic execution benchmark, not financial throughput",
    "sizes": [100000, 1000000], "entities": [1, 16, 256], "workers": [1, 2, 4],
    "repeats": 3, "features": 8, "candidates": ["ridge_1", "ridge_1000"],
    "training_seed": 2026110301, "mapping_seed": 2026110302, "selection_seed": 2026110303,
    "input_seed_base": 2026110400, "bootstrap_seed": 2026110304,
    "training_n": 4096, "mapping_n": 1024, "selection_n": 1024,
    "candidate_alphas": [1., 1000.], "threshold_grid": [0.05, 0.2, 0.5],
    "cost": 0.2, "pseudo_dates": 64, "bootstrap_replicates": 1999,
    "block_length_pseudo_dates": 4, "chunk_events": 8192,
    "ci": "95% paired percentile interval over aligned synthetic pseudo-date means; no coverage claim",
    "cache_state": "uncontrolled", "max_tree_rss_bytes": 12 * 1024**3,
    "max_artifacts_bytes": 2 * 1024**3, "min_free_bytes": 12 * 1024**3,
    "sample_interval_seconds": 0.02,
    "decision": "forecast above/below selected threshold sets +1/-1; otherwise retain own position",
    "accounting": "q_t chosen from x_t and own prior q; reward q_t*y_next-c*abs(q_t-q_previous); terminal c*abs(q_last) once",
    "time_order": "x_t available at action; y_next accessed only during settlement",
    "parallelism": "independent entities; no parallelization of a single entity across time",
    "dates": "64 common relative-horizon bins; aggregate equal entity weights, not actual dates",
}
_SHARED = None


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def tree_size(path):
    total = 0
    for p in Path(path).rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except FileNotFoundError:
            # A child may atomically move a temporary output between samples.
            continue
    return total


@contextmanager
def stage(records, name):
    wall, cpu = time.perf_counter(), time.process_time()
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    yield
    usage_after = resource.getrusage(resource.RUSAGE_SELF)
    records[name] = {"wall_seconds": time.perf_counter() - wall,
                     "self_cpu_seconds": time.process_time() - cpu,
                     "self_user_seconds": usage_after.ru_utime - usage_before.ru_utime,
                     "self_system_seconds": usage_after.ru_stime - usage_before.ru_stime}


def synthetic(n, seed):
    """Generator supplies observations and later outcomes, never forecasts."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, PROTOCOL["features"])).astype(np.float32)
    truth = np.array([0.55, -0.3, 0.2, 0.1, -0.05, 0.03, 0., 0.], dtype=np.float32)
    y = (x @ truth + rng.normal(0, 0.8, n)).astype(np.float32)
    return x, y


def infer(x, models):
    """Actual computation by both frozen linear predictors in every run."""
    return x @ np.asarray([m["coef"] for m in models], dtype=np.float64).T


def choose_positions(forecast, threshold, previous):
    """Actions depend only on frozen forecasts and the candidate's own state."""
    raw = np.where(forecast > threshold, 1., np.where(forecast < -threshold, -1., 0.))
    changed = raw != 0
    last = np.maximum.accumulate(np.where(changed, np.arange(len(raw)), -1))
    return np.where(last < 0, previous, raw[np.maximum(last, 0)])


def ledger(forecasts, future_outcomes, thresholds, chunk_events=8192, keep_trace=False):
    n, candidates = forecasts.shape
    assert n > 0 and future_outcomes.shape == (n,)
    dates = min(PROTOCOL["pseudo_dates"], n)
    daily = np.zeros((dates, candidates), dtype=np.float64)
    counts = np.bincount(np.arange(n) * dates // n, minlength=dates)
    positions = np.zeros(candidates)
    turnover = np.zeros(candidates)
    terminal = np.zeros(candidates)
    trace = np.empty((n, candidates)) if keep_trace else None
    for start in range(0, n, chunk_events):
        stop = min(n, start + chunk_events)
        bins = np.arange(start, stop) * dates // n
        for c in range(candidates):
            q = choose_positions(forecasts[start:stop, c], thresholds[c], positions[c])
            change = np.abs(np.diff(q, prepend=positions[c]))
            # Outcomes enter here, after the action array has been fixed.
            net = q * future_outcomes[start:stop] - PROTOCOL["cost"] * change
            daily[:, c] += np.bincount(bins, weights=net, minlength=dates)
            turnover[c] += change.sum()
            positions[c] = q[-1]
            if trace is not None:
                trace[start:stop, c] = q
    terminal[:] = PROTOCOL["cost"] * np.abs(positions)
    daily[-1] -= terminal
    positions[:] = 0  # settlement occurs once, after all chunks
    result = {"daily": daily, "daily_event_counts": counts, "turnover": turnover,
              "terminal_cost": terminal, "terminal_count": np.ones(candidates, dtype=int),
              "final_position": positions}
    if trace is not None:
        result["actions"] = trace
    return result


def accounting_checks():
    rng = np.random.default_rng(73)
    f = rng.normal(size=(103, 2))
    y = rng.normal(size=103)
    thresholds = [0.2, 0.5]
    ref = ledger(f, y, thresholds, chunk_events=103, keep_trace=True)
    for size in [1, 7, 32, 8192]:
        got = ledger(f, y, thresholds, chunk_events=size, keep_trace=True)
        for k in ref:
            np.testing.assert_allclose(got[k], ref[k], rtol=1e-12, atol=1e-12)
    guarded = ledger(f, y + 1000, thresholds, chunk_events=7, keep_trace=True)
    np.testing.assert_array_equal(ref["actions"], guarded["actions"])
    # Independent scalar implementation checks one-off charges and settlement.
    expected = np.zeros(2)
    for c in range(2):
        q = 0.
        for t in range(len(f)):
            a = 1. if f[t, c] > thresholds[c] else (-1. if f[t, c] < -thresholds[c] else q)
            expected[c] += a * y[t] - PROTOCOL["cost"] * abs(a - q)
            q = a
        expected[c] -= PROTOCOL["cost"] * abs(q)
    np.testing.assert_allclose(ref["daily"].sum(axis=0), expected, rtol=1e-12, atol=1e-12)
    constant = ledger(np.ones((31, 2)), np.zeros(31), [0.2, 0.2], chunk_events=3)
    np.testing.assert_allclose(constant["daily"].sum(axis=0), [-0.4, -0.4])
    np.testing.assert_array_equal(constant["terminal_count"], [1, 1])
    # Altering candidate B cannot affect candidate A's ledger.
    f2 = f.copy(); f2[:, 1] *= -10
    changed_b = ledger(f2, y, thresholds)
    np.testing.assert_allclose(changed_b["daily"][:, 0], ref["daily"][:, 0])
    return {"passed": True, "checks": ["scalar_reference", "terminal_once", "chunk_consistency",
            "future_outcomes_cannot_change_actions", "candidate_state_independence"],
            "tolerance": {"rtol": 1e-12, "atol": 1e-12}}


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != PROTOCOL:
        raise RuntimeError("Existing frozen protocol differs; use a new output directory")
    dump(protocol_path, PROTOCOL)
    model_path = out / "frozen_models.json"
    if model_path.exists():
        environment = json.loads((out / "environment.json").read_text())
        if environment["source_sha256_at_preparation"] != digest(__file__):
            raise RuntimeError("Source differs from frozen preparation; use a new output directory")
        return
    timings = {}
    with stage(timings, "training"):
        x, y = synthetic(PROTOCOL["training_n"], PROTOCOL["training_seed"])
        x = x.astype(np.float64)
        models = []
        for name, alpha in zip(PROTOCOL["candidates"], PROTOCOL["candidate_alphas"]):
            coef = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ y)
            models.append({"name": name, "coef": coef.tolist(), "alpha": alpha})
    with stage(timings, "mapping"):
        x, y = synthetic(PROTOCOL["mapping_n"], PROTOCOL["mapping_seed"])
        forecasts = infer(x, models)
        for c, model in enumerate(models):
            scores = []
            for threshold in PROTOCOL["threshold_grid"]:
                scores.append(float(ledger(forecasts[:, c:c+1], y, [threshold])["daily"].sum()))
            i = int(np.argmax(scores))  # fixed ascending threshold tie order
            model["threshold"] = PROTOCOL["threshold_grid"][i]
            model["mapping_scores"] = scores
    with stage(timings, "selection"):
        x, y = synthetic(PROTOCOL["selection_n"], PROTOCOL["selection_seed"])
        forecasts = infer(x, models)
        scores = ledger(forecasts, y, [m["threshold"] for m in models])["daily"].sum(axis=0)
        chosen = models[int(np.argmax(scores))]["name"]
    dump(model_path, {"models": models, "development_selected_id": chosen,
                     "selection_scores": scores.tolist(), "protocol_sha256": digest(protocol_path)})
    dump(out / "environment.json", {"python": sys.version, "executable": sys.executable,
         "numpy": np.__version__, "psutil": psutil.__version__, "platform": sys.platform,
         "cpu_count": os.cpu_count(), "source_sha256_at_preparation": digest(__file__),
         "native_threads_per_process": 1})
    dump(out / "development_costs.json", {"timing": timings,
         "scope": "Once-per-task synthetic training/mapping/selection, excluded from 42 timed runs",
         "selected_id": chosen, "model_sha256": digest(model_path),
         "process_lifetime_high_water_rss_bytes_not_stage_peak":
             resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
         "memory_note": "ru_maxrss is a process-lifetime high-water mark, not isolated development-stage peak"})


def input_path(out, n, e):
    return out / "inputs" / f"synthetic_n{n}_e{e}.npz"


def ensure_input(out, n, e):
    path = input_path(out, n, e)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        x, y = synthetic(n, PROTOCOL["input_seed_base"] + n + e)
        np.savez_compressed(path, observations=x, subsequent_outcomes=y,
                            entity_offsets=np.linspace(0, n, e+1, dtype=np.int64))
        dump(path.with_suffix(".json"), {"n": n, "entities": e,
            "seed": PROTOCOL["input_seed_base"] + n + e, "sha256": digest(path),
            "generator_supplied_forecasts": False})
    return path


def io_snapshot():
    p = psutil.Process()
    io = p.io_counters()
    return {"pid": p.pid, "read_bytes": io.read_bytes, "write_bytes": io.write_bytes,
            "read_chars": io.read_chars, "write_chars": io.write_chars}


def entity_job(entity_ids):
    x, y, offsets, models = _SHARED
    timings = {"inference": 0., "state_ledger": 0.}
    cpu = {"inference": 0., "state_ledger": 0.}
    daily = np.zeros((PROTOCOL["pseudo_dates"], 2))
    terminal, turnover = np.zeros(2), np.zeros(2)
    terminals = np.zeros(2, dtype=np.int64)
    for entity in entity_ids:
        lo, hi = offsets[entity:entity+2]
        t, c = time.perf_counter(), time.process_time()
        forecasts = infer(x[lo:hi], models)
        timings["inference"] += time.perf_counter() - t
        cpu["inference"] += time.process_time() - c
        t, c = time.perf_counter(), time.process_time()
        result = ledger(forecasts, y[lo:hi], [m["threshold"] for m in models],
                        chunk_events=PROTOCOL["chunk_events"])
        daily += result["daily"] / result["daily_event_counts"][:, None]
        terminal += result["terminal_cost"]
        turnover += result["turnover"]
        terminals += result["terminal_count"]
        timings["state_ledger"] += time.perf_counter() - t
        cpu["state_ledger"] += time.process_time() - c
    return {"daily": daily, "terminal_cost": terminal, "turnover": turnover,
            "terminal_count": terminals, "timings": timings, "cpu": cpu, "io": io_snapshot()}


def paired_bootstrap(daily):
    diff = daily[:, 0] - daily[:, 1]
    n, length = len(diff), PROTOCOL["block_length_pseudo_dates"]
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"])
    starts = rng.integers(0, n, size=(PROTOCOL["bootstrap_replicates"], math.ceil(n / length)))
    indices = ((starts[:, :, None] + np.arange(length)) % n).reshape(len(starts), -1)[:, :n]
    lo, hi = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
    return {"contrast": "ridge_1 minus ridge_1000", "point": float(diff.mean()),
            "percentile_95": [float(lo), float(hi)], "scope": PROTOCOL["ci"],
            "bootstrap_seed": PROTOCOL["bootstrap_seed"], "bootstrap_replicates": len(starts)}


def child_run(out, run_dir, n, e, w):
    global _SHARED
    assert 1 <= w <= e and n // e >= PROTOCOL["pseudo_dates"]
    frozen_environment = json.loads((out / "environment.json").read_text())
    assert frozen_environment["source_sha256_at_preparation"] == digest(__file__)
    assert frozen_environment["numpy"] == np.__version__
    assert frozen_environment["psutil"] == psutil.__version__
    stages = {}
    with stage(stages, "input_decompression"):
        with np.load(input_path(out, n, e), allow_pickle=False) as z:
            raw_x = z["observations"]
            y = z["subsequent_outcomes"]
            offsets = z["entity_offsets"]
    with stage(stages, "preprocessing"):
        x = np.ascontiguousarray(raw_x, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        del raw_x
        assert x.shape == (n, PROTOCOL["features"]) and len(offsets) == e + 1
        assert np.isfinite(x).all() and np.isfinite(y).all()
        x.flags.writeable = y.flags.writeable = False
    with stage(stages, "model_load"):
        models = json.loads((out / "frozen_models.json").read_text())["models"]
    _SHARED = x, y, offsets, models
    with stage(stages, "parallel_inference_and_ledger"):
        groups = [v.tolist() for v in np.array_split(np.arange(e), w)]
        if w == 1:
            results = [entity_job(groups[0])]
        else:
            with ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("fork")) as pool:
                results = list(pool.map(entity_job, groups))
        daily = sum((r["daily"] for r in results)) / e
        np.testing.assert_array_equal(sum((r["terminal_count"] for r in results)), [e, e])
    for name in ("inference", "state_ledger"):
        stages[name] = {"worker_wall_seconds_sum": sum(r["timings"][name] for r in results),
                        "worker_cpu_seconds_sum": sum(r["cpu"][name] for r in results),
                        "wall_semantics": "sum over workers, overlaps in parallel; do not add to parent elapsed stages"}
    with stage(stages, "outputs"):
        tmp = run_dir / "tmp"; tmp.mkdir(exist_ok=True)
        np.save(tmp / "paired_pseudo_date_means.npy", daily)
        os.replace(tmp / "paired_pseudo_date_means.npy", run_dir / "paired_pseudo_date_means.npy")
        dump(run_dir / "ledger_totals.json", {k: sum((r[k] for r in results)).tolist()
             for k in ("terminal_cost", "turnover", "terminal_count")})
    with stage(stages, "bootstrap"):
        paired = paired_bootstrap(daily)
    with stage(stages, "hashing"):
        hashes = {str(p.relative_to(out)): digest(p) for p in
            [input_path(out, n, e), out / "frozen_models.json", out / "protocol.json",
             out / "environment.json", run_dir / "paired_pseudo_date_means.npy", run_dir / "ledger_totals.json"]}
    dump(run_dir / "paired_report.json", {"n": n, "entities": e, "workers": w,
         "paired": paired, "stages": stages, "sha256": hashes,
         "process_io_final": [r["io"] for r in results] + [io_snapshot()],
         "actual_inference": True, "cache_state": "uncontrolled"})


def supervise(out, n, e, w, repeat, prefix="run"):
    run_dir = out / "runs" / f"{prefix}_n{n}_e{e}_w{w}_r{repeat}"
    if (run_dir / "metrics.json").exists():
        return json.loads((run_dir / "metrics.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).resolve()), "worker", "--out", str(out),
               "--n", str(n), "--entities", str(e), "--workers", str(w), "--run-dir", str(run_dir)]
    before = time.perf_counter()
    with (run_dir / "process.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        root = psutil.Process(process.pid)
        rss_peak, disk_peak, samples, max_procs = 0, 0, 0, 0
        ios = {}
        while True:
            try:
                tree = [root] + root.children(recursive=True)
            except psutil.NoSuchProcess:
                tree = []
            rss = 0
            for p in tree:
                try:
                    rss += p.memory_info().rss
                    io = p.io_counters()
                    ios[p.pid] = {"read_bytes": io.read_bytes, "write_bytes": io.write_bytes,
                                  "read_chars": io.read_chars, "write_chars": io.write_chars}
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            rss_peak = max(rss_peak, rss)
            max_procs = max(max_procs, len(tree))
            disk_peak = max(disk_peak, tree_size(run_dir / "tmp"))
            samples += 1
            if rss_peak > PROTOCOL["max_tree_rss_bytes"]:
                os.killpg(process.pid, signal.SIGTERM)
                os.wait4(process.pid, 0)
                process.returncode = -signal.SIGTERM
                raise RuntimeError("Process-tree memory cap exceeded")
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                process.returncode = os.waitstatus_to_exitcode(status)
                break
            time.sleep(PROTOCOL["sample_interval_seconds"])
    wall = time.perf_counter() - before
    if process.returncode:
        raise RuntimeError(f"Child failed ({process.returncode}): {run_dir / 'process.log'}")
    report = json.loads((run_dir / "paired_report.json").read_text())
    for snapshot in report["process_io_final"]:
        previous = ios.setdefault(snapshot["pid"], {})
        for k, value in snapshot.items():
            if k != "pid":
                previous[k] = max(previous.get(k, 0), value)
    metrics = {"n": n, "entities": e, "workers": w, "repeat": repeat,
       "wall_seconds": wall, "user_cpu_seconds": usage.ru_utime, "system_cpu_seconds": usage.ru_stime,
       "cpu_seconds": usage.ru_utime + usage.ru_stime,
       "aggregate_peak_rss_bytes_sampled": rss_peak, "temporary_disk_peak_bytes_sampled": disk_peak,
       "sample_count": samples, "max_observed_processes": max_procs,
       "io_tree": {k: sum(v.get(k, 0) for v in ios.values())
                   for k in ("read_bytes", "write_bytes", "read_chars", "write_chars")},
       "events_per_second": n / wall, "candidate_event_updates": 2 * n,
       "source_sha256": digest(__file__), "environment_sha256": digest(out / "environment.json"),
       "paired": report["paired"], "stages": report["stages"],
       "startup_shutdown_and_unattributed_wall_seconds": wall - sum(
           s.get("wall_seconds", 0.) for s in report["stages"].values()),
       "measurement": {"wall": "before Popen through process exit after final paired report",
            "cpu": "wait4 aggregate user/system usage of child and its reaped descendants",
            "rss": "20 ms sampled sum of process RSS; shared pages counted per process; lower bound on peak",
            "io": "per-PID maxima including worker final snapshots; OS physical and logical counters; late exit I/O may be missed",
            "temporary_disk": "20 ms sampled tmp directory bytes; short-lived files may be missed",
            "cache_state": "uncontrolled", "scope": PROTOCOL["scope"]}}
    dump(run_dir / "metrics.json", metrics)
    return metrics


def budget_check(out):
    if tree_size(out) > PROTOCOL["max_artifacts_bytes"]:
        raise RuntimeError("Profile artifacts exceed 2 GiB cap")
    if shutil.disk_usage(out).free < PROTOCOL["min_free_bytes"]:
        raise RuntimeError("Less than 12 GiB free on artifact filesystem")


def write_report(out, results):
    lines = ["# Synthetic complete-pipeline profiling", "",
        "Completed 42 timed subprocess runs: N = 100,000 / 1,000,000; E = 1 / 16 / 256; "
        "W = 1 / 2 / 4 with W > E skipped; three repetitions. "
        "Two frozen Ridge candidates execute real inference every run. "
        "This measures a synthetic execution workload, not financial or retail deployment throughput.", "",
        "| Events | Entities | Workers | Wall mean ± SD (s) | CPU mean (s) | Max aggregate RSS (MiB) | Mean input events/s |",
        "|---:|---:|---:|---:|---:|---:|---:|"]
    for n in PROTOCOL["sizes"]:
        for e in PROTOCOL["entities"]:
            for w in PROTOCOL["workers"]:
                group = [r for r in results if (r["n"], r["entities"], r["workers"]) == (n, e, w)]
                if not group:
                    continue
                wall = [r["wall_seconds"] for r in group]
                lines.append(f"| {n:,} | {e} | {w} | {np.mean(wall):.3f} ± {np.std(wall, ddof=1):.3f} | "
                    f"{np.mean([r['cpu_seconds'] for r in group]):.3f} | "
                    f"{max(r['aggregate_peak_rss_bytes_sampled'] for r in group) / 1024**2:.1f} | "
                    f"{np.mean([r['events_per_second'] for r in group]):,.0f} |")
    lines += ["", "## Interpretation and measurement", "",
        "- N denotes source events; both candidates are evaluated, yielding 2N candidate-event updates.",
        "- Training, threshold mapping, and development candidate selection were performed once and frozen; "
        "their separate timings are in `development_costs.json`.",
        "- Timed wall spans Popen creation to process exit after the paired report, including interpreter startup, "
        "input decompression, preprocessing, model loading, inference, state accounting, output, bootstrap, and hashes.",
        "- Parent stage wall times are elapsed times. Inference and state-ledger substage wall times are worker-seconds "
        "summed across parallel processes; they overlap and must not be added to elapsed parent timings.",
        "- Aggregate CPU comes from wait4, including reaped descendants. RSS is the 20 ms sampled sum over the process "
        "tree; shared pages are counted in each process and brief peaks can be missed.",
        "- Read/write bytes and logical read/write characters use per-PID I/O counters, supplemented by worker final "
        "snapshots. Cache state is uncontrolled; physical read bytes can be zero. Final exit I/O may be missed.",
        "- Temporary disk is a 20 ms sampled peak, so short-lived output staging files may be missed. "
        "Uncompressed events and predictions are processed in memory; only compressed inputs and small daily outputs remain.",
        "- Workers partition independent entities. A single entity remains sequential with state carried across chunks. "
        "Extra workers may be slower for this small model and workload; these observations do not establish general scaling.",
        "", "## Scientific and reproducibility checks", "",
        "Scalar-reference accounting, chunk boundaries, once-only terminal fees, candidate state independence, and "
        "future-outcome guards pass. The checks are repeated before each N tier. Across worker counts and repetitions, "
        "aligned pseudo-date outputs agree to rtol = atol = 1e-12.", "",
        "Each paired report resamples common blocks of 64 synthetic relative-horizon bins with B = 1,999 and block "
        "length 4. Within each bin, per-entity mean reward is averaged equally across entities. These are pseudo-dates, "
        "not calendar dates, and the interval is a computational output with no real-data coverage or profitability claim.", "",
        "`protocol.json`, `frozen_models.json`, input manifests, `environment.json`, and per-run SHA-256 records retain "
        "seeds and provenance. `grid_summary.json` contains all run-level/stage-level/resource measurements.", ""]
    (out / "profile_report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "pilot", "full", "worker", "checks"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--entities", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if args.command == "worker":
        child_run(args.out, args.run_dir, args.n, args.entities, args.workers)
        return
    prepare(args.out)
    checks = accounting_checks()
    dump(args.out / "accounting_checks.json", checks)
    if args.command in ("prepare", "checks"):
        print(json.dumps(checks))
        return
    if args.command == "pilot":
        budget_check(args.out)
        ensure_input(args.out, args.n, args.entities)
        result = supervise(args.out, args.n, args.entities, args.workers, 0, "pilot")
        dump(args.out / "pilot_summary.json", result)
        print(json.dumps({k: result[k] for k in ["wall_seconds", "cpu_seconds", "aggregate_peak_rss_bytes_sampled"]}))
        return
    results = []
    start = time.perf_counter()
    for n in PROTOCOL["sizes"]:
        dump(args.out / f"accounting_checks_before_n{n}.json", accounting_checks())
        for e in PROTOCOL["entities"]:
            budget_check(args.out)
            ensure_input(args.out, n, e)
            reference = None
            for w in PROTOCOL["workers"]:
                if w > e:
                    continue
                for repeat in range(PROTOCOL["repeats"]):
                    if time.perf_counter() - start > 3 * 3600:
                        raise RuntimeError("Base profile grid exceeded 3-hour reservation")
                    budget_check(args.out)
                    result = supervise(args.out, n, e, w, repeat)
                    daily = np.load(args.out / "runs" / f"run_n{n}_e{e}_w{w}_r{repeat}" / "paired_pseudo_date_means.npy")
                    if reference is None:
                        reference = daily
                    np.testing.assert_allclose(daily, reference, rtol=1e-12, atol=1e-12)
                    results.append(result)
                    dump(args.out / "grid_progress.json", {"completed": len(results), "expected": 42, "runs": results})
                    print(json.dumps({"completed": len(results), "n": n, "e": e, "w": w,
                                      "repeat": repeat, "wall_seconds": result["wall_seconds"]}), flush=True)
    assert len(results) == 42
    dump(args.out / "grid_summary.json", {"completed": len(results), "runs": results,
         "parallel_equivalence": "all worker/repeat outputs within rtol=atol=1e-12",
         "source_sha256": digest(__file__), "artifact_bytes": tree_size(args.out)})
    write_report(args.out, results)


if __name__ == "__main__":
    main()
