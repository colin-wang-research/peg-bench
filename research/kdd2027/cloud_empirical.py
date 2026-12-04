#!/usr/bin/env python3
"""Real Alibaba observations in an explicitly assumed delayed-capacity simulator."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from financial_empirical import dump, write_csv, sha

SEED = 20261015


def load_data(source):
    z = np.load(source)
    ok = (z["count"] >= 6) & np.isfinite(z["load"])
    take = np.flatnonzero(ok[:, :192].mean(1) >= .9)[:256]
    ids, load, ok = z["machine_ids"][take], z["load"][take].astype(float), ok[take]
    assert len(ids) == 256
    train_mean = np.nanmean(np.where(ok[:, :192], load[:, :192], np.nan), 1)
    filled = load.copy()
    previous = train_mean.copy()
    for t in range(384):
        filled[:, t] = np.where(ok[:, t], load[:, t], previous)
        previous = filled[:, t]
    return ids, load, ok, filled, train_mean


def samples(filled, ok, start, end):
    xs, ys, index = [], [], []
    # at decision t, observations are through t-1; predict load[t+1]
    for t in range(max(start, 12), end - 1):
        valid = ok[:, t + 1]
        phase = np.full((len(filled), 2), [np.sin(2 * np.pi * (t + 1) / 48), np.cos(2 * np.pi * (t + 1) / 48)])
        x = np.column_stack([filled[:, t - 12:t], ok[:, t - 12:t], phase])
        xs.append(x[valid])
        ys.append(filled[valid, t + 1])
        index.extend((int(i), t) for i in np.flatnonzero(valid))
    return np.concatenate(xs), np.concatenate(ys), np.asarray(index)


def all_features(filled, ok):
    x = []
    for t in range(12, 384):
        phase = np.full((len(filled), 2), [np.sin(2 * np.pi * (t + 1) / 48), np.cos(2 * np.pi * (t + 1) / 48)])
        x.append(np.column_stack([filled[:, t - 12:t], ok[:, t - 12:t], phase]))
    return np.stack(x, axis=1)


def simulate(load, ok, predictions, means, start, end, buffer, deadband, lam):
    """Act at t before load[t]; action applies to t+1, never t itself."""
    n = len(load)
    active = np.ceil(means * 10 - 1e-10) / 10
    prior = active.copy()
    scheduled = active.copy()
    records = []
    for t in range(start, end):
        # Both active and scheduled were determined without load[t].
        active = scheduled.copy()
        proposed = np.ceil(np.clip(predictions[:, t] + buffer, 0, 1) * 10 - 1e-10) / 10
        next_scheduled = np.where(np.abs(proposed - active) + 1e-10 >= deadband, proposed, active)
        change = np.abs(active - prior)
        shortage = np.maximum(load[:, t] - active, 0)
        cost = active + 10 * shortage + lam * change
        records.append(dict(t=t, cost=np.where(ok[:, t], cost, np.nan), active=active.copy(),
                            shortage=np.where(ok[:, t], shortage, np.nan), change=change.copy(),
                            scored=ok[:, t].copy(), scheduled_next=next_scheduled.copy()))
        scheduled, prior = next_scheduled, active.copy()
    return records


def summarize(records, ids, model, lam):
    rows = []
    for day in sorted({r["t"] // 48 for r in records}):
        r = [r for r in records if r["t"] // 48 == day]
        costs = np.stack([v["cost"] for v in r])
        shortage = np.stack([v["shortage"] for v in r])
        capacity = np.stack([v["active"] for v in r])
        change = np.stack([v["change"] for v in r])
        for i, entity in enumerate(ids):
            rows.append(dict(model=model, machine_id=int(entity), trace_day=day, switch_coefficient=lam,
                             observed_bins=int(np.isfinite(costs[:, i]).sum()), total_bins=len(r),
                             mean_cost=float(np.nanmean(costs[:, i])) if np.isfinite(costs[:, i]).any() else None,
                             mean_shortage=float(np.nanmean(shortage[:, i])) if np.isfinite(shortage[:, i]).any() else None,
                             mean_capacity=float(capacity[:, i].mean()), switching=float(change[:, i].sum()),
                             switches=int(np.count_nonzero(change[:, i] > 1e-9))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output
    (out / "models").mkdir()
    tic = time.perf_counter()
    ids, load, ok, filled, means = load_data(args.source)
    dump(out / "DESIGN.json", dict(utc=datetime.now(timezone.utc).isoformat(), source_sha256=sha(args.source),
                                   script_sha256=sha(__file__), protocol_sha256=sha(Path(__file__).with_name("CLOUD_EMPIRICAL_PROTOCOL_20261015.md")),
                                   selected_machine_ids=ids.tolist(), training_bins=[0, 192], validation_bins=[192, 288], test_bins=[288, 384],
                                   coverage={s: float(ok[:, a:b].mean()) for s, a, b in (("train", 0, 192), ("val", 192, 288), ("test", 288, 384))}))
    train_x, train_y, _ = samples(filled, ok, 0, 192)
    val_x, val_y, _ = samples(filled, ok, 192, 288)
    test_x, test_y, _ = samples(filled, ok, 288, 384)
    scaler = StandardScaler().fit(train_x)
    full_x = all_features(filled, ok)
    preds = {"Training-mean": np.repeat(means[:, None], 384, 1), "Persistence": np.column_stack([means, filled[:, :-1]])}
    metrics, timings = [], []
    models = {"Ridge": Ridge(alpha=100), "LightGBM": lgb.LGBMRegressor(n_estimators=200, num_leaves=31, learning_rate=.05,
                                                                             min_child_samples=100, n_jobs=4, random_state=SEED,
                                                                             verbosity=-1, deterministic=True, force_col_wise=True)}
    for name, m in models.items():
        xtr = scaler.transform(train_x) if name == "Ridge" else train_x
        t = time.perf_counter()
        m.fit(xtr, train_y)
        timings.append(dict(component=name + "_fit", seconds=time.perf_counter() - t, records=len(train_y)))
        t = time.perf_counter()
        flat = full_x.reshape(-1, full_x.shape[-1])
        yp = m.predict(scaler.transform(flat) if name == "Ridge" else flat).reshape(len(ids), -1)
        preds[name] = np.column_stack([np.repeat(means[:, None], 12, 1), np.clip(yp, 0, 1)])
        timings.append(dict(component=name + "_inference", seconds=time.perf_counter() - t, records=len(flat)))
        with (out / f"models/{name}.pkl").open("wb") as f:
            pickle.dump((scaler, m), f)
        for split, x, y in (("val", val_x, val_y), ("test", test_x, test_y)):
            p = m.predict(scaler.transform(x) if name == "Ridge" else x)
            metrics.append(dict(model=name, split=split, mse=float(np.mean((p - y) ** 2)), n=len(y)))
    for k in (16, 32, 64, 128):
        t = time.perf_counter()
        km = MiniBatchKMeans(k, batch_size=2048, n_init=3, random_state=SEED).fit(scaler.transform(train_x))
        labels = km.predict(scaler.transform(train_x))
        centers = np.bincount(labels, weights=train_y, minlength=k) / np.maximum(np.bincount(labels, minlength=k), 1)
        labels_all = km.predict(scaler.transform(full_x.reshape(-1, full_x.shape[-1])))
        yp = centers[labels_all].reshape(len(ids), -1)
        name = f"KMeans{k}"
        preds[name] = np.column_stack([np.repeat(means[:, None], 12, 1), np.clip(yp, 0, 1)])
        timings.append(dict(component=name + "_fit_and_predict", seconds=time.perf_counter() - t, records=len(train_y), codes_used=int(np.unique(labels).size)))
        with (out / f"models/{name}.pkl").open("wb") as f:
            pickle.dump((scaler, km, centers), f)
        for split, x, y in (("val", val_x, val_y), ("test", test_x, test_y)):
            p = centers[km.predict(scaler.transform(x))]
            metrics.append(dict(model=name, split=split, mse=float(np.mean((p - y) ** 2)), n=len(y)))
    # Save all test/validation predictions before capacity mapping selection.
    np.savez_compressed(out / "frozen_predictions.npz", machine_ids=ids, observed_load=load, observed=ok, **preds)
    # Score exactly the saved forecasts at the same two-step target indices.
    metrics = []
    for name, p in preds.items():
        for split, start, end in (("val", 192, 288), ("test", 288, 384)):
            _, y, index = samples(filled, ok, start, end)
            yp = p[index[:, 0], index[:, 1]]
            metrics.append(dict(model=name, split=split, mse=float(np.mean((yp - y) ** 2)), n=len(y)))
    selections, grid, daily = [], [], []
    paths = {}
    for name, p in preds.items():
        options = []
        for b in (0, .05, .1, .2):
            for db in (0, .1, .2):
                rows = simulate(load, ok, p, means, 192, 288, b, db, .1)
                score = float(np.nanmean(np.stack([r["cost"] for r in rows])))
                option = dict(model=name, buffer=b, deadband=db, val_cost=score)
                grid.append(option)
                options.append(option)
        chosen = sorted(options, key=lambda r: (r["val_cost"], r["buffer"], r["deadband"]))[0]
        selections.append(chosen)
        for lam in (0, .1, .5, 1):
            rows = simulate(load, ok, p, means, 288, 384, chosen["buffer"], chosen["deadband"], lam)
            daily += summarize(rows, ids, name, lam)
            if lam == .1:
                paths[name + "_capacity"] = np.stack([r["active"] for r in rows])
                paths[name + "_scheduled_next"] = np.stack([r["scheduled_next"] for r in rows])
                paths[name + "_cost"] = np.stack([r["cost"] for r in rows])
    # Validation-selected single constant capacity, same for all machines.
    const = []
    for c in np.arange(0, 1.01, .1):
        values = np.where(ok[:, 192:288], c + 10 * np.maximum(load[:, 192:288] - c, 0), np.nan)
        const.append((float(np.nanmean(values)), float(c)))
    _, chosen_const = min(const)
    p = np.full_like(load, chosen_const)
    for lam in (0, .1, .5, 1):
        rows = simulate(load, ok, p, np.full_like(means, chosen_const), 288, 384, 0, 0, lam)
        daily += summarize(rows, ids, "Constant-capacity", lam)
    np.savez_compressed(out / "test_capacity_paths.npz", machine_ids=ids, trace_bins=np.arange(288, 384), **paths)
    write_csv(out / "prediction_metrics.csv", metrics)
    write_csv(out / "mapping_selection.csv", selections)
    write_csv(out / "validation_grid.csv", grid)
    write_csv(out / "daily_machine_results.csv", daily)
    aggregate = []
    for name in list(preds) + ["Constant-capacity"]:
        for lam in (0, .1, .5, 1):
            rows = [r for r in daily if r["model"] == name and r["switch_coefficient"] == lam]
            aggregate.append(dict(model=name, switch_coefficient=lam, days=2, machines=256,
                                  **{field: float(np.mean([r[field] for r in rows if r[field] is not None])) for field in ("mean_cost", "mean_shortage", "mean_capacity", "switching", "switches")},
                                  scored_bins=sum(r["observed_bins"] for r in rows)))
    write_csv(out / "aggregate_results.csv", aggregate)
    paired = []
    for b, a in (("LightGBM", "Persistence"), ("KMeans64", "LightGBM")):
        for day in (6, 7):
            arows = {r["machine_id"]: r for r in daily if r["model"] == a and r["switch_coefficient"] == .1 and r["trace_day"] == day}
            brows = {r["machine_id"]: r for r in daily if r["model"] == b and r["switch_coefficient"] == .1 and r["trace_day"] == day}
            diffs = np.array([brows[i]["mean_cost"] - arows[i]["mean_cost"] for i in arows if arows[i]["mean_cost"] is not None])
            paired.append(dict(model_b=b, model_a=a, trace_day=day, mean_machine_cost_difference=float(diffs.mean()),
                               machine_q25=float(np.quantile(diffs, .25)), machine_q75=float(np.quantile(diffs, .75)),
                               machines=len(diffs), inference="descriptive paired daily difference; no IID-machine significance"))
    write_csv(out / "paired_daily_differences.csv", paired)
    # Causality perturbation: load[t] cannot change scheduled action at t.
    p = preds["LightGBM"]
    rows = simulate(load, ok, p, means, 288, 291, 0, 0, .1)
    perturbed = load.copy()
    perturbed[:, 288:] += 10
    check = simulate(perturbed, ok, p, means, 288, 291, 0, 0, .1)
    assert np.array_equal(rows[0]["scheduled_next"], check[0]["scheduled_next"])
    assert np.array_equal(rows[0]["active"], np.ceil(means * 10 - 1e-10) / 10)
    assert np.array_equal(rows[1]["active"], rows[0]["scheduled_next"])
    timing_rows = []
    chosen = next(r for r in selections if r["model"] == "LightGBM")
    for n in (16, 64, 256):
        times = []
        for _ in range(5):
            t = time.perf_counter()
            simulate(load[:n], ok[:n], p[:n], means[:n], 288, 384, chosen["buffer"], chosen["deadband"], .1)
            times.append(time.perf_counter() - t)
        timing_rows.append(dict(component="delayed_capacity_replay", entities=n, events=n * 96,
                                median_seconds=float(np.median(times)), events_per_second=float(n * 96 / np.median(times)),
                                includes="state update, cost arrays, result allocation; excludes input I/O and fitting"))
    write_csv(out / "replay_scaling.csv", timing_rows)
    write_csv(out / "timings.csv", timings)
    dump(out / "COMPLETE.json", dict(utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - tic,
                                     training_samples=len(train_y), validation_samples=len(val_y), test_samples=len(test_y),
                                     constant_capacity=chosen_const, status="real trace-driven simulation; no counterfactual or SLA claims"))
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
