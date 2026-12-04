#!/usr/bin/env python3
"""Apply frozen cloud weights/mappings to additional training-eligible machines."""
import argparse
import json
from pathlib import Path
import pickle
import time
import numpy as np
from cloud_empirical import all_features, simulate, summarize
from financial_empirical import dump, write_csv, sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--fitted", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    z = np.load(a.source)
    valid = (z["count"] >= 6) & np.isfinite(z["load"])
    take = np.flatnonzero(valid[:, :192].mean(1) >= .9)
    ids, load, ok = z["machine_ids"][take], z["load"][take].astype(float), valid[take]
    means = np.nanmean(np.where(ok[:, :192], load[:, :192], np.nan), 1)
    previous, filled = means.copy(), load.copy()
    for t in range(384):
        filled[:, t] = np.where(ok[:, t], load[:, t], previous)
        previous = filled[:, t]
    import csv
    with (a.fitted / "mapping_selection.csv").open() as f:
        selection = {r["model"]: (float(r["buffer"]), float(r["deadband"])) for r in csv.DictReader(f)}
    design = json.loads((a.fitted / "DESIGN.json").read_text())
    seen = np.isin(ids, design["selected_machine_ids"])
    assert seen.sum() == 256 and (~seen).sum() > 0
    x = all_features(filled, ok)
    flat = x.reshape(-1, 26)
    pred = {"Persistence": np.column_stack([means, filled[:, :-1]])}
    infer = []
    for name in ("Ridge", "LightGBM", "KMeans64"):
        tic = time.perf_counter()
        with (a.fitted / f"models/{name}.pkl").open("rb") as f:
            model = pickle.load(f)
        if name == "KMeans64":
            scaler, km, values = model
            p = values[km.predict(scaler.transform(flat))]
        else:
            scaler, estimator = model
            p = estimator.predict(scaler.transform(flat) if name == "Ridge" else flat)
        pred[name] = np.column_stack([np.repeat(means[:, None], 12, 1), np.clip(p.reshape(len(ids), -1), 0, 1)])
        infer.append(dict(model=name, records=len(flat), seconds=time.perf_counter() - tic,
                          includes="model deserialization, transforms, prediction; excludes all_features and input read"))
    daily, aggregate = [], []
    for name, p in pred.items():
        b, db = selection[name]
        rr = simulate(load, ok, p, means, 288, 384, b, db, .1)
        for group, mask in (("fit_entities", seen), ("heldout_entities", ~seen)):
            rows = [{**r, "group": group} for r in summarize([{k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in rr], ids[mask], name, .1)]
            daily.extend(rows)
            aggregate.append(dict(model=name, group=group, entities=int(mask.sum()), days=2,
                                  mean_cost=float(np.mean([r["mean_cost"] for r in rows if r["mean_cost"] is not None])),
                                  mean_shortage=float(np.mean([r["mean_shortage"] for r in rows if r["mean_shortage"] is not None])),
                                  mean_capacity=float(np.mean([r["mean_capacity"] for r in rows])),
                                  mean_daily_switches=float(np.mean([r["switches"] for r in rows])),
                                  scored_bins=sum(r["observed_bins"] for r in rows), total_bins=96 * int(mask.sum())))
    write_csv(a.output / "daily_machine_results.csv", daily)
    write_csv(a.output / "aggregate_results.csv", aggregate)
    timings = []
    b, db = selection["LightGBM"]
    for n in sorted({min(n, len(ids)) for n in (16, 64, 256, 1024, len(ids))}):
        times = []
        for _ in range(5):
            tic = time.perf_counter()
            simulate(load[:n], ok[:n], pred["LightGBM"][:n], means[:n], 288, 384, b, db, .1)
            times.append(time.perf_counter() - tic)
        timings.append(dict(entities=n, events=n * 96, median_seconds=float(np.median(times)), events_per_second=float(n * 96 / np.median(times)),
                            includes="state, costs, arrays; excludes fitting, preprocessing, input I/O"))
    write_csv(a.output / "replay_scaling.csv", timings)
    write_csv(a.output / "inference_timings.csv", infer)
    np.savez_compressed(a.output / "frozen_predictions.npz", machine_ids=ids, fitted_entities=seen, observed_load=load, observed=ok, **pred)
    dump(a.output / "COMPLETE.json", dict(entities=len(ids), fitted_entities=int(seen.sum()), heldout_entities=int((~seen).sum()),
                                         source_sha256=sha(a.source), fitted_design_sha256=sha(a.fitted / "DESIGN.json"),
                                         note="Frozen model, scaler and mappings. Heldout entities have earlier observed histories; not cold start. Only two test dates."))
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
