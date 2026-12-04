#!/usr/bin/env python3
"""Observed UCI sales in an assumed one-day-lead inventory system."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from financial_empirical import dump, write_csv, sha

SEED = 20261015


def prepare(path):
    raw = pd.read_csv(path, dtype={"InvoiceNo": str, "StockCode": str})
    assert len(raw) == 541909, "incomplete official CSV"
    raw["InvoiceDate"] = pd.to_datetime(raw.InvoiceDate, format="%m/%d/%Y %H:%M")
    good = ((raw.Country == "United Kingdom") & ~raw.InvoiceNo.str.upper().str.startswith("C") &
            (raw.Quantity > 0) & (raw.UnitPrice > 0) & raw.StockCode.str.match(r"^[0-9]{5}[A-Z]?$", na=False))
    filtered = raw.loc[good].copy()
    filtered["date"] = filtered.InvoiceDate.dt.normalize()
    grouped = filtered.groupby(["date", "StockCode"]).Quantity.sum().unstack(fill_value=0)
    dates = pd.date_range("2010-12-01", "2011-11-30", freq="D")
    grouped = grouped.reindex(dates, fill_value=0)
    train_end = int(dates.searchsorted(pd.Timestamp("2011-09-01")))
    val_end = int(dates.searchsorted(pd.Timestamp("2011-10-01")))
    eligible = sorted(grouped.columns[(grouped.iloc[:train_end] > 0).sum(0) >= 30])
    codes = eligible[:256]
    assert len(codes) == 256 and len(dates) == 365
    sales = grouped[codes].to_numpy(dtype=float)
    scale = sales[:train_end].mean(0)
    return dates, codes, sales / scale, scale, train_end, val_end, dict(raw_rows=len(raw), retained_transaction_rows=len(filtered), eligible_products=len(eligible))


def features(demand, t):
    n = demand.shape[1]
    phase = np.tile([np.sin(2 * np.pi * t / 7), np.cos(2 * np.pi * t / 7)], (n, 1))
    return np.column_stack([demand[t - 28:t].T, phase]).astype("float32")


def simulate(demand, forecast, scale, start, end, safety, lam):
    """Receive yesterday's order, order using history, then realize today's sales."""
    n = demand.shape[1]
    onhand = np.ceil(2 * scale) / scale
    pending = np.zeros(n)
    rows = []
    for t in range(start, end):
        onhand = onhand + pending
        before = onhand.copy()
        order = np.ceil(np.maximum(forecast[t] * safety - onhand, 0) * scale - 1e-10) / scale
        order = np.maximum(order, 0)
        sold = np.minimum(onhand, demand[t])
        shortage = demand[t] - sold
        onhand = onhand - sold
        cost = .05 * onhand + shortage + lam * (order > 0)
        rows.append(dict(t=t, before=before, inventory=onhand.copy(), order=order, pending=order.copy(),
                         sold=sold, shortage=shortage, cost=cost))
        pending = order
    return rows


def paired(rows, out):
    rng = np.random.default_rng(SEED)
    by = {(r["model"], r["date"]): r for r in rows if r["order_coefficient"] == .1}
    dates = sorted({r["date"] for r in rows})
    detail, intervals = [], []
    for b, a in (("LightGBM", "Seasonal"), ("KMeans64", "LightGBM")):
        delta = np.array([by[b, dt]["mean_cost"] - by[a, dt]["mean_cost"] for dt in dates])
        detail += [dict(model_b=b, model_a=a, date=dt, mean_product_cost_difference=float(d)) for dt, d in zip(dates, delta)]
        for block in (7, 14):
            starts = rng.integers(0, len(dates), (19999, int(np.ceil(len(dates) / block))))
            ix = ((starts[:, :, None] + np.arange(block)) % len(dates)).reshape(19999, -1)[:, :len(dates)]
            boot = delta[ix].mean(1)
            ci, fam = np.quantile(boot, [.025, .975]), np.quantile(boot, [.0125, .9875])
            intervals.append(dict(model_b=b, model_a=a, n_dates=len(dates), block_length=block,
                                  mean_cost_difference=float(delta.mean()), pointwise_low=float(ci[0]), pointwise_high=float(ci[1]),
                                  family_low=float(fam[0]), family_high=float(fam[1]), family_size=2))
    write_csv(out / "paired_daily_differences.csv", detail)
    write_csv(out / "paired_intervals.csv", intervals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output
    (out / "models").mkdir()
    tic = time.perf_counter()
    dates, codes, demand, scale, train_end, val_end, audit = prepare(args.csv)
    end = len(dates)
    date_strings = dates.strftime("%Y-%m-%d").to_numpy(dtype=str)
    dump(out / "DESIGN.json", dict(utc=datetime.now(timezone.utc).isoformat(), csv_sha256=sha(args.csv),
                                   script_sha256=sha(__file__), protocol_sha256=sha(Path(__file__).with_name("RETAIL_EMPIRICAL_PROTOCOL_20261015.md")),
                                   **audit, products=codes, train_dates=[str(date_strings[0]), str(date_strings[train_end - 1])],
                                   val_dates=[str(date_strings[train_end]), str(date_strings[val_end - 1])],
                                   test_dates=[str(date_strings[val_end]), str(date_strings[-1])],
                                   source="Daqing Chen, UCI Online Retail, DOI:10.24432/C5BW33, CC BY 4.0",
                                   scope="observed sales scenario; no latent demand or actual inventory counterfactual"))
    np.savez_compressed(out / "daily_sales.npz", dates=date_strings, products=np.array(codes), normalized_sales=demand, training_scale=scale)
    all_x = np.stack([features(demand, t) for t in range(28, end)])
    def dataset(a, b):
        t = np.arange(max(a, 28), b - 1)
        return all_x[t - 28].reshape(-1, 30), (demand[t] + demand[t + 1]).reshape(-1)
    xtr, ytr = dataset(0, train_end)
    xv, yv = dataset(train_end, val_end)
    xt, yt = dataset(val_end, end)
    scaler = StandardScaler().fit(xtr)
    flat = all_x.reshape(-1, 30)
    preds = {"Training-mean": np.full_like(demand, 2.), "Seasonal": np.zeros_like(demand)}
    for t in range(28, end):
        preds["Seasonal"][t] = demand[t - 7] + demand[t - 6]
    timings, metrics = [], []
    models = {"Ridge": Ridge(alpha=100), "LightGBM": lgb.LGBMRegressor(n_estimators=200, num_leaves=31, learning_rate=.05,
                                                                             min_child_samples=100, n_jobs=4, random_state=SEED,
                                                                             verbosity=-1, deterministic=True, force_col_wise=True)}
    for name, model in models.items():
        t = time.perf_counter()
        model.fit(scaler.transform(xtr) if name == "Ridge" else xtr, ytr)
        timings.append(dict(component=name + "_fit", seconds=time.perf_counter() - t, records=len(ytr)))
        t = time.perf_counter()
        p = np.maximum(model.predict(scaler.transform(flat) if name == "Ridge" else flat), 0).reshape(end - 28, len(codes))
        preds[name] = np.vstack([np.zeros((28, len(codes))), p])
        timings.append(dict(component=name + "_predict", seconds=time.perf_counter() - t, records=len(flat)))
        with (out / f"models/{name}.pkl").open("wb") as f:
            pickle.dump((scaler, model), f)
    for k in (16, 32, 64, 128):
        t = time.perf_counter()
        km = MiniBatchKMeans(k, batch_size=2048, n_init=3, random_state=SEED).fit(scaler.transform(xtr))
        labels = km.predict(scaler.transform(xtr))
        values = np.bincount(labels, weights=ytr, minlength=k) / np.maximum(np.bincount(labels, minlength=k), 1)
        p = np.maximum(values[km.predict(scaler.transform(flat))], 0).reshape(end - 28, len(codes))
        name = f"KMeans{k}"
        preds[name] = np.vstack([np.zeros((28, len(codes))), p])
        timings.append(dict(component=name + "_fit_and_predict", seconds=time.perf_counter() - t, records=len(ytr), codes_used=int(np.unique(labels).size)))
        with (out / f"models/{name}.pkl").open("wb") as f:
            pickle.dump((scaler, km, values), f)
    np.savez_compressed(out / "frozen_predictions.npz", dates=date_strings, products=np.array(codes), **preds)
    for name, p in preds.items():
        for split, a, b in (("val", train_end, val_end), ("test", val_end, end)):
            y = demand[a:b - 1] + demand[a + 1:b]
            yp = p[a:b - 1]
            metrics.append(dict(model=name, split=split, mse=float(np.mean((yp - y) ** 2)), mae=float(np.mean(np.abs(yp - y))), n=int(y.size)))
    write_csv(out / "prediction_metrics.csv", metrics)
    grid, selections, daily, terminal, paths = [], [], [], [], {}
    for name, p in preds.items():
        options = []
        for safety in (1, 1.5, 2, 3):
            rows = simulate(demand, p, scale, train_end, val_end, safety, .1)
            option = dict(model=name, safety_factor=safety, validation_cost=float(np.mean([r["cost"] for r in rows])))
            options.append(option)
            grid.append(option)
        choice = min(options, key=lambda r: (r["validation_cost"], r["safety_factor"]))
        selections.append(choice)
        for lam in (0, .1, .5, 1):
            rows = simulate(demand, p, scale, val_end, end, choice["safety_factor"], lam)
            for r in rows:
                daily.append(dict(model=name, date=str(date_strings[r["t"]]), order_coefficient=lam,
                                  mean_cost=float(r["cost"].mean()), mean_shortage=float(r["shortage"].mean()),
                                  mean_inventory=float(r["inventory"].mean()), mean_order=float(r["order"].mean()),
                                  order_fraction=float(np.mean(r["order"] > 0))))
            if lam == .1:
                for key in ("before", "inventory", "order", "pending", "sold", "shortage", "cost"):
                    paths[name + "_" + key] = np.stack([r[key] for r in rows])
                terminal.append(dict(model=name, mean_terminal_onhand=float(rows[-1]["inventory"].mean()), mean_terminal_pending=float(rows[-1]["pending"].mean()),
                                     terminal_rule="in-transit recorded; no salvage or future demand credit"))
    write_csv(out / "mapping_selection.csv", selections)
    write_csv(out / "validation_grid.csv", grid)
    write_csv(out / "daily_results.csv", daily)
    write_csv(out / "terminal_inventory.csv", terminal)
    np.savez_compressed(out / "test_inventory_paths.npz", dates=date_strings[val_end:], products=np.array(codes), **paths)
    aggregate = []
    for name in preds:
        for lam in (0, .1, .5, 1):
            rows = [r for r in daily if r["model"] == name and r["order_coefficient"] == lam]
            aggregate.append(dict(model=name, order_coefficient=lam, days=len(rows), products=len(codes),
                                  **{f: float(np.mean([r[f] for r in rows])) for f in ("mean_cost", "mean_shortage", "mean_inventory", "mean_order", "order_fraction")}))
    write_csv(out / "aggregate_results.csv", aggregate)
    paired(daily, out)
    timings_replay = []
    choice = next(r for r in selections if r["model"] == "LightGBM")
    for n in (16, 64, 256):
        times = []
        for _ in range(5):
            t = time.perf_counter()
            simulate(demand[:, :n], preds["LightGBM"][:, :n], scale[:n], val_end, end, choice["safety_factor"], .1)
            times.append(time.perf_counter() - t)
        med = float(np.median(times))
        timings_replay.append(dict(entities=n, events=n * (end - val_end), median_seconds=med, events_per_second=n * (end - val_end) / med,
                                   includes="receive, order, sales, costs, arrays; excludes fitting and input I/O"))
    write_csv(out / "replay_scaling.csv", timings_replay)
    write_csv(out / "timings.csv", timings)
    dump(out / "COMPLETE.json", dict(utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - tic,
                                     training_samples=len(ytr), validation_samples=len(yv), test_samples=len(yt), products=len(codes), test_days=end - val_end,
                                     status="real sales-scenario simulation; not real inventory savings"))
    print(json.dumps([r for r in aggregate if r["order_coefficient"] == .1], indent=2), flush=True)


if __name__ == "__main__":
    main()
