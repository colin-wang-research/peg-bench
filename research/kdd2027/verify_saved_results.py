#!/usr/bin/env python3
"""Check saved empirical outputs without fitting models or selecting policies."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from reference_replay import Decision, Mapping, MarketStep, replay


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def close(actual, expected, context):
    if not np.allclose(actual, expected, rtol=1e-9, atol=1e-5, equal_nan=True):
        raise AssertionError(context)


def finance(root):
    folder = root / "experiments/financial_20261015_v2"
    daily = rows(folder / "daily_results.csv")
    assert len(daily) == 960
    selections = {(r["model"], int(r["horizon"]), r["family"]): r
                  for r in rows(folder / "mapping_selection.csv")}
    checked = set()
    for r in daily:
        model, h, family, dt = r["model"], int(r["horizon"]), r["family"], r["date"]
        path = folder / "paths" / f"{model}_h{h}_{family}_{dt}.npz"
        with np.load(path, allow_pickle=False) as z:
            t, tn, mid, end, q = (z[k] for k in ("timestamp_us", "next_timestamp_us", "mid", "next_mid", "position"))
            assert np.all(tn - t == h * 1_000_000)
            assert np.array_equal(tn[:-1], t[1:])
            assert np.array_equal(end[:-1], mid[1:])
            delta = np.diff(np.r_[0., q])
            notional = float(np.sum(np.abs(delta) * mid) + abs(q[-1]) * end[-1])
            gross = float(np.sum(q * (end - mid)))
            spread = float(np.sum(np.abs(delta) * mid * z["lagged_half_spread_bps"] / 10_000)
                           + z["terminal_spread_cost"])
            fees = notional * float(r["fee_bps"]) / 10_000
            close(gross, float(r["gross_pnl"]), "financial gross")
            close(spread, float(r["spread_cost"]), "financial spread")
            close(fees, float(r["linear_fees"]), "financial fees")
            close(gross - spread - fees, float(r["net_pnl"]), "financial net")
            close(np.abs(delta).sum() + abs(q[-1]), float(r["turnover_btc"]), "financial turnover")
            market = hashlib.sha256(np.column_stack([t, tn, mid, end]).tobytes()).hexdigest()
            assert market == r["market_sha256"]
            if path not in checked:
                choice = selections[model, h, family]
                mapping = Mapping(family, float(choice["threshold_bps"]), float(choice["rho"]))
                steps = (MarketStep(Decision("BTCUSDT", int(a) * 1000, (int(a) - 1_000_000) * 1000,
                                             float(m), float(p)), int(b) * 1000, float(e))
                         for a, b, m, e, p in zip(t, tn, mid, end, z["prediction_bps"]))
                scalar = replay(steps, mapping=mapping, fee_bps=3).summary()
                close(scalar["net_pnl"], gross - notional * .0003, "independent scalar ledger")
                checked.add(path)
    assert len(checked) == 192
    lookup = {(r["model"], int(r["horizon"]), r["family"], r["date"]): float(r["net_pnl"])
              for r in daily if float(r["fee_bps"]) == 3}
    dates = sorted({r["date"] for r in daily})
    for r in rows(folder / "paired_comparisons.csv"):
        h, family = int(r["horizon"]), r["family"]
        diff = [lookup[r["model_b"], h, family, dt] - lookup[r["model_a"], h, family, dt] for dt in dates]
        close(diff, json.loads(r["daily_differences"]), "financial paired dates")
        close(np.mean(diff), float(r["mean_daily_difference"]), "financial paired mean")
    verified_inputs = 0
    for r in json.loads((folder / "data_audit.json").read_text()):
        if r["status"] == "included":
            path = root / "data/financial_snapshots/BTCUSDT" / r["date"] / "time_bars.npz"
            if path.exists():
                assert sha(path) == r["sha256"]
                verified_inputs += 1
    return {"daily_rows": len(daily), "independent_scalar_paths": len(checked), "input_hashes_verified": verified_inputs,
            "paired_rows": 30, "accounting": "nonoverlapping cash ledger; fees and spread including terminal close"}


def cloud(root, transfer=False):
    folder = root / "experiments" / ("cloud_transfer_20261015_v2" if transfer else "cloud_20261015_v2")
    main = root / "experiments/cloud_20261015_v2"
    selection = {r["model"]: r for r in rows(main / "mapping_selection.csv")}
    recorded = rows(folder / "daily_machine_results.csv")
    values = np.load(folder / "frozen_predictions.npz", allow_pickle=False)
    load, ok, ids = values["observed_load"], values["observed"], values["machine_ids"]
    means = np.nanmean(np.where(ok[:, :192], load[:, :192], np.nan), axis=1)
    checked = 0
    for model in selection:
        if model not in values:
            continue
        sel, p = selection[model], values[model]
        active = np.ceil(means * 10 - 1e-10) / 10
        capacity, change = [], []
        prior = active.copy()
        for t in range(288, 384):
            capacity.append(active.copy())
            change.append(np.abs(active - prior))
            proposed = np.ceil(np.clip(p[:, t] + float(sel["buffer"]), 0, 1) * 10 - 1e-10) / 10
            scheduled = np.where(np.abs(proposed - active) + 1e-10 >= float(sel["deadband"]), proposed, active)
            prior, active = active.copy(), scheduled
        capacity, change = np.asarray(capacity), np.asarray(change)
        observed = ok[:, 288:384].T
        shortage = np.maximum(load[:, 288:384].T - capacity, 0)
        if not transfer:
            with np.load(folder / "test_capacity_paths.npz", allow_pickle=False) as saved:
                close(capacity, saved[model + "_capacity"], "cloud saved capacity")
                cost = np.where(observed, capacity + 10 * shortage + .1 * change, np.nan)
                close(cost, saved[model + "_cost"], "cloud saved cost")
        index = {int(v): i for i, v in enumerate(ids)}
        for r in recorded:
            if r["model"] != model:
                continue
            i = index[int(r["machine_id"])]
            day = int(r["trace_day"]) - 6
            span = slice(day * 48, (day + 1) * 48)
            use = observed[span, i]
            assert int(use.sum()) == int(r["observed_bins"])
            if use.any():
                cost = capacity[span, i] + 10 * shortage[span, i] + float(r["switch_coefficient"]) * change[span, i]
                close(cost[use].mean(), float(r["mean_cost"]), "cloud daily cost")
            close(capacity[span, i].mean(), float(r["mean_capacity"]), "cloud daily capacity")
            close(change[span, i].sum(), float(r["switching"]), "cloud switching")
            checked += 1
    return {"machines": len(ids), "daily_machine_rows_verified": checked,
            "decision_steps": len(ids) * 96, "observed_bins": int(ok[:, 288:384].sum()),
            "state_rule": "capacity chosen at t applies at t+1; fixed actions for switching-cost scan"}


def retail(root):
    folder = root / "experiments/retail_20261015"
    recorded = rows(folder / "daily_results.csv")
    with np.load(folder / "daily_sales.npz", allow_pickle=False) as data:
        demand, scale, dates = data["normalized_sales"], data["training_scale"], data["dates"]
    predictions = np.load(folder / "frozen_predictions.npz", allow_pickle=False)
    saved = np.load(folder / "test_inventory_paths.npz", allow_pickle=False)
    selection = rows(folder / "mapping_selection.csv")
    first = int(np.flatnonzero(dates == "2011-10-01")[0])
    checked = 0
    for selection_row in selection:
        model, safety = selection_row["model"], float(selection_row["safety_factor"])
        stock = np.ceil(2 * scale) / scale
        pending = np.zeros_like(stock)
        for j, t in enumerate(range(first, len(dates))):
            before = stock + pending
            order = np.maximum(np.ceil(np.maximum(predictions[model][t] * safety - before, 0) * scale - 1e-10) / scale, 0)
            sold = np.minimum(before, demand[t])
            shortage = demand[t] - sold
            stock, pending = before - sold, order
            for key, value in (("before", before), ("order", order), ("pending", pending), ("sold", sold),
                               ("shortage", shortage), ("inventory", stock)):
                close(value, saved[model + "_" + key][j], "retail state conservation " + key)
            for r in recorded:
                if r["model"] == model and r["date"] == str(dates[t]):
                    cost = .05 * stock + shortage + float(r["order_coefficient"]) * (order > 0)
                    close(cost.mean(), float(r["mean_cost"]), "retail daily cost")
                    checked += 1
    assert checked == 1952
    lookup = {(r["model"], r["date"]): float(r["mean_cost"]) for r in recorded if float(r["order_coefficient"]) == .1}
    for r in rows(folder / "paired_daily_differences.csv"):
        delta = lookup[r["model_b"], r["date"]] - lookup[r["model_a"], r["date"]]
        close(delta, float(r["mean_product_cost_difference"]), "retail paired date")
    return {"products": len(scale), "test_dates": len(dates) - first, "daily_rows_verified": checked,
            "state_rule": "receive prior order, place next-day order, realize observed sales; no same-day order fill"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"checked_utc": datetime.now(timezone.utc).isoformat(), "financial": finance(args.root),
              "cloud": cloud(args.root), "cloud_transfer": cloud(args.root, transfer=True), "retail": retail(args.root)}
    report["all_checks_passed"] = True
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
