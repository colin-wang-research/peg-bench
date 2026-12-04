#!/usr/bin/env python3
"""Paired circular date-block bootstrap for a fixed financial P&L contrast.

The estimand is mean daily sum_e weight_e * (PnL_B - PnL_A). It is not a
Sharpe difference, profitability test, or bootstrap over resimulated policies.
All candidates/entities share the same resampled dates. Matching coverage and
market-path hashes are mandatory; missing observations never become zeros.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date, timedelta
import hashlib
import json
import math
from pathlib import Path
import random
import statistics


def quantile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    location = (len(ordered) - 1) * p
    lo = math.floor(location)
    hi = math.ceil(location)
    return ordered[lo] + (location - lo) * (ordered[hi] - ordered[lo])


def bootstrap_indices(n: int, length: int, rng: random.Random) -> list[int]:
    indices = []
    while len(indices) < n:
        start = rng.randrange(n)
        indices.extend((start + offset) % n for offset in range(length))
    return indices[:n]


def _finite(value, name):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def analyze(rows: list[dict], plan: dict) -> dict:
    weights = {key: _finite(value, "entity weight") for key, value in plan["entity_weights"].items()}
    if not weights or any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("fixed entity weights must be nonnegative with positive total")
    if not isinstance(plan.get("numeraire"), str) or not plan["numeraire"].strip():
        raise ValueError("specify a common P&L numeraire and entity weight interpretation")
    comparisons = plan["comparisons"]
    if not comparisons:
        raise ValueError("at least one named contrast is required")
    ids = [c["id"] for c in comparisons]
    if len(set(ids)) != len(ids) or any(not x for x in ids):
        raise ValueError("contrast ids must be nonempty and unique")
    if any(c.get("status") not in {"planned", "exploratory"} for c in comparisons):
        raise ValueError("mark each contrast planned or exploratory; no automatic selection correction")
    if any(c["candidate"] == c["reference"] for c in comparisons):
        raise ValueError("a contrast requires distinct candidates")
    candidates = sorted({c[key] for c in comparisons for key in ("candidate", "reference")})
    alpha = _finite(plan.get("alpha", 0.05), "alpha")
    count = plan.get("hypothesis_family_size", len(comparisons))
    repeats = plan.get("bootstrap_repeats", 5000)
    lengths = plan.get("block_lengths", [1, 3])
    if not 0 < alpha < 1 or type(count) is not int or count < len(comparisons):
        raise ValueError("alpha must lie in (0,1); family size includes all inspected contrasts")
    if type(repeats) is not int or repeats < 100:
        raise ValueError("at least 100 bootstrap draws required; use more for tail precision")
    if not lengths or len(set(lengths)) != len(lengths) or any(type(x) is not int or x < 1 for x in lengths):
        raise ValueError("block lengths must be distinct positive integers")
    fee = _finite(plan["fee_bps"], "fee_bps")
    if fee < 0:
        raise ValueError("fee_bps must be nonnegative")
    indexed = {}
    configs = {}
    for row in rows:
        if row["candidate_id"] not in candidates or row["horizon_id"] != plan["horizon_id"] or float(row["fee_bps"]) != fee:
            continue
        if row["entity_id"] not in weights:
            raise ValueError("declare weights for every entity in the selected candidate/panel")
        parsed = date.fromisoformat(row["date"])
        if parsed.isoformat() != row["date"]:
            raise ValueError("dates require canonical ISO format")
        key = (row["candidate_id"], row["entity_id"], row["date"])
        if key in indexed:
            raise ValueError(f"duplicate candidate/entity/date: {key}; do not silently pool sessions")
        row = dict(row)
        for name in ("net_pnl", "gross_pnl", "fees", "traded_notional", "turnover_units"):
            row[name] = _finite(row[name], name)
        for name in ("start_timestamp_ns", "end_timestamp_ns", "elapsed_ns", "active_ns",
                     "intervals", "terminal_closes", "nonzero_trades"):
            row[name] = int(row[name])
        if (row["elapsed_ns"] <= 0 or row["end_timestamp_ns"] - row["start_timestamp_ns"] != row["elapsed_ns"]
                or not 0 <= row["active_ns"] <= row["elapsed_ns"] or row["intervals"] < 1
                or row["terminal_closes"] not in (0, 1) or row["nonzero_trades"] < 0
                or any(row[name] < 0 for name in ("fees", "traded_notional", "turnover_units"))):
            raise ValueError("invalid daily coverage/activity")
        day_start_ns = (parsed-date(1970, 1, 1)).days * 86_400 * 10**9
        if not day_start_ns <= row["start_timestamp_ns"] < row["end_timestamp_ns"] <= day_start_ns + 86_400 * 10**9:
            raise ValueError("daily timestamps do not match their UTC date")
        if not math.isclose(row["gross_pnl"] - row["fees"], row["net_pnl"], rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError("daily net P&L does not equal gross minus fees")
        fingerprint = row["market_sha256"]
        if len(fingerprint) != 64 or any(ch not in "0123456789abcdef" for ch in fingerprint):
            raise ValueError("a market-path SHA256 is required for each day")
        config = tuple((k, row[k]) for k in sorted(row) if k.startswith("mapping_")) + (
            ("policy_fee_bps", row["policy_fee_bps"]), ("model_id", row["model_id"]),
            ("session_id", row["session_id"]))
        config_key = key[:2]
        if config_key in configs and configs[config_key] != config:
            raise ValueError("candidate configuration changed between dates")
        configs[config_key] = config
        indexed[key] = row
    days = sorted({key[2] for key in indexed})
    start, end = date.fromisoformat(plan["start_date"]), date.fromisoformat(plan["end_date"])
    if start > end:
        raise ValueError("start_date must not follow end_date")
    expected_days = [(start + timedelta(days=i)).isoformat() for i in range((end-start).days+1)]
    if days != expected_days:
        raise ValueError("observed dates do not match the frozen start/end date range")
    n = len(days)
    if n < 2 or any((date.fromisoformat(b) - date.fromisoformat(a)).days != 1 for a, b in zip(days, days[1:])):
        raise ValueError("require at least two consecutive, observed common dates")
    if any(n < 2 * length for length in lengths):
        raise ValueError("need at least two blocks per resample; shorten block or add dates")
    expected = {(c, e, d) for c in candidates for e in weights for d in days}
    if set(indexed) != expected:
        missing = sorted(expected - set(indexed))[:5]
        raise ValueError(f"incomplete common-date/entity coverage; missing examples: {missing}")
    for candidate in candidates:
        for entity in weights:
            sequence = [indexed[candidate, entity, d] for d in days]
            if any(a["end_timestamp_ns"] != b["start_timestamp_ns"] for a, b in zip(sequence, sequence[1:])):
                raise ValueError("date boundaries must join within the continuous entity session")
            if [r["terminal_closes"] for r in sequence] != [0]*(n-1) + [1]:
                raise ValueError("one terminal liquidation required at the end of each entity session")
    signature_fields = ("start_timestamp_ns", "end_timestamp_ns", "elapsed_ns", "intervals", "market_sha256", "terminal_closes")
    for entity in weights:
        for day in days:
            signatures = {tuple(indexed[c, entity, day][key] for key in signature_fields) for c in candidates}
            if len(signatures) != 1:
                raise ValueError(f"unmatched market path or session boundary at {entity}/{day}")
    series = {c: [math.fsum(weights[e] * indexed[c, e, d]["net_pnl"] for e in weights) for d in days] for c in candidates}
    differences = {c["id"]: [b - a for a, b in zip(series[c["reference"]], series[c["candidate"]])] for c in comparisons}
    output = {"schema_version": 1,
              "estimand": "mean UTC-day sum_e weight_e * (candidate unit-inventory P&L - reference P&L)",
              "plan": plan, "dates": days, "n_dates": n,
              "daily_candidate_values": series, "daily_paired_differences": differences,
              "resampling": "circular moving date blocks; common indices for all entities and candidates; no state replay",
              "assumptions": "approximately stationary weak dependence across observed date blocks; fixed models/policies/weights",
              "limits": "conditional on these fitted paths; no training-seed uncertainty, test-winner correction, annual Sharpe or causal mapping effect",
              "time_support_note": "Short time support: event/entity counts do not add independent dates." if n < 30 else "Date support still requires dependence assessment.",
              "contrasts": {}, "candidate_means": {c: statistics.fmean(v) for c, v in series.items()},
              "activity_by_entity": {}, "bootstrap": []}
    for c in comparisons:
        output["contrasts"][c["id"]] = {**c, "difference": statistics.fmean(differences[c["id"]])}
    for candidate in candidates:
        activity = {}
        for entity in weights:
            subset = [indexed[candidate, entity, d] for d in days]
            activity[entity] = {key: math.fsum(r[key] for r in subset) for key in ("net_pnl", "fees", "traded_notional", "turnover_units", "nonzero_trades")}
            activity[entity]["active_time_fraction"] = sum(r["active_ns"] for r in subset) / sum(r["elapsed_ns"] for r in subset)
        output["activity_by_entity"][candidate] = activity
    for length in lengths:
        rng = random.Random(plan.get("seed", 20261015))
        contrast_samples = {key: [] for key in differences}
        candidate_samples = {key: [] for key in series}
        for _ in range(repeats):
            indices = bootstrap_indices(n, length, rng)
            for key, values in differences.items():
                contrast_samples[key].append(statistics.fmean(values[i] for i in indices))
            for key, values in series.items():
                candidate_samples[key].append(statistics.fmean(values[i] for i in indices))
        tail = alpha / (2 * count)
        result = {"block_length_dates": length, "draws": repeats,
                  "difference_interval_method": "percentile; Bonferroni nominal family adjustment",
                  "difference_nominal_coverage": 1 - alpha / count,
                  "family_size": count,
                  "tail_draws_expected": repeats * tail,
                  "difference_intervals": {k: [quantile(v, tail), quantile(v, 1-tail)] for k, v in contrast_samples.items()},
                  "own_mean_intervals_pointwise": {k: [quantile(v, alpha/2), quantile(v, 1-alpha/2)] for k, v in candidate_samples.items()}}
        output["bootstrap"].append(result)
    output["inference_note"] = ("Nominal bootstrap coverage is approximate, especially for few dates. Own-mean intervals are pointwise. "
                                "Block lengths are sensitivity analyses, not opportunities to choose a favorable interval. "
                                "Family adjustment does not repair post-selection or invalid dependence assumptions.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily-csv", nargs="+", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    provenance = []
    for path in args.daily_csv:
        raw = path.read_bytes()
        provenance.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()})
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    plan_raw = args.plan.read_bytes()
    report = analyze(rows, json.loads(plan_raw))
    report["provenance"] = {"daily_csvs": provenance, "plan_sha256": hashlib.sha256(plan_raw).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.output}: {report['n_dates']} common dates; no historical paper results implied.")


if __name__ == "__main__":
    main()
