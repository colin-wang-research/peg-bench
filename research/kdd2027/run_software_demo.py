#!/usr/bin/env python3
"""Reproducible offline integration check; all prices/forecasts are synthetic.

Two artificial predictors, two independent entities, four mappings and five
fee settings exercise the complete ledger-to-paired-inference path. Neither
predictor is LightGBM/Kairos; parameters are fixed software fixtures, not tuned
scientific baselines. Coarse six-hour intervals are used only for compactness.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from finite_mdp import _json_ready, endpoint_counterexample, exact_frontier, solve
from paired_inference import analyze
from recorded_replay import DAY_NS, RunSpec, record_session
from reference_replay import Decision, Mapping, MarketStep


def synthetic_session(entity: str, model: str):
    base = (date(2026, 1, 1)-date(1970, 1, 1)).days*DAY_NS
    step = DAY_NS//4
    phase = 0 if entity == "synthetic_x" else .4
    def price(i):
        return 100 + 2*math.sin(i*.19+phase) + .01*i
    for i in range(15*4):
        prediction = math.sin(i*.31+phase+(0 if model == "synthetic_A" else .5))*.001
        yield MarketStep(Decision(entity, base+i*step, base+i*step, price(i), prediction),
                         base+(i+1)*step, price(i+1))


def run(destination: Path, save_events: bool = True):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mappings = [Mapping("sign"), Mapping("threshold", threshold=.0004),
                Mapping("smoothing", rho=.7), Mapping("combined", threshold=.0004, rho=.7)]
    with TemporaryDirectory(prefix=".software-demo-", dir=destination.parent) as temp:
        root = Path(temp)/"demo"
        root.mkdir()
        daily_rows, summaries = [], []
        for model in ("synthetic_A", "synthetic_B"):
            for entity in ("synthetic_x", "synthetic_y"):
                for mapping in mappings:
                    fixed_notional = None
                    gross_zero_fee = None
                    for fee in (0, 1, 3, 5, 10):
                        candidate = f"{model}_{mapping.family}"
                        folder = root/"sessions"/f"{candidate}_{entity}_{fee}bps"
                        report = record_session(synthetic_session(entity, model), folder,
                                                RunSpec(candidate, model, "synthetic", "15_synthetic_days"),
                                                mapping, fee, 3, save_events,
                                                {"kind": "SYNTHETIC SOFTWARE FIXTURE; not trained predictions"})
                        ledger = report["ledger"]
                        if fixed_notional is None:
                            fixed_notional, gross_zero_fee = ledger["traded_notional"], ledger["gross_pnl"]
                        if not math.isclose(fixed_notional, ledger["traded_notional"], rel_tol=1e-12):
                            raise AssertionError("fixed-action fee scan changed activity")
                        if not math.isclose(ledger["net_pnl"], gross_zero_fee-fee*fixed_notional/10000, abs_tol=1e-9):
                            raise AssertionError("fixed-action affine fee identity failed")
                        with (folder/"daily.csv").open(newline="") as handle:
                            daily_rows.extend(csv.DictReader(handle))
                        summaries.append({"candidate_id": candidate, "entity_id": entity, "fee_bps": fee,
                                          **{key: ledger[key] for key in ("net_pnl", "gross_pnl", "fees", "traded_notional",
                                                                         "turnover_units", "nonzero_trades", "active_time_fraction")}})
        with (root/"daily_all.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(daily_rows[0]))
            writer.writeheader()
            writer.writerows(daily_rows)
        with (root/"session_summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        plan = {"status": "SYNTHETIC SOFTWARE CHECK ONLY; fixed fixture contrasts",
                "horizon_id": "synthetic", "fee_bps": 3,
                "start_date": "2026-01-01", "end_date": "2026-01-15",
                "numeraire": "artificial common currency; weights scale independent unit-inventory ledgers",
                "entity_weights": {"synthetic_x": .5, "synthetic_y": .5},
                "comparisons": [
                    {"id": "B_minus_A_sign", "candidate": "synthetic_B_sign", "reference": "synthetic_A_sign", "status": "planned"},
                    {"id": "combined_minus_sign_A", "candidate": "synthetic_A_combined", "reference": "synthetic_A_sign", "status": "planned"},
                    {"id": "combined_minus_sign_B", "candidate": "synthetic_B_combined", "reference": "synthetic_B_sign", "status": "planned"}],
                "alpha": .05, "hypothesis_family_size": 3, "bootstrap_repeats": 2000,
                "block_lengths": [1, 3], "seed": 20261015}
        result = analyze(daily_rows, plan)
        (root/"comparison_plan.json").write_text(json.dumps(plan, indent=2)+"\n")
        (root/"paired_inference.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        mdp = endpoint_counterexample()
        frontier = exact_frontier(mdp, "root", F(0), F(3))
        for i in range(61):
            cost = F(i, 20)
            segments = [s for s in frontier["segments"] if s["lower"] <= cost <= s["upper"]]
            envelope = max(s["gross"]-cost*s["cost"] for s in segments)
            if solve(mdp, cost)["values"][0, "root"] != envelope:
                raise AssertionError("exact frontier disagrees with dense DP")
        (root/"finite_mdp_frontier.json").write_text(json.dumps(_json_ready(frontier), indent=2)+"\n")
        manifest = {"status": "SOFTWARE VALIDATION ONLY; no historical financial or cloud result",
                    "sessions": len(summaries), "daily_rows": len(daily_rows),
                    "dimensions": {"synthetic_models": 2, "independent_entities": 2, "mappings": 4, "fees": 5,
                                   "dates_per_session": 15, "intervals_per_day": 4},
                    "checks": ["fixed-action fee identity for every session", "common dates and market hashes",
                               "paired date-block analysis", "61 exact dense DP/frontier agreements"],
                    "files": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in sorted(root.rglob("*")) if path.is_file()}}
        (root/"MANIFEST.json").write_text(json.dumps(manifest, indent=2)+"\n")
        root.rename(destination)
    return {key: value for key, value in manifest.items() if key != "files"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-events", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir, not args.no_events), indent=2))


if __name__ == "__main__":
    main()
