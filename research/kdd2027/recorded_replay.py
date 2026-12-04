#!/usr/bin/env python3
"""Stream one financial session to event and UTC-day CSV ledgers.

This uses the new unit-inventory accounting definition, not the historical
paper's forward-label score. No model fitting or parameter selection occurs.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Iterable

from reference_replay import LedgerEvent, Mapping, MarketStep, read_csv, replay

DAY_NS = 86_400 * 10**9
EPOCH = date(1970, 1, 1)


@dataclass(frozen=True)
class RunSpec:
    candidate_id: str
    model_id: str
    horizon_id: str
    session_id: str

    def __post_init__(self):
        if any(not isinstance(v, str) or not v.strip() for v in asdict(self).values()):
            raise ValueError("run identifiers must be nonempty strings")


DAY_FIELDS = [
    "date", "entity_id", "start_timestamp_ns", "end_timestamp_ns", "market_sha256",
    "intervals", "elapsed_ns", "active_ns", "position_start", "position_end",
    "gross_pnl", "fees", "net_pnl", "traded_notional", "turnover_units",
    "nonzero_trades", "terminal_closes", "terminal_fees", "equity_end",
]


class DailyRecorder:
    """Retain one day, flush on a day change; never reset trading state.

    Intervals cannot straddle midnight internally: supply actual intermediate
    marks instead of inventing intrainterval prices. An interval ending exactly
    at midnight belongs to its start date. The terminal fee belongs to the last
    interval's date, including when liquidation is at that midnight boundary.
    Reuse this same sink, as well as ReplayState, across input chunks.
    """

    def __init__(self, on_day: Callable[[dict], None], on_event: Callable[[LedgerEvent], None] | None = None):
        self.on_day = on_day
        self.on_event = on_event
        self.current: dict | None = None
        self.digest = hashlib.sha256()
        self.closed = False

    def _flush(self):
        if self.current is not None:
            self.current["market_sha256"] = self.digest.hexdigest()
            self.on_day(dict(self.current))
            self.current = None
            self.digest = hashlib.sha256()

    def __call__(self, event: LedgerEvent):
        if self.closed:
            raise ValueError("daily recorder already finalized")
        if event.kind == "interval":
            day = event.timestamp_ns // DAY_NS
            if event.next_timestamp_ns > (day + 1) * DAY_NS:
                raise ValueError("interval straddles UTC midnight; provide an observed boundary mark")
            label = (EPOCH + timedelta(days=day)).isoformat()
            if self.current is not None and label != self.current["date"]:
                self._flush()
            if self.current is None:
                self.current = dict.fromkeys(DAY_FIELDS, 0)
                self.current.update(date=label, entity_id=event.entity_id,
                                    start_timestamp_ns=event.timestamp_ns,
                                    position_start=event.position_before)
            # Exact parsed prices and endpoints bind each model to the same market path.
            payload = [event.timestamp_ns, event.next_timestamp_ns,
                       float(event.mid).hex(), float(event.next_mid).hex()]
            self.digest.update((json.dumps(payload, separators=(",", ":")) + "\n").encode())
            self.current["intervals"] += 1
        elif event.kind == "terminal_close":
            if self.current is None:
                raise ValueError("terminal event has no preceding interval")
            self.current["terminal_closes"] += 1
            self.current["terminal_fees"] += event.fees
        else:
            raise ValueError("unknown event kind")
        for name in ("gross_pnl", "fees", "net_pnl", "traded_notional", "turnover_units",
                     "nonzero_trades", "elapsed_ns", "active_ns"):
            self.current[name] += getattr(event, name)
        self.current.update(end_timestamp_ns=event.next_timestamp_ns,
                            position_end=event.position_after, equity_end=event.equity_after)
        if self.on_event is not None:
            self.on_event(event)
        if event.kind == "terminal_close":
            self._flush()
            self.closed = True

    def finish(self):
        if self.current is not None:
            raise ValueError("finish requires an explicitly closed session")
        self.closed = True


def record_session(rows: Iterable[MarketStep], destination: Path, spec: RunSpec,
                   mapping: Mapping = Mapping(), fee_bps: float = 3,
                   policy_fee_bps: float | None = None, save_events: bool = True,
                   provenance: dict | None = None) -> dict:
    """Publish a new output directory only after the complete scan succeeds."""
    if destination.exists():
        raise FileExistsError(f"experiment destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = {**asdict(spec), "fee_bps": fee_bps,
                "policy_fee_bps": fee_bps if policy_fee_bps is None else policy_fee_bps,
                **{f"mapping_{k}": v for k, v in asdict(mapping).items()}}
    with TemporaryDirectory(prefix=".replay-", dir=destination.parent) as temp:
        root = Path(temp) / "session"
        root.mkdir()
        with (root / "daily.csv").open("w", newline="", encoding="utf-8") as day_file:
            day_writer = csv.DictWriter(day_file, fieldnames=list(metadata) + DAY_FIELDS)
            day_writer.writeheader()
            event_file = None
            try:
                event_writer = None
                if save_events:
                    event_file = (root / "events.csv").open("w", newline="", encoding="utf-8")
                    event_writer = csv.DictWriter(event_file, fieldnames=list(metadata) + list(LedgerEvent.__dataclass_fields__))
                    event_writer.writeheader()
                recorder = DailyRecorder(
                    lambda d: day_writer.writerow({**metadata, **d}),
                    (lambda e: event_writer.writerow({**metadata, **asdict(e)})) if event_writer else None,
                )
                state = replay(rows, mapping=mapping, fee_bps=fee_bps,
                               policy_fee_bps=policy_fee_bps, on_event=recorder)
                recorder.finish()
            finally:
                if event_file is not None:
                    event_file.close()
        report = {"schema_version": 1, "status": "new accounting; scientific status depends on supplied data",
                  "run": metadata, "provenance": provenance or {}, "ledger": state.summary(),
                  "day_rule": "UTC start-date; no straddling intervals; terminal fee on final interval date",
                  "assumptions": "unit inventory; mid-price fills; linear fees; no impact, latency or margin",
                  "events_saved": save_events}
        (root / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        root.rename(destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    for name in ("candidate-id", "model-id", "horizon-id", "session-id"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--family", choices=["sign", "threshold", "smoothing", "combined"], default="sign")
    parser.add_argument("--threshold", type=float, default=0)
    parser.add_argument("--rho", type=float, default=0.9)
    parser.add_argument("--fee-threshold-multiplier", type=float, default=0)
    parser.add_argument("--fee-bps", type=float, default=3)
    parser.add_argument("--policy-fee-bps", type=float)
    parser.add_argument("--no-events", action="store_true")
    args = parser.parse_args()
    digest = hashlib.sha256()
    with args.input_csv.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    spec = RunSpec(args.candidate_id, args.model_id, args.horizon_id, args.session_id)
    report = record_session(read_csv(args.input_csv), args.output_dir, spec,
                            Mapping(args.family, args.threshold, args.rho, args.fee_threshold_multiplier),
                            args.fee_bps, args.policy_fee_bps, not args.no_events,
                            {"input_csv": str(args.input_csv), "input_sha256": digest.hexdigest()})
    print(json.dumps({"destination": str(args.output_dir), "ledger": report["ledger"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
