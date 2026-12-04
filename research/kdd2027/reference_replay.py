#!/usr/bin/env python3
"""One-asset, price-taking reference ledger for future PEG-Bench experiments.

This is an accounting prototype, not a venue execution simulator. It uses
nonoverlapping price intervals, idealized fills at the observed mid-price,
linear fees, unit inventory, and an explicitly charged terminal close. It has
no impact, queue, latency, margin, interest, or fill model. It produces no
annualized score. The synthetic benchmark is not a market experiment.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import platform
import statistics
import time
import tracemalloc
from typing import Callable, Iterable


@dataclass(frozen=True)
class Decision:
    entity_id: str
    timestamp_ns: int
    prediction_available_ns: int
    mid: float
    prediction: float


@dataclass(frozen=True)
class MarketStep:
    decision: Decision
    next_timestamp_ns: int
    next_mid: float


@dataclass(frozen=True)
class LedgerEvent:
    """One realized interval or the separately charged terminal liquidation.

    A sink may stream this record to disk; the ledger retains no event list.
    Terminal events have zero duration and no prediction. Both event kinds
    book net_pnl = gross_pnl - fees in price-currency units.
    """

    kind: str
    event_index: int
    entity_id: str
    timestamp_ns: int
    next_timestamp_ns: int
    prediction_available_ns: int | None
    prediction: float | None
    mid: float
    next_mid: float
    position_before: float
    position_after: float
    gross_pnl: float
    fees: float
    net_pnl: float
    traded_notional: float
    turnover_units: float
    nonzero_trades: int
    elapsed_ns: int
    active_ns: int
    cash_after: float
    equity_after: float


@dataclass(frozen=True)
class Mapping:
    family: str = "sign"
    threshold: float = 0.0
    rho: float = 0.9
    fee_threshold_multiplier: float = 0.0

    def __post_init__(self):
        if self.family not in {"sign", "threshold", "smoothing", "combined"}:
            raise ValueError("unknown mapping family")
        for name in ("threshold", "rho", "fee_threshold_multiplier"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.threshold < 0 or self.fee_threshold_multiplier < 0:
            raise ValueError("threshold parameters must be nonnegative")
        if not 0 <= self.rho < 1:
            raise ValueError("rho must lie in [0, 1)")

    def target(self, decision: Decision, previous: float, fee_bps: float) -> float:
        # The policy receives no next price or forward label.
        forecast = decision.prediction
        value = float((forecast > 0) - (forecast < 0))
        if self.family in {"threshold", "combined"}:
            threshold = self.threshold + self.fee_threshold_multiplier * fee_bps / 10_000
            if abs(forecast) <= threshold:
                value = 0.0
        if self.family in {"smoothing", "combined"}:
            value = self.rho * previous + (1 - self.rho) * value
        return value


@dataclass
class ReplayState:
    configuration: tuple | None = None
    entity_id: str | None = None
    next_timestamp_ns: int | None = None
    next_mid: float | None = None
    position_units: float = 0.0
    cash: float = 0.0
    gross_pnl: float = 0.0
    fees: float = 0.0
    traded_notional: float = 0.0
    turnover_units: float = 0.0
    peak_equity: float = 0.0
    max_drawdown: float = 0.0
    elapsed_ns: int = 0
    active_ns: int = 0
    decisions: int = 0
    nonzero_trades: int = 0
    closed: bool = False

    @property
    def equity(self) -> float:
        return self.cash + self.position_units * (self.next_mid or 0.0)

    def mark(self, price: float) -> None:
        equity = self.cash + self.position_units * price
        self.peak_equity = max(self.peak_equity, equity)
        self.max_drawdown = max(self.max_drawdown, self.peak_equity - equity)

    def trade(self, target: float, price: float, fee_bps: float) -> None:
        delta = target - self.position_units
        notional = abs(delta) * price
        fee = notional * fee_bps / 10_000
        self.cash -= delta * price + fee
        self.position_units = target
        self.fees += fee
        self.traded_notional += notional
        self.turnover_units += abs(delta)
        self.nonzero_trades += int(delta != 0.0)
        self.mark(price)

    def summary(self) -> dict:
        result = asdict(self)
        result["net_pnl"] = self.equity
        result["active_time_fraction"] = self.active_ns / self.elapsed_ns if self.elapsed_ns else 0.0
        result["pnl_units"] = "price currency for at most one asset unit"
        return result


def replay(
    rows: Iterable[MarketStep],
    *,
    mapping: Mapping = Mapping(),
    fee_bps: float = 3.0,
    policy_fee_bps: float | None = None,
    state: ReplayState | None = None,
    close: bool = True,
    on_event: Callable[[LedgerEvent], None] | None = None,
) -> ReplayState:
    """Scan one ordered entity/session, carrying state across input chunks.

    Prices must join exactly across consecutive intervals (to float tolerance).
    An event is acted on before its next price is realized. At each interval,
    q*(next_mid-mid) is booked once; costs use the current price and inventory
    change. To freeze actions across fee scenarios, hold policy_fee_bps fixed.
    State must continue with the same mapping and fee settings between chunks.
    The optional sink is called after each realized interval and terminal close.
    A sink error aborts the run; discard partial outputs/state before retrying.
    """
    policy_fee = fee_bps if policy_fee_bps is None else policy_fee_bps
    if any(not math.isfinite(x) or x < 0 for x in (fee_bps, policy_fee)):
        raise ValueError("fees must be finite and nonnegative")
    state = state if state is not None else ReplayState()
    if state.closed:
        raise ValueError("cannot append to a closed session")
    configuration = (mapping.family, mapping.threshold, mapping.rho,
                     mapping.fee_threshold_multiplier, fee_bps, policy_fee)
    if state.configuration is not None and state.configuration != configuration:
        raise ValueError("mapping and fees must remain fixed within a session")
    state.configuration = configuration
    for row in rows:
        d = row.decision
        if any(type(t) is not int for t in (d.timestamp_ns, d.prediction_available_ns, row.next_timestamp_ns)):
            raise ValueError("timestamps must be integer nanoseconds")
        if not d.entity_id or any(not math.isfinite(x) for x in (d.mid, row.next_mid, d.prediction)):
            raise ValueError("entity and finite prices/prediction are required")
        if min(d.mid, row.next_mid) <= 0:
            raise ValueError("prices must be positive")
        if d.prediction_available_ns > d.timestamp_ns:
            raise ValueError("prediction was unavailable at decision time")
        if row.next_timestamp_ns <= d.timestamp_ns:
            raise ValueError("next timestamp must follow the decision")
        if state.entity_id is not None:
            if d.entity_id != state.entity_id:
                raise ValueError("separate entities require separate replay states")
            if d.timestamp_ns != state.next_timestamp_ns:
                raise ValueError("intervals must be contiguous and nonoverlapping")
            if not math.isclose(d.mid, state.next_mid, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("price discontinuity at interval boundary")
        target = mapping.target(d, state.position_units, policy_fee)
        previous = state.position_units
        traded_notional = abs(target - previous) * d.mid
        fees = traded_notional * fee_bps / 10_000
        gross = target * (row.next_mid - d.mid)
        state.trade(target, d.mid, fee_bps)
        state.gross_pnl += gross
        duration = row.next_timestamp_ns - d.timestamp_ns
        state.elapsed_ns += duration
        state.active_ns += duration if target != 0.0 else 0
        state.entity_id = d.entity_id
        state.next_mid = row.next_mid
        state.next_timestamp_ns = row.next_timestamp_ns
        state.decisions += 1
        state.mark(row.next_mid)
        if on_event is not None:
            on_event(LedgerEvent(
                "interval", state.decisions - 1, d.entity_id, d.timestamp_ns,
                row.next_timestamp_ns, d.prediction_available_ns, d.prediction,
                d.mid, row.next_mid, previous, target, gross, fees, gross - fees,
                traded_notional, abs(target - previous), int(target != previous),
                duration, duration if target != 0 else 0, state.cash, state.equity,
            ))
    if close:
        if state.next_mid is not None:
            previous = state.position_units
            notional = abs(previous) * state.next_mid
            fees = notional * fee_bps / 10_000
            state.trade(0.0, state.next_mid, fee_bps)
            if on_event is not None:
                on_event(LedgerEvent(
                    "terminal_close", state.decisions, state.entity_id,
                    state.next_timestamp_ns, state.next_timestamp_ns, None, None,
                    state.next_mid, state.next_mid, previous, 0.0, 0.0, fees,
                    -fees, notional, abs(previous), int(previous != 0.0),
                    0, 0, state.cash, state.equity,
                ))
        state.closed = True
    return state


def read_csv(path: Path) -> Iterable[MarketStep]:
    """Read one entity/session; this function does not align model predictions."""
    fields = {"entity_id", "timestamp_ns", "prediction_available_ns", "mid", "prediction", "next_timestamp_ns", "next_mid"}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not fields.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV requires columns: {', '.join(sorted(fields))}")
        for row in reader:
            yield MarketStep(
                Decision(row["entity_id"], int(row["timestamp_ns"]), int(row["prediction_available_ns"]), float(row["mid"]), float(row["prediction"])),
                int(row["next_timestamp_ns"]), float(row["next_mid"]),
            )


def synthetic_rows(n: int) -> Iterable[MarketStep]:
    for i in range(n):
        yield MarketStep(
            Decision("synthetic", i * 10**9, i * 10**9, 100 + math.sin(i * 0.01), math.sin(i * 0.13) / 1000),
            (i + 1) * 10**9, 100 + math.sin((i + 1) * 0.01),
        )


def benchmark(sizes: list[int], repeats: int, mapping: Mapping, fee: float) -> list[dict]:
    results = []
    for size in sizes:
        elapsed = []
        for _ in range(repeats):
            start = time.perf_counter()
            state = replay(synthetic_rows(size), mapping=mapping, fee_bps=fee)
            elapsed.append(time.perf_counter() - start)
        tracemalloc.start()
        replay(synthetic_rows(size), mapping=mapping, fee_bps=fee)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        seconds = statistics.median(elapsed)
        results.append({"events": size, "seconds": elapsed, "median_seconds": seconds,
                        "events_per_second": size / seconds,
                        "peak_python_allocated_bytes_separate_pass": peak,
                        "ledger": state.summary()})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--family", choices=["sign", "threshold", "smoothing", "combined"], default="sign")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--rho", type=float, default=0.9)
    parser.add_argument("--fee-threshold-multiplier", type=float, default=0.0,
                        help="heuristic threshold coefficient; not a validated break-even rule")
    parser.add_argument("--fee-bps", type=float, default=3.0)
    parser.add_argument("--policy-fee-bps", type=float,
                        help="hold fixed across fee scans to freeze this mapping's actions")
    parser.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or any(n < 1 for n in args.sizes):
        parser.error("sizes and repeats must be positive")
    mapping = Mapping(args.family, args.threshold, args.rho, args.fee_threshold_multiplier)
    result = {"status": "accounting prototype; no historical paper results recomputed",
              "runtime": {"python": platform.python_version(), "platform": platform.platform()},
              "mapping": asdict(mapping), "fee_bps": args.fee_bps,
              "policy_fee_bps": args.policy_fee_bps,
              "assumptions": "one asset unit; mid-price fills; linear fees; no impact/latency/margin"}
    if args.input_csv:
        result.update({"input": str(args.input_csv), "kind": "user-supplied aligned intervals",
                       "ledger": replay(read_csv(args.input_csv), mapping=mapping, fee_bps=args.fee_bps,
                                        policy_fee_bps=args.policy_fee_bps).summary()})
    else:
        if args.policy_fee_bps is not None:
            parser.error("--policy-fee-bps applies to --input-csv mode")
        result.update({"kind": "synthetic systems smoke benchmark",
                       "timing_scope": "synthetic event generation, policy, ledger, final close; no disk IO",
                       "memory_scope": "tracemalloc peak Python allocations in a separate pass; not RSS",
                       "benchmarks": benchmark(args.sizes, args.repeats, mapping, args.fee_bps)})
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
