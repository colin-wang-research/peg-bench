#!/usr/bin/env python3
"""Verify the official archive and aggregate observed samples into 30-min bins.

No resampling, interpolation, demand or SLA reconstruction is implied. Reading
the entire archive is necessary because its rows are not globally time sorted.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tarfile
import time

import numpy as np
import pandas as pd

EXPECTED = "3e6ee87fd204bb85b9e234c5c75a5096580fdabc8f085b224033080090753a7a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tic = time.perf_counter()
    digest = hashlib.sha256()
    with args.archive.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    assert digest.hexdigest() == EXPECTED
    sums = np.zeros((5001, 384), dtype=float)
    count = np.zeros((5001, 384), dtype=np.uint32)
    total, valid, excluded = 0, 0, 0
    mint, maxt = float("inf"), -float("inf")
    with tarfile.open(args.archive, "r:gz") as tar:
        member = next(m for m in tar if m.isfile() and m.name.endswith("machine_usage.csv"))
        stream = tar.extractfile(member)
        chunks = pd.read_csv(stream, header=None, usecols=[0, 1, 2], names=["machine", "timestamp", "cpu", "memory", "memgps", "mkpi", "netin", "netout", "disk"],
                             dtype={"machine": "str", "timestamp": "float64", "cpu": "float64"}, chunksize=1_000_000)
        for k, chunk in enumerate(chunks):
            ids = chunk["machine"].str.removeprefix("m_").astype("int32").to_numpy()
            ts, cpu = chunk["timestamp"].to_numpy(), chunk["cpu"].to_numpy()
            ok = np.isfinite(ts) & np.isfinite(cpu) & (ts >= 0) & (ts < 8 * 86400) & (cpu >= 0) & (cpu <= 100) & (ids > 0) & (ids < 5001)
            total += len(chunk)
            valid += int(ok.sum())
            excluded += int((~ok).sum())
            b = (ts[ok] // 1800).astype(int)
            flat = ids[ok] * 384 + b
            sums += np.bincount(flat, weights=cpu[ok] / 100, minlength=sums.size).reshape(sums.shape)
            count += np.bincount(flat, minlength=sums.size).reshape(sums.shape).astype(np.uint32)
            if np.any(ok):
                mint, maxt = min(mint, float(ts[ok].min())), max(maxt, float(ts[ok].max()))
            if k % 10 == 0:
                print(json.dumps(dict(rows=total, elapsed_seconds=round(time.perf_counter() - tic, 2))), flush=True)
    ids = np.flatnonzero(count.sum(1))
    means = np.divide(sums[ids], count[ids], out=np.full_like(sums[ids], np.nan), where=count[ids] > 0)
    np.savez_compressed(args.output / "observed_cpu_30min.npz", machine_ids=ids, load=means.astype("float32"), count=count[ids])
    source = dict(dataset="Alibaba Cluster Trace 2018, machine_usage", url="https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/machine_usage.tar.gz",
                  archive_sha256=EXPECTED, archive_bytes=args.archive.stat().st_size, member=member.name, member_bytes=member.size,
                  acquired_utc=datetime.now(timezone.utc).isoformat(), rows_read=total, valid_rows=valid, excluded_rows=excluded,
                  min_timestamp_seconds=mint, max_timestamp_seconds=maxt, machines=len(ids), bin_seconds=1800,
                  processing_seconds=time.perf_counter() - tic,
                  aggregation="Unweighted mean of valid observed CPU-percent samples within a half-hour bin; no interpolation; not a time-weighted demand estimate.",
                  terms="Official project README permits research/study. Raw archive is not redistributed; this is not a claim of a general redistribution license.")
    (args.output / "SOURCE.json").write_text(json.dumps(source, indent=2) + "\n")
    print(json.dumps(source, indent=2), flush=True)


if __name__ == "__main__":
    main()
