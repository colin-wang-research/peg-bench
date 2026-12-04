#!/usr/bin/env python3
"""Acquire a bounded public Google 2011 usage excerpt for schema inspection.

Downloads at most 2 MiB of one gzip object's compressed prefix, plus the small
official schema. Requires HTTP byte-range support; refuses a full-object 200.
The retained prefix is incomplete gzip, not an integrity-verified full shard.
No scheduling simulation, model fitting or scientific evaluation occurs.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
import zlib

BASE = "https://storage.googleapis.com/clusterdata-2011-2/"
OBJECT = "task_usage/part-00000-of-00500.csv.gz"
DOCUMENTATION = "https://github.com/google/cluster-data/blob/master/ClusterData2011_2.md"


def inspect_usage(text: str, names: list[str], max_rows: int) -> tuple[list[list[str]], dict]:
    if len(names) != 20 or names[:2] != ["start time", "end time"] or names[5] != "CPU rate":
        raise ValueError("unexpected official usage schema")
    rows = []
    missing = 0
    for line in text.splitlines(keepends=True):
        if not line.endswith("\n"):
            break  # Never treat a truncated final CSV row as a record.
        row = next(csv.reader([line]))
        if len(row) != len(names):
            raise ValueError("usage record field count differs from official schema")
        start, end = int(row[0]), int(row[1])
        if start < 0 or end <= start:
            raise ValueError("invalid reporting interval")
        if row[5]:
            value = float(row[5])
            if not math.isfinite(value) or value < 0:
                raise ValueError("invalid CPU rate")
        else:
            missing += 1
        rows.append(row)
        if len(rows) >= max_rows:
            break
    if not rows:
        raise ValueError("prefix contains no complete usage records")
    return rows, {"retained_rows": len(rows), "distinct_tasks": len({(r[2], r[3]) for r in rows}),
                  "min_start_us": min(int(r[0]) for r in rows),
                  "max_end_us": max(int(r[1]) for r in rows), "missing_cpu_rate_rows": missing,
                  "selection": "first complete rows of first compressed shard; nonrepresentative schema excerpt"}


def acquire(destination: Path, compressed_bytes: int = 65_536, max_rows: int = 1000):
    if destination.exists():
        raise FileExistsError(destination)
    if not 1024 <= compressed_bytes <= 2 * 1024 * 1024 or not 1 <= max_rows <= 10_000:
        raise ValueError("use 1 KiB..2 MiB compressed, and 1..10000 excerpt rows")
    schema_url = BASE + "schema.csv"
    with urlopen(schema_url, timeout=30) as response:
        schema_raw = response.read(65_537)
        if len(schema_raw) > 65_536:
            raise ValueError("schema exceeds conservative size bound")
    schema = list(csv.DictReader(io.StringIO(schema_raw.decode("utf-8"))))
    selected = sorted((r for r in schema if r["file pattern"].startswith("task_usage/")), key=lambda r: int(r["field number"]))
    names = [r["content"] for r in selected]
    url = BASE + OBJECT
    request = Request(url, headers={"Range": f"bytes=0-{compressed_bytes-1}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=30) as response:
        if response.status != 206:
            raise ValueError("server did not honor byte range; refusing full-shard download")
        content_range = response.headers.get("Content-Range", "")
        match = re.fullmatch(r"bytes 0-(\d+)/(\d+)", content_range)
        if not match or int(match[1]) != compressed_bytes - 1:
            raise ValueError("unexpected content-range")
        raw = response.read(compressed_bytes + 1)
        if len(raw) != compressed_bytes:
            raise ValueError("range length mismatch")
        source = {"url": url, "generation": response.headers.get("x-goog-generation"),
                  "etag": response.headers.get("ETag"), "content_range": content_range,
                  "full_object_bytes": int(match[2]), "compressed_bytes_downloaded": len(raw),
                  "prefix_sha256": hashlib.sha256(raw).hexdigest()}
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    decoded = decoder.decompress(raw, 16 * 1024 * 1024)
    if decoder.unconsumed_tail:
        raise ValueError("prefix expands beyond conservative decoded-size bound")
    # Decode only complete newline-terminated rows; UTF-8 CSV source is ASCII here.
    complete = decoded[:decoded.rfind(b"\n")+1]
    rows, summary = inspect_usage(complete.decode("utf-8"), names, max_rows)
    report = {"schema_version": 1, "retrieved_utc": datetime.now(timezone.utc).isoformat(),
              "status": "real public schema excerpt only; no cloud benchmark result",
              "source": source, "schema_url": schema_url,
              "schema_sha256": hashlib.sha256(schema_raw).hexdigest(), "summary": summary,
              "attribution": "Google cluster-data; John Wilkes and Charles Reiss; ClusterData 2011",
              "license": "CC-BY 4.0 (official repository documentation)",
              "license_url": "https://creativecommons.org/licenses/by/4.0/",
              "documentation_url": DOCUMENTATION,
              "integrity_limit": "partial gzip has no complete CRC/MD5 validation; prefix SHA256 only",
              "timing_rule": "period mean CPU rate is an outcome; conservatively unavailable until report end plus collection delay",
              "task_limit": "observed usage is allocation-dependent, not identified uncensored demand; no SLA/latency counterfactual"}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".trace-probe-", dir=destination.parent) as temp:
        root = Path(temp) / "excerpt"
        root.mkdir()
        (root / "compressed_prefix.gz.part").write_bytes(raw)
        (root / "official_schema.csv").write_bytes(schema_raw)
        with (root / "usage_excerpt.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(names)
            writer.writerows(rows)
        report["excerpt_sha256"] = hashlib.sha256((root / "usage_excerpt.csv").read_bytes()).hexdigest()
        (root / "SOURCE.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        root.rename(destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--compressed-bytes", type=int, default=65_536)
    parser.add_argument("--rows", type=int, default=1000)
    args = parser.parse_args()
    print(json.dumps(acquire(args.output_dir, args.compressed_bytes, args.rows), indent=2))


if __name__ == "__main__":
    main()
