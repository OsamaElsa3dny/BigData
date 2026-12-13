#!/usr/bin/env python3
"""
Phase 3 (Team 3 / Role B) — Pandas Implementation
Task: Pickup-Zone Revenue & Trip-Count Aggregation (NYC Yellow Taxi Jan 2025)

Implements the exact same filtering and per-PULocationID aggregation as:
  - Hadoop Streaming (mapper.py / combiner.py / reducer.py)
  - PySpark RDDs (task_pyspark_rdd.py)
  - PySpark DataFrames (task_pyspark_df.py)

Supports both full in-memory load (default) and optional --chunksize mode
to illustrate Pandas single-node memory scaling and sampling/chunking limits.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

USE_COLS = [
    "PULocationID",
    "trip_distance",
    "fare_amount",
    "tip_amount",
    "total_amount",
]

DTYPES = {
    "PULocationID": "float64",
    "trip_distance": "float64",
    "fare_amount": "float64",
    "tip_amount": "float64",
    "total_amount": "float64",
}


def peak_rss_mb() -> float:
    if sys.platform == "win32":  # `resource` is POSIX-only; psutil reports the Windows peak working set
        import psutil
        return psutil.Process().memory_info().peak_wset / (1024.0 * 1024.0)
    import resource
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports in kilobytes
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def filter_frame(df: pd.DataFrame) -> pd.DataFrame:
    mask = (
        df["PULocationID"].notna()
        & (df["PULocationID"] >= 1)
        & (df["PULocationID"] <= 265)
        & (df["trip_distance"] > 0.0)
        & (df["trip_distance"] <= 100.0)
        & (df["fare_amount"] > 0.0)
        & (df["fare_amount"] <= 500.0)
        & (df["total_amount"] > 0.0)
        & (df["tip_amount"] >= 0.0)
    )
    filtered = df.loc[mask].copy()
    filtered["PULocationID"] = filtered["PULocationID"].astype("int64")
    return filtered


def run_pandas_task(input_csv: Path, output_csv: Path, chunksize: int | None = None) -> dict:
    t0 = time.perf_counter()

    if chunksize is None:
        df = pd.read_csv(input_csv, usecols=USE_COLS, dtype=DTYPES)
        raw_rows = len(df)
        df = filter_frame(df)
        grouped = (
            df.groupby("PULocationID", as_index=False)
            .agg(
                trip_count=("total_amount", "count"),
                total_revenue=("total_amount", "sum"),
                total_fare=("fare_amount", "sum"),
                total_tip=("tip_amount", "sum"),
                total_distance=("trip_distance", "sum"),
            )
            .sort_values("PULocationID")
        )
    else:
        raw_rows = 0
        partials = []
        for chunk in pd.read_csv(input_csv, usecols=USE_COLS, dtype=DTYPES, chunksize=chunksize):
            raw_rows += len(chunk)
            fchunk = filter_frame(chunk)
            if not fchunk.empty:
                part = fchunk.groupby("PULocationID", as_index=False).agg(
                    trip_count=("total_amount", "count"),
                    total_revenue=("total_amount", "sum"),
                    total_fare=("fare_amount", "sum"),
                    total_tip=("tip_amount", "sum"),
                    total_distance=("trip_distance", "sum"),
                )
                partials.append(part)
        grouped = (
            pd.concat(partials, ignore_index=True)
            .groupby("PULocationID", as_index=False)
            .sum()
            .sort_values("PULocationID")
        )

    grouped["avg_total"] = grouped["total_revenue"] / grouped["trip_count"]
    grouped["avg_fare"] = grouped["total_fare"] / grouped["trip_count"]
    grouped["avg_tip"] = grouped["total_tip"] / grouped["trip_count"]
    grouped["avg_distance"] = grouped["total_distance"] / grouped["trip_count"]

    float_cols = [
        "total_revenue", "total_fare", "total_tip", "total_distance",
        "avg_total", "avg_fare", "avg_tip", "avg_distance",
    ]
    for col in float_cols:
        grouped[col] = grouped[col].round(4)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(output_csv, index=False)

    elapsed = time.perf_counter() - t0
    metrics = {
        "engine": "pandas_chunked" if chunksize else "pandas",
        "input": str(input_csv),
        "output": str(output_csv),
        "chunksize": chunksize,
        "raw_rows": int(raw_rows),
        "valid_trips": int(grouped["trip_count"].sum()),
        "active_zones": int(len(grouped)),
        "total_revenue": round(float(grouped["total_revenue"].sum()), 2),
        "elapsed_seconds": round(elapsed, 4),
        "peak_rss_mb": round(peak_rss_mb(), 2),
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Pickup-Zone Aggregation (Pandas)")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV file path")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV file path")
    parser.add_argument("--chunksize", type=int, default=None, help="Optional chunk size for streaming Pandas")
    parser.add_argument("--metrics-json", type=Path, default=None, help="Optional path to write JSON run metrics")
    args = parser.parse_args()

    metrics = run_pandas_task(args.input, args.output, chunksize=args.chunksize)
    print(json.dumps(metrics, indent=2))
    if args.metrics_json:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
