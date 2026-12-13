#!/usr/bin/env python3
"""
Phase 3 (Team 3 / Role B) — PySpark RDD Implementation
Task: Pickup-Zone Revenue & Trip-Count Aggregation (NYC Yellow Taxi Jan 2025)

Implements the exact same filtering and per-PULocationID aggregation using
low-level PySpark RDD transformations (mapPartitions + reduceByKey, which
performs map-side combining analogous to Hadoop's Combiner).

Always calls spark.stop() cleanly in a finally block.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.sql import SparkSession


def parse_partition(lines):
    """Parse and filter CSV lines in each partition, emitting (PULocationID, (1, total, fare, tip, dist))."""
    for line in lines:
        if not line or line.startswith("VendorID"):
            continue
        parts = line.rstrip("\r\n").split(",")
        if len(parts) < 17:
            continue
        try:
            pu_id = int(float(parts[7]))
            trip_distance = float(parts[4])
            fare_amount = float(parts[10])
            tip_amount = float(parts[13])
            total_amount = float(parts[16])
        except ValueError:
            continue

        if not (1 <= pu_id <= 265):
            continue
        if not (0.0 < trip_distance <= 100.0):
            continue
        if not (0.0 < fare_amount <= 500.0):
            continue
        if total_amount <= 0.0 or tip_amount < 0.0:
            continue

        yield (pu_id, (1, total_amount, fare_amount, tip_amount, trip_distance))


def combine_vals(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4])


def run_pyspark_rdd_task(input_csv: Path, output_csv: Path, master: str = "local[*]") -> dict:
    t_total_start = time.perf_counter()
    spark = (
        SparkSession.builder
        .appName("Phase3_NYC_Taxi_PySpark_RDD")
        .master(master)
        .config("spark.driver.memory", "4g")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        t_compute_start = time.perf_counter()
        rdd = spark.sparkContext.textFile(str(input_csv))
        aggregated = (
            rdd.mapPartitions(parse_partition)
            .reduceByKey(combine_vals)
            .sortByKey(ascending=True)
            .collect()
        )

        output_csv.parent.mkdir(parents=True, exist_ok=True)
        total_trips = 0
        total_revenue = 0.0
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "PULocationID", "trip_count", "total_revenue", "total_fare",
                "total_tip", "total_distance", "avg_total", "avg_fare",
                "avg_tip", "avg_distance",
            ])
            for pu_id, (cnt, tot, fare, tip, dist) in aggregated:
                total_trips += cnt
                total_revenue += tot
                writer.writerow([
                    pu_id,
                    cnt,
                    f"{tot:.4f}",
                    f"{fare:.4f}",
                    f"{tip:.4f}",
                    f"{dist:.4f}",
                    f"{tot / cnt:.4f}",
                    f"{fare / cnt:.4f}",
                    f"{tip / cnt:.4f}",
                    f"{dist / cnt:.4f}",
                ])

        compute_elapsed = time.perf_counter() - t_compute_start
        total_elapsed = time.perf_counter() - t_total_start
        return {
            "engine": "pyspark_rdd",
            "input": str(input_csv),
            "output": str(output_csv),
            "valid_trips": int(total_trips),
            "active_zones": int(len(aggregated)),
            "total_revenue": round(total_revenue, 2),
            "compute_seconds": round(compute_elapsed, 4),
            "elapsed_seconds": round(total_elapsed, 4),
        }
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Pickup-Zone Aggregation (PySpark RDD)")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV file path (or HDFS URI)")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV file path")
    parser.add_argument("--master", default="local[*]", help="Spark master URL")
    parser.add_argument("--metrics-json", type=Path, default=None, help="Optional path to write JSON run metrics")
    args = parser.parse_args()

    metrics = run_pyspark_rdd_task(args.input, args.output, master=args.master)
    print(json.dumps(metrics, indent=2))
    if args.metrics_json:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
