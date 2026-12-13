#!/usr/bin/env python3
"""
Phase 3 (Team 3 / Role B) — PySpark DataFrame / Spark SQL Implementation
Task: Pickup-Zone Revenue & Trip-Count Aggregation (NYC Yellow Taxi Jan 2025)

Implements the exact same filtering and per-PULocationID aggregation using
PySpark DataFrames (Catalyst optimizer + Tungsten whole-stage codegen).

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
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

RAW_SCHEMA = StructType([
    StructField("VendorID", IntegerType(), True),
    StructField("tpep_pickup_datetime", StringType(), True),
    StructField("tpep_dropoff_datetime", StringType(), True),
    StructField("passenger_count", DoubleType(), True),
    StructField("trip_distance", DoubleType(), True),
    StructField("RatecodeID", DoubleType(), True),
    StructField("store_and_fwd_flag", StringType(), True),
    StructField("PULocationID", IntegerType(), True),
    StructField("DOLocationID", IntegerType(), True),
    StructField("payment_type", IntegerType(), True),
    StructField("fare_amount", DoubleType(), True),
    StructField("extra", DoubleType(), True),
    StructField("mta_tax", DoubleType(), True),
    StructField("tip_amount", DoubleType(), True),
    StructField("tolls_amount", DoubleType(), True),
    StructField("improvement_surcharge", DoubleType(), True),
    StructField("total_amount", DoubleType(), True),
    StructField("congestion_surcharge", DoubleType(), True),
    StructField("Airport_fee", DoubleType(), True),
    StructField("cbd_congestion_fee", DoubleType(), True),
])


def run_pyspark_df_task(input_csv: Path, output_csv: Path, master: str = "local[*]") -> dict:
    t_total_start = time.perf_counter()
    spark = (
        SparkSession.builder
        .appName("Phase3_NYC_Taxi_PySpark_DataFrame")
        .master(master)
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        t_compute_start = time.perf_counter()
        df = spark.read.csv(str(input_csv), header=True, schema=RAW_SCHEMA)

        filtered = df.filter(
            F.col("PULocationID").isNotNull()
            & (F.col("PULocationID") >= 1)
            & (F.col("PULocationID") <= 265)
            & (F.col("trip_distance") > 0.0)
            & (F.col("trip_distance") <= 100.0)
            & (F.col("fare_amount") > 0.0)
            & (F.col("fare_amount") <= 500.0)
            & (F.col("total_amount") > 0.0)
            & (F.col("tip_amount") >= 0.0)
        )

        agg_df = (
            filtered.groupBy("PULocationID")
            .agg(
                F.count("*").alias("trip_count"),
                F.sum("total_amount").alias("total_revenue"),
                F.sum("fare_amount").alias("total_fare"),
                F.sum("tip_amount").alias("total_tip"),
                F.sum("trip_distance").alias("total_distance"),
            )
            .withColumn("avg_total", F.col("total_revenue") / F.col("trip_count"))
            .withColumn("avg_fare", F.col("total_fare") / F.col("trip_count"))
            .withColumn("avg_tip", F.col("total_tip") / F.col("trip_count"))
            .withColumn("avg_distance", F.col("total_distance") / F.col("trip_count"))
            .orderBy("PULocationID")
        )

        rows = agg_df.collect()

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
            for r in rows:
                total_trips += r["trip_count"]
                total_revenue += r["total_revenue"]
                writer.writerow([
                    int(r["PULocationID"]),
                    int(r["trip_count"]),
                    f"{r['total_revenue']:.4f}",
                    f"{r['total_fare']:.4f}",
                    f"{r['total_tip']:.4f}",
                    f"{r['total_distance']:.4f}",
                    f"{r['avg_total']:.4f}",
                    f"{r['avg_fare']:.4f}",
                    f"{r['avg_tip']:.4f}",
                    f"{r['avg_distance']:.4f}",
                ])

        compute_elapsed = time.perf_counter() - t_compute_start
        total_elapsed = time.perf_counter() - t_total_start
        return {
            "engine": "pyspark_df",
            "input": str(input_csv),
            "output": str(output_csv),
            "valid_trips": int(total_trips),
            "active_zones": int(len(rows)),
            "total_revenue": round(total_revenue, 2),
            "compute_seconds": round(compute_elapsed, 4),
            "elapsed_seconds": round(total_elapsed, 4),
        }
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Pickup-Zone Aggregation (PySpark DataFrame)")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV file path (or HDFS URI)")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV file path")
    parser.add_argument("--master", default="local[*]", help="Spark master URL")
    parser.add_argument("--metrics-json", type=Path, default=None, help="Optional path to write JSON run metrics")
    args = parser.parse_args()

    metrics = run_pyspark_df_task(args.input, args.output, master=args.master)
    print(json.dumps(metrics, indent=2))
    if args.metrics_json:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
