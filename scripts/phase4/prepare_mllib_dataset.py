#!/usr/bin/env python3
"""
Phase 4 (Team 4 / Role A) — Distributed Data Cleaning, Lookup Enrichment &
MLlib Feature Dataset Preparation (NYC TLC Yellow Taxi — January 2025).

Reads raw trip telemetry (Parquet from local `data/raw/` or HDFS
`/bigdata_project/raw/parquet/`, or the locked 10k CSV sample via `--sample`),
broadcast-joins `taxi_zone_lookup.csv` for both pickup and dropoff geographies,
audits and removes domain veracity anomalies, preserves the 15.54% Flex Fare
missing-metadata signal (`payment_type == 0`), engineers leak-free spatial,
temporal, kinematic, and policy features, and persists the MLlib-ready Parquet
dataset plus audit artifacts.

Always calls `spark.stop()` cleanly in a `finally:` block.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase4.spark_utils import (  # noqa: E402
    build_spark_session,
    configure_spark_env,
    write_parquet_portable,
)

PARQUET_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet"
EXPECTED_PARQUET_SHA256 = "9af277e4c0d3f9deb30644da822981e1e7df6af58313170fd3aa8a474485488a"

RAW_PARQUET_LOCAL = PROJECT_ROOT / "data" / "raw" / "yellow_tripdata_2025-01.parquet"
SAMPLE_10K_LOCAL = PROJECT_ROOT / "data" / "sample" / "yellow_tripdata_2025-01_sample_10k.csv"
LOOKUP_LOCAL = PROJECT_ROOT / "data" / "lookup" / "taxi_zone_lookup.csv"

HDFS_RAW_PARQUET = "hdfs://localhost:9000/bigdata_project/raw/parquet/yellow_tripdata_2025-01.parquet"
HDFS_LOOKUP_CSV = "hdfs://localhost:9000/bigdata_project/lookup/taxi_zone_lookup.csv"
HDFS_OUT_PARQUET = "hdfs://localhost:9000/bigdata_project/processed/yellow_tripdata_2025-01_mllib.parquet"

OUT_PARQUET_FULL = PROJECT_ROOT / "data" / "processed" / "yellow_tripdata_2025-01_mllib.parquet"
OUT_PARQUET_SAMPLE = PROJECT_ROOT / "data" / "processed" / "yellow_tripdata_2025-01_mllib_sample10k.parquet"
OUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "phase4"
LOG_DIR_DEFAULT = PROJECT_ROOT / "logs" / "phase4"


def ensure_raw_parquet_downloaded(dest: Path) -> None:
    """Download official NYC TLC Jan 2025 Parquet if absent and verify SHA-256."""
    if dest.is_file():
        return
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {PARQUET_URL} -> {dest} ...", flush=True)
    h = hashlib.sha256()
    with requests.get(PARQUET_URL, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
                    h.update(chunk)
    actual_sha = h.hexdigest()
    if actual_sha != EXPECTED_PARQUET_SHA256:
        raise RuntimeError(
            f"SHA-256 mismatch on downloaded Parquet: expected {EXPECTED_PARQUET_SHA256}, got {actual_sha}"
        )
    print(f"Verified official Parquet SHA-256: {actual_sha[:20]}...", flush=True)


def prepare_dataset(
    mode: str = "full",
    master: str = "local[*]",
    driver_memory: str = "6g",
    out_dir: Path = OUT_DIR_DEFAULT,
    log_dir: Path = LOG_DIR_DEFAULT,
    download_if_missing: bool = False,
) -> dict:
    """Execute distributed cleaning, zone lookup join, and MLlib feature engineering."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / (
        "01_prepare_mllib_dataset_sample.log" if mode == "sample" else "01_prepare_mllib_dataset.log"
    )

    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    if mode == "full" and download_if_missing and not RAW_PARQUET_LOCAL.is_file():
        ensure_raw_parquet_downloaded(RAW_PARQUET_LOCAL)

    env_info = configure_spark_env()
    t0 = time.perf_counter()
    spark = build_spark_session(
        app_name=f"Phase4_NYC_Taxi_Prepare_MLlib_{mode}",
        master=master,
        driver_memory=driver_memory,
    )

    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType, IntegerType

    try:
        log("=" * 82)
        log("PHASE 4 (TEAM 4 / ROLE A) — MLLIB DATASET CLEANING & FEATURE PREPARATION")
        log(f"Timestamp    : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
        log(f"Mode         : {mode}")
        log(f"Spark Version: {spark.version}")
        log(f"Python       : {env_info['python']}")
        log(f"JAVA_HOME    : {env_info['java_home']}")
        log("=" * 82)

        # 1. Load raw trip records + lookup table
        if mode == "hdfs":
            trips_src = HDFS_RAW_PARQUET
            lookup_src = HDFS_LOOKUP_CSV
            target_parquet: str | Path = HDFS_OUT_PARQUET
            raw_df = spark.read.parquet(trips_src)
        elif mode == "sample":
            trips_src = str(SAMPLE_10K_LOCAL)
            lookup_src = str(LOOKUP_LOCAL)
            target_parquet = OUT_PARQUET_SAMPLE
            raw_df = (
                spark.read.csv(trips_src, header=True, inferSchema=True)
                .withColumn("tpep_pickup_datetime", F.to_timestamp("tpep_pickup_datetime"))
                .withColumn("tpep_dropoff_datetime", F.to_timestamp("tpep_dropoff_datetime"))
            )
        else:
            if not RAW_PARQUET_LOCAL.is_file():
                raise FileNotFoundError(
                    f"Missing {RAW_PARQUET_LOCAL}. Pass --download-if-missing or run scripts/01_download_and_verify.py"
                )
            trips_src = str(RAW_PARQUET_LOCAL)
            lookup_src = str(LOOKUP_LOCAL)
            target_parquet = OUT_PARQUET_FULL
            raw_df = spark.read.parquet(trips_src)

        zones_df = spark.read.csv(lookup_src, header=True, inferSchema=True)
        log(f"\n[1] INPUT SOURCES")
        log(f"  - Trips Source : {trips_src}")
        log(f"  - Zones Lookup : {lookup_src}")

        # Standardize core column types before auditing
        df = (
            raw_df
            .withColumn("VendorID", F.col("VendorID").cast(IntegerType()))
            .withColumn("PULocationID", F.col("PULocationID").cast(IntegerType()))
            .withColumn("DOLocationID", F.col("DOLocationID").cast(IntegerType()))
            .withColumn("payment_type", F.col("payment_type").cast(IntegerType()))
            .withColumn("passenger_count_raw", F.col("passenger_count").cast(DoubleType()))
            .withColumn("RatecodeID_raw", F.col("RatecodeID").cast(IntegerType()))
            .withColumn("trip_distance", F.col("trip_distance").cast(DoubleType()))
            .withColumn("fare_amount", F.col("fare_amount").cast(DoubleType()))
            .withColumn("extra", F.coalesce(F.col("extra").cast(DoubleType()), F.lit(0.0)))
            .withColumn("mta_tax", F.coalesce(F.col("mta_tax").cast(DoubleType()), F.lit(0.0)))
            .withColumn("tip_amount", F.col("tip_amount").cast(DoubleType()))
            .withColumn("tolls_amount", F.coalesce(F.col("tolls_amount").cast(DoubleType()), F.lit(0.0)))
            .withColumn(
                "improvement_surcharge",
                F.coalesce(F.col("improvement_surcharge").cast(DoubleType()), F.lit(0.0)),
            )
            .withColumn("total_amount", F.col("total_amount").cast(DoubleType()))
            .withColumn(
                "congestion_surcharge_clean",
                F.coalesce(F.col("congestion_surcharge").cast(DoubleType()), F.lit(0.0)),
            )
            .withColumn(
                "Airport_fee_clean",
                F.coalesce(F.col("Airport_fee").cast(DoubleType()), F.lit(0.0)),
            )
            .withColumn(
                "cbd_congestion_fee_clean",
                F.coalesce(F.col("cbd_congestion_fee").cast(DoubleType()), F.lit(0.0)),
            )
            .withColumn(
                "duration_min",
                (
                    F.unix_timestamp("tpep_dropoff_datetime")
                    - F.unix_timestamp("tpep_pickup_datetime")
                )
                / 60.0,
            )
            .withColumn(
                "speed_mph",
                F.when(F.col("duration_min") > 0, F.col("trip_distance") / (F.col("duration_min") / 60.0))
                 .otherwise(F.lit(None).cast(DoubleType())),
            )
        )

        # 2. Single-pass distributed waterfall audit of sequential cleaning predicates
        c1 = (
            F.col("tpep_pickup_datetime").isNotNull()
            & F.col("tpep_dropoff_datetime").isNotNull()
            & F.col("PULocationID").isNotNull()
            & F.col("DOLocationID").isNotNull()
            & F.col("trip_distance").isNotNull()
            & F.col("fare_amount").isNotNull()
            & F.col("total_amount").isNotNull()
            & F.col("tip_amount").isNotNull()
        )
        c2 = c1 & (F.col("tpep_pickup_datetime") >= F.lit("2025-01-01 00:00:00")) & (
            F.col("tpep_pickup_datetime") < F.lit("2025-02-01 00:00:00")
        )
        c3 = c2 & (F.col("duration_min") >= 1.0) & (F.col("duration_min") <= 180.0)
        c4 = c3 & (F.col("trip_distance") > 0.0) & (F.col("trip_distance") <= 100.0)
        c5 = (
            c4
            & (F.col("fare_amount") > 0.0)
            & (F.col("fare_amount") <= 500.0)
            & (F.col("total_amount") > 0.0)
            & (F.col("total_amount") <= 1000.0)
            & (F.col("tip_amount") >= 0.0)
            & (F.col("tolls_amount") >= 0.0)
            & (F.col("extra") >= 0.0)
        )
        c6 = c5 & (F.col("speed_mph") >= 0.5) & (F.col("speed_mph") <= 100.0)
        c7 = c6 & F.col("PULocationID").between(1, 265) & F.col("DOLocationID").between(1, 265)

        audit_row = df.agg(
            F.count("*").alias("n_raw"),
            F.sum(c1.cast("long")).alias("n_c1"),
            F.sum(c2.cast("long")).alias("n_c2"),
            F.sum(c3.cast("long")).alias("n_c3"),
            F.sum(c4.cast("long")).alias("n_c4"),
            F.sum(c5.cast("long")).alias("n_c5"),
            F.sum(c6.cast("long")).alias("n_c6"),
            F.sum(c7.cast("long")).alias("n_c7"),
            F.mean("trip_distance").alias("raw_mean_dist"),
            F.mean("fare_amount").alias("raw_mean_fare"),
            F.mean("total_amount").alias("raw_mean_total"),
        ).collect()[0]

        n_raw = int(audit_row["n_raw"])
        stage_counts = [
            ("1. Non-null core timestamps/zones/amounts", n_raw, int(audit_row["n_c1"])),
            ("2. Strict January 2025 pickup window", int(audit_row["n_c1"]), int(audit_row["n_c2"])),
            ("3. Valid trip duration [1, 180] min", int(audit_row["n_c2"]), int(audit_row["n_c3"])),
            ("4. Valid trip distance (0, 100] miles", int(audit_row["n_c3"]), int(audit_row["n_c4"])),
            ("5. Valid monetary ranges (fare, total, tip, tolls)", int(audit_row["n_c4"]), int(audit_row["n_c5"])),
            ("6. Plausible average speed [0.5, 100] mph", int(audit_row["n_c5"]), int(audit_row["n_c6"])),
            ("7. Valid TLC LocationIDs [1, 265]", int(audit_row["n_c6"]), int(audit_row["n_c7"])),
        ]

        log("\n[2] DISTRIBUTED DATA CLEANING WATERFALL")
        log(f"  Raw Input Records : {n_raw:,}")
        waterfall = []
        for rule_name, before_n, after_n in stage_counts:
            removed_n = before_n - after_n
            log(f"  - {rule_name:<50} | removed {removed_n:>9,} | remaining {after_n:>10,}")
            waterfall.append({
                "step": rule_name,
                "before": before_n,
                "removed": removed_n,
                "remaining": after_n,
            })

        cleaned = df.filter(c7)

        # 3. Broadcast join with official 265-zone lookup table (Pickup & Dropoff)
        pu_zones = (
            zones_df
            .select(
                F.col("LocationID").cast(IntegerType()).alias("PULocationID"),
                F.coalesce(F.col("Borough"), F.lit("Unknown")).alias("PU_Borough"),
                F.coalesce(F.col("Zone"), F.lit("Unknown")).alias("PU_Zone"),
                F.coalesce(F.col("service_zone"), F.lit("Unknown")).alias("PU_service_zone"),
            )
        )
        do_zones = (
            zones_df
            .select(
                F.col("LocationID").cast(IntegerType()).alias("DOLocationID"),
                F.coalesce(F.col("Borough"), F.lit("Unknown")).alias("DO_Borough"),
                F.coalesce(F.col("Zone"), F.lit("Unknown")).alias("DO_Zone"),
                F.coalesce(F.col("service_zone"), F.lit("Unknown")).alias("DO_service_zone"),
            )
        )

        enriched = (
            cleaned
            .join(F.broadcast(pu_zones), on="PULocationID", how="left")
            .join(F.broadcast(do_zones), on="DOLocationID", how="left")
        )

        # 4. Feature Engineering for MLlib (strictly keeping raw monetary sub-components
        # separate from spatial/temporal/categorical features; passenger_count invalid 0/>6
        # converted to NULL so MLlib Imputer fits median purely on training split!)
        two_pi_over_24 = 2.0 * math.pi / 24.0
        featured = (
            enriched
            .withColumn(
                "is_flex_fare_missing_meta",
                F.when(F.col("passenger_count_raw").isNull() | (F.col("payment_type") == 0), F.lit(1.0))
                 .otherwise(F.lit(0.0)),
            )
            .withColumn(
                "passenger_count",
                F.when(
                    F.col("passenger_count_raw").isNotNull()
                    & (F.col("passenger_count_raw") >= 1.0)
                    & (F.col("passenger_count_raw") <= 6.0),
                    F.col("passenger_count_raw"),
                ).otherwise(F.lit(None).cast(DoubleType())),
            )
            .withColumn("pickup_hour", F.hour("tpep_pickup_datetime").cast(IntegerType()))
            .withColumn("day_of_week", F.dayofweek("tpep_pickup_datetime").cast(IntegerType()))
            .withColumn("day_of_month", F.dayofmonth("tpep_pickup_datetime").cast(IntegerType()))
            .withColumn("hour_sin", F.sin(F.col("pickup_hour") * F.lit(two_pi_over_24)))
            .withColumn("hour_cos", F.cos(F.col("pickup_hour") * F.lit(two_pi_over_24)))
            .withColumn(
                "is_weekend",
                F.when(F.col("day_of_week").isin(1, 7), F.lit(1.0)).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "is_rush_hour",
                F.when(
                    (~F.col("day_of_week").isin(1, 7))
                    & F.col("pickup_hour").isin(7, 8, 9, 16, 17, 18, 19),
                    F.lit(1.0),
                ).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "is_night_tariff",
                F.when((F.col("pickup_hour") >= 20) | (F.col("pickup_hour") < 6), F.lit(1.0))
                 .otherwise(F.lit(0.0)),
            )
            .withColumn(
                "is_post_cbd_rollout",
                F.when(F.col("tpep_pickup_datetime") >= F.lit("2025-01-05 00:00:00"), F.lit(1.0))
                 .otherwise(F.lit(0.0)),
            )
            .withColumn(
                "is_same_borough",
                F.when(F.col("PU_Borough") == F.col("DO_Borough"), F.lit(1.0)).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "is_same_zone",
                F.when(F.col("PULocationID") == F.col("DOLocationID"), F.lit(1.0)).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "is_airport_trip",
                F.when(
                    F.col("PU_service_zone").isin("Airports", "EWR")
                    | F.col("DO_service_zone").isin("Airports", "EWR")
                    | F.col("PULocationID").isin(1, 132, 138)
                    | F.col("DOLocationID").isin(1, 132, 138),
                    F.lit(1.0),
                ).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "is_manhattan_core",
                F.when(
                    (F.col("PU_Borough") == "Manhattan") | (F.col("DO_Borough") == "Manhattan"),
                    F.lit(1.0),
                ).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "ratecode_cat",
                F.when(F.col("RatecodeID_raw") == 1, F.lit("1_Standard"))
                 .when(F.col("RatecodeID_raw") == 2, F.lit("2_JFK"))
                 .when(F.col("RatecodeID_raw") == 3, F.lit("3_Newark"))
                 .when(F.col("RatecodeID_raw") == 4, F.lit("4_Nassau_Westchester"))
                 .when(F.col("RatecodeID_raw") == 5, F.lit("5_Negotiated"))
                 .when(F.col("RatecodeID_raw") == 6, F.lit("6_Group"))
                 .otherwise(F.lit("99_Flex_Unknown")),
            )
            .withColumn(
                "payment_cat",
                F.when(F.col("payment_type") == 1, F.lit("1_Credit_Card"))
                 .when(F.col("payment_type") == 2, F.lit("2_Cash"))
                 .when(F.col("payment_type") == 0, F.lit("0_Flex_Fare"))
                 .when(F.col("payment_type") == 3, F.lit("3_No_Charge"))
                 .when(F.col("payment_type") == 4, F.lit("4_Dispute"))
                 .otherwise(F.lit("5_Other")),
            )
            .withColumn(
                "vendor_cat",
                F.when(F.col("VendorID") == 1, F.lit("1_CMT"))
                 .when(F.col("VendorID") == 2, F.lit("2_VeriFone"))
                 .otherwise(F.lit("9_Other_Vendor")),
            )
            .withColumn("tip_pct", (F.col("tip_amount") / F.col("fare_amount")) * 100.0)
            .withColumn(
                "is_generous_tip",
                F.when(F.col("tip_pct") >= 20.0, F.lit(1.0)).otherwise(F.lit(0.0)),
            )
            .select(
                # Identifiers & timestamps (metadata only, not fed directly into VectorAssembler)
                "PULocationID",
                "DOLocationID",
                "payment_type",
                "pickup_hour",
                "day_of_week",
                "day_of_month",
                # Engineered numeric features for MLlib
                "trip_distance",
                "duration_min",
                "speed_mph",
                "passenger_count",
                "is_flex_fare_missing_meta",
                "hour_sin",
                "hour_cos",
                "is_weekend",
                "is_rush_hour",
                "is_night_tariff",
                "is_post_cbd_rollout",
                "is_same_borough",
                "is_same_zone",
                "is_airport_trip",
                "is_manhattan_core",
                # Engineered categorical features for MLlib StringIndexer + OneHotEncoder
                "PU_Borough",
                "DO_Borough",
                "PU_service_zone",
                "DO_service_zone",
                "ratecode_cat",
                "payment_cat",
                "vendor_cat",
                # Monetary & target columns (regression target = total_amount;
                # classification target = is_generous_tip on Credit Card trips)
                "fare_amount",
                "extra",
                "tolls_amount",
                "congestion_surcharge_clean",
                "Airport_fee_clean",
                "cbd_congestion_fee_clean",
                "tip_amount",
                "tip_pct",
                "total_amount",
                "is_generous_tip",
            )
        )

        # 5. Compute post-cleaning summary metrics (answering Q4 before-vs-after cleaning impact)
        post_stats = featured.agg(
            F.count("*").alias("n_clean"),
            F.mean("trip_distance").alias("clean_mean_dist"),
            F.expr("percentile_approx(trip_distance, 0.5)").alias("clean_median_dist"),
            F.mean("duration_min").alias("clean_mean_dur"),
            F.mean("speed_mph").alias("clean_mean_speed"),
            F.mean("fare_amount").alias("clean_mean_fare"),
            F.expr("percentile_approx(fare_amount, 0.5)").alias("clean_median_fare"),
            F.mean("total_amount").alias("clean_mean_total"),
            F.expr("percentile_approx(total_amount, 0.5)").alias("clean_median_total"),
            F.sum(F.when(F.col("passenger_count").isNull(), 1).otherwise(0)).alias("null_passenger_for_imputer"),
            F.sum(F.when(F.col("payment_type") == 1, 1).otherwise(0)).alias("n_credit_card"),
            F.mean(
                F.when(F.col("payment_type") == 1, F.col("is_generous_tip"))
            ).alias("cc_generous_tip_rate"),
            F.mean("is_post_cbd_rollout").alias("post_cbd_share"),
            F.mean("is_airport_trip").alias("airport_trip_share"),
        ).collect()[0]

        n_clean = int(post_stats["n_clean"])
        retention_pct = (n_clean / n_raw * 100.0) if n_raw else 0.0

        log("\n[3] POST-CLEANING SUMMARY & VERACITY IMPACT (Q4 -> PHASE 4 HANDOFF)")
        log(f"  - Cleaned Records Retained : {n_clean:,} / {n_raw:,} ({retention_pct:.2f}%)")
        log(f"  - Total Removed Anomalies  : {n_raw - n_clean:,} ({100.0 - retention_pct:.2f}%)")
        log(
            f"  - Mean Trip Distance       : Raw {float(audit_row['raw_mean_dist']):.2f} mi -> "
            f"Cleaned {float(post_stats['clean_mean_dist']):.2f} mi (Median {float(post_stats['clean_median_dist']):.2f} mi)"
        )
        log(
            f"  - Mean Base Fare           : Raw ${float(audit_row['raw_mean_fare']):.2f} -> "
            f"Cleaned ${float(post_stats['clean_mean_fare']):.2f} (Median ${float(post_stats['clean_median_fare']):.2f})"
        )
        log(
            f"  - Mean Total Amount (Target): Raw ${float(audit_row['raw_mean_total']):.2f} -> "
            f"Cleaned ${float(post_stats['clean_mean_total']):.2f} (Median ${float(post_stats['clean_median_total']):.2f})"
        )
        log(
            f"  - passenger_count Nulls Deferred to MLlib Train-Only Imputer: "
            f"{int(post_stats['null_passenger_for_imputer']):,} ({int(post_stats['null_passenger_for_imputer']) / n_clean * 100:.2f}%)"
        )
        log(
            f"  - Credit-Card Subset (Tip Classifier): {int(post_stats['n_credit_card']):,} trips "
            f"(Generous Tip >=20% share = {float(post_stats['cc_generous_tip_rate']) * 100:.2f}%)"
        )

        # 6. Persist MLlib-ready Parquet dataset
        log(f"\n[4] WRITING CLEANED MLLIB PARQUET -> {target_parquet}")
        t_write = time.perf_counter()
        saved_path = write_parquet_portable(featured, target_parquet)
        write_sec = time.perf_counter() - t_write
        total_sec = time.perf_counter() - t0
        log(f"  - Saved Parquet to : {saved_path} ({write_sec:.2f}s)")
        log(f"  - Total Elapsed    : {total_sec:.2f}s")

        summary_payload = {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "mode": mode,
            "spark_version": spark.version,
            "input_source": trips_src,
            "lookup_source": lookup_src,
            "output_parquet": saved_path,
            "raw_rows": n_raw,
            "cleaned_rows": n_clean,
            "removed_rows": n_raw - n_clean,
            "retention_pct": round(retention_pct, 4),
            "cleaning_waterfall": waterfall,
            "before_vs_after_cleaning": {
                "raw_mean_trip_distance_mi": round(float(audit_row["raw_mean_dist"]), 4),
                "clean_mean_trip_distance_mi": round(float(post_stats["clean_mean_dist"]), 4),
                "clean_median_trip_distance_mi": round(float(post_stats["clean_median_dist"]), 4),
                "raw_mean_fare_usd": round(float(audit_row["raw_mean_fare"]), 4),
                "clean_mean_fare_usd": round(float(post_stats["clean_mean_fare"]), 4),
                "clean_median_fare_usd": round(float(post_stats["clean_median_fare"]), 4),
                "raw_mean_total_usd": round(float(audit_row["raw_mean_total"]), 4),
                "clean_mean_total_usd": round(float(post_stats["clean_mean_total"]), 4),
                "clean_median_total_usd": round(float(post_stats["clean_median_total"]), 4),
                "clean_mean_duration_min": round(float(post_stats["clean_mean_dur"]), 4),
                "clean_mean_speed_mph": round(float(post_stats["clean_mean_speed"]), 4),
            },
            "mllib_cohort_summary": {
                "null_passenger_count_for_train_imputer": int(post_stats["null_passenger_for_imputer"]),
                "credit_card_trips": int(post_stats["n_credit_card"]),
                "credit_card_generous_tip_rate": round(float(post_stats["cc_generous_tip_rate"]), 4),
                "post_cbd_rollout_share": round(float(post_stats["post_cbd_share"]), 4),
                "airport_corridor_share": round(float(post_stats["airport_trip_share"]), 4),
            },
            "elapsed_seconds": round(total_sec, 4),
        }

        audit_suffix = "_sample10k" if mode == "sample" else ""
        audit_json = out_dir / f"cleaning_and_feature_audit{audit_suffix}.json"
        audit_json.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return summary_payload
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4A: Prepare Cleaned MLlib Feature Parquet")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--sample", action="store_true", help="Run on locked 10k CSV sample")
    grp.add_argument("--hdfs", action="store_true", help="Read/write against hdfs://localhost:9000/bigdata_project")
    parser.add_argument("--master", default="local[*]", help="Spark master URL")
    parser.add_argument("--driver-memory", default="6g", help="Spark driver memory")
    parser.add_argument(
        "--download-if-missing",
        action="store_true",
        help="Download official Jan 2025 Parquet from NYC TLC CloudFront if local raw Parquet is missing",
    )
    args = parser.parse_args()

    mode = "sample" if args.sample else ("hdfs" if args.hdfs else "full")
    prepare_dataset(
        mode=mode,
        master=args.master,
        driver_memory=args.driver_memory,
        download_if_missing=args.download_if_missing,
    )


if __name__ == "__main__":
    main()
