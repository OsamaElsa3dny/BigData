#!/usr/bin/env python3
"""
Phase 1 (Team 1 / Role A): Dataset Acquisition, Verification, CSV Export,
10k Stratified/Uniform Sample Generation, and Data Quality Audit.

Dataset:
  - NYC TLC Yellow Taxi Trip Records (January 2025)
  - Official NYC Taxi Zone Lookup Table
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PARQUET_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet"
LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
LANDING_PAGE_URL = "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page"
DATA_DICTIONARY_URL = (
    "https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf"
)

PARQUET_PATH = PROJECT_ROOT / "data" / "raw" / "yellow_tripdata_2025-01.parquet"
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "yellow_tripdata_2025-01.csv"
LOOKUP_PATH = PROJECT_ROOT / "data" / "lookup" / "taxi_zone_lookup.csv"
SAMPLE_PATH = PROJECT_ROOT / "data" / "sample" / "yellow_tripdata_2025-01_sample_10k.csv"
LOG_PATH = PROJECT_ROOT / "logs" / "01_dataset_verification.log"
PROFILE_JSON_PATH = PROJECT_ROOT / "logs" / "dataset_profile.json"

BATCH_SIZE = 250_000
SAMPLE_SIZE = 10_000
SAMPLE_SEED = 42


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def count_lines(path: Path) -> int:
    count = 0
    with path.open("rb") as fh:
        while buf := fh.read(8 * 1024 * 1024):
            count += buf.count(b"\n")
    return count


def arrow_to_spark_type(arrow_type: pa.DataType) -> str:
    if pa.types.is_int64(arrow_type):
        return "bigint"
    if pa.types.is_int32(arrow_type):
        return "int"
    if pa.types.is_float64(arrow_type):
        return "double"
    if pa.types.is_float32(arrow_type):
        return "float"
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return "string"
    if pa.types.is_timestamp(arrow_type):
        return "timestamp"
    if pa.types.is_boolean(arrow_type):
        return "boolean"
    return str(arrow_type)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify NYC TLC dataset and prepare CSV + 10k sample.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Force re-download of Parquet and Lookup files from official NYC TLC CloudFront URLs.",
    )
    args = parser.parse_args()

    for d in [PARQUET_PATH.parent, LOOKUP_PATH.parent, SAMPLE_PATH.parent, LOG_PATH.parent]:
        d.mkdir(parents=True, exist_ok=True)

    if args.download or not PARQUET_PATH.exists():
        download_file(PARQUET_URL, PARQUET_PATH)
    if args.download or not LOOKUP_PATH.exists():
        download_file(LOOKUP_URL, LOOKUP_PATH)

    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    log("=" * 78)
    log("PHASE 1 (TEAM 1 / ROLE A) — DATASET ACQUISITION & VERIFICATION LOG")
    log(f"Timestamp: {run_ts}")
    log("=" * 78)
    log(f"Landing Page   : {LANDING_PAGE_URL}")
    log(f"Data Dictionary: {DATA_DICTIONARY_URL}")
    log(f"Parquet URL    : {PARQUET_URL}")
    log(f"Lookup URL     : {LOOKUP_URL}")
    log("")

    # 1. File sizes and checksums for raw downloads
    pq_bytes = PARQUET_PATH.stat().st_size
    pq_mb = pq_bytes / (1024 * 1024)
    pq_sha = sha256_file(PARQUET_PATH)

    lk_bytes = LOOKUP_PATH.stat().st_size
    lk_kb = lk_bytes / 1024
    lk_sha = sha256_file(LOOKUP_PATH)

    log("[1] SOURCE FILE CHECKSUMS & SIZES")
    log(f"  - {PARQUET_PATH.relative_to(PROJECT_ROOT)}: {pq_bytes:,} bytes ({pq_mb:.2f} MB) | SHA-256: {pq_sha}")
    log(f"  - {LOOKUP_PATH.relative_to(PROJECT_ROOT)}: {lk_bytes:,} bytes ({lk_kb:.2f} KB) | SHA-256: {lk_sha}")
    log("")

    # 2. Parquet schema & metadata
    pf = pq.ParquetFile(PARQUET_PATH)
    schema = pf.schema_arrow
    total_rows = pf.metadata.num_rows
    total_cols = len(schema)
    num_row_groups = pf.metadata.num_row_groups

    log("[2] PARQUET SCHEMA & METADATA")
    log(f"  - Total Rows       : {total_rows:,}")
    log(f"  - Total Columns    : {total_cols}")
    log(f"  - Row Groups       : {num_row_groups}")
    log(f"  - Requirement >=500k rows: {'PASS' if total_rows >= 500_000 else 'FAIL'} ({total_rows:,} rows)")
    log("")

    # Prepare deterministic sample indices across full dataset
    rng = np.random.default_rng(SAMPLE_SEED)
    sample_indices = np.sort(rng.choice(total_rows, size=SAMPLE_SIZE, replace=False))

    # Load lookup table for join verification
    lookup_df = pd.read_csv(LOOKUP_PATH)
    valid_location_ids = set(lookup_df["LocationID"].astype(int).tolist())
    unknown_ids = set(
        lookup_df.loc[lookup_df["Borough"].isin(["Unknown", "N/A"]) | lookup_df["Borough"].isna(), "LocationID"]
        .astype(int)
        .tolist()
    )

    # 3. Stream-convert Parquet -> CSV, extract 10k sample, and accumulate batch metrics
    log("[3] STREAMING PARQUET -> CSV CONVERSION, 10K SAMPLE & QUALITY AUDIT")
    null_counts = {name: 0 for name in schema.names}
    anomalies = {
        "fare_amount_le_0": 0,
        "total_amount_le_0": 0,
        "trip_distance_le_0": 0,
        "trip_distance_gt_100": 0,
        "passenger_count_eq_0": 0,
        "passenger_count_null": 0,
        "dropoff_before_pickup": 0,
        "tip_amount_lt_0": 0,
        "pickup_outside_jan_2025": 0,
        "pu_id_in_lookup": 0,
        "do_id_in_lookup": 0,
        "pu_id_unknown_or_na_zone": 0,
        "do_id_unknown_or_na_zone": 0,
    }

    min_pu_dt = None
    max_pu_dt = None
    min_do_dt = None
    max_do_dt = None

    jan_start = pd.Timestamp("2025-01-01 00:00:00")
    jan_end = pd.Timestamp("2025-01-31 23:59:59")

    row_hashes_list: list[np.ndarray] = []
    sample_frames: list[pd.DataFrame] = []

    if CSV_PATH.exists():
        CSV_PATH.unlink()

    offset = 0
    sample_ptr = 0
    first_batch = True

    with CSV_PATH.open("wb") as csv_fh:
        for batch in pf.iter_batches(batch_size=BATCH_SIZE):
            batch_len = batch.num_rows
            table = pa.Table.from_batches([batch])

            # Write CSV chunk using pyarrow.csv for high throughput & clean ISO formatting
            write_opts = pa_csv.WriteOptions(include_header=first_batch)
            pa_csv.write_csv(table, csv_fh, write_options=write_opts)

            # Null counts per column
            for name in schema.names:
                null_counts[name] += table[name].null_count

            # Extract uniform sample rows belonging to this batch
            end_offset = offset + batch_len
            batch_sample_positions = []
            while sample_ptr < SAMPLE_SIZE and sample_indices[sample_ptr] < end_offset:
                batch_sample_positions.append(int(sample_indices[sample_ptr] - offset))
                sample_ptr += 1

            df = table.to_pandas()
            if batch_sample_positions:
                sample_frames.append(df.iloc[batch_sample_positions].copy())

            # Row hashes for exact duplicate detection
            row_hashes_list.append(pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64))

            # Timestamp min/max & out-of-month check
            pu_dt = df["tpep_pickup_datetime"]
            do_dt = df["tpep_dropoff_datetime"]
            b_min_pu, b_max_pu = pu_dt.min(), pu_dt.max()
            b_min_do, b_max_do = do_dt.min(), do_dt.max()
            min_pu_dt = b_min_pu if min_pu_dt is None or b_min_pu < min_pu_dt else min_pu_dt
            max_pu_dt = b_max_pu if max_pu_dt is None or b_max_pu > max_pu_dt else max_pu_dt
            min_do_dt = b_min_do if min_do_dt is None or b_min_do < min_do_dt else min_do_dt
            max_do_dt = b_max_do if max_do_dt is None or b_max_do > max_do_dt else max_do_dt

            anomalies["pickup_outside_jan_2025"] += int(((pu_dt < jan_start) | (pu_dt > jan_end)).sum())
            anomalies["dropoff_before_pickup"] += int((do_dt < pu_dt).sum())

            # Numeric anomalies
            anomalies["fare_amount_le_0"] += int((df["fare_amount"] <= 0).sum())
            anomalies["total_amount_le_0"] += int((df["total_amount"] <= 0).sum())
            anomalies["trip_distance_le_0"] += int((df["trip_distance"] <= 0).sum())
            anomalies["trip_distance_gt_100"] += int((df["trip_distance"] > 100).sum())
            anomalies["passenger_count_eq_0"] += int((df["passenger_count"] == 0).sum())
            anomalies["passenger_count_null"] += int(df["passenger_count"].isna().sum())
            anomalies["tip_amount_lt_0"] += int((df["tip_amount"] < 0).sum())

            # Lookup join checks
            pu_ids = df["PULocationID"]
            do_ids = df["DOLocationID"]
            anomalies["pu_id_in_lookup"] += int(pu_ids.isin(valid_location_ids).sum())
            anomalies["do_id_in_lookup"] += int(do_ids.isin(valid_location_ids).sum())
            anomalies["pu_id_unknown_or_na_zone"] += int(pu_ids.isin(unknown_ids).sum())
            anomalies["do_id_unknown_or_na_zone"] += int(do_ids.isin(unknown_ids).sum())

            first_batch = False
            offset = end_offset

    sample_df = pd.concat(sample_frames, ignore_index=True)
    sample_df.to_csv(SAMPLE_PATH, index=False)

    csv_bytes = CSV_PATH.stat().st_size
    csv_mb = csv_bytes / (1024 * 1024)
    csv_lines = count_lines(CSV_PATH)
    csv_sha = sha256_file(CSV_PATH)

    sample_bytes = SAMPLE_PATH.stat().st_size
    sample_kb = sample_bytes / 1024
    sample_lines = count_lines(SAMPLE_PATH)
    sample_sha = sha256_file(SAMPLE_PATH)

    log(f"  - CSV Exported     : {CSV_PATH.relative_to(PROJECT_ROOT)}")
    log(f"    Size             : {csv_bytes:,} bytes ({csv_mb:.2f} MB)")
    log(f"    Line Count       : {csv_lines:,} (header + {csv_lines - 1:,} rows)")
    log(f"    Row Match Check  : {'PASS' if csv_lines == total_rows + 1 else 'FAIL'}")
    log(f"    Requirement >=200 MB: {'PASS' if csv_mb >= 200.0 else 'FAIL'} ({csv_mb:.2f} MB)")
    log(f"    Compression Ratio: {csv_bytes / pq_bytes:.2f}x (CSV vs Parquet)")
    log(f"    SHA-256          : {csv_sha}")
    log(f"  - 10k Sample       : {SAMPLE_PATH.relative_to(PROJECT_ROOT)} (seed={SAMPLE_SEED})")
    log(f"    Size             : {sample_bytes:,} bytes ({sample_kb:.2f} KB)")
    log(f"    Line Count       : {sample_lines:,} (header + {sample_lines - 1:,} rows)")
    log(f"    SHA-256          : {sample_sha}")
    log("")

    # 4. Exact duplicate row check (using 64-bit hash prefilter + exact verification on hash collisions)
    all_hashes = np.concatenate(row_hashes_list)
    unique_hashes, counts = np.unique(all_hashes, return_counts=True)
    dup_hash_set = set(unique_hashes[counts > 1].tolist())
    exact_duplicates = 0
    if dup_hash_set:
        # Collect only candidate rows whose hash appeared >1 time
        candidate_frames: list[pd.DataFrame] = []
        hash_offset = 0
        for batch in pf.iter_batches(batch_size=BATCH_SIZE):
            b_len = batch.num_rows
            b_hashes = all_hashes[hash_offset : hash_offset + b_len]
            mask = np.isin(b_hashes, list(dup_hash_set))
            if np.any(mask):
                candidate_frames.append(batch.to_pandas().loc[mask])
            hash_offset += b_len
        if candidate_frames:
            cand_df = pd.concat(candidate_frames, ignore_index=True)
            exact_duplicates = int(cand_df.duplicated(keep="first").sum())

    # 5. Summary statistics for key numeric columns
    numeric_cols = ["passenger_count", "trip_distance", "fare_amount", "tip_amount", "total_amount"]
    numeric_stats: dict[str, dict[str, float]] = {}
    for col in numeric_cols:
        col_table = pq.read_table(PARQUET_PATH, columns=[col])
        arr = col_table[col]
        arr_clean = pc.drop_null(arr)
        q = pc.quantile(arr_clean, q=[0.5]).to_pylist()[0]
        numeric_stats[col] = {
            "non_null_count": len(arr_clean),
            "min": float(pc.min(arr_clean).as_py()),
            "mean": float(pc.mean(arr_clean).as_py()),
            "median": float(q),
            "max": float(pc.max(arr_clean).as_py()),
        }

    log("[4] COLUMN SCHEMA & MISSING VALUE AUDIT")
    log(f"  {'Column':<24} {'Arrow Type':<18} {'Spark Type':<12} {'Nulls':>10} {'Null %':>8}")
    log("  " + "-" * 76)
    schema_profile: list[dict[str, Any]] = []
    for field in schema:
        nc = null_counts[field.name]
        npct = (nc / total_rows) * 100.0
        spark_t = arrow_to_spark_type(field.type)
        log(f"  {field.name:<24} {str(field.type):<18} {spark_t:<12} {nc:>10,} {npct:>7.2f}%")
        schema_profile.append(
            {
                "name": field.name,
                "arrow_type": str(field.type),
                "spark_type": spark_t,
                "null_count": nc,
                "null_pct": round(npct, 4),
            }
        )
    log("")

    log("[5] DATA QUALITY ANOMALIES & VERACITY SUMMARY")
    log(f"  - Pickup Date Range         : {min_pu_dt} to {max_pu_dt}")
    log(f"  - Dropoff Date Range        : {min_do_dt} to {max_do_dt}")
    log(f"  - Exact Duplicate Rows      : {exact_duplicates:,} ({exact_duplicates / total_rows * 100:.4f}%)")
    for k, v in anomalies.items():
        if k.startswith("pu_id") or k.startswith("do_id"):
            continue
        log(f"  - {k:<26}: {v:,} ({v / total_rows * 100:.2f}%)")
    log("")

    log("[6] NUMERIC SUMMARY STATISTICS (RAW, PRE-CLEANING)")
    log(f"  {'Column':<18} {'Min':>10} {'Median':>10} {'Mean':>10} {'Max':>12}")
    log("  " + "-" * 64)
    for col, st in numeric_stats.items():
        log(
            f"  {col:<18} {st['min']:>10.2f} {st['median']:>10.2f} "
            f"{st['mean']:>10.2f} {st['max']:>12.2f}"
        )
    log("")

    pu_match_pct = anomalies["pu_id_in_lookup"] / total_rows * 100.0
    do_match_pct = anomalies["do_id_in_lookup"] / total_rows * 100.0
    pu_known_pct = (anomalies["pu_id_in_lookup"] - anomalies["pu_id_unknown_or_na_zone"]) / total_rows * 100.0
    do_known_pct = (anomalies["do_id_in_lookup"] - anomalies["do_id_unknown_or_na_zone"]) / total_rows * 100.0

    log("[7] TAXI ZONE LOOKUP JOIN VERIFICATION")
    log(f"  - Lookup Rows (LocationIDs) : {len(lookup_df):,}")
    log(f"  - Unique Boroughs           : {sorted(lookup_df['Borough'].dropna().unique().tolist())}")
    log(f"  - PULocationID in Lookup    : {anomalies['pu_id_in_lookup']:,}/{total_rows:,} ({pu_match_pct:.4f}%)")
    log(f"  - DOLocationID in Lookup    : {anomalies['do_id_in_lookup']:,}/{total_rows:,} ({do_match_pct:.4f}%)")
    log(f"  - PU Known Borough (excl. Unknown/N/A): {pu_known_pct:.2f}%")
    log(f"  - DO Known Borough (excl. Unknown/N/A): {do_known_pct:.2f}%")
    log("")
    log("Verification completed successfully.")

    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    profile: dict[str, Any] = {
        "generated_at_utc": run_ts,
        "dataset_name": "NYC TLC Yellow Taxi Trip Records (January 2025) + Taxi Zone Lookup",
        "urls": {
            "landing_page": LANDING_PAGE_URL,
            "data_dictionary": DATA_DICTIONARY_URL,
            "parquet": PARQUET_URL,
            "lookup_csv": LOOKUP_URL,
        },
        "files": {
            "parquet": {
                "relative_path": str(PARQUET_PATH.relative_to(PROJECT_ROOT)),
                "bytes": pq_bytes,
                "mb": round(pq_mb, 2),
                "sha256": pq_sha,
            },
            "csv": {
                "relative_path": str(CSV_PATH.relative_to(PROJECT_ROOT)),
                "bytes": csv_bytes,
                "mb": round(csv_mb, 2),
                "lines": csv_lines,
                "sha256": csv_sha,
            },
            "lookup": {
                "relative_path": str(LOOKUP_PATH.relative_to(PROJECT_ROOT)),
                "bytes": lk_bytes,
                "kb": round(lk_kb, 2),
                "rows": len(lookup_df),
                "sha256": lk_sha,
            },
            "sample_10k": {
                "relative_path": str(SAMPLE_PATH.relative_to(PROJECT_ROOT)),
                "bytes": sample_bytes,
                "kb": round(sample_kb, 2),
                "lines": sample_lines,
                "rows": sample_lines - 1,
                "seed": SAMPLE_SEED,
                "sha256": sample_sha,
            },
        },
        "dimensions": {
            "total_rows": total_rows,
            "total_columns": total_cols,
            "num_row_groups": num_row_groups,
            "csv_vs_parquet_ratio": round(csv_bytes / pq_bytes, 2),
        },
        "thresholds": {
            "min_500k_rows_pass": total_rows >= 500_000,
            "min_200mb_csv_pass": csv_mb >= 200.0,
            "csv_row_count_matches_parquet": csv_lines == total_rows + 1,
            "sample_10k_row_count_exact": (sample_lines - 1) == SAMPLE_SIZE,
        },
        "date_range": {
            "pickup_min": str(min_pu_dt),
            "pickup_max": str(max_pu_dt),
            "dropoff_min": str(min_do_dt),
            "dropoff_max": str(max_do_dt),
        },
        "schema": schema_profile,
        "quality_audit": {
            "exact_duplicate_rows": exact_duplicates,
            **anomalies,
            "pu_match_pct": round(pu_match_pct, 4),
            "do_match_pct": round(do_match_pct, 4),
            "pu_known_borough_pct": round(pu_known_pct, 2),
            "do_known_borough_pct": round(do_known_pct, 2),
        },
        "numeric_stats": {
            k: {sk: round(sv, 4) if isinstance(sv, float) else sv for sk, sv in v.items()}
            for k, v in numeric_stats.items()
        },
        "lookup_boroughs": sorted(lookup_df["Borough"].dropna().unique().tolist()),
    }
    PROFILE_JSON_PATH.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
