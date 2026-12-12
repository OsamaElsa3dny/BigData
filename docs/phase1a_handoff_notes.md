# Phase 1 (Team 1 / Role A) — Dataset Acquisition, Verification & HDFS Handoff Notes

**Role Owner:** Team 1 — Member A  
**Generated (UTC):** `2026-12-12 18:40:26 UTC`  
**Project Thresholds:**
- Minimum rows `>= 500,000`: **PASS** (`3,475,226` rows — **6.95x** minimum)
- Minimum size `>= 200 MB`: **PASS** (`370.12 MB` CSV — **1.85x** minimum)

---

## 1. Official Dataset Citation & Exact URLs

- **Dataset Name:** NYC Taxi and Limousine Commission (TLC) — Yellow Taxi Trip Records (January 2025) + Official NYC Taxi Zone Lookup Table
- **Official Landing Page:** `https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page`
- **Official Data Dictionary (PDF):** `https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf`
- **Direct Trip Data URL (Parquet):** `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet`
- **Direct Lookup Table URL (CSV):** `https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv`

### File Sizes, Line Counts & SHA-256 Checksums

| Artifact | Local Path | HDFS Path | Size | Rows / Lines | SHA-256 |
|---|---|---|---:|---:|---|
| Raw Trips (Parquet) | `data/raw/yellow_tripdata_2025-01.parquet` | `/bigdata_project/raw/parquet/yellow_tripdata_2025-01.parquet` | `59,158,238` B (`56.42 MB`) | `3,475,226` rows (4 row groups) | `9af277e4c0d3f9deb30644da822981e1e7df6af58313170fd3aa8a474485488a` |
| Raw Trips (CSV) | `data/raw/yellow_tripdata_2025-01.csv` | `/bigdata_project/raw/csv/yellow_tripdata_2025-01.csv` | `388,095,947` B (`370.12 MB`) | `3,475,227` lines (`3,475,226` + header) | `a573234e2b7f1666f682c0d0b68b36e9c0d0855d4dab63583b5554ee818f4e68` |
| Taxi Zone Lookup | `data/lookup/taxi_zone_lookup.csv` | `/bigdata_project/lookup/taxi_zone_lookup.csv` | `12,331` B (`12.04 KB`) | `265` zones | `1a99e105092230f8620f301edcca7f80d3080642ff404d28ed957d3fa222c8ed` |
| Uniform 10k Sample | `data/sample/yellow_tripdata_2025-01_sample_10k.csv` | `/bigdata_project/sample/yellow_tripdata_2025-01_sample_10k.csv` | `1,084,921` B (`1,059.49 KB`) | `10,001` lines (`10,000` + header, `seed=42`) | `004adb99ec044341271ef97336c923c83508624083d8fba50cc7214a19e40182` |

- **CSV vs Parquet Ratio:** `6.56x` (`370.12 MB` uncompressed CSV vs `56.42 MB` columnar Snappy/Parquet).

---

## 2. Schema & Missing Value Profile (20 Columns)

| # | Column Name | Arrow Type | Spark SQL Type | Null Count | Null % | Downstream Role |
|---:|---|---|---|---:|---:|---|
| 1 | `VendorID` | `int32` | `int` | `0` | `0.00%` | TPEP provider (`1`=CMT, `2`=VeriFone, `6`/`7`) |
| 2 | `tpep_pickup_datetime` | `timestamp[us]` | `timestamp` | `0` | `0.00%` | Temporal features (hour, day, weekend), duration |
| 3 | `tpep_dropoff_datetime` | `timestamp[us]` | `timestamp` | `0` | `0.00%` | Trip duration calculation & sanity filtering |
| 4 | `passenger_count` | `int64` | `bigint` | `540,149` | `15.54%` | Demand & ML feature (requires imputation/handling) |
| 5 | `trip_distance` | `double` | `double` | `0` | `0.00%` | Core distance feature & outlier filtering |
| 6 | `RatecodeID` | `int64` | `bigint` | `540,149` | `15.54%` | Standard/JFK/Newark/Negotiated fare code |
| 7 | `store_and_fwd_flag` | `large_string` | `string` | `540,149` | `15.54%` | `Y`/`N` store-and-forward flag |
| 8 | `PULocationID` | `int32` | `int` | `0` | `0.00%` | **Join key** -> `taxi_zone_lookup.LocationID` |
| 9 | `DOLocationID` | `int32` | `int` | `0` | `0.00%` | **Join key** -> `taxi_zone_lookup.LocationID` |
| 10 | `payment_type` | `int64` | `bigint` | `0` | `0.00%` | `1`=Credit card, `2`=Cash, `3`=No charge, `4`=Dispute |
| 11 | `fare_amount` | `double` | `double` | `0` | `0.00%` | Metered fare (target/feature) |
| 12 | `extra` | `double` | `double` | `0` | `0.00%` | Rush hour & overnight surcharges |
| 13 | `mta_tax` | `double` | `double` | `0` | `0.00%` | Standard \$0.50 MTA tax |
| 14 | `tip_amount` | `double` | `double` | `0` | `0.00%` | Tip analysis / MLlib regression or high-tip classifier |
| 15 | `tolls_amount` | `double` | `double` | `0` | `0.00%` | Bridge/tunnel tolls |
| 16 | `improvement_surcharge` | `double` | `double` | `0` | `0.00%` | \$0.30/\$1.00 improvement surcharge |
| 17 | `total_amount` | `double` | `double` | `0` | `0.00%` | Total charged to passenger |
| 18 | `congestion_surcharge` | `double` | `double` | `540,149` | `15.54%` | NYS congestion surcharge |
| 19 | `Airport_fee` | `double` | `double` | `540,149` | `15.54%` | LaGuardia / JFK airport pickup fee |
| 20 | `cbd_congestion_fee` | `double` | `double` | `0` | `0.00%` | Manhattan Congestion Relief Zone fee (Jan 2025 launch) |

---

## 3. Data Quality Audit & Pre-Cleaning Statistics

### Date Range & Duplicates
- **Pickup Timestamp Range:** `2024-12-31 20:47:55` to `2025-02-01 00:00:44`
- **Dropoff Timestamp Range:** `2024-12-18 07:52:40` to `2025-02-01 23:44:11`
- **Exact Duplicate Rows:** `0` (`0.0000%`)

### Observed Data Veracity Anomalies
| Anomaly Condition | Record Count | % of 3,475,226 | Recommended Phase 2A Action |
|---|---:|---:|---|
| `passenger_count IS NULL` (plus 4 other cols) | `540,149` | `15.54%` | Impute/flag or isolate missing-metadata vendor records |
| `fare_amount <= 0` | `145,516` | `4.19%` | Filter out negative/zero adjustments (`fare_amount > 0`) |
| `trip_distance <= 0` | `90,893` | `2.62%` | Filter `trip_distance > 0` for mileage/speed analytics |
| `total_amount <= 0` | `63,596` | `1.83%` | Filter `total_amount > 0` |
| `passenger_count == 0` | `24,656` | `0.71%` | Treat as invalid or impute to median (`1`) |
| `trip_distance > 100` miles | `162` | `<0.01%` | Cap/remove GPS glitch outliers (raw max = `276,423.57` mi) |
| `tpep_dropoff_datetime < tpep_pickup_datetime` | `124` | `<0.01%` | Drop reversed timestamps |
| `tip_amount < 0` | `124` | `<0.01%` | Drop negative tip reversals |
| Pickup outside `2025-01-01`–`2025-01-31` | `22` | `<0.01%` | Filter strictly to January 2025 |

### Raw Numeric Summary Statistics (Pre-Cleaning)
| Column | Min | Median | Mean | Max |
|---|---:|---:|---:|---:|
| `passenger_count` | `0.00` | `1.00` | `1.30` | `9.00` |
| `trip_distance` | `0.00` | `1.67` | `5.86` | `276,423.57` |
| `fare_amount` | `-900.00` | `12.11` | `17.08` | `863,372.12` |
| `tip_amount` | `-86.00` | `2.45` | `2.96` | `400.00` |
| `total_amount` | `-901.00` | `19.95` | `25.61` | `863,380.37` |

### Lookup Join Verification (`taxi_zone_lookup.csv`)
- **Lookup Rows:** `265` unique `LocationID` values across `7` `Borough` values (`Bronx`, `Brooklyn`, `EWR`, `Manhattan`, `Queens`, `Staten Island`, `Unknown`).
- **`PULocationID` match rate:** `3,475,226 / 3,475,226` (`100.0000%`; `99.73%` known borough excluding `Unknown`/`N/A`).
- **`DOLocationID` match rate:** `3,475,226 / 3,475,226` (`100.0000%`; `99.31%` known borough excluding `Unknown`/`N/A`).

---

## 4. HDFS Storage Architecture & Verification

- **Hadoop Version:** `Hadoop 3.4.2` (`JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64`)
- **Default FS URI:** `hdfs://localhost:9000`
- **Replication Factor (`dfs.replication`):** `1` (single-node pseudo-distributed cluster)
- **Block Size (`dfs.blocksize`):** `128 MB` (`134,217,728` bytes)
- **Cluster Health (`hdfs fsck`):** `HEALTHY` — `1` Live DataNode (`127.0.0.1:9866`), `0` missing blocks, `0` corrupt blocks, `6` total blocks (`448,351,437` bytes total across `4` files in `8` directories).

```text
/bigdata_project/
├── raw/
│   ├── parquet/
│   │   └── yellow_tripdata_2025-01.parquet     (56.4 MB, 1 block)  -> PySpark / MLlib input
│   └── csv/
│       └── yellow_tripdata_2025-01.csv         (370.1 MB, 3 blocks: 128M + 128M + 114.1M) -> Hadoop Streaming
├── lookup/
│   └── taxi_zone_lookup.csv                    (12.0 KB, 1 block)  -> Phase 2 joins
├── sample/
│   └── yellow_tripdata_2025-01_sample_10k.csv  (1.0 MB, 1 block)   -> Dev / benchmark small slice
├── processed/                                  (empty)             -> Team 2A cleaned Parquet target
└── outputs/                                    (empty)             -> Team 3 / 4 outputs target
```

**Why both Parquet and CSV are stored in HDFS:**
1. **Hadoop Streaming (Phase 3A)** reads line-delimited text natively via `stdin`/`stdout`, so storing the `370.12 MB` CSV lets Hadoop Streaming process all **3 HDFS blocks** (`128 MB` splits) across mappers without custom binary InputFormats.
2. **PySpark (Phases 2, 3B, 4)** leverages columnar Parquet (`56.42 MB`, **6.56x** smaller) with predicate pushdown and schema preservation.

---

## 5. Teammate Handoff Guide

- **Team 1 / Role B (Problem, 5 Questions, Five Vs, HDFS Section):**
  - Use the exact figures above for **Volume** (`3,475,226` rows, `370.12 MB` CSV / `56.42 MB` Parquet, 3 HDFS blocks), **Velocity** (full month of NYC taxi trips + Jan 2025 introduction of `cbd_congestion_fee`), **Variety** (timestamps, continuous fares/distances, categorical flags/payment types + relational CSV lookup table across 265 zones), **Veracity** (`540,149` / `15.54%` nulls in 5 columns, `145,516` negative/zero fares, `90,893` zero/negative distances, `162` extreme distances up to `276,423.57` mi, `124` inverted timestamps), and **Value** (borough demand patterns, airport/CBD fee impact, tipping behavior, fare/tip prediction).
  - Embed screenshots from `screenshots/01_hdfs_jps_and_report.png`, `02_hdfs_directory_and_sizes.png`, `03_hdfs_fsck_blocks.png`, and `04_hdfs_storage_overview.png`.
- **Team 2 / Role A & B (PySpark Cleaning, SQL EDA & Plots):**
  - Read raw trips from `hdfs://localhost:9000/bigdata_project/raw/parquet/yellow_tripdata_2025-01.parquet` and lookup from `hdfs://localhost:9000/bigdata_project/lookup/taxi_zone_lookup.csv`.
  - Address all documented anomalies in Section 3, engineer features (e.g., `trip_duration_min`, `pickup_hour`, `day_of_week`, `tip_pct`, `speed_mph`), and write the final cleaned Parquet to `hdfs://localhost:9000/bigdata_project/processed/`.
- **Team 3 / Roles A, B, C (MapReduce, Benchmarks & Integration):**
  - **10k development sample:** `data/sample/yellow_tripdata_2025-01_sample_10k.csv` (and HDFS `/bigdata_project/sample/yellow_tripdata_2025-01_sample_10k.csv`).
  - **Hadoop Streaming CSV input:** `hdfs://localhost:9000/bigdata_project/raw/csv/yellow_tripdata_2025-01.csv` (`3,475,227` lines; **note:** skip the header line in `mapper.py` with `if line.startswith("VendorID"): continue`, and parse 20 comma-separated columns).
- **Team 4 (MLlib):**
  - Wait for Team 2A's cleaned Parquet in `/bigdata_project/processed/` (develop feature pipeline first against the 10k sample; remember `passenger_count` and `RatecodeID` have `15.54%` nulls in raw data).
- **Team 5 (Final Report & Insights):**
  - Copy verified counts, URLs, SHA-256 hashes, HDFS block table, and the 4 PNG figures from `screenshots/` directly into the Phase 1 section of the 10–14 page PDF report.
