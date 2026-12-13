# Phase 1 — Problem Definition, Dataset Acquisition, Five Vs & HDFS Storage Structure

> **Purpose:** Complete, report-ready Phase 1 chapter covering both **Role A** (dataset acquisition, verification, HDFS storage, logs, and screenshots) and **Role B** (problem definition, significance, analytical questions, Five Vs analysis, and HDFS architecture narrative) for direct integration into the final 10–14 page PDF report.

---

## 1.1 Real-World Problem Definition & Significance

### Problem Statement
Metropolitan taxi networks generate millions of spatiotemporal trip events every month, creating substantial operational, financial, and regulatory complexity for city transit planners, fleet operators, and drivers. New York City's Yellow Taxi fleet operates across five boroughs and 265 official taxi zones under dynamic pricing rules, airport surcharges, rush-hour supplements, and—beginning **January 5, 2025**—a newly enacted Manhattan Central Business District (CBD) Congestion Relief Zone surcharge (`cbd_congestion_fee`, \$0.75 per Yellow Taxi trip entering, ending in, or passing through the zone).

Analyzing these records presents two coupled challenges:
1. **Analytical & Policy Challenge:** Urban mobility stakeholders need reliable, fine-grained answers on where demand concentrates, how the January 2025 CBD congestion fee reshapes trip volume and total rider cost, what drives driver tipping behavior, and how accurately trip fares can be predicted before or at trip completion.
2. **Data Engineering Challenge:** Raw trip telemetry at multi-million-row scale (`3,475,226` trips in a single month; `370.12 MB` in CSV format) exhibits severe data quality anomalies—including `15.54%` co-occurring missing metadata fields, negative reversal fares (`-$900.00`), zero-distance rides, inverted timestamps, and extreme GPS distance outliers (`276,423.57` miles)—that break naive single-node workflows and distort summary metrics if left uncleaned.

### Real-World Significance
- **Policy & Pricing Transparency:** January 2025 marks the historic launch of NYC congestion pricing for Yellow Taxis. Empirically quantifying how `cbd_congestion_fee` (`64.64%` of January trips) interacts with base fares, surcharges, and tips provides immediate evidence for regulators and fleet managers.
- **Revenue & Fleet Optimization:** Combining trip telemetry with the 265-zone geospatial lookup table enables borough-to-borough flow profiling, airport corridor pricing (`Airport_fee`), and peak-hour dispatch planning.
- **Scalable Big Data Architecture:** Even one month of NYC Yellow Taxi data (`3.475M` rows) requires multi-block distributed storage (`3` × `128 MB` HDFS blocks in CSV), and scaling to a full year (`~40M+` rows, `>4 GB` CSV) exceeds single-machine pandas ergonomics. Building an end-to-end **HDFS → PySpark → Hadoop Streaming MapReduce → Spark MLlib** pipeline demonstrates a reproducible distributed blueprint applicable to city-scale mobility datasets.

---

## 1.2 Analytical Questions & Pipeline Traceability

To address the problem systematically across all four project phases, the team formulated **six** concrete analytical questions (exceeding the minimum requirement of five):

1. **Q1 (Spatial-Temporal Demand & Revenue Patterns — Phase 2):**  
   How do Yellow Taxi trip volumes, average trip distances, and total revenues vary across NYC boroughs, top pickup/dropoff taxi zones (joined via `taxi_zone_lookup.csv`), hours of the day, and weekdays versus weekends?
2. **Q2 (Congestion Pricing Policy Impact — Phase 2):**  
   What share of January 2025 trips incurred the newly introduced `cbd_congestion_fee`, how did daily trip volume and average total rider cost shift before versus after the January 5 rollout, and which pickup/dropoff corridors carried the highest surcharge incidence?
3. **Q3 (Payment Methods & Tipping Behavior — Phases 2 & 4):**  
   How do payment types (`Credit Card`, `Cash`, `Flex Fare / Unspecified`, `Dispute`, `No Charge`), trip distance, pickup hour, and airport/Manhattan origin zones influence tip amounts and tip percentages?
4. **Q4 (Data Veracity & Cleaning Impact — Phase 2A):**  
   What proportion of raw TLC records contain structural nulls, negative/zero fares, zero or extreme GPS distances, or reversed timestamps, and how significantly do these anomalies bias key aggregate metrics (e.g., mean trip distance and mean fare) prior to PySpark cleaning?
5. **Q5 (Distributed Processing & Scalability — Phase 3):**  
   When executing the exact same pickup-zone revenue and trip-count aggregation task, how do **Pandas**, **Hadoop Streaming MapReduce** (Python Mapper/Combiner/Reducer on HDFS), **PySpark RDDs**, and **PySpark DataFrames / Spark SQL** compare in numerical correctness, execution time, and scalability across multiple input sizes?
6. **Q6 (Fare / Tip Prediction — Phase 4 MLlib):**  
   Using cleaned trip, temporal, and zone features in a PySpark MLlib pipeline, how accurately can two distinct MLlib algorithms predict trip total fare (`total_amount`)—or tipping outcomes—on an identical train/test split, and which model achieves superior generalization?

### Traceability Matrix: Analytical Questions Across Project Phases

| Question | Primary Theme | Responsible Team(s) | Datasets / Tables Used | Core Techniques & Expected Outputs |
|---|---|---|---|---|
| **Q1** | Spatial-temporal demand & zone joins | Team 2B, Team 5A | Cleaned Trips + `taxi_zone_lookup.csv` | PySpark DataFrames, Spark SQL `JOIN` / `GROUP BY`, borough & hourly heatmaps/charts |
| **Q2** | Jan 2025 CBD congestion fee analysis | Team 2B, Team 5A | Cleaned Trips (`cbd_congestion_fee`, pickup timestamp) | Pre- vs. post-Jan 5 filtering, corridor aggregations, surcharge share plots |
| **Q3** | Payment & tipping behavior | Team 2B, Team 4, Team 5A | Cleaned Trips (`payment_type`, `tip_amount`, `Airport_fee`) | Conditional SQL aggregations, tip % distributions, feature importance |
| **Q4** | Veracity & preprocessing effect | Team 1, Team 2A | Raw Parquet (`3,475,226` rows) vs. Cleaned Parquet | Null/outlier audit, before-vs.-after descriptive statistics comparison |
| **Q5** | Distributed engine benchmarking | Team 3A, 3B, 3C | Raw CSV (`370.12 MB`), 10k sample, multi-size slices | Hadoop Streaming (`mapper.py`, `combiner.py`, `reducer.py`), RDD, DataFrame, Pandas timings |
| **Q6** | Predictive analytics | Team 4A, 4B | Cleaned Parquet (`/bigdata_project/processed/`) | MLlib `VectorAssembler` pipeline, 2 models on identical split, RMSE/R² or F1/AUC table |

---

## 1.3 Dataset Acquisition, Profile & Data Quality Audit

### Official Source & Verification
- **Dataset Name:** NYC Taxi and Limousine Commission (TLC) — Yellow Taxi Trip Records (January 2025) & Taxi Zone Lookup Table
- **Official Landing Page:** `https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page`
- **Official Data Dictionary:** `https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf`
- **Direct Trip Parquet URL:** `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet`
- **Direct Lookup CSV URL:** `https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv`

| Criterion | Project Minimum | Verified Dataset Value | Status |
|---|---|---|---|
| Record Count | `>= 500,000` rows | **`3,475,226` rows** (`6.95×` minimum) | **PASS** |
| Dataset File Size | `>= 200 MB` | **`370.12 MB` CSV** (`388,095,947` B; `56.42 MB` Parquet) | **PASS** |
| Relational Lookup Table | Recommended for joins | **`265` taxi zones**, `7` boroughs (`100.00%` ID match) | **PASS** |
| Reproducible Dev Sample | — | **`10,000` rows** uniform random sample (`seed=42`, `1.03 MB`) | **READY** |

### Schema Summary (20 Columns) & Key Distributions
- **Complete Columns (`0` nulls across `3,475,226` rows — 15 columns):** `VendorID` (`int`), `tpep_pickup_datetime` (`timestamp`), `tpep_dropoff_datetime` (`timestamp`), `trip_distance` (`double`), `PULocationID` (`int`), `DOLocationID` (`int`), `payment_type` (`bigint`), `fare_amount` (`double`), `extra` (`double`), `mta_tax` (`double`), `tip_amount` (`double`), `tolls_amount` (`double`), `improvement_surcharge` (`double`), `total_amount` (`double`), `cbd_congestion_fee` (`double`).
- **Columns with Missing Values (`540,149` nulls / `15.54%` each — 5 columns):** `passenger_count` (`bigint`), `RatecodeID` (`bigint`), `store_and_fwd_flag` (`string`), `congestion_surcharge` (`double`), `Airport_fee` (`double`).
- **Structural Finding (`payment_type = 0`):** Value-count profiling across `payment_type` reveals `2,444,393` Credit Card (`70.34%`), `390,429` Cash (`11.23%`), `76,481` Dispute (`2.20%`), `23,773` No Charge (`0.68%`), `1` Unknown, and **`540,149` Flex Fare / Unspecified (`15.54%`, `payment_type = 0`)**—matching the exact `540,149` co-occurring nulls in the five metadata/surcharge fields above.
- **Vendor Breakdown (`VendorID`):** `2` = `2,719,860` (`78.26%`), `1` = `753,671` (`21.69%`), `7` = `1,206` (`0.03%`), `6` = `489` (`0.01%`).
- **CBD Congestion Fee Breakdown (`cbd_congestion_fee`):** `2,246,495` trips (`64.64%`) charged `+$0.75` (earliest pickup `2025-01-04 21:58:34`), `1,222,178` (`35.17%`) charged `$0.00`, and `6,553` (`0.19%`) recorded `-$0.75` adjustments.
- **Lookup Join Verification:** Both `PULocationID` and `DOLocationID` match `taxi_zone_lookup.csv` (`265` zones) at `100.0000%` (`99.73%` known pickup borough and `99.31%` known dropoff borough excluding `Unknown`/`N/A` zone codes `264`/`265`).

### Pre-Cleaning Data Quality & Veracity Audit
An automated audit (`scripts/01_download_and_verify.py`) confirmed **`0` exact duplicate rows** across the full dataset, while uncovering substantial domain anomalies requiring Phase 2A PySpark cleaning:
- **Non-positive / reversed financials:** `145,516` rows (`4.19%`) with `fare_amount <= 0` (min `-$900.00`), `63,596` rows (`1.83%`) with `total_amount <= 0` (min `-$901.00`), and `124` rows (`<0.01%`) with `tip_amount < 0` (min `-$86.00`).
- **Distance & passenger anomalies:** `90,893` rows (`2.62%`) with `trip_distance <= 0`, `162` rows (`<0.01%`) with `trip_distance > 100` miles (max `276,423.57` miles), and `24,656` rows (`0.71%`) with `passenger_count == 0`.
- **Temporal anomalies:** `124` rows (`<0.01%`) where `tpep_dropoff_datetime < tpep_pickup_datetime`, and `22` rows with `tpep_pickup_datetime` outside January 2025 (overall range `2024-12-31 20:47:55` to `2025-02-01 00:00:44`).
- **Distortion of Raw Averages:** Extreme GPS/meter outliers inflate raw mean `trip_distance` to `5.86` mi despite a median of `1.67` mi, and push raw `fare_amount` up to `$863,372.12` (mean `$17.08` vs. median `$12.11`).

*(See Figure: `screenshots/05_phase1_data_quality_profile.png`)*

---

## 1.4 Relevance of the Five Vs of Big Data

| Big Data Dimension | Concrete Evidence in NYC TLC Yellow Taxi Dataset (January 2025) | Engineering & Analytical Implication |
|---|---|---|
| **Volume** | **`3,475,226` records** × `20` columns; **`370.12 MB`** uncompressed CSV (`3` × `128 MB` HDFS blocks) and **`56.42 MB`** Snappy Parquet (`6.56×` compression). | Exceeds project thresholds (`>=500k` rows / `>=200 MB`); represents a single-month slice of a multi-year city archive (`~40M+` rows/year), justifying HDFS storage and distributed PySpark/MapReduce execution. |
| **Velocity** | Continuous citywide meter telemetry averaging **`~112,104` trips/day** (`~4,671` trips/hour), capturing live policy shifts such as the **Jan 5, 2025** launch of `cbd_congestion_fee`. | Demonstrates high-frequency event arrival patterns and temporal drift (hourly rush peaks, weekday vs. weekend cycles, and mid-month regulatory fee transitions). |
| **Variety** | Combines **microsecond timestamps** (`tpep_pickup_datetime`, `tpep_dropoff_datetime`), **continuous monetary/spatial metrics** (`fare_amount`, `trip_distance`, `cbd_congestion_fee`), **categorical vendor/payment codes**, and a **relational CSV dimension table** (`taxi_zone_lookup.csv`, `265` zones across `7` boroughs). | Requires schema-aware Parquet ingestion, multi-key relational joins (`PULocationID`, `DOLocationID`), and mixed numeric/categorical feature encoding in MLlib. |
| **Veracity** | **`540,149` rows (`15.54%`)** carry nulls across 5 columns (tied to `payment_type = 0`); **`145,516` (`4.19%`)** have `fare_amount <= 0`; **`90,893` (`2.62%`)** have `trip_distance <= 0`; GPS outliers reach **`276,423.57` mi**; **`124`** trips end before they start. | Raw mean distance (`5.86` mi) is `3.5×` the median (`1.67` mi) due to outliers, proving that rigorous distributed data cleaning (Phase 2A) is mandatory before SQL analytics or MLlib training. |
| **Value** | Enables actionable urban mobility insights: quantifying the **`64.64%` CBD congestion fee incidence**, airport surcharge dynamics, credit-card vs. cash tipping patterns, and ML-driven fare prediction. | Converts noisy raw taxi logs into policy evaluation metrics, zone-level revenue intelligence, and reproducible engine-performance benchmarks. |

---

## 1.5 HDFS Storage Structure & Verification

The dataset was stored on a local **Hadoop 3.4.2** pseudo-distributed HDFS cluster (`JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64`, `fs.defaultFS=hdfs://localhost:9000`, `dfs.replication=1`, `dfs.blocksize=128 MB`).

### Directory Layout & Dual-Format Design
```text
/bigdata_project/
├── raw/
│   ├── parquet/
│   │   └── yellow_tripdata_2025-01.parquet     (56.4 MB | 1 block)   -> PySpark (Phases 2 & 4)
│   └── csv/
│       └── yellow_tripdata_2025-01.csv         (370.1 MB | 3 blocks) -> Hadoop Streaming (Phase 3A)
├── lookup/
│   └── taxi_zone_lookup.csv                    (12.0 KB | 1 block)   -> Zone Joins (Phase 2B)
├── sample/
│   └── yellow_tripdata_2025-01_sample_10k.csv  (1.0 MB | 1 block)    -> Dev & Scaling Slices
├── processed/                                  (target directory for Phase 2A cleaned Parquet)
└── outputs/                                    (target directory for Phase 3 & 4 outputs)
```

- **Why Dual Format (`CSV` + `Parquet`):** Storing `yellow_tripdata_2025-01.csv` (`370.12 MB`) allows Hadoop Streaming in Phase 3A to read line-delimited text natively across **3 HDFS blocks** (`134,217,728` B + `134,217,728` B + `119,660,491` B), while storing `yellow_tripdata_2025-01.parquet` (`56.42 MB`, `1` block) gives PySpark columnar pruning, schema preservation, and `6.56×` storage reduction.

### HDFS Health & Block Allocation Summary (`hdfs fsck`)
- **Cluster Daemons (`jps`):** `NameNode`, `DataNode`, `SecondaryNameNode` (`1` Live DataNode at `127.0.0.1:9866`, capacity `459.52 GB`, `Safe mode is OFF`).
- **Filesystem Integrity:** `Status: HEALTHY` — `4` files across `8` directories, `448,351,437` bytes total, **`6` validated blocks**, **`0` missing blocks**, **`0` corrupt blocks**, **`100.0%` minimally replicated**.
- **End-to-End Line Verification:** `hdfs dfs -cat /bigdata_project/raw/csv/yellow_tripdata_2025-01.csv | wc -l` returned **`3,475,227`** lines (`1` header + `3,475,226` data rows), matching the source Parquet file row-for-row.

### Supporting Evidence (Logs & Figures)
- **Logs:** `logs/01_dataset_verification.log`, `logs/dataset_profile.json`, `logs/02_hdfs_upload_and_verify.log`
- **Figures:**
  - `screenshots/01_hdfs_jps_and_report.png` — Active JVM daemons (`jps`) & `hdfs dfsadmin -report`
  - `screenshots/02_hdfs_directory_and_sizes.png` — Recursive HDFS tree (`-ls -R -h`), disk usage (`-du -h -v`), and line-count/content verification
  - `screenshots/03_hdfs_fsck_blocks.png` — `hdfs fsck /bigdata_project -files -blocks -locations` confirming 6 healthy blocks
  - `screenshots/04_hdfs_storage_overview.png` — Parquet vs. CSV compression comparison & 128 MB block allocation chart
  - `screenshots/05_phase1_data_quality_profile.png` — Missing-value profile & pre-cleaning veracity anomaly breakdown
