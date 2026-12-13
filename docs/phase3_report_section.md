# Phase 3 — MapReduce Implementation, Multi-Engine Benchmarks & Integration

> **Purpose:** Complete, report-ready Phase 3 chapter covering **Team 3 (Roles A, B, and C)**: Hadoop Streaming MapReduce (`mapper.py`, `combiner.py`, `reducer.py`), identical task implementations in **Pandas**, **PySpark RDDs**, and **PySpark DataFrames**, controlled single-machine multi-size benchmarks (`10k` to `3,475,226` rows), Pandas memory/sampling limits, cross-engine numerical verification, and integration checks answering **Analytical Question Q5**.

---

## 3.1 Shared Benchmark Task Definition (Answering Q5)

To ensure a strictly apples-to-apples comparison across all four processing paradigms (**Pandas**, **Hadoop Streaming MapReduce**, **PySpark RDDs**, and **PySpark DataFrames**), every engine executes the **exact same data-quality filter and pickup-zone revenue aggregation** on the exact same CSV input files:

- **Input:** Raw NYC TLC Yellow Taxi Trip Records CSV (`yellow_tripdata_2025-01.csv`, `3,475,226` rows, `370.12 MB`, `20` columns) and deterministic slices (`10k`, `100k`, `500k`, `1M`, `full_3.48M`).
- **Shared Validity Filters (applied identically in all 4 engines):**
  1. `PULocationID` valid integer in `[1, 265]`
  2. `0 < trip_distance <= 100` miles
  3. `0 < fare_amount <= 500` USD
  4. `total_amount > 0` USD
  5. `tip_amount >= 0` USD
- **Grouping Key:** `PULocationID`
- **Aggregated Metrics per Pickup Zone:**
  - `trip_count`, `total_revenue` (`SUM(total_amount)`), `total_fare` (`SUM(fare_amount)`), `total_tip` (`SUM(tip_amount)`), `total_distance` (`SUM(trip_distance)`)
  - Derived averages: `avg_total`, `avg_fare`, `avg_tip`, `avg_distance`
- **Verified Full-Dataset Output (`3,475,226` raw rows):** **`3,253,672` valid trips** (`93.62%` retention) across **`259` active pickup zones**, totaling **`$87,234,133.41`** in revenue.

---

## 3.2 Hadoop Streaming MapReduce Design (Role A)

The MapReduce pipeline is implemented in pure Python (`scripts/phase3/mapper.py`, `scripts/phase3/combiner.py`, `scripts/phase3/reducer.py`) and executed via **Apache Hadoop 3.4.2 Streaming** (`hadoop-streaming-3.4.2.jar`) through `scripts/phase3/run_hadoop_streaming.sh` (supporting both HDFS `hdfs://localhost:9000/bigdata_project/raw/csv/yellow_tripdata_2025-01.csv` and local `LocalJobRunner` execution).

### Map / Combine / Reduce Dataflow
1. **Mapper (`mapper.py`):** Skips the CSV header (`VendorID,...`), parses each record, applies the five shared validity predicates, zero-pads `PULocationID` (`001`–`265`) so Hadoop's lexicographical sort matches numeric order, and emits:
   `<PULocationID>\t1,<total_amount>,<fare_amount>,<tip_amount>,<trip_distance>`
2. **Combiner (`combiner.py`):** Performs map-side local pre-aggregation on the five **associative and commutative** partial sums `(count, sum_total, sum_fare, sum_tip, sum_distance)`. Because averages are non-associative, means are deferred to the reducer while sums and counts are safely combined locally.
3. **Reducer (`reducer.py`):** Aggregates the partial tuples per `PULocationID` and computes final means (`avg_total`, `avg_fare`, `avg_tip`, `avg_distance`) rounded to 4 decimal places.

### Verified Hadoop Streaming Counters & Combiner Shuffle Impact

| Metric | Full Dataset (`3.48M` rows, With Combiner) | `1M` Slice (With Combiner) | `1M` Slice (Without Combiner) | Combiner Impact (`1M`) |
|---|---:|---:|---:|---|
| Map Input Records | `3,475,227` | `1,000,001` | `1,000,001` | — |
| Map Output Records | `3,253,672` | `965,363` | `965,363` | — |
| Map Output Bytes | `84,101,740 B` (`80.21 MB`) | `24,812,899 B` (`23.66 MB`) | `24,812,899 B` (`23.66 MB`) | — |
| Combine Input Records | `3,253,672` | `965,363` | `0` | — |
| Combine Output Records | **`2,858`** | **`922`** | `0` | **99.90% fewer records** (`1,047×`) |
| **Reduce Shuffle Bytes** | **`169,279 B` (`165.31 KB`)** | **`52,144 B` (`50.92 KB`)** | **`26,743,649 B` (`25.50 MB`)** | **99.81% less shuffle** (`512.9×`) |
| Reduce Output Records | `259` zones | `247` zones | `247` zones | Exact match (`$0.000000` diff) |

*Key Insight:* On a single-node SSD, local shuffle I/O is fast enough that 1M-row wall-clock times are similar (`2.63s` vs `2.63s`), but the Combiner cuts intermediate shuffle volume by **`512.9×`** (`25.50 MB` → `50.92 KB`), which directly prevents network congestion and disk spill bottlenecks on multi-node HDFS/YARN clusters.

*(See Figure: `screenshots/phase3/05_combiner_ablation_and_correctness.png` and full log `logs/phase3/01_hadoop_streaming.log`)*

---

## 3.3 Multi-Engine Benchmark Comparison (Roles B & C)

All four engines were benchmarked sequentially in isolated processes on the **same machine** (`macOS arm64`, `12` CPU cores, Python `3.11.18`, OpenJDK `17.0.21`, PySpark `4.3.0`, Pandas `3.1.2`, Hadoop `3.4.2`) across five deterministic input sizes (`10k`, `100k`, `500k`, `1M`, `3,475,226` rows).

### Wall-Clock Execution Time & Throughput Table

| Input Slice | Raw Rows | CSV Size | Pandas (`s`) | PySpark DF (`s`, compute) | PySpark RDD (`s`, compute) | Hadoop Streaming (`s`) |
|---|---:|---:|---:|---:|---:|---:|
| `10k` | `10,000` | `1.03 MB` | **`0.008`** | `3.658` (`1.648`) | `4.332` (`2.582`) | `1.660` |
| `100k` | `100,000` | `10.53 MB` | **`0.021`** | `3.944` (`1.389`) | `2.420` (`0.775`) | `1.618` |
| `500k` | `500,000` | `53.16 MB` | **`0.076`** | `6.936` (`2.252`) | `2.686` (`0.925`) | `1.604` |
| `1M` | `1,000,000` | `107.38 MB` | **`0.149`** | `4.839` (`1.621`) | `2.736` (`0.984`) | `2.632` |
| **`full_3.48M`** | **`3,475,226`** | **`370.12 MB`** | **`0.479`** | **`4.075` (`2.305`)** | **`3.075` (`1.450`)** | **`5.613`** |

### Full-Dataset (`3,475,226` Rows) Throughput & Architectural Analysis
- **Pandas (`0.479s`, `7.26M` rows/s):** Fastest on a single month (`370 MB` CSV) because C/Cython vectorized CSV parsing (`usecols=5`) and hash-table aggregation incur zero JVM startup or serialization overhead.
- **PySpark RDD (`3.075s` wall-clock / `1.450s` compute, `1.13M` rows/s):** Amortizes ~`1.6s` JVM/SparkSession initialization across 12 local cores; `mapPartitions` + `reduceByKey` performs map-side combining in-memory without writing intermediate splits to disk.
- **PySpark DataFrame (`4.075s` wall-clock / `2.305s` compute, `853k` rows/s):** Catalyst query planning + JVM startup adds ~`1.8s` fixed overhead; on multi-GB Parquet workloads or complex multi-table SQL joins, DataFrames overtake RDDs due to columnar pruning and Tungsten whole-stage codegen.
- **Hadoop Streaming (`5.613s`, `619k` rows/s):** Spawns external Python mapper/combiner/reducer subprocesses across 12 map splits and materializes sorted intermediate data through Hadoop's disk-backed shuffle framework—making it slower than in-memory Spark for a single pass, yet capable of processing arbitrarily large HDFS datasets with bounded RAM.

*(See Figures: `screenshots/phase3/01_execution_time_scaling.png`, `screenshots/phase3/02_throughput_and_speedup.png`)*

---

## 3.4 Pandas Memory Scaling & Sampling Limits

While Pandas leads wall-clock time on `370 MB`, its peak resident memory (RSS) scales **linearly** with dataset size:

| Slice | Rows | CSV Size | Pandas In-Memory Peak RSS | Pandas Chunked (`250k`) Peak RSS | Chunked Time |
|---|---:|---:|---:|---:|---:|
| `10k` | `10,000` | `1.03 MB` | `101.2 MB` | — | — |
| `100k` | `100,000` | `10.53 MB` | `119.5 MB` | — | — |
| `500k` | `500,000` | `53.16 MB` | `203.6 MB` | `171.0 MB` (`-16%`) | `0.079s` |
| `1M` | `1,000,000` | `107.38 MB` | `299.8 MB` | `187.6 MB` (`-37%`) | `0.153s` |
| **`full_3.48M`** | **`3,475,226`** | **`370.12 MB`** | **`786.0 MB`** | **`235.1 MB` (`-70%`)** | **`0.475s`** |

- **Memory Expansion & Multi-Month Ceiling:** Even when projecting only 5 numeric columns, Pandas consumes **`786 MB` RSS** (`~2.1×` raw CSV size) for 1 month (`~200 MB` per million rows). Loading all 20 columns (including strings/timestamps for EDA) expands RAM usage by `~3.2×`, meaning a **12-month NYC TLC archive (`~41.7M` rows, `~4.4 GB` CSV)** exceeds an **8 GB laptop RAM ceiling** around ~3–4 months and exceeds **16 GB** around ~7–8 months, forcing **sampling**, **chunking**, or **distributed execution** (PySpark / Hadoop).
- **Chunking Trade-off:** Processing in `250k`-row chunks cuts full-month peak RSS by **70.1%** (`786.0 MB` → `235.1 MB`) at identical runtime (`0.475s`), but chunking cannot easily express multi-table joins, window functions, or iterative MLlib pipelines—where PySpark DataFrames shine.

*(See Figure: `screenshots/phase3/03_pandas_memory_and_limits.png`)*

---

## 3.5 Cross-Engine Correctness Verification & Top Pickup Zones

Every engine's output CSV was automatically checked against the Pandas reference across all five input sizes (`outputs/phase3/correctness_verification.json`):
- **Active Pickup Zones:** Exact match at every slice (`170`, `223`, `241`, `247`, `259` zones)
- **Valid Trip Counts:** Exact `0` discrepancy per zone across all `3,253,672` valid trips
- **Monetary & Distance Totals/Averages:** **`$0.000000` maximum absolute difference** across all 259 zones!

### Top 5 Pickup Zones by Verified Total Revenue (January 2025)

| Rank | `PULocationID` | Zone (Borough) | Valid Trips | Total Revenue | Avg Total | Avg Distance | Avg Tip |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | `132` | **JFK Airport** (Queens) | `134,808` | **`$10,900,170.03`** | `$80.86` | `15.61 mi` | `$9.34` |
| 2 | `138` | **LaGuardia Airport** (Queens) | `86,502` | **`$5,781,083.75`** | `$66.83` | `9.62 mi` | `$9.03` |
| 3 | `161` | **Midtown Center** (Manhattan) | `161,409` | **`$3,866,742.45`** | `$23.96` | `2.21 mi` | `$3.03` |
| 4 | `230` | **Times Sq/Theatre District** (Manhattan) | `118,266` | **`$3,173,299.94`** | `$26.83` | `2.83 mi` | `$3.26` |
| 5 | `237` | **Upper East Side South** (Manhattan) | `158,096` | **`$3,143,875.51`** | `$19.89` | `1.68 mi` | `$2.58` |

*Business Insight:* Although **Midtown Center** (`161,409` trips) and **Upper East Side South** (`158,096` trips) lead in trip volume, **JFK Airport** (`$10.90M`, `$80.86` avg) and **LaGuardia Airport** (`$5.78M`, `$66.83` avg) dominate total revenue—together generating **`19.12%` (`$16.68M`)** of all January 2025 Yellow Taxi revenue from just `6.80%` of trips.

*(See Figure: `screenshots/phase3/04_top15_pickup_zones_revenue.png`)*

---

## 3.6 Integration & Reproducibility Checklist (Role C)

Verified automatically via `scripts/phase3/verify_integration.py`:
- **Locked 10k Sample:** `data/sample/yellow_tripdata_2025-01_sample_10k.csv` verified against SHA-256 `004adb99ec044341271ef97336c923c83508624083d8fba50cc7214a19e40182`.
- **`spark.stop()` Audit:** Confirmed present in every PySpark script (`scripts/04_pyspark_cleaning_eda.py`, `scripts/phase3/task_pyspark_rdd.py`, `scripts/phase3/task_pyspark_df.py`).
- **Single-Machine Fair Benchmarking:** All 4 engines executed on the same host across all 5 slices (`logs/phase3/02_unified_benchmarks.log`).
- **Saved Outputs, Logs & Charts:** All CSV/JSON outputs (`outputs/phase3/`), terminal logs (`logs/phase3/`), and 5 PNG charts (`screenshots/phase3/`) generated and verified.

---

## 3.7 Execution on HDFS (full dataset)

The benchmark runs above used Hadoop's local mode on local CSV slices, so that all four engines read from the same disk. To meet the "execute the job using HDFS" requirement, the same `mapper.py` / `combiner.py` / `reducer.py` were also run with HDFS input and output (`scripts/phase3/run_hadoop_streaming_hdfs.py`, log `logs/phase3/03_hadoop_streaming_hdfs.log`, results `outputs/phase3/hdfs_run/`):

- **Setup:** Hadoop 3.3.6 pseudo-distributed HDFS (`hdfs://localhost:9000`, 128 MB blocks, replication 1, JDK 8, Windows 11), MapReduce LocalJobRunner.
- **Input:** `/bigdata_project/raw/csv/yellow_tripdata_2025-01.csv` (388,095,947 B; SHA-256 identical to the Phase 1 export; 3 blocks; fsck HEALTHY). **Output:** `/bigdata_project/outputs/phase3_mr_full/`.

| Job (input in HDFS) | Wall-clock | Map output records | Reduce input records | Reduce shuffle bytes | Zones / trips | Max diff vs Pandas |
|---|---:|---:|---:|---:|---|---:|
| 10k sample, combiner | 3.4 s | 9,393 | — | — | 170 / 9,393 | $0.000000 |
| Full 3.48M, **with combiner** | 20.6 s | 3,253,672 | **747** | **50,509 B** | 259 / 3,253,672 | $0.000000 |
| Full 3.48M, no combiner | 21.6 s | 3,253,672 | 3,253,672 | 90,609,102 B | 259 / 3,253,672 | $0.000000 |

The combiner removes **99.94 %** of shuffle bytes on the full file. The PySpark DataFrame implementation reading the same HDFS file (`logs/phase3/04_pyspark_df_on_hdfs.log`) returned identical totals: 259 zones, 3,253,672 trips, $87,234,133.41. HDFS timings come from a different machine than the benchmark table and should not be compared with it.
