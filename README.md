# Big Data Analytics Final Project — NYC Yellow Taxi (January 2025)

End-to-end big-data pipeline on the **NYC TLC Yellow Taxi Trip Records, January 2025** (3,475,226 trips, 370 MB CSV) and the **Taxi Zone Lookup Table**:
HDFS storage → PySpark cleaning & Spark SQL EDA → Hadoop Streaming MapReduce vs Pandas / PySpark RDD / PySpark DataFrame benchmarks → Spark MLlib.

## Deliverables at a glance

| Requirement | Where |
|---|---|
| Report (PDF, 12 pages) | `docs/BDA_Final_Report.pdf` (source `docs/final_report.md`; team names in `docs/team_members.md`; build with `python scripts/build_report.py`) |
| Phase 1 — problem, questions, dataset URL, Five Vs, HDFS | `scripts/01_*`, `scripts/02_upload_to_hdfs.sh`, `logs/`, `screenshots/0*.png`, `notebooks/phase1_dataset_and_hdfs.ipynb` |
| Phase 2 — PySpark cleaning, Spark SQL EDA, visualisations | `scripts/04_pyspark_cleaning_eda.py`, `notebooks/phase2_cleaning_eda.ipynb`, `outputs/phase2/`, `screenshots/phase2/`, `logs/phase2/` |
| Phase 3 — Hadoop Streaming (`mapper.py`, `combiner.py`, `reducer.py`) vs Pandas / RDD / DataFrame | `scripts/phase3/`, `notebooks/phase3_mapreduce_vs_spark.ipynb`, `outputs/phase3/`, `logs/phase3/` |
| Phase 4 — MLlib (regression + classification, 3 algorithms each) | `scripts/phase4/`, `notebooks/phase4_mllib.ipynb`, `outputs/phase4/`, `logs/phase4/` |
| Insights & recommendations | Report Section 5; per-phase write-ups in `docs/phase*_report_section.md` |
| Executed notebooks, logs, `spark.stop()`, libraries & setup | `notebooks/` (all executed), `logs/`, `requirements.txt`, this README; checked by `scripts/phase3/verify_integration.py` |

**Requirements:** Python 3.11+ with `requirements.txt`; PySpark 4.x needs a full **JDK 17 or 21** (set `JAVA_HOME` or unzip a JDK into `.tools/`, auto-discovered); Hadoop 3.4.x for the HDFS / Hadoop Streaming steps; Chrome or Edge to print the report PDF.

### Run everything (after the dataset download in step 2 below)
```bash
python scripts/04_pyspark_cleaning_eda.py                 # Phase 2 (add --hdfs to read/write HDFS)
python scripts/phase3/run_hadoop_streaming_hdfs.py --upload   # Phase 3 MapReduce on HDFS, full data (Windows: add --wrapper <env .cmd>)
./scripts/phase3/run_hadoop_streaming.sh --hdfs           # same on Linux/macOS (bash runner)
python scripts/phase3/run_benchmarks.py                   # Phase 3 four-engine benchmark
python scripts/phase4/prepare_mllib_dataset.py && python scripts/phase4/train_fare_regression.py && python scripts/phase4/train_tip_classifier.py
python scripts/build_notebooks.py --execute               # Phase 1-3 notebooks (executed)
python scripts/phase4/build_notebook.py --execute         # Phase 4 notebook (executed)
python scripts/build_report.py                            # final PDF report
python scripts/phase3/verify_integration.py --zip         # all checks + submission zip
```
Windows (PowerShell): use `.\.venv\Scripts\python.exe` in place of `python`.

---

## Phase 1 (Team 1)

## Repository Structure

```text
Project/
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── 01_download_and_verify.py     # Checksums, schema/null/anomaly audit, CSV export, 10k sample
│   ├── 02_upload_to_hdfs.sh          # Creates /bigdata_project/* in HDFS, uploads & verifies via fsck
│   ├── 03_generate_screenshots.py    # Renders terminal, HDFS overview & data quality PNGs
│   ├── start_hdfs.sh                 # Starts local Hadoop 3.4.2 NameNode/DataNode/SecondaryNameNode
│   └── stop_hdfs.sh                  # Stops local Hadoop daemons cleanly
├── data/
│   ├── raw/                          # Downloaded Parquet (56.42 MB) & exported CSV (370.12 MB) [gitignored]
│   ├── lookup/taxi_zone_lookup.csv   # Official 265-zone lookup table (12.04 KB)
│   └── sample/yellow_tripdata_2025-01_sample_10k.csv  # Reproducible 10,000-row sample (seed=42)
├── logs/
│   ├── 01_dataset_verification.log   # Full dataset verification & anomaly audit output
│   ├── 02_hdfs_upload_and_verify.log # Full HDFS upload, ls, du, fsck, and wc -l transcript
│   ├── dataset_profile.json          # Machine-readable dataset metrics
│   └── sections/                     # Individual command outputs used for screenshots
├── screenshots/
│   ├── 01_hdfs_jps_and_report.png
│   ├── 02_hdfs_directory_and_sizes.png
│   ├── 03_hdfs_fsck_blocks.png
│   ├── 04_hdfs_storage_overview.png
│   └── 05_phase1_data_quality_profile.png
└── docs/
    ├── phase1a_handoff_notes.md      # Technical schema, audit & HDFS paths for Teams 2–4
    ├── phase1_report_section.md      # Complete Phase 1 (Role A + B) report chapter for Team 5
    └── phase1_team5_bullets.md       # Executive bullet notes, verified numbers & figure captions
```

## Setup & Reproduction

### 1. Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(Or with `uv`: `uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt`)*

### 2. Download, Verify, Convert CSV & Generate 10k Sample
```bash
.venv/bin/python scripts/01_download_and_verify.py --download
```
- Outputs: `data/raw/yellow_tripdata_2025-01.{parquet,csv}`, `data/lookup/taxi_zone_lookup.csv`, `data/sample/yellow_tripdata_2025-01_sample_10k.csv`, `logs/01_dataset_verification.log`, and `logs/dataset_profile.json`.

### 3. Upload to Local HDFS (`Hadoop 3.4.2`, `hdfs://localhost:9000`) & Capture Logs
```bash
./scripts/02_upload_to_hdfs.sh
```
- Automatically ensures `NameNode`, `DataNode`, and `SecondaryNameNode` are running, waits for safemode exit, creates `/bigdata_project/{raw/parquet,raw/csv,lookup,sample,processed,outputs}`, uploads all 4 files, and verifies block health (`hdfs fsck`) and CSV line count (`3,475,227`).
- To start/stop HDFS manually for downstream PySpark or Hadoop Streaming runs:
  ```bash
  ./scripts/start_hdfs.sh   # start daemons & leave running
  ./scripts/stop_hdfs.sh    # stop daemons cleanly
  ```

### 4. Generate Storage & Data Quality Visuals
```bash
.venv/bin/python scripts/03_generate_screenshots.py
```

## Verified Highlights
- **Rows:** `3,475,226` (exceeds `500,000` minimum by `6.95×`)
- **Raw CSV Size:** `370.12 MB` across `3` HDFS blocks (`128 MB` block size; exceeds `200 MB` minimum)
- **Raw Parquet Size:** `56.42 MB` (`6.56×` compression ratio vs CSV)
- **Lookup Join Coverage:** `100.00%` of `PULocationID` and `DOLocationID` match `taxi_zone_lookup.csv` (`265` zones)
- **HDFS Health:** `Status: HEALTHY` (`0` missing blocks, `0` corrupt blocks, `1` Live DataNode)

## Phase 1 Documentation
- [docs/phase1_report_section.md](docs/phase1_report_section.md) — Full Phase 1 report prose (Problem Definition, 6 Analytical Questions, Dataset Audit, Five Vs, HDFS Architecture)
- [docs/phase1_team5_bullets.md](docs/phase1_team5_bullets.md) — Short bullet notes, verified stats cheat-sheet, and figure captions for Team 5
- [docs/phase1a_handoff_notes.md](docs/phase1a_handoff_notes.md) — Technical handoff paths and anomaly rules for Teams 2–4

---

## Phase 2 (Team 2) — PySpark Cleaning, Preprocessing & Spark SQL EDA

`scripts/04_pyspark_cleaning_eda.py` (also run cell by cell in `notebooks/phase2_cleaning_eda.ipynb`):
- **Cleaning (PySpark DataFrames):** keeps & flags the 15.54 % flex-fare null block (median/zero imputation), standardises inconsistent codes, applies 10 domain rules as a single-pass waterfall, removes exact and business-key duplicates, flags (keeps) IQR outliers → **3,241,351 rows (93.27 %)**, written to `data/processed/yellow_tripdata_2025-01_clean.parquet` (or HDFS `/bigdata_project/processed/` with `--hdfs`).
- **Feature engineering & joins:** duration, speed, hour/weekday/time band, tip %, fare per mile, airport / CBD flags, broadcast join to zone names.
- **Spark SQL EDA:** 19 queries (aggregations, filters, joins, window functions, percentiles) answering Q1–Q4 → `outputs/phase2/eda_*.csv`, `outputs/phase2/cleaning_summary.json`.
- **12 figures** in `screenshots/phase2/`; log in `logs/phase2/04_pyspark_cleaning_eda.log`; write-up in `docs/phase2_report_section.md`.

```bash
python scripts/04_pyspark_cleaning_eda.py            # full data (~70 s on 12 cores)
python scripts/04_pyspark_cleaning_eda.py --sample   # 10k sample
```

---

## Phase 3 (Team 3) — MapReduce, Multi-Engine Benchmarks & Integration

All four processing engines execute the **exact same pickup-zone revenue and trip-count aggregation** (Answering **Q5**) across 5 deterministic input sizes (`10k`, `100k`, `500k`, `1M`, `3.48M` rows) with verified `$0.000000` cross-engine discrepancy (`3,253,672` valid trips across `259` active pickup zones, `$87,234,133.41` total revenue).

### Phase 3 Files
- `scripts/phase3/mapper.py`, `combiner.py`, `reducer.py` — Python Hadoop Streaming MapReduce pipeline (`99.80%` shuffle byte reduction via Combiner)
- `scripts/phase3/run_hadoop_streaming.sh` — Runs Hadoop 3.4.2 Streaming on HDFS (`--hdfs`) or local mode (`--local`) and saves logs to `logs/phase3/`
- `scripts/phase3/task_pandas.py` — Pandas implementation (in-memory + `--chunksize` memory-limit mode)
- `scripts/phase3/task_pyspark_rdd.py` — PySpark RDD implementation (`mapPartitions` + `reduceByKey`, calls `spark.stop()`)
- `scripts/phase3/task_pyspark_df.py` — PySpark DataFrame implementation (Catalyst/Tungsten, calls `spark.stop()`)
- `scripts/phase3/run_benchmarks.py` — Unified single-machine benchmark, correctness verifier, and chart generator
- `scripts/phase3/verify_integration.py` — Team 3C integration audit (`spark.stop()`, 10k checksum, outputs, logs, charts, `--zip` submission packager)
- `docs/phase3_report_section.md` & `docs/phase3_team5_bullets.md` — Report-ready Phase 3 chapter & Team 5 bullet summary
- `outputs/phase3/` — Standardized CSV/JSON results, `benchmark_results.csv`, `correctness_verification.json`, `pickup_zone_revenue_enriched.csv`
- `screenshots/phase3/` — 5 comparison & scaling charts (`01..05_*.png`)

### Reproduce Phase 3
```bash
# 1. Run Hadoop Streaming on HDFS (requires HDFS running via ./scripts/start_hdfs.sh)
./scripts/phase3/run_hadoop_streaming.sh --hdfs --python .venv/bin/python

# 2. Run unified 4-engine multi-size benchmarks + correctness verification + charts
.venv/bin/python scripts/phase3/run_benchmarks.py --hadoop-mode local

# 3. Verify all integration gates & build submission zip
.venv/bin/python scripts/phase3/verify_integration.py --zip
```

---

## Phase 4 (Team 4) — Advanced Analytics: Machine Learning with PySpark MLlib

Track: **MLlib**. Two tasks on the cleaned January 2025 data (3,232,635 trips): **fare regression** (Q6) and **generous-tip classification** (Q3), each comparing 3 algorithms on one identical 80/20 split with leakage guards.

| Task | Best model | Key result |
|---|---|---|
| Fare regression | Random Forest | RMSE $4.41, R² 0.953 (Linear Reg. $5.22, GBT $4.43, mean baseline $20.27) |
| Tip classification | GBT | AUC-ROC 0.627, accuracy 78.1% vs 76.5% majority baseline (weak: tipping is not explained by trip features) |

### Phase 4 Files
- `scripts/phase4/spark_utils.py` — Spark/JDK discovery, portable Parquet write, leakage assertion
- `scripts/phase4/prepare_mllib_dataset.py` — distributed cleaning waterfall, broadcast zone joins, feature engineering (`--sample` / `--hdfs` / `--download-if-missing`)
- `scripts/phase4/train_fare_regression.py` — Imputer/StringIndexer/OHE/Assembler/Scaler pipeline; LinearRegression (tuned), RandomForest, GBT; subgroup analysis; scaling curve
- `scripts/phase4/train_tip_classifier.py` — LogisticRegression (tuned), RandomForest, GBT classifiers (AUC-ROC/PR, F1, confusion matrix)
- `scripts/phase4/generate_charts.py`, `scripts/phase4/build_notebook.py` — charts and executed notebook `notebooks/phase4_mllib.ipynb`
- `outputs/phase4/`, `logs/phase4/`, `screenshots/phase4/`, `docs/phase4_report_section.md`, `docs/phase4_team5_bullets.md`

### Reproduce Phase 4
PySpark 4.x needs a **full JDK 17/21 with `jdk.incubator.vector`** (e.g. Temurin 21). Either set `JAVA_HOME` or unzip a JDK into `.tools/` (auto-discovered).
```bash
python scripts/phase4/prepare_mllib_dataset.py --download-if-missing
python scripts/phase4/train_fare_regression.py
python scripts/phase4/train_tip_classifier.py
python scripts/phase4/generate_charts.py
python scripts/phase4/build_notebook.py --execute
python scripts/phase3/verify_integration.py        # all-phase integration check
```
Windows (PowerShell): use `.\.venv\Scripts\python.exe` in place of `python`.
