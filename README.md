# Big Data Analytics Final Project — Phase 1

Complete Phase 1 deliverables for **Team 1 (Roles A & B)**: dataset acquisition, data quality verification, local HDFS storage setup, terminal execution logs, storage & veracity screenshots, problem definition, analytical questions, Five Vs analysis, and downstream handoff package using **NYC TLC Yellow Taxi Trip Records (January 2025)** and the **NYC Taxi Zone Lookup Table**.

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
