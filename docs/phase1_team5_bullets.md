# Phase 1 (Team 1: Role A + Role B) — Bullet Notes & Figure Guide for Team 5

Copy-paste summary for **Team 5 (Final Report & Insights)** per Quick Rule #3 (*"Send short bullet notes + plots for your own section"*). For full prose ready for the report, see `docs/phase1_report_section.md`.

---

## Key Verified Numbers Cheat-Sheet (Use Consistently Across Report)
- **Dataset:** NYC TLC Yellow Taxi Trip Records (January 2025) + Official NYC Taxi Zone Lookup Table
- **Landing Page:** `https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page`
- **Direct Parquet URL:** `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet`
- **Direct Lookup URL:** `https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv`
- **Rows & Columns:** `3,475,226` trip rows (`>= 500k` **PASS**, `6.95×` min) × `20` columns; `265` taxi zones (`7` boroughs)
- **File Sizes:** `370.12 MB` CSV (`388,095,947` B, `>= 200 MB` **PASS**) vs. `56.42 MB` Parquet (`59,158,238` B, `6.56×` smaller); `10k` uniform random sample = `1,059.49 KB` (`seed=42`)
- **HDFS Setup:** Hadoop `3.4.2`, `hdfs://localhost:9000`, `dfs.replication=1`, `dfs.blocksize=128 MB`, `1` Live DataNode (`127.0.0.1:9866`)
- **HDFS Health (`fsck`):** `Status: HEALTHY`, `4` files, `8` dirs, `6` total blocks (`3` blocks for CSV, `1` each for Parquet/sample/lookup), `448,351,437` B total, `0` corrupt/missing blocks, HDFS CSV `wc -l = 3,475,227`

---

## Short Bullet Notes by Sub-Section

### Problem Definition & Significance (Role B)
- **Context:** Urban taxi telemetry in NYC (`~112,104` trips/day in Jan 2025) requires scalable analytics to evaluate demand, tipping drivers, fare predictability, and the **Jan 5, 2025** launch of the Manhattan CBD Congestion Relief Zone surcharge (`cbd_congestion_fee = $0.75`, impacting `64.64%` of Jan 2025 rides).
- **Challenge:** Single-node tools struggle as monthly multi-million-row files scale across months/years, while raw records contain significant noise (`15.54%` structural nulls, negative reversal fares, zero/extreme GPS distances) that skews raw statistics.
- **Solution:** End-to-end distributed pipeline using **HDFS** for multi-block storage, **PySpark DataFrames/SQL** for cleaning and EDA, **Hadoop Streaming + PySpark** for performance benchmarking, and **PySpark MLlib** for predictive modeling.

### 6 Analytical Questions (for Introduction, Phase 1 & Section 3 Answers)
1. **Q1:** How do trip volumes, distances, and revenues vary across NYC boroughs, joined taxi zones, hours of day, and weekdays vs. weekends?
2. **Q2:** What share of Jan 2025 trips incurred `cbd_congestion_fee`, and how did trip counts, total costs, and top corridors shift around the Jan 5 rollout?
3. **Q3:** How do payment types (`70.34%` Credit Card, `15.54%` Flex Fare, `11.23%` Cash), distance, time, and airport pickups affect tip amounts and tip percentages?
4. **Q4:** How prevalent are nulls and anomalies in raw TLC data, and how much do they distort aggregate metrics before vs. after PySpark cleaning?
5. **Q5:** How do Pandas, Hadoop Streaming MapReduce, PySpark RDDs, and PySpark DataFrames compare in correctness, runtime, and scalability on the same zone-revenue aggregation task?
6. **Q6:** How accurately can PySpark MLlib models predict trip total fare (or tipping outcomes) on an identical train/test split?

### Five Vs Summary Bullets (Role B)
- **Volume:** `3,475,226` rows, `370.12 MB` CSV (`3` HDFS blocks) / `56.42 MB` Parquet (`1` block); 1 month of multi-year archive.
- **Velocity:** `~112,104` trips/day (`~4,671` trips/hr) capturing live policy rollout (`cbd_congestion_fee` active from `2025-01-04 21:58:34`).
- **Variety:** Microsecond timestamps, monetary/spatial doubles, vendor/payment categoricals, and relational 265-zone lookup CSV (`100.00%` ID match).
- **Veracity:** `0` exact duplicates, but `540,149` (`15.54%`) co-occurring nulls on 5 columns (exact match with `payment_type=0`), `145,516` (`4.19%`) `fare_amount <= 0`, `90,893` (`2.62%`) `trip_distance <= 0`, `162` distances `>100` mi (max `276,423.57` mi distorting mean to `5.86` vs median `1.67` mi), and `124` reversed timestamps.
- **Value:** Quantifies `+$0.75` CBD fee impact (`2,246,495` trips), airport/borough revenue patterns, tipping behavior, and ML fare prediction.

---

## Figures & Captions Ready for Report Inclusion

| Figure File | Recommended Report Section | Suggested Caption |
|---|---|---|
| `screenshots/01_hdfs_jps_and_report.png` | Phase 1 — HDFS Setup | *Figure 1.1: Active Hadoop 3.4.2 JVM daemons (`jps`) and HDFS cluster capacity report (`hdfs dfsadmin -report`) showing 1 Live DataNode and Safe Mode OFF.* |
| `screenshots/02_hdfs_directory_and_sizes.png` | Phase 1 — HDFS Structure | *Figure 1.2: HDFS `/bigdata_project` directory hierarchy, storage sizes (`370.1 M` CSV, `56.4 M` Parquet), sample record previews, and exact HDFS line count (`3,475,227`).* |
| `screenshots/03_hdfs_fsck_blocks.png` | Phase 1 — Block Verification | *Figure 1.3: HDFS filesystem check (`hdfs fsck -files -blocks -locations`) confirming `HEALTHY` status, 3 blocks for the 370.12 MB CSV, and 0 corrupt/missing blocks.* |
| `screenshots/04_hdfs_storage_overview.png` | Phase 1 — Storage Profile | *Figure 1.4: HDFS file size comparison against the 200 MB threshold (highlighting `6.56×` Parquet compression) and 128 MB block allocation across uploaded files.* |
| `screenshots/05_phase1_data_quality_profile.png` | Phase 1 — Dataset Audit & Veracity | *Figure 1.5: Pre-cleaning schema completeness (540,149 co-occurring nulls tied to `payment_type = 0`) and data veracity anomaly counts across 3,475,226 raw trips.* |
