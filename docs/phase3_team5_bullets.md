# Phase 3 (Team 3) — Verified Bullet Notes & Figure Captions for Team 5

## Verified Key Numbers Cheat-Sheet
- **Shared Benchmark Task:** Pickup-zone (`PULocationID`) revenue & trip-count aggregation with 5 identical validity filters (`PULocationID ∈ [1,265]`, `0 < trip_distance ≤ 100`, `0 < fare_amount ≤ 500`, `total_amount > 0`, `tip_amount ≥ 0`).
- **Full Dataset Result (`3,475,226` raw rows / `370.12 MB` CSV):** **`3,253,672` valid trips** across **`259` active pickup zones**, **`$87,234,133.41`** total revenue.
- **Cross-Engine Verification:** **100% PASS** across all 5 slices (`10k`, `100k`, `500k`, `1M`, `3.48M`) — exact `trip_count` match per zone and **`$0.000000` max revenue discrepancy** between Pandas, Hadoop Streaming, PySpark RDD, and PySpark DataFrame.
- **Full-Dataset Runtime (12-core macOS arm64, single machine):**
  - Pandas (in-memory): **`0.479s`** (`7.26M` rows/s, `786.0 MB` peak RSS)
  - Pandas (chunked `250k`): **`0.475s`** (`235.1 MB` peak RSS — **70.1% lower RAM**)
  - PySpark RDD (`reduceByKey`): **`3.075s`** wall-clock (**`1.450s`** compute-only)
  - PySpark DataFrame (Catalyst): **`4.075s`** wall-clock (**`2.305s`** compute-only)
  - Hadoop Streaming (Python MR + Combiner): **`5.613s`** across 12 map splits
- **Hadoop Combiner Impact:**
  - On `1M` rows: reduced shuffle bytes from **`25.50 MB` → `50.92 KB`** (**`512.9×` / `99.81%` reduction**) and reducer input records from **`965,363` → `922`** (**`99.90%` reduction**).
  - On full `3.48M` rows: reduced `3,253,672` map output records (`80.21 MB`) to **`2,858` combiner output records** (`165.31 KB` shuffle — **`99.80%` reduction**).
- **Top Revenue Zones:** #1 **JFK Airport** (`$10.90M`, `134,808` trips, `$80.86` avg), #2 **LaGuardia Airport** (`$5.78M`, `86,502` trips, `$66.83` avg), #3 **Midtown Center** (`$3.87M`, `161,409` trips, `$23.96` avg).

## Figure Captions (`screenshots/phase3/`)
1. `01_execution_time_scaling.png` — *Wall-clock execution time (linear and log scales) across Pandas, PySpark DataFrames, PySpark RDDs, and Hadoop Streaming from 10k to 3.48M rows, showing JVM startup amortization.*
2. `02_throughput_and_speedup.png` — *Processing throughput (thousands of rows/sec) across input sizes and full 3.48M-row runtime comparison across all four engines.*
3. `03_pandas_memory_and_limits.png` — *Pandas in-memory vs. 250k-chunked peak RSS scaling and multi-month RAM projection illustrating single-node memory ceilings.*
4. `04_top15_pickup_zones_revenue.png` — *Top 15 NYC Yellow Taxi pickup zones by verified total revenue (January 2025), highlighting airport vs. Midtown revenue concentration.*
5. `05_combiner_ablation_and_correctness.png` — *Hadoop Streaming combiner ablation and cross-engine numerical equivalence verification table (`$0.000000` max discrepancy).*
