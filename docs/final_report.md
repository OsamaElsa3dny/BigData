<div class="title-page" markdown="1">

<p class="course">Big Data Analytics — Final Project</p>

# Urban Mobility at Scale: A Distributed Analytics Pipeline for NYC Yellow Taxi Trips (January 2025)

<p class="subtitle">HDFS · PySpark DataFrames &amp; Spark SQL · Hadoop Streaming MapReduce · Spark MLlib</p>

<div class="team" markdown="1">

**Team members**

TEAM_MEMBERS_PLACEHOLDER

</div>

<p class="date">Submission date: 14 December 2026</p>

<div class="abstract" markdown="1">

**Abstract.** We built an end-to-end big-data pipeline on the NYC TLC Yellow Taxi Trip Records for January 2025: 3,475,226 trips, 370 MB as CSV, joined to the 265-zone lookup table. The raw files were stored in HDFS (Hadoop 3.4.2, 128 MB blocks). They were cleaned and explored with PySpark DataFrames and Spark SQL, and one zone-revenue task was implemented in Pandas, Hadoop Streaming MapReduce, PySpark RDDs and PySpark DataFrames and benchmarked at five input sizes. Two prediction problems were then modelled with Spark MLlib. Cleaning removed 6.7 % of records and corrected the raw mean trip distance from 5.86 to 3.17 miles. Airports produce 19 % of revenue from 7 % of trips, and weekday taxi trips average under 10 mph from 9 am to 6 pm. The new CBD congestion fee reached 73.6 % of trips from 5 January without reducing demand. All four engines returned identical results ($0.000000 maximum difference); on one month of data Pandas was fastest, while Spark's fixed overhead was amortised as input grew and the Hadoop combiner cut shuffle volume by 99.9 % on HDFS. A Random Forest predicts the trip total with RMSE $4.41 (R² 0.953) without using any fare component, but whether a rider tips generously is barely predictable (AUC 0.63). We close with six insights and four recommendations for fleet operators and city regulators.

</div>
</div>

## 1. Problem Definition, Dataset Profile & HDFS Storage

### 1.1 Problem and significance
New York's yellow taxis complete about 105,000 trips per day across five boroughs and 265 taxi zones. On **5 January 2025** a Manhattan Central Business District (CBD) congestion charge of $0.75 per taxi trip was introduced. Regulators and fleet operators need reliable answers to four practical questions: where and when demand and revenue concentrate, what the new fee did, what drives tipping (a large share of driver income), and how well trip prices can be predicted. The raw trip feed is large and noisy, with negative fares, GPS distances of 276,000 miles and trips that end before they start. A naive single-machine analysis would therefore be both slow at multi-month scale and biased. The project builds a reproducible distributed pipeline that addresses both problems.

### 1.2 Analytical questions

| # | Question | Phase |
|---|---|---|
| Q1 | How do trip volume, distance and revenue vary by borough, zone, hour and weekday vs weekend? | 2 |
| Q2 | What share of trips paid the new CBD fee, and how did demand and rider cost change around 5 January? | 2 |
| Q3 | How do payment type, distance, time and airport trips relate to tipping? | 2, 4 |
| Q4 | How prevalent are invalid records and how much do they bias aggregate metrics? | 1, 2 |
| Q5 | How do Pandas, Hadoop MapReduce, PySpark RDDs and DataFrames compare in correctness, speed and scalability on the same task? | 3 |
| Q6 | How accurately can MLlib models predict the trip total (and generous tipping)? | 4 |

### 1.3 Dataset
* **Name:** NYC Taxi & Limousine Commission — *Yellow Taxi Trip Records*, January 2025, plus the *Taxi Zone Lookup Table*.
* **URLs:** https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page — files: `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet` and `https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv`.
* **Size:** 3,475,226 rows × 20 columns (6.95× the 500k minimum); **370.12 MB** as CSV (above the 200 MB minimum), 56.42 MB as Parquet.
* **Schema:** pickup/drop-off timestamps, distance, pickup/drop-off zone IDs, rate code, payment type, passenger count and nine monetary columns (fare, extra, MTA tax, tip, tolls, improvement surcharge, congestion surcharge, airport fee, **CBD congestion fee**) summing to `total_amount`.
* **Quality (Q4):** 540,149 rows (15.54 %) have nulls in five columns, exactly the `payment_type = 0` "flex fare" group. 145,516 rows (4.2 %) have fare ≤ 0 (minimum −$900), 90,893 (2.6 %) have zero distance, 124 end before they start, and 22 lie outside January. There are no exact duplicates.

### 1.4 The Five Vs

| V | Evidence in this dataset | Implication |
|---|---|---|
| **Volume** | 3.48 M rows / 370 MB for **one** month; the yearly archive is ~40 M rows / > 4 GB | Multi-block HDFS storage; Pandas memory grows linearly (786 MB for one month, 5 columns) |
| **Velocity** | ~112,000 trips/day (~4,700/h); policy changes mid-month (CBD fee from 5 Jan) | Time-series and before/after analysis; a natural streaming source |
| **Variety** | Timestamps, continuous money/distance, categorical codes, plus a relational zone table | Schema-aware Parquet, joins, mixed feature encoding for MLlib |
| **Veracity** | 15.5 % structural nulls, negative fares, 276,424-mile distance, reversed timestamps | Raw mean distance (5.86 mi) is 3.5× the median; cleaning is mandatory |
| **Value** | Pricing-policy evaluation, revenue hot-spots, dispatch planning, fare estimation | Insights and recommendations in Section 5 |

### 1.5 HDFS storage structure
The data was stored on a pseudo-distributed **Hadoop 3.4.2** cluster (`hdfs://localhost:9000`, block size 128 MB, replication 1). CSV is kept for Hadoop Streaming (line-oriented text) and Parquet for Spark (columnar, 6.6× smaller):

```
/bigdata_project/
├── raw/parquet/yellow_tripdata_2025-01.parquet   56.4 MB   1 block   -> PySpark
├── raw/csv/yellow_tripdata_2025-01.csv          370.1 MB   3 blocks  -> Hadoop Streaming
├── lookup/taxi_zone_lookup.csv                   12.0 KB   1 block   -> joins
├── sample/yellow_tripdata_2025-01_sample_10k.csv  1.0 MB   1 block   -> development
├── processed/   (cleaned Parquet, Phase 2 / 4)
└── outputs/     (MapReduce and Spark results)
```
`hdfs fsck /bigdata_project` reported **HEALTHY**: 6 blocks, 0 missing, 0 corrupt. `hdfs dfs -cat … | wc -l` returned 3,475,227 lines (header + every row).

<div class="fig1"><img src="../screenshots/04_hdfs_storage_overview.png"></div>
<p class="cap">Figure 1 — HDFS file sizes against the 200 MB threshold (Parquet is 6.6× smaller than CSV) and 128 MB block allocation per file.</p>
<div class="fig1"><img src="../screenshots/05_phase1_data_quality_profile.png"></div>
<p class="cap">Figure 2 — Pre-cleaning missing-value profile (540,149 co-occurring nulls tied to payment_type = 0) and anomaly counts in the raw data.</p>

## 2. Data Cleaning, Preprocessing & Exploratory Analysis

### 2.1 Cleaning with PySpark DataFrames
All cleaning runs in PySpark (`scripts/04_pyspark_cleaning_eda.py`; `notebooks/phase2_cleaning_eda.ipynb`).
* **Missing values:** the 540k-row null block is a whole payment category, not random noise. Dropping it would understate demand by 15 %, so the rows are kept and flagged (`is_flex_fare`). Passenger count is imputed with the median (1) and missing surcharges with 0.
* **Inconsistencies:** `store_and_fwd_flag` is standardised (null → `U`), rate code 99 → standard, and types are unified.
* **Invalid records:** ten domain rules are evaluated in a single distributed pass as a waterfall (Figure 2, left).
* **Duplicates:** 0 exact duplicates; 1 business-key duplicate.
* **Outliers:** impossible values were removed by the domain caps. Statistical outliers (Tukey 1.5×IQR: 12.3 % of distances, 9.4 % of fares) are flagged but kept, because they are genuine airport and outer-borough trips.

The result is **3,241,351 rows (93.27 % retained)**. The raw mean distance was inflated 85 % by GPS errors (5.86 → 3.17 mi), while the raw mean fare and total were biased *down* by reversal records ($25.61 → $26.77 total). Medians hardly change, so the anomalies sit in the tails (Q4).

**Feature engineering:** duration, speed, pickup date/hour/weekday, weekend flag, time band, tip %, fare per mile, distance bucket, airport flag, CBD-charged and post-5-January flags. Pickup and drop-off borough and zone names come from a **broadcast join** with the lookup table. Cleaned data is written as Parquet to `processed/`.

<div class="fig1"><img src="../screenshots/phase2/01_cleaning_waterfall_and_before_after.png"></div>
<p class="cap">Figure 3 — Rows removed per cleaning rule (each row counted once, against the first rule it fails) and means before vs after cleaning.</p>

### 2.2 Exploratory analysis with Spark SQL
The EDA uses Spark SQL aggregations, filters, joins (zone lookup; pickups vs drop-offs per zone), window functions (`RANK() OVER (PARTITION BY borough)`, 7-day rolling mean, share-of-total) and approximate percentiles. Distributions are strongly right-skewed (skewness: distance 3.1, fare 3.6, tip 4.8). Distance correlates 0.95 with fare and 0.80 with duration.

**Q1 — Where and when.** Manhattan generates 89.5 % of pickups but only 76.0 % of revenue. Queens, with JFK and LaGuardia, has 8.2 % of trips but **21.4 % of revenue** (mean ticket $69.61 vs $22.74). The two airports are the top revenue zones ($10.82 M and $5.76 M) ahead of Midtown Center ($3.85 M), even though Midtown Center has more trips. 84.8 % of trips stay inside Manhattan; the busiest route is Upper East Side South ↔ North (45,657 trips, ~7 min). Weekday demand peaks at 17–18 h. On weekends, 15 % of trips start between midnight and 3 am, compared with 3.5 % on weekdays. Average weekday speed is only **9.5–10 mph from 9 am to 6 pm**, against 19 mph at 4 am. JFK has 5.4 pickups per drop-off and LaGuardia 2.9, while residential zones such as East Harlem are net sinks (0.4–0.5).

<div class="fig2">
<img src="../screenshots/phase2/04_borough_trips_vs_revenue.png">
<img src="../screenshots/phase2/02_hourly_demand_weekday_weekend.png">
</div>
<div class="fig2">
<img src="../screenshots/phase2/05_top_pickup_zones_revenue.png">
<img src="../screenshots/phase2/10_speed_by_hour.png">
</div>
<p class="cap">Figure 4 — Borough share of trips vs revenue; hourly demand profile; top-15 revenue zones (orange = airports); average speed by hour.</p>

**Q2 — The CBD congestion fee.** From 5 January, **73.6 %** of trips paid the $0.75 fee: 77.9 % of Manhattan pickups, 41.3 % of Queens pickups (airport runs into Manhattan) and 8.2 % in the Bronx. Yellow taxis alone generated **$1.60 M** in CBD fees in January. The highest-fee corridors are short Midtown ↔ Upper East Side hops with more than 98 % incidence. Demand did **not** fall: trips per day rose from 85,242 (1–4 January) to 107,422 (5–31 January), and from 83,485 to 113,926 on matched Thursdays and Fridays. The mean amount paid per trip fell ($28.06 → $26.62) despite the fee, because holiday-week trips were longer (3.59 vs 3.13 mi). The fee itself adds about $0.55 to the average trip. The pre-period is only four holiday days, so this comparison is descriptive, not causal.

<div class="fig1"><img src="../screenshots/phase2/03_daily_trips_cbd_rollout.png"></div>
<div class="fig1"><img src="../screenshots/phase2/07_cbd_fee_impact.png"></div>
<p class="cap">Figure 5 — Daily trips with 7-day mean and the CBD fee start; mean rider cost before vs after and fee incidence by pickup borough.</p>

**Q3 — Payment and tipping.** Card payments make up 74.6 % of trips, flex fare 12.7 % and cash 11.3 %. Tips are recorded only for card payments (94.4 % of card trips vs 0.01 % of cash trips), so "cash riders don't tip" is an artefact of the data, not a behaviour. For card trips the tip percentage falls with distance: the median is 33 % for trips under 1 mile and 22 % for trips over 10 miles. This is consistent with fixed preset tip buttons on small fares. Airport riders tip more dollars ($11.86 vs $3.32) but a lower percentage (21.9 % vs 26.5 %). Tip % peaks in the evening (28 % at 18 h). Card trips starting in Brooklyn (6.1 %) and the Bronx (1.0 %) record far lower tip rates than Manhattan (26.8 %).

<div class="fig1"><img src="../screenshots/phase2/08_payment_and_tipping.png"></div>
<div class="fig2">
<img src="../screenshots/phase2/09_tip_pct_by_hour.png">
<img src="../screenshots/phase2/06_borough_od_heatmap.png">
</div>
<p class="cap">Figure 6 — Payment mix and share of trips with a recorded tip; card tip % by distance and by hour; borough origin–destination matrix (% of all trips).</p>

## 3. Distributed Processing & Performance Evaluation

### 3.1 Shared task
All engines compute the same aggregation (answering Q5): for each **pickup zone**, the number of valid trips and the sums and means of total amount, fare, tip and distance. The same five validity filters are applied everywhere (zone 1–265, 0 < distance ≤ 100, 0 < fare ≤ 500, total > 0, tip ≥ 0). Inputs are identical CSV files of 10k, 100k, 500k, 1M and 3.48M rows.

### 3.2 Hadoop Streaming MapReduce
`mapper.py` parses each CSV line, applies the filters and emits `zone \t 1,total,fare,tip,distance`, with zero-padded keys so Hadoop's text sort is numeric. `combiner.py` pre-sums the associative parts (count and sums) on the map side. `reducer.py` merges the partial sums and computes the means. **Execution on HDFS** (`scripts/phase3/run_hadoop_streaming_hdfs.py`, log `logs/phase3/03_hadoop_streaming_hdfs.log`): the CSV was stored in HDFS at `/bigdata_project/raw/csv/` (3 blocks of 128 MB, fsck HEALTHY), and `hadoop-streaming` read it from HDFS and wrote the result to `/bigdata_project/outputs/` (Hadoop 3.3.6, MapReduce local job runner). The full 3.48M-row job finished in 20.6 s. With the combiner, the 3,253,672 map output records reached the reducer as only 747 records, and shuffle bytes fell from **90.6 MB to 50.5 KB (−99.9 %)** with identical output. Wall-clock time hardly changed on one machine (21.6 s → 20.6 s), because the shuffle never crosses a network. The same PySpark DataFrame task, reading the same HDFS file, returned identical results (`logs/phase3/04_pyspark_df_on_hdfs.log`).

### 3.3 PySpark implementations
* **RDD:** `textFile → mapPartitions(parse+filter) → reduceByKey(tuple sum) → mapValues(means)`. `reduceByKey` combines on the map side, playing the same role as the Hadoop combiner.
* **DataFrame / Spark SQL:** `read.csv → filter → groupBy(PULocationID).agg(count, sum, avg)`, optimised by Catalyst and Tungsten.
* **Pandas:** `read_csv(usecols)` → boolean mask → `groupby().agg()`, plus a 250k-row chunked variant.

### 3.4 Correctness
All four engines produced the same 259 zones and 3,253,672 valid trips on the full data, with **$87,234,133.41** total revenue, and a maximum absolute difference of **$0.000000** at every input size (`outputs/phase3/correctness_verification.json`). The notebook `phase3_mapreduce_vs_spark.ipynb` re-runs all four on the 10k sample and reproduces the saved MapReduce output exactly; the HDFS runs above match the Pandas reference to $0.000000.

### 3.5 Execution time and scalability
The multi-size benchmark below was run with every engine on one 12-core machine reading the same local CSV slices (Hadoop Streaming in local mode, so all four engines read from the same local disk). Times are wall-clock seconds; Spark compute time (excluding session start) is in brackets:

| Input | Rows | CSV | Pandas | Hadoop Streaming | PySpark RDD | PySpark DataFrame |
|---|---:|---:|---:|---:|---:|---:|
| 10k | 10,000 | 1 MB | **0.008** | 1.66 | 4.33 (2.58) | 3.66 (1.65) |
| 100k | 100,000 | 11 MB | **0.021** | 1.62 | 2.42 (0.78) | 3.94 (1.39) |
| 500k | 500,000 | 53 MB | **0.076** | 1.60 | 2.69 (0.93) | 6.94 (2.25) |
| 1M | 1,000,000 | 107 MB | **0.149** | 2.63 | 2.74 (0.98) | 4.84 (1.62) |
| Full | 3,475,226 | 370 MB | **0.479** | 5.61 | 3.08 (1.45) | 4.08 (2.31) |

<div class="fig1"><img src="../screenshots/phase3/01_execution_time_scaling.png"></div>
<div class="fig1"><img src="../screenshots/phase3/03_pandas_memory_and_limits.png"></div>
<p class="cap">Figure 7 — Execution time vs input size for the four engines; Pandas peak memory (in-memory vs chunked) and projected multi-month RAM needs.</p>

**Interpretation.**
* **Pandas** is fastest at this scale because one month fits in RAM and vectorised C code pays no JVM, scheduling or serialisation cost. However, its memory grows linearly (101 MB → 786 MB peak). A 12-month archive would exceed a 16 GB laptop, and chunking reduces memory (−70 %) only for simple aggregations.
* **Spark** has a fixed overhead of about 1.5–2 s (JVM, session, task scheduling). Its run time hardly changes from 10k to 3.48M rows, so throughput grows about 300×: the overhead is amortised and the work is parallel across 12 cores. The RDD version is slightly faster than the DataFrame version here: one simple aggregation with a hand-written tuple reduce gives Catalyst nothing to optimise, while the DataFrame path pays CSV schema inference and query planning.
* **Hadoop Streaming** is slowest on the full file (5.6 s). It starts external Python processes, parses text and writes the sorted shuffle to disk. In exchange it processes arbitrarily large HDFS inputs with bounded memory, and the combiner makes its network traffic tiny.
* **Conclusion:** for a single month on one machine, Pandas wins. As data grows past one machine's memory (multi-month or multi-year), only the distributed engines scale out, and Spark's in-memory model beats disk-based MapReduce for iterative and multi-step work such as Phase 4.
* **Limitation:** all timings come from a single pseudo-distributed node; on a real cluster, network shuffle would favour the combiner and Spark even more.

<div class="fig1"><img src="../screenshots/phase3/05_combiner_ablation_and_correctness.png"></div>
<p class="cap">Figure 8 — Combiner ablation (shuffle bytes and reducer input records, 1M rows) and cross-engine correctness check.</p>

## 4. Advanced Analytics — Machine Learning with Spark MLlib

**Track:** MLlib. Two problems were defined on 3,232,635 cleaned trips (same rules as Phase 2 plus a speed sanity check).

* **Task A — trip total regression (Q6):** predict `total_amount` before the fare is metered.
* **Task B — generous-tip classification (Q3):** predict whether a card-paying rider tips ≥ 20 % of the fare (2,418,553 trips; 76.5 % positive).

**Features & pipeline.** The inputs are distance, duration, speed, passenger count, cyclical hour (sin/cos), weekend, rush-hour, night and post-CBD flags, same-zone, airport and Manhattan flags, plus one-hot encoded borough, service zone, rate code, payment type and vendor: 63 features in total. The pipeline is `Imputer → StringIndexer → OneHotEncoder → VectorAssembler → StandardScaler`, fitted on the 80 % training split only (seed 42, 2,585,567 / 647,068 rows), and every model uses the same split. **Leakage guard:** all nine fare components that add up to `total_amount` are excluded, and an assertion in the code enforces this. Without the guard, R² would trivially be 1.

| Regression model | RMSE | MAE | R² | Within $5 | Train time |
|---|---:|---:|---:|---:|---:|
| Baseline (mean) | $20.27 | $12.69 | 0.000 | 24.6 % | — |
| Linear Regression (ElasticNet, tuned by TrainValidationSplit) | $5.22 | $2.61 | 0.934 | 88.9 % | 15.8 s |
| **Random Forest** (30 trees, depth 10) | **$4.41** | $2.13 | **0.953** | **91.9 %** | 48.0 s |
| GBT (30 iterations, depth 6) | $4.43 | $2.12 | 0.952 | 91.3 % | 62.7 s |

| Tip classifier | AUC-ROC | AUC-PR | Accuracy | Weighted F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 0.500 | — | 76.5 % | — |
| Logistic Regression (tuned) | 0.615 | 0.820 | 78.0 % | 0.700 |
| Random Forest | 0.620 | 0.824 | 78.1 % | 0.699 |
| **GBT** | **0.627** | **0.829** | 78.1 % | 0.700 |

<div class="fig1"><img src="../screenshots/phase4/01_regression_model_comparison.png"></div>
<div class="fig1"><img src="../screenshots/phase4/04_regression_subgroup_error.png"></div>
<p class="cap">Figure 9 — Regression metrics by model (test set) and Random Forest error by segment (corridor, CBD period, payment type).</p>
<div class="fig1 narrow"><img src="../screenshots/phase4/03_regression_feature_importance.png"></div>
<div class="fig1"><img src="../screenshots/phase4/05_mllib_scaling_and_learning_curve.png"></div>
<p class="cap">Figure 10 — Top feature importances (GBT / RF); MLlib training time and test RMSE vs training-set size.</p>
<div class="fig1"><img src="../screenshots/phase4/06_tip_classification_results.png"></div>
<p class="cap">Figure 11 — Generous-tip classifiers vs the majority baseline, ROC curves and confusion matrix of the best model.</p>

**Interpretation.**
* All regression models remove at least 74 % of the baseline error, and train and test error are almost equal (RF 4.39 vs 4.41), so the models do not overfit.
* The tree ensembles beat linear regression by 15.5 % RMSE because airport flat fares, rate codes and distance × duration interactions are non-linear.
* Distance is by far the most important feature (GBT importance 0.71), followed by duration.
* Errors are concentrated on **airport trips** (RMSE $10.06, 61 % within $5, vs $3.24 and 95 % in Manhattan), whose price depends on tolls and flat fares not visible before the trip.
* Trips after the CBD launch are predicted better than holiday-week trips ($4.28 vs $5.42).
* Tip classification is a valid **negative result**. All models barely beat the majority class (78.1 % vs 76.5 %), with AUC of about 0.63. Generous tipping is mostly not explained by trip characteristics, and better predictors (rider history, tip-screen defaults) are not in the data.
* Scalability: linear regression stops improving after 100k rows. GBT keeps improving with more data (RMSE −20 % from 10k to 2.6M rows) at near-linear training time, which is where distributed training pays off.

## 5. Insights, Recommendations, Limitations & Conclusion

### 5.1 Answers to the analytical questions

| Q | Evidence-based answer |
|---|---|
| Q1 | Demand is overwhelmingly Manhattan (89.5 % of pickups; 84.8 % of trips stay inside Manhattan), peaks at 17–18 h on weekdays and after midnight on weekends; revenue is skewed to airports (JFK + LGA = 19 % of revenue from 7 % of trips). |
| Q2 | 73.6 % of trips paid the $0.75 CBD fee from 5 January ($1.60 M in the month); daily trips rose afterwards and the mean amount per trip fell, because the mix of trips changed — no sign of fee-driven demand loss in January. |
| Q3 | Tips are only observable for card trips (94 % tip). Tip % is highest on short trips (median 33 %) and in the evening, lower on airport trips, and very low in Brooklyn and the Bronx. Trip features predict generous tipping only weakly (AUC 0.63). |
| Q4 | 6.7 % of rows were invalid; they inflated the mean distance by 85 % and depressed the mean fare and total. Medians were robust. The 15.5 % null block is a payment category and must not be dropped. |
| Q5 | All engines agree to the cent. Pandas is fastest on one month in memory; Spark amortises a ~2 s overhead and scales; Hadoop Streaming is slowest but memory-bounded, and its combiner removes 99.8–99.9 % of shuffle. The MapReduce job was executed on HDFS with the full data. |
| Q6 | Random Forest predicts the trip total within $4.41 RMSE (R² 0.953; 92 % within $5) without using any fare component; airport trips are the weak spot. |

### 5.2 Key insights
1. **Airports are the revenue engine.** JFK and LaGuardia produce 19 % of revenue from 7 % of trips (mean ticket $81 and $67 vs $23 in Manhattan). JFK also has 5.4 pickups per drop-off, so the airport supply chain (taxi holding lots) drives a large share of driver income.
2. **Traffic, not demand, limits Manhattan throughput.** Weekday speeds stay at 9.5–10 mph for the whole 9 am–6 pm period, so each cab-hour delivers fewer miles exactly when demand is highest.
3. **The CBD fee is a broad, small surcharge, not a demand shock.** It applies to three quarters of trips, but trip volume kept growing after 5 January. The short intra-Manhattan hops with > 98 % fee incidence are where riders notice it most, relative to fare.
4. **Data quality changes conclusions.** Raw averages overstate trip length by 85 %, and the 15.5 % null block is a real payment category. Cleaning rules and imputation choices must be documented and kept stable for any reporting.
5. **Recorded tipping reflects payment technology.** Cash tips are invisible, and short card fares get the highest percentages (consistent with preset tip buttons). Tip generosity cannot be predicted well from the trip itself.
6. **Engine choice depends on scale, not fashion.** For one month, Pandas is 6–12× faster than the distributed engines. Spark's advantage appears once data exceeds memory or the workflow is iterative (MLlib), and Hadoop's combiner shows why map-side aggregation matters for network-bound clusters.

### 5.3 Recommendations
1. **Fleet operators — rebalance toward airports and away from sinks.** Use the zone flow-imbalance table to route empty cabs from net-sink residential zones (East Harlem, Clinton West) to JFK, LaGuardia and Penn Station (net outflow 108k, 56k and 43k trips in January).
2. **Regulator (TLC/MTA) — monitor the CBD fee with a weekday-matched, multi-month dashboard.** January shows no demand loss, but the pre-period is too short and festive for causal claims. Extend the same Spark pipeline to February–June 2025 and compare against 2024 to measure real elasticity, especially on short Midtown trips.
3. **Upfront pricing — deploy the Random Forest fare model with an airport-specific add-on.** It is accurate within $5 for 92 % of trips. Add toll and flat-fare features for the JFK/LGA/EWR segment (current RMSE $10) before using it for rider quotes, and use large residuals to flag possible meter fraud or data errors.
4. **Data governance — fix the data at the source.** Ask vendors to populate the five null fields for flex-fare trips, capture cash tips, and reject records with negative durations or impossible distances at ingestion. Keep the documented cleaning waterfall as the standard pre-processing step.

### 5.4 Limitations
* One month of one city. Seasonality, weather and events are not covered, and the four-day pre-CBD window is a holiday period, so the policy analysis is descriptive, not causal.
* Everything ran on a single node (pseudo-distributed HDFS, MapReduce local job runner, Spark local[*]), so absolute timings would differ on a multi-node cluster. The multi-size benchmark and the HDFS MapReduce run were done on different machines; their timings should not be compared with each other.
* Cash tips are not recorded, which biases all tipping analysis toward card riders.
* The ML models use one train/test split without cross-validation (tuning used a validation split). Airport fares and tipping lack important explanatory variables.

### 5.5 Conclusion
The project delivered a complete, reproducible pipeline: HDFS storage, PySpark cleaning and Spark SQL exploration, a four-engine correctness and performance study, and Spark MLlib models. It produced evidence-based answers to all six questions. Its two main lessons are that careful distributed cleaning is a prerequisite for trustworthy taxi analytics, and that the right engine depends on data size: Pandas for one month in memory, Spark once the data or the workflow outgrows a single machine.

### Appendix — Reproducibility
Code, executed notebooks, logs and outputs are in the submitted folder. See `README.md` for the setup and run commands, and `requirements.txt` for the Python libraries (PySpark 4.3.0 with JDK 17/21, Hadoop 3.4.2).

| Phase | Scripts | Notebook | Logs |
|---|---|---|---|
| 1 | `scripts/01_download_and_verify.py`, `02_upload_to_hdfs.sh` | `phase1_dataset_and_hdfs.ipynb` | `logs/01_*.log`, `logs/02_*.log` |
| 2 | `scripts/04_pyspark_cleaning_eda.py` | `phase2_cleaning_eda.ipynb` | `logs/phase2/` |
| 3 | `scripts/phase3/mapper.py`, `combiner.py`, `reducer.py`, `run_hadoop_streaming_hdfs.py`, `run_hadoop_streaming.sh`, `task_*.py`, `run_benchmarks.py` | `phase3_mapreduce_vs_spark.ipynb` | `logs/phase3/` |
| 4 | `scripts/phase4/*.py` | `phase4_mllib.ipynb` | `logs/phase4/` |
