# Phase 2 — Distributed Data Processing & Exploratory Data Analysis

> All numbers come from `outputs/phase2/` and `logs/phase2/04_pyspark_cleaning_eda.log`, produced by `scripts/04_pyspark_cleaning_eda.py` (PySpark 4.3.0, local[*], full January 2025 file). The same steps run cell by cell in `notebooks/phase2_cleaning_eda.ipynb`.

---

## 2.1 Cleaning & Preprocessing (PySpark DataFrames)

| Problem | Treatment |
|---|---|
| **Missing values** — 540,149 rows (15.54 %) have nulls in `passenger_count`, `RatecodeID`, `store_and_fwd_flag`, `congestion_surcharge`, `Airport_fee` | Exactly the `payment_type = 0` (flex fare) group, so the rows are **kept** and flagged `is_flex_fare`. `passenger_count` null/0 → median 1; surcharges → 0; RatecodeID null/99 → 1 (standard). |
| **Inconsistencies** | `store_and_fwd_flag` trimmed and upper-cased, null → `U`; types unified (CSV vs Parquet); timestamps kept as NYC wall-clock (session time zone fixed). |
| **Invalid records** | 10 domain rules applied as a single-pass waterfall (each row is charged to the first rule it fails). |
| **Duplicates** | Exact duplicates (0) and business-key duplicates (vendor + both timestamps + both zones + amount): 1. |
| **Outliers** | Impossible values removed by the domain caps; the remaining statistical outliers (Tukey 1.5×IQR) are **flagged, not removed**, because long airport trips are genuine. |

**Cleaning waterfall (3,475,226 → 3,241,351 rows, 93.27 % retained):**

| Rule (keep condition) | Rows removed |
|---|---:|
| Pickup inside January 2025 | 22 |
| Duration 1–180 min | 41,488 |
| Distance in (0, 100] mi | 64,507 |
| Fare in (0, 500] $ | 127,553 |
| No negative tip / surcharge / toll / CBD fee | 101 |
| Total amount > 0 | 14 |
| Speed ≤ 80 mph | 181 |
| Passengers ≤ 6 | 8 |
| Exact / business-key duplicates | 0 / 1 |

**Effect of cleaning (Q4):**

| Metric | Raw mean (median) | Cleaned mean (median) | Raw extreme |
|---|---|---|---|
| Trip distance | 5.86 mi (1.67) | **3.17 mi** (1.70) | max 276,423.57 mi |
| Fare amount | $17.08 ($12.12) | $17.91 ($12.80) | min −$900, max $863,372 |
| Total amount | $25.61 ($19.95) | $26.77 ($20.35) | min −$901 |
| Duration | 15.0 min (11.7) | 14.7 min (11.7) | min −51,472 min |

The raw mean distance is inflated **85 %** by a handful of GPS errors. Raw means of fare and total are biased *downwards* by reversal (negative) records. Medians barely move, which shows the anomalies sit in the tails.

**IQR outliers flagged (kept):** distance > 6.35 mi: 12.3 % of trips; fare > $36.60: 9.4 %; duration > 34.8 min: 5.6 %; tip > $10: 5.2 %. These are mostly airport and outer-borough trips.

**Feature engineering:** `duration_min`, `speed_mph`, `pickup_date/hour/day`, `is_weekend`, `time_band` (AM peak / PM peak / night / off-peak), `tip_pct`, `fare_per_mile`, `distance_bucket`, `is_airport` (JFK/LGA/EWR at either end), `cbd_charged`, `post_cbd` (pickup ≥ Jan 5), plus pickup/dropoff borough and zone names from a **broadcast join** with the 265-row zone lookup. The cleaned data is saved as Parquet (`data/processed/yellow_tripdata_2025-01_clean.parquet`; `/bigdata_project/processed/` with `--hdfs`).

## 2.2 Statistical Profile

* Distributions are strongly right-skewed: skewness of distance 3.1, fare 3.6, tip 4.8 (Figure 2.11). Medians are therefore reported next to means.
* Pearson correlation on all 3.24 M cleaned trips (Figure 2.12): distance–fare **0.95**, distance–total 0.93, distance–duration 0.80, distance–tip 0.56. Distance is the main driver of price, which Phase 4 confirms.

## 2.3 Exploratory Analysis with Spark SQL

Techniques used: `GROUP BY` aggregations, filters, `CASE` derivations, broadcast **joins** with the lookup table, a DataFrame join of two aggregates (pickups vs drop-offs per zone), **window functions** (`RANK() OVER (PARTITION BY borough)`, 7-day rolling mean, share-of-total `SUM() OVER ()`), and `percentile_approx`.

### Q1 — Demand and revenue in space and time
* **Overall:** 3,241,351 valid trips, **$86.78 M** revenue, 104,560 trips/day, mean trip 3.17 mi / 14.7 min / $26.77.
* **Borough concentration** (Figure 2.4): Manhattan generates 89.5 % of pickups but only 76.0 % of revenue. Queens has 8.2 % of trips but **21.4 % of revenue** (mean ticket $69.61 vs $22.74 in Manhattan), because it contains both major airports.
* **Top revenue zones** (Figure 2.5): JFK Airport ($10.82 M, 133,341 trips) and LaGuardia ($5.76 M) out-earn Midtown Center ($3.85 M), which has more trips (160,967).
* **Flows** (Figure 2.6): 84.8 % of all trips start and end in Manhattan. The busiest route is Upper East Side South ↔ North (45,657 trips both ways, ~7 min, ~$15.7).
* **Net flow imbalance:** JFK has 5.4 pickups per drop-off (+108,545 net outflow), LaGuardia 2.9×, Penn Station 1.6×. Residential zones such as East Harlem and Clinton West are net sinks (ratio 0.4–0.5), so cabs that drop off there leave empty.
* **Time** (Figures 2.2, 2.3, 2.10): weekday demand peaks at 17–18 h. Weekend demand is shifted into the night: 0–3 h holds 15.0 % of weekend trips vs 3.5 % on weekdays. Thursday is the busiest weekday (113,953 trips/day) and Monday the quietest (85,555; includes the MLK holiday, Jan 20). On weekdays, mean speed falls from ~19 mph at 4 h to **9.5–10 mph from 9 h to 18 h**. Midtown traffic stays congested all working day, not only in the rush hours.

### Q2 — CBD congestion fee (from Jan 5, 2025)
* From Jan 5, **73.6 %** of trips paid the $0.75 fee: 77.9 % of Manhattan pickups, 41.3 % of Queens pickups (airport runs into Manhattan), 8.2 % in the Bronx. The fee raised **$1.60 M** in January from yellow taxis alone.
* The top fee corridors are short intra-Manhattan hops (Midtown Center ↔ Upper East Side, Penn Station ↔ Times Square), each with > 98 % incidence.
* **Demand did not fall** (Figure 2.3): trips/day rose from 85,242 (Jan 1–4) to 107,422 (Jan 5–31). On matched Thursdays/Fridays the figures are 83,485 (Jan 2–3) vs 113,926 (Jan 9–10, 16–17).
* **Mean rider cost per trip fell** from $28.06 to $26.62 despite the fee, because the holiday days had longer trips (3.59 vs 3.13 mi). The fee itself adds about $0.55 per average trip (0.736 × $0.75).
* Caveat: Jan 1–4 is a holiday period with only 4 days, so the comparison is descriptive, not causal.

### Q3 — Payment and tipping
* Payment mix of clean trips (Figure 2.8): credit card 74.6 %, flex fare 12.7 %, cash 11.3 %, dispute 1.1 %, no charge 0.4 %.
* **Tips are only recorded for card payments:** 94.4 % of card trips show a tip vs 0.01 % of cash trips. So "cash riders don't tip" is a data artefact, not a behaviour.
* For card trips, tip % falls with distance: median **33 % on trips < 1 mi** vs 22 % on 10+ mi trips. This is consistent with fixed preset tip amounts on small fares.
* Airport trips get bigger tips in dollars ($11.86 vs $3.32) but a smaller percentage (21.9 % vs 26.5 %).
* Tip % is highest in the evening peak (28.0 % at 18 h) and lowest at 5–6 h (23.3 %) (Figure 2.9).
* Card-paid pickups in Brooklyn (6.1 %) and the Bronx (1.0 %) record far lower tip % than Manhattan (26.8 %).

## 2.4 Figures (`screenshots/phase2/`)
1. `01_cleaning_waterfall_and_before_after.png` — rows removed per rule; means before vs after
2. `02_hourly_demand_weekday_weekend.png` — hourly share of trips by day type
3. `03_daily_trips_cbd_rollout.png` — daily trips, 7-day mean, CBD start
4. `04_borough_trips_vs_revenue.png` — borough share of trips vs revenue
5. `05_top_pickup_zones_revenue.png` — top 15 zones by revenue
6. `06_borough_od_heatmap.png` — borough origin–destination matrix
7. `07_cbd_fee_impact.png` — rider cost before/after, fee incidence by borough
8. `08_payment_and_tipping.png` — payment mix; card tip % by distance
9. `09_tip_pct_by_hour.png` · 10. `10_speed_by_hour.png` · 11. `11_distributions.png` · 12. `12_correlation_matrix.png`
