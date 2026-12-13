#!/usr/bin/env python3
"""
Phase 2 — Distributed Data Cleaning, Preprocessing, Feature Engineering & EDA
NYC TLC Yellow Taxi Trip Records, January 2025 (+ Taxi Zone Lookup).

Everything is done with PySpark DataFrames and Spark SQL; only small aggregated
results are collected to pandas for plotting.

  python scripts/04_pyspark_cleaning_eda.py            # full 3.48M-row Parquet
  python scripts/04_pyspark_cleaning_eda.py --sample   # 10k CSV sample (quick check)
  python scripts/04_pyspark_cleaning_eda.py --hdfs     # read/write via hdfs://localhost:9000

Outputs
  logs/phase2/04_pyspark_cleaning_eda.log      (tee of stdout, written by the caller / notebook)
  outputs/phase2/cleaning_summary.json          (cleaning waterfall, duplicates, IQR outliers, before/after stats)
  outputs/phase2/eda_*.csv                      (every Spark SQL result used in the report)
  screenshots/phase2/*.png                      (12 figures)
  data/processed/yellow_tripdata_2025-01_clean.parquet

The functions are imported by notebooks/phase2_cleaning_eda.ipynb, which runs the
same steps cell by cell. spark.stop() is always called in main().
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.phase4.spark_utils import build_spark_session, write_parquet_portable  # noqa: E402

from pyspark.sql import DataFrame, SparkSession, Window  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

RAW_PARQUET = ROOT / "data" / "raw" / "yellow_tripdata_2025-01.parquet"
SAMPLE_CSV = ROOT / "data" / "sample" / "yellow_tripdata_2025-01_sample_10k.csv"
ZONES_CSV = ROOT / "data" / "lookup" / "taxi_zone_lookup.csv"
HDFS = "hdfs://localhost:9000/bigdata_project"

OUT_DIR = ROOT / "outputs" / "phase2"
PLOT_DIR = ROOT / "screenshots" / "phase2"
CLEAN_PARQUET = ROOT / "data" / "processed" / "yellow_tripdata_2025-01_clean.parquet"

CBD_START = "2025-01-05"          # MTA congestion relief zone toll start date
AIRPORT_ZONES = (1, 132, 138)     # Newark (EWR), JFK Airport, LaGuardia Airport

PAYMENT_LABEL = """CASE payment_type WHEN 1 THEN 'Credit card' WHEN 2 THEN 'Cash'
    WHEN 3 THEN 'No charge' WHEN 4 THEN 'Dispute' WHEN 0 THEN 'Flex fare / unknown'
    ELSE 'Other' END"""

NUMERIC_PROFILE = ["trip_distance", "fare_amount", "tip_amount", "total_amount", "duration_min"]


# ============================================================ 1. LOAD
def load(spark: SparkSession, sample: bool = False, hdfs: bool = False) -> tuple[DataFrame, DataFrame]:
    if hdfs:
        trips = spark.read.parquet(f"{HDFS}/raw/parquet/yellow_tripdata_2025-01.parquet")
        zones = spark.read.csv(f"{HDFS}/lookup/taxi_zone_lookup.csv", header=True, inferSchema=True)
    else:
        if sample or not RAW_PARQUET.exists():
            print("Using the 10k CSV sample")
            trips = spark.read.csv(str(SAMPLE_CSV), header=True, inferSchema=True)
        else:
            trips = spark.read.parquet(str(RAW_PARQUET))
        zones = spark.read.csv(str(ZONES_CSV), header=True, inferSchema=True)
    # CSV sample and Parquet differ in a couple of types: normalise
    trips = (trips
             .withColumn("tpep_pickup_datetime", F.col("tpep_pickup_datetime").cast("timestamp"))
             .withColumn("tpep_dropoff_datetime", F.col("tpep_dropoff_datetime").cast("timestamp"))
             .withColumn("passenger_count", F.col("passenger_count").cast("int"))
             .withColumn("RatecodeID", F.col("RatecodeID").cast("int"))
             .withColumn("payment_type", F.col("payment_type").cast("int")))
    return trips, zones


def add_duration(df: DataFrame) -> DataFrame:
    return (df.withColumn("duration_min", (F.unix_timestamp("tpep_dropoff_datetime")
                                           - F.unix_timestamp("tpep_pickup_datetime")) / 60.0)
              .withColumn("speed_mph", F.when(F.col("duration_min") > 0,
                                              F.col("trip_distance") / (F.col("duration_min") / 60.0))))


def profile(df: DataFrame, label: str) -> dict:
    """Mean / median / p99 / max for the key numeric columns (used for Q4 before-vs-after)."""
    aggs = []
    for c in NUMERIC_PROFILE:
        aggs += [F.mean(c).alias(f"{c}__mean"),
                 F.percentile_approx(c, [0.5, 0.99], 10000).alias(f"{c}__q"),
                 F.max(c).alias(f"{c}__max"), F.min(c).alias(f"{c}__min")]
    r = df.agg(F.count(F.lit(1)).alias("rows"), *aggs).collect()[0].asDict()
    out = {"stage": label, "rows": int(r["rows"])}
    for c in NUMERIC_PROFILE:
        q = r[f"{c}__q"]
        out[c] = {"mean": round(float(r[f"{c}__mean"]), 3), "median": round(float(q[0]), 3),
                  "p99": round(float(q[1]), 3), "min": round(float(r[f"{c}__min"]), 3),
                  "max": round(float(r[f"{c}__max"]), 3)}
    return out


def null_counts(df: DataFrame) -> dict:
    row = df.agg(*[F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).collect()[0]
    return {k: int(v) for k, v in row.asDict().items() if v}


# ============================================================ 2. CLEAN
def cleaning_rules():
    """(name, keep-condition). Applied in this order; the waterfall counts first failure."""
    money_cols = ["tip_amount", "tolls_amount", "extra", "mta_tax", "improvement_surcharge",
                  "congestion_surcharge", "Airport_fee", "cbd_congestion_fee"]
    non_negative = F.lit(True)
    for c in money_cols:
        non_negative = non_negative & (F.col(c) >= 0)
    return [
        ("Missing key fields", F.col("tpep_pickup_datetime").isNotNull()
         & F.col("tpep_dropoff_datetime").isNotNull() & F.col("PULocationID").isNotNull()
         & F.col("DOLocationID").isNotNull() & F.col("fare_amount").isNotNull()),
        ("Pickup outside Jan 2025", (F.col("tpep_pickup_datetime") >= "2025-01-01")
         & (F.col("tpep_pickup_datetime") < "2025-02-01")),
        ("Duration not 1-180 min", F.col("duration_min").between(1, 180)),
        ("Distance not in (0, 100] mi", (F.col("trip_distance") > 0) & (F.col("trip_distance") <= 100)),
        ("Fare not in (0, 500] $", (F.col("fare_amount") > 0) & (F.col("fare_amount") <= 500)),
        ("Negative tip/surcharge/toll", non_negative),
        ("Total amount <= 0", F.col("total_amount") > 0),
        ("Speed > 80 mph", F.col("speed_mph") <= 80),
        ("Passengers > 6", F.col("passenger_count").isNull() | (F.col("passenger_count") <= 6)),
        ("Invalid zone ID", F.col("PULocationID").between(1, 265) & F.col("DOLocationID").between(1, 265)),
    ]


def clean(raw: DataFrame) -> tuple[DataFrame, dict]:
    """Impute, standardise, filter (waterfall), de-duplicate. Returns (clean_df, audit)."""
    rows_before = raw.count()
    nulls_before = null_counts(raw)

    # --- missing values: the 15.5 % null block is the payment_type = 0 'flex fare' group.
    # Keep those trips (dropping them would bias demand), flag them, and impute.
    df = (raw.withColumn("is_flex_fare", (F.col("payment_type") == 0).cast("int"))
             .withColumn("passenger_count",
                         F.when(F.col("passenger_count").isNull() | (F.col("passenger_count") == 0), F.lit(1))
                          .otherwise(F.col("passenger_count")))          # median = 1
             .withColumn("RatecodeID", F.when(F.col("RatecodeID").isNull() | (F.col("RatecodeID") == 99), 1)
                                       .otherwise(F.col("RatecodeID")))   # 99 = unknown -> standard
             .fillna({"congestion_surcharge": 0.0, "Airport_fee": 0.0, "cbd_congestion_fee": 0.0})
             # --- inconsistencies: standardise the Y/N flag, unknown -> 'U'
             .withColumn("store_and_fwd_flag", F.upper(F.trim(F.coalesce(F.col("store_and_fwd_flag"), F.lit("U"))))))
    df = add_duration(df)

    # --- invalid records: single-pass waterfall (row counted against the FIRST rule it fails)
    rules = cleaning_rules()
    passed = F.lit(True)
    agg_exprs = []
    for name, keep in rules:
        keep_ok = F.coalesce(keep, F.lit(False))
        agg_exprs.append(F.sum((passed & ~keep_ok).cast("int")).alias(name))
        passed = passed & keep_ok
    waterfall_row = df.agg(*agg_exprs).collect()[0].asDict()
    waterfall = [{"rule": n, "removed": int(waterfall_row[n] or 0)} for n, _ in rules]
    df = df.filter(passed)

    # --- duplicates: exact, then business-key duplicates (same vendor, timestamps, zones, amount)
    n_valid = df.count()
    df = df.dropDuplicates()
    n_exact = df.count()
    key = ["VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID", "total_amount"]
    df = df.dropDuplicates(key)
    n_after = df.count()
    waterfall += [{"rule": "Exact duplicates", "removed": n_valid - n_exact},
                  {"rule": "Business-key duplicates", "removed": n_exact - n_after}]

    audit = {"rows_before": rows_before, "rows_after": n_after,
             "retention_pct": round(100 * n_after / rows_before, 2),
             "nulls_before": nulls_before, "waterfall": waterfall}
    return df, audit


def iqr_outliers(df: DataFrame, cols=("trip_distance", "fare_amount", "duration_min", "tip_amount")) -> dict:
    """Tukey IQR fences on the cleaned data. Outliers are FLAGGED, not removed: long airport
    trips are genuine and the domain caps above already removed impossible values."""
    qs = df.approxQuantile(list(cols), [0.25, 0.75], 0.001)
    total = df.count()
    res = {}
    for c, (q1, q3) in zip(cols, qs):
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n = df.filter((F.col(c) < lo) | (F.col(c) > hi)).count()
        res[c] = {"q1": round(q1, 3), "q3": round(q3, 3), "lower_fence": round(lo, 3),
                  "upper_fence": round(hi, 3), "outliers": n, "outlier_pct": round(100 * n / total, 2)}
    return res


# ============================================================ 3. FEATURES + JOIN
def engineer(df: DataFrame, zones: DataFrame) -> DataFrame:
    zones = zones.select(F.col("LocationID").cast("int").alias("LocationID"), "Borough", "Zone", "service_zone")
    pu = zones.select(F.col("LocationID").alias("PULocationID"), F.col("Borough").alias("PU_Borough"),
                      F.col("Zone").alias("PU_Zone"))
    do = zones.select(F.col("LocationID").alias("DOLocationID"), F.col("Borough").alias("DO_Borough"),
                      F.col("Zone").alias("DO_Zone"))
    df = (df.withColumn("pickup_date", F.to_date("tpep_pickup_datetime"))
            .withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
            .withColumn("day_num", F.dayofweek("tpep_pickup_datetime"))            # 1 = Sunday
            .withColumn("pickup_day", F.date_format("tpep_pickup_datetime", "E"))
            .withColumn("is_weekend", F.col("day_num").isin(1, 7).cast("int"))
            .withColumn("time_band", F.when(F.col("pickup_hour").between(7, 9), "AM peak")
                                      .when(F.col("pickup_hour").between(16, 19), "PM peak")
                                      .when((F.col("pickup_hour") >= 22) | (F.col("pickup_hour") <= 4), "Night")
                                      .otherwise("Off-peak"))
            .withColumn("tip_pct", F.round(F.col("tip_amount") / F.col("fare_amount") * 100, 3))
            .withColumn("fare_per_mile", F.col("fare_amount") / F.col("trip_distance"))
            .withColumn("is_airport", (F.col("PULocationID").isin(*AIRPORT_ZONES)
                                       | F.col("DOLocationID").isin(*AIRPORT_ZONES)).cast("int"))
            .withColumn("cbd_charged", (F.col("cbd_congestion_fee") > 0).cast("int"))
            .withColumn("post_cbd", (F.col("tpep_pickup_datetime") >= CBD_START).cast("int"))
            .withColumn("distance_bucket", F.when(F.col("trip_distance") < 1, "0-1 mi")
                                            .when(F.col("trip_distance") < 3, "1-3 mi")
                                            .when(F.col("trip_distance") < 5, "3-5 mi")
                                            .when(F.col("trip_distance") < 10, "5-10 mi")
                                            .otherwise("10+ mi"))
            .withColumn("bucket_order", F.when(F.col("trip_distance") < 1, 1).when(F.col("trip_distance") < 3, 2)
                                         .when(F.col("trip_distance") < 5, 3).when(F.col("trip_distance") < 10, 4)
                                         .otherwise(5)))
    # zone table is tiny (265 rows) -> broadcast hash join instead of a shuffle join
    return df.join(F.broadcast(pu), "PULocationID", "left").join(F.broadcast(do), "DOLocationID", "left")


# ============================================================ 4. SPARK SQL EDA
QUERIES = {
    # ---------- Q1 demand & revenue
    "overview": """
        SELECT COUNT(*) trips, ROUND(AVG(trip_distance),2) avg_miles, ROUND(AVG(duration_min),2) avg_minutes,
               ROUND(AVG(fare_amount),2) avg_fare, ROUND(AVG(total_amount),2) avg_total,
               ROUND(SUM(total_amount),2) revenue, COUNT(DISTINCT pickup_date) days,
               ROUND(COUNT(*)/COUNT(DISTINCT pickup_date)) trips_per_day
        FROM trips""",
    "hourly_weekday_weekend": """
        SELECT pickup_hour, is_weekend, COUNT(*) trips, ROUND(AVG(speed_mph),2) avg_speed_mph,
               ROUND(AVG(total_amount),2) avg_total
        FROM trips GROUP BY pickup_hour, is_weekend ORDER BY is_weekend, pickup_hour""",
    "day_of_week": """
        SELECT day_num, pickup_day, COUNT(*) trips, COUNT(DISTINCT pickup_date) n_days,
               ROUND(COUNT(*)/COUNT(DISTINCT pickup_date)) trips_per_day, ROUND(AVG(total_amount),2) avg_total
        FROM trips GROUP BY day_num, pickup_day ORDER BY day_num""",
    "borough": """
        SELECT PU_Borough, COUNT(*) trips, ROUND(100*COUNT(*)/SUM(COUNT(*)) OVER (),2) trip_share_pct,
               ROUND(SUM(total_amount),0) revenue, ROUND(100*SUM(total_amount)/SUM(SUM(total_amount)) OVER (),2) revenue_share_pct,
               ROUND(AVG(trip_distance),2) avg_miles, ROUND(AVG(total_amount),2) avg_total
        FROM trips GROUP BY PU_Borough ORDER BY trips DESC""",
    "top_pickup_zones": """
        SELECT PU_Zone, PU_Borough, COUNT(*) trips, ROUND(SUM(total_amount),0) revenue,
               ROUND(AVG(total_amount),2) avg_total
        FROM trips GROUP BY PU_Zone, PU_Borough ORDER BY revenue DESC LIMIT 15""",
    "top_routes": """
        SELECT PU_Zone, DO_Zone, COUNT(*) trips, ROUND(AVG(total_amount),2) avg_total,
               ROUND(AVG(duration_min),1) avg_minutes
        FROM trips WHERE PULocationID <> DOLocationID
        GROUP BY PU_Zone, DO_Zone ORDER BY trips DESC LIMIT 10""",
    "borough_od_matrix": """
        SELECT PU_Borough, DO_Borough, COUNT(*) trips
        FROM trips WHERE PU_Borough NOT IN ('Unknown','N/A') AND DO_Borough NOT IN ('Unknown','N/A')
        GROUP BY PU_Borough, DO_Borough""",
    # window function: rank zones inside each borough
    "top_zone_per_borough": """
        SELECT * FROM (
          SELECT PU_Borough, PU_Zone, COUNT(*) trips,
                 RANK() OVER (PARTITION BY PU_Borough ORDER BY COUNT(*) DESC) rnk
          FROM trips GROUP BY PU_Borough, PU_Zone) WHERE rnk <= 3 ORDER BY PU_Borough, rnk""",
    "distance_bucket": """
        SELECT distance_bucket, COUNT(*) trips, ROUND(100*COUNT(*)/SUM(COUNT(*)) OVER (),2) share_pct,
               ROUND(AVG(fare_amount),2) avg_fare, ROUND(AVG(fare_per_mile),2) fare_per_mile,
               ROUND(AVG(duration_min),1) avg_minutes
        FROM trips GROUP BY distance_bucket, bucket_order ORDER BY bucket_order""",
    # ---------- Q2 congestion pricing
    "daily_cbd": """
        SELECT pickup_date, COUNT(*) trips, ROUND(100*AVG(cbd_charged),2) cbd_share_pct,
               ROUND(AVG(total_amount),2) avg_total, ROUND(AVG(fare_amount),2) avg_fare,
               ROUND(SUM(total_amount),0) revenue,
               ROUND(AVG(COUNT(*)) OVER (ORDER BY pickup_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)) trips_7d_avg
        FROM trips GROUP BY pickup_date ORDER BY pickup_date""",
    "cbd_pre_post": """
        SELECT CASE WHEN post_cbd=1 THEN 'After (Jan 5-31)' ELSE 'Before (Jan 1-4)' END period,
               COUNT(DISTINCT pickup_date) days, ROUND(COUNT(*)/COUNT(DISTINCT pickup_date)) trips_per_day,
               ROUND(100*AVG(cbd_charged),2) cbd_share_pct, ROUND(AVG(fare_amount),2) avg_fare,
               ROUND(AVG(total_amount),2) avg_total, ROUND(AVG(trip_distance),2) avg_miles,
               ROUND(AVG(congestion_surcharge),3) avg_congestion_surcharge
        FROM trips GROUP BY post_cbd ORDER BY post_cbd""",
    "cbd_pre_post_weekday_matched": """
        SELECT CASE WHEN pickup_date < DATE'2025-01-05' THEN 'Thu-Fri Jan 2-3 (before)'
                    ELSE 'Thu-Fri Jan 9-10 & 16-17 (after)' END period,
               COUNT(DISTINCT pickup_date) days, ROUND(COUNT(*)/COUNT(DISTINCT pickup_date)) trips_per_day,
               ROUND(AVG(total_amount),2) avg_total, ROUND(100*AVG(cbd_charged),2) cbd_share_pct
        FROM trips WHERE pickup_date IN (DATE'2025-01-02', DATE'2025-01-03', DATE'2025-01-09',
                                         DATE'2025-01-10', DATE'2025-01-16', DATE'2025-01-17')
        GROUP BY 1 ORDER BY 1 DESC""",
    "cbd_by_pickup_borough": """
        SELECT PU_Borough, COUNT(*) trips, ROUND(100*AVG(cbd_charged),2) cbd_share_pct,
               ROUND(SUM(cbd_congestion_fee),0) cbd_fees_collected
        FROM trips WHERE post_cbd=1 GROUP BY PU_Borough ORDER BY trips DESC""",
    "cbd_top_corridors": """
        SELECT PU_Zone, DO_Zone, COUNT(*) trips, ROUND(100*AVG(cbd_charged),1) cbd_share_pct,
               ROUND(SUM(cbd_congestion_fee),0) cbd_fees
        FROM trips WHERE post_cbd=1 GROUP BY PU_Zone, DO_Zone
        HAVING COUNT(*) >= 2000 ORDER BY cbd_fees DESC LIMIT 10""",
    # ---------- Q3 payment & tipping
    "payment": f"""
        SELECT {PAYMENT_LABEL} payment, COUNT(*) trips, ROUND(100*COUNT(*)/SUM(COUNT(*)) OVER (),2) share_pct,
               ROUND(AVG(tip_amount),2) avg_tip, ROUND(AVG(tip_pct),2) avg_tip_pct,
               ROUND(100*AVG(CASE WHEN tip_amount>0 THEN 1 ELSE 0 END),2) tipped_pct
        FROM trips GROUP BY 1 ORDER BY trips DESC""",
    "tip_by_distance": """
        SELECT distance_bucket, COUNT(*) trips, ROUND(AVG(tip_amount),2) avg_tip,
               ROUND(percentile_approx(tip_pct, 0.5),2) median_tip_pct, ROUND(AVG(tip_pct),2) avg_tip_pct
        FROM trips WHERE payment_type=1 GROUP BY distance_bucket, bucket_order ORDER BY bucket_order""",
    "tip_by_hour": """
        SELECT pickup_hour, ROUND(AVG(tip_pct),2) avg_tip_pct, ROUND(AVG(tip_amount),2) avg_tip
        FROM trips WHERE payment_type=1 GROUP BY pickup_hour ORDER BY pickup_hour""",
    "tip_airport_vs_city": """
        SELECT CASE WHEN is_airport=1 THEN 'Airport trip' ELSE 'Non-airport trip' END segment,
               COUNT(*) trips, ROUND(AVG(tip_amount),2) avg_tip, ROUND(AVG(tip_pct),2) avg_tip_pct,
               ROUND(AVG(total_amount),2) avg_total
        FROM trips WHERE payment_type=1 GROUP BY is_airport""",
    "tip_by_borough": """
        SELECT PU_Borough, COUNT(*) trips, ROUND(AVG(tip_pct),2) avg_tip_pct, ROUND(AVG(tip_amount),2) avg_tip
        FROM trips WHERE payment_type=1 GROUP BY PU_Borough HAVING COUNT(*) > 500 ORDER BY avg_tip_pct DESC""",
}


def zone_flow_imbalance(df: DataFrame) -> DataFrame:
    """DataFrame-API join of two aggregates: pickups vs drop-offs per zone (net outflow)."""
    pick = df.groupBy(F.col("PU_Zone").alias("zone")).agg(F.count("*").alias("pickups"))
    drop = df.groupBy(F.col("DO_Zone").alias("zone")).agg(F.count("*").alias("dropoffs"))
    return (pick.join(drop, "zone", "full_outer").fillna(0)
                .withColumn("net_outflow", F.col("pickups") - F.col("dropoffs"))
                .withColumn("pickup_dropoff_ratio", F.round(F.col("pickups") / F.greatest(F.col("dropoffs"), F.lit(1)), 2))
                .filter((F.col("pickups") + F.col("dropoffs")) >= 5000)
                .orderBy(F.desc("net_outflow")))


def run_sql(spark: SparkSession, df: DataFrame, show: bool = True) -> dict:
    df.createOrReplaceTempView("trips")
    res = {}
    for name, sql in QUERIES.items():
        sdf = spark.sql(sql)
        if show:
            print(f"\n--- {name} ---")
            sdf.show(40, truncate=False)
        res[name] = sdf.toPandas()
    fi = zone_flow_imbalance(df)
    pdf = fi.toPandas()
    res["zone_flow_imbalance"] = pd_concat_head_tail(pdf, 8)
    if show:
        print("\n--- zone_flow_imbalance (top net outflow / inflow) ---")
        print(res["zone_flow_imbalance"].to_string(index=False))
    return res


def pd_concat_head_tail(pdf, n):
    import pandas as pd
    return pd.concat([pdf.head(n), pdf.tail(n)]).reset_index(drop=True)


def statistics(df: DataFrame) -> dict:
    cols = ["trip_distance", "duration_min", "fare_amount", "tip_amount", "total_amount", "speed_mph"]
    corr = {a: {b: round(df.stat.corr(a, b), 3) for b in cols} for a in cols}
    shape = df.agg(*[F.skewness(c).alias(f"{c}_skew") for c in cols],
                   *[F.kurtosis(c).alias(f"{c}_kurt") for c in cols]).collect()[0].asDict()
    return {"pearson_correlation": corr,
            "skewness": {c: round(shape[f"{c}_skew"], 3) for c in cols},
            "kurtosis": {c: round(shape[f"{c}_kurt"], 3) for c in cols}}


# ============================================================ 5. PLOTS
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "text.color": INK})
    return plt


def make_plots(res: dict, audit: dict, stats: dict, sample_pdf, plot_dir: Path = PLOT_DIR) -> list[str]:
    import numpy as np
    plt = _style()
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(plot_dir / name, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    k = lambda v: f"{v/1e3:,.0f}k" if v < 1e6 else f"{v/1e6:,.2f}M"  # noqa: E731
    from matplotlib.ticker import FuncFormatter
    thousands = FuncFormatter(lambda v, _: f"{v:,.0f}")

    # 01 cleaning waterfall + before/after
    wf = [w for w in audit["waterfall"] if w["removed"] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    names = [w["rule"] for w in wf][::-1]
    vals = [w["removed"] for w in wf][::-1]
    axes[0].barh(names, vals, color=BLUE, height=0.6)
    for i, v in enumerate(vals):
        axes[0].text(v, i, f" {v:,}", va="center", fontsize=8, color=INK2)
    axes[0].set_title(f"Rows removed per cleaning rule ({audit['rows_before']:,} -> {audit['rows_after']:,})")
    axes[0].set_xlabel("rows removed (first rule failed)")
    axes[0].set_xlim(0, max(vals) * 1.25)
    axes[0].xaxis.set_major_formatter(thousands)
    b, a = audit["profile_before"], audit["profile_after"]
    metrics = ["trip_distance", "fare_amount", "total_amount"]
    x = np.arange(len(metrics))
    axes[1].bar(x - 0.2, [b[m]["mean"] for m in metrics], 0.4, color=GRAY, label="Raw mean")
    axes[1].bar(x + 0.2, [a[m]["mean"] for m in metrics], 0.4, color=BLUE, label="Cleaned mean")
    for i, m in enumerate(metrics):
        axes[1].text(i - 0.2, b[m]["mean"], f"{b[m]['mean']:.2f}", ha="center", va="bottom", fontsize=8)
        axes[1].text(i + 0.2, a[m]["mean"], f"{a[m]['mean']:.2f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x, ["distance (mi)", "fare ($)", "total ($)"])
    axes[1].set_title("Mean before vs after cleaning")
    axes[1].legend()
    save(fig, "01_cleaning_waterfall_and_before_after.png")

    # 02 hourly demand weekday vs weekend (share of trips per day-type)
    d = res["hourly_weekday_weekend"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for flag, lab, col in ((0, "Weekday", BLUE), (1, "Weekend", ORANGE)):
        s = d[d["is_weekend"] == flag]
        ax.plot(s["pickup_hour"], 100 * s["trips"] / s["trips"].sum(), marker="o", ms=4, lw=2, color=col, label=lab)
    ax.set(xlabel="pickup hour", ylabel="% of that day-type's trips", xticks=range(24))
    ax.set_title("Hourly share of trips, weekday vs weekend")
    ax.legend()
    save(fig, "02_hourly_demand_weekday_weekend.png")

    # 03 daily trips + 7-day avg, CBD start marker
    d = res["daily_cbd"]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(d["pickup_date"], d["trips"], color="#a9cdf5", width=0.8, label="Daily trips")
    ax.plot(d["pickup_date"], d["trips_7d_avg"], color=BLUE, lw=2, label="7-day rolling mean")
    ax.axvline(np.datetime64(CBD_START) - np.timedelta64(12, "h"), color=ORANGE, ls="--", lw=1.5)
    ax.text(np.datetime64(CBD_START), ax.get_ylim()[1] * 0.95, " CBD congestion fee starts (Jan 5)",
            color=INK2, fontsize=8, va="top")
    ax.set_title("Daily yellow-taxi trips, January 2025")
    ax.set_ylabel("trips")
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="lower right")
    fig.autofmt_xdate()
    save(fig, "03_daily_trips_cbd_rollout.png")

    # 04 borough share of trips vs revenue
    d = res["borough"][~res["borough"]["PU_Borough"].isin(["Unknown", "N/A"])]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(d))
    ax.bar(x - 0.2, d["trip_share_pct"], 0.4, color=BLUE, label="% of trips")
    ax.bar(x + 0.2, d["revenue_share_pct"], 0.4, color=ORANGE, label="% of revenue")
    for i, (t, r) in enumerate(zip(d["trip_share_pct"], d["revenue_share_pct"])):
        ax.text(i - 0.2, t, f"{t:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + 0.2, r, f"{r:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, d["PU_Borough"])
    ax.set_ylabel("% of total")
    ax.set_title("Pickup borough: share of trips vs share of revenue")
    ax.legend()
    save(fig, "04_borough_trips_vs_revenue.png")

    # 05 top 15 pickup zones by revenue
    d = res["top_pickup_zones"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    cols = [ORANGE if z in ("JFK Airport", "LaGuardia Airport", "Newark Airport") else BLUE for z in d["PU_Zone"]]
    ax.barh(d["PU_Zone"], d["revenue"] / 1e6, color=cols, height=0.65)
    for i, (r, t) in enumerate(zip(d["revenue"], d["trips"])):
        ax.text(r / 1e6, i, f" ${r/1e6:.2f}M · {k(t)} trips", va="center", fontsize=7.5, color=INK2)
    ax.set_xlim(0, d["revenue"].max() / 1e6 * 1.35)
    ax.set_xlabel("revenue (US$ millions)")
    ax.set_title("Top 15 pickup zones by revenue (orange = airport)")
    save(fig, "05_top_pickup_zones_revenue.png")

    # 06 borough origin-destination heatmap (log share)
    od = res["borough_od_matrix"].pivot(index="PU_Borough", columns="DO_Borough", values="trips").fillna(0)
    order = [b for b in ["Manhattan", "Queens", "Brooklyn", "Bronx", "Staten Island", "EWR"] if b in od.index]
    od = od.reindex(index=order, columns=[c for c in order if c in od.columns]).fillna(0)
    share = 100 * od / od.values.sum()
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    im = ax.imshow(np.log10(share.values + 1e-3), cmap="Blues", vmin=-3, vmax=2)
    ax.set_xticks(range(share.shape[1]), share.columns, rotation=30, ha="right")
    ax.set_yticks(range(share.shape[0]), share.index)
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.values[i, j]
            ax.text(j, i, f"{v:.2f}%" if v < 10 else f"{v:.1f}%", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 5 else INK)
    ax.grid(False)
    ax.set_xlabel("drop-off borough")
    ax.set_ylabel("pickup borough")
    ax.set_title("Borough origin-destination flows (% of all trips)")
    save(fig, "06_borough_od_heatmap.png")

    # 07 CBD: pre vs post and by borough
    pp = res["cbd_pre_post"]
    cb = res["cbd_by_pickup_borough"]
    cb = cb[~cb["PU_Borough"].isin(["Unknown", "N/A"])]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    axes[0].bar(pp["period"], pp["avg_total"], color=[GRAY, BLUE], width=0.55)
    for i, v in enumerate(pp["avg_total"]):
        axes[0].text(i, v, f"${v:.2f}\n({pp['cbd_share_pct'][i]:.1f}% charged CBD fee)", ha="center",
                     va="bottom", fontsize=8)
    axes[0].set_ylim(0, pp["avg_total"].max() * 1.25)
    axes[0].set_ylabel("average total per trip ($)")
    axes[0].set_title("Average rider cost before vs after Jan 5")
    axes[1].barh(cb["PU_Borough"][::-1], cb["cbd_share_pct"][::-1], color=BLUE, height=0.6)
    for i, v in enumerate(cb["cbd_share_pct"][::-1]):
        axes[1].text(v, i, f" {v:.1f}%", va="center", fontsize=8)
    axes[1].set_xlim(0, 105)
    axes[1].set_xlabel("% of trips charged the CBD fee (Jan 5-31)")
    axes[1].set_title("CBD-fee incidence by pickup borough")
    save(fig, "07_cbd_fee_impact.png")

    # 08 payment & tipping
    pay = res["payment"]
    tb = res["tip_by_distance"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    axes[0].barh(pay["payment"][::-1], pay["share_pct"][::-1], color=BLUE, height=0.6)
    for i, (s, t) in enumerate(zip(pay["share_pct"][::-1], pay["tipped_pct"][::-1])):
        axes[0].text(s, i, f" {s:.1f}% of trips · {t:.0f}% tipped", va="center", fontsize=7.5)
    axes[0].set_xlim(0, pay["share_pct"].max() * 1.6)
    axes[0].set_xlabel("% of trips")
    axes[0].set_title("Payment type mix and share of trips with a recorded tip")
    axes[1].bar(tb["distance_bucket"], tb["avg_tip_pct"], color=AQUA, width=0.6, label="mean tip %")
    axes[1].plot(tb["distance_bucket"], tb["median_tip_pct"], color=INK, marker="o", lw=1.5, label="median tip %")
    axes[1].set_ylabel("tip as % of fare")
    axes[1].set_title("Credit-card tip % by trip distance")
    axes[1].legend()
    save(fig, "08_payment_and_tipping.png")

    # 09 tip % by hour (credit card)
    th = res["tip_by_hour"]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    ax.plot(th["pickup_hour"], th["avg_tip_pct"], color=AQUA, marker="o", ms=4, lw=2)
    ax.set(xticks=range(24), xlabel="pickup hour", ylabel="mean tip % of fare")
    ax.set_title("Credit-card tip % by pickup hour")
    save(fig, "09_tip_pct_by_hour.png")

    # 10 speed by hour (weekday) - congestion signal
    d = res["hourly_weekday_weekend"]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    for flag, lab, col in ((0, "Weekday", BLUE), (1, "Weekend", ORANGE)):
        s = d[d["is_weekend"] == flag]
        ax.plot(s["pickup_hour"], s["avg_speed_mph"], marker="o", ms=4, lw=2, color=col, label=lab)
    ax.set(xticks=range(24), xlabel="pickup hour", ylabel="mean speed (mph)")
    ax.set_title("Average trip speed by hour")
    ax.legend()
    save(fig, "10_speed_by_hour.png")

    # 11 distributions (2% sample of the cleaned data)
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.9))
    for ax, (c, cap, lab) in zip(axes, [("trip_distance", 20, "distance (mi, capped 20)"),
                                         ("fare_amount", 100, "fare ($, capped 100)"),
                                         ("duration_min", 90, "duration (min, capped 90)"),
                                         ("tip_pct", 50, "tip % (card trips, capped 50)")]):
        s = sample_pdf[c].dropna()
        if c == "tip_pct":
            s = sample_pdf.loc[sample_pdf["payment_type"] == 1, c]
        ax.hist(s.clip(upper=cap), bins=50, color=BLUE)
        ax.axvline(s.median(), color=ORANGE, lw=1.5)
        ax.set_title(lab, fontsize=9)
        ax.set_yticks([])
    fig.suptitle("Distributions of key variables (2% random sample; orange line = median)", fontsize=10, fontweight="bold")
    save(fig, "11_distributions.png")

    # 12 correlation heatmap (computed in Spark on all cleaned rows)
    corr = stats["pearson_correlation"]
    labels = list(corr)
    m = np.array([[corr[a][b] for b in labels] for a in labels])
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(m[i, j]) > 0.6 else INK)
    ax.grid(False)
    fig.colorbar(im, fraction=0.046)
    ax.set_title("Pearson correlation (all cleaned trips)")
    save(fig, "12_correlation_matrix.png")
    return saved


# ============================================================ MAIN
def run(spark: SparkSession, sample: bool = False, hdfs: bool = False, save_parquet: bool = True) -> dict:
    t0 = time.perf_counter()
    # TLC timestamps are NYC local wall-clock: keep them as-is regardless of the machine's timezone
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    raw, zones = load(spark, sample, hdfs)
    print(f"Raw rows: {raw.count():,} | columns: {len(raw.columns)}")
    raw.printSchema()
    profile_before = profile(add_duration(raw), "raw")

    cleaned, audit = clean(raw)
    audit["profile_before"] = profile_before
    print("\n--- Cleaning waterfall ---")
    for w in audit["waterfall"]:
        print(f"  {w['rule']:<30} removed {w['removed']:>9,}")
    df = engineer(cleaned, zones).cache()
    print(f"\nRows after cleaning: {df.count():,} ({audit['retention_pct']}% retained)")
    audit["profile_after"] = profile(df, "cleaned")
    audit["iqr_outliers_flagged"] = iqr_outliers(df)
    print("IQR outliers (flagged, kept):", json.dumps(audit["iqr_outliers_flagged"], indent=1))
    df.select(*NUMERIC_PROFILE).summary("count", "mean", "stddev", "min", "25%", "50%", "75%", "max").show()

    stats = statistics(df)
    audit["statistics"] = stats
    print("Skewness:", stats["skewness"])

    res = run_sql(spark, df)
    sample_pdf = (df.select("trip_distance", "fare_amount", "duration_min", "tip_pct", "payment_type")
                    .sample(False, 0.02, seed=42).toPandas())

    suffix = "_sample10k" if sample else ""
    out_dir = OUT_DIR if not sample else OUT_DIR / "sample10k"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, pdf in res.items():
        pdf.to_csv(out_dir / f"eda_{name}.csv", index=False)
    audit["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    (out_dir / "cleaning_summary.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    plots = make_plots(res, audit, stats, sample_pdf, PLOT_DIR if not sample else PLOT_DIR / "sample10k")
    print("Saved figures:", plots)

    if save_parquet:
        target = f"{HDFS}/processed/yellow_tripdata_2025-01_clean.parquet" if hdfs else \
            str(CLEAN_PARQUET).replace(".parquet", f"{suffix}.parquet")
        print("Cleaned Parquet written to:", write_parquet_portable(df.drop("speed_mph"), target))
    df.unpersist()
    print(f"Phase 2 finished in {time.perf_counter() - t0:.1f}s")
    return {"audit": audit, "results": res, "df": df}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="store_true", help="use the 10k CSV sample")
    ap.add_argument("--hdfs", action="store_true", help="read raw data from / write cleaned data to HDFS")
    ap.add_argument("--no-parquet", action="store_true", help="skip writing the cleaned Parquet")
    a = ap.parse_args()
    spark = build_spark_session("Phase2_Cleaning_EDA", driver_memory="6g")
    try:
        run(spark, a.sample, a.hdfs, not a.no_parquet)
    finally:
        spark.stop()
        print("spark.stop() called - session closed cleanly.")


if __name__ == "__main__":
    main()
