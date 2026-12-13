"""
PySpark Cleaning, SQL EDA & Plots
NYC Yellow Taxi Jan 2025.  Project root: C:\\c++\\BigData

Run:  python scripts\\04_pyspark_cleaning_eda.py
Needs: pip install pyspark "pandas<3" matplotlib
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import matplotlib
matplotlib.use("Agg")                       # save PNGs, no window
import matplotlib.pyplot as plt

# =============================================================== PATHS
ROOT = Path(r"C:\c++\BigData")
PARQUET = ROOT / "data" / "raw" / "yellow_tripdata_2025-01.parquet"
SAMPLE = ROOT / "data" / "sample" / "yellow_tripdata_2025-01_sample_10k.csv"
ZONES = ROOT / "data" / "lookup" / "taxi_zone_lookup.csv"
OUT_CSV = ROOT / "data" / "processed" / "yellow_clean.csv"
PLOTS = ROOT / "screenshots" / "eda_plots"
LOGS = ROOT / "logs"
for p in (PLOTS, LOGS, OUT_CSV.parent):
    p.mkdir(parents=True, exist_ok=True)

spark = SparkSession.builder.appName("TaxiEDA").master("local[*]").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# =============================================================== 1. LOAD
if PARQUET.exists():
    df = spark.read.parquet(str(PARQUET))
else:
    print("Full parquet not found -> using 10k sample")
    df = spark.read.csv(str(SAMPLE), header=True, inferSchema=True)

zones = spark.read.csv(str(ZONES), header=True, inferSchema=True)
rows_before = df.count()
print("Rows before cleaning:", rows_before)

print("\n--- Schema ---")
df.printSchema()

print("--- Null counts (raw) ---")
nulls = df.agg(*[F.sum(F.col(c).isNull().cast("int")).alias(c)
                 for c in df.columns]).collect()[0].asDict()
for col, n in nulls.items():
    if n:
        print(f"  {col:<24}{n:>10,}  ({n / rows_before:.1%})")

print("\n--- Summary statistics (raw numeric columns) ---")
df.select("trip_distance", "fare_amount", "tip_amount", "total_amount",
          "passenger_count").describe().show()

# =============================================================== 2. CLEAN
# 2.1 fill missing values
df = df.fillna({"passenger_count": 1, "RatecodeID": 1,
                "congestion_surcharge": 0, "Airport_fee": 0})

# 2.2 helper columns used by the rules
df = (df.withColumn("duration_min",
                    (F.unix_timestamp("tpep_dropoff_datetime")
                     - F.unix_timestamp("tpep_pickup_datetime")) / 60)
        .withColumn("speed_mph",
                    F.col("trip_distance") / (F.col("duration_min") / 60)))

# 2.3 cleaning rules (name, condition that KEEPS the row)
rules = [
    ("null key fields",
     F.col("tpep_pickup_datetime").isNotNull() & F.col("tpep_dropoff_datetime").isNotNull()
     & F.col("PULocationID").isNotNull() & F.col("DOLocationID").isNotNull()
     & F.col("fare_amount").isNotNull()),
    ("pickup outside Jan 2025",
     (F.col("tpep_pickup_datetime") >= "2025-01-01") & (F.col("tpep_pickup_datetime") < "2025-02-01")),
    ("duration not 1-180 min",   F.col("duration_min").between(1, 180)),
    ("distance not in (0,100]",  (F.col("trip_distance") > 0) & (F.col("trip_distance") <= 100)),
    ("passengers not 1-6",       F.col("passenger_count").between(1, 6)),
    ("fare not in (0,500]",      (F.col("fare_amount") > 0) & (F.col("fare_amount") <= 500)),
    ("negative extra charges",
     (F.col("tip_amount") >= 0) & (F.col("tolls_amount") >= 0) & (F.col("extra") >= 0)),
    ("total_amount <= 0",        F.col("total_amount") > 0),
    ("speed > 100 mph",          F.col("speed_mph") <= 100),
    ("invalid zone id",
     F.col("PULocationID").between(1, 265) & F.col("DOLocationID").between(1, 265)),
]

print("\n--- Cleaning rules ---")
report = []
for name, keep in rules:
    before = df.count()
    df = df.filter(keep)
    removed = before - df.count()
    report.append((name, removed))
    print(f"  {name:<28} removed {removed:>9,}")

before = df.count()
df = df.dropDuplicates()
report.append(("exact duplicates", before - df.count()))
print(f"  {'exact duplicates':<28} removed {before - df.count():>9,}")

# 2.4 new features
df = (df.withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
        .withColumn("pickup_date", F.to_date("tpep_pickup_datetime"))
        .withColumn("pickup_day", F.date_format("tpep_pickup_datetime", "E"))
        .withColumn("day_num", F.dayofweek("tpep_pickup_datetime"))        # 1 = Sunday
        .withColumn("is_weekend", F.col("day_num").isin(1, 7))
        .withColumn("tip_pct", F.col("tip_amount") / F.col("fare_amount") * 100)
        .withColumn("distance_bucket",
                    F.when(F.col("trip_distance") < 1, "1) 0-1 mi")
                     .when(F.col("trip_distance") < 3, "2) 1-3 mi")
                     .when(F.col("trip_distance") < 5, "3) 3-5 mi")
                     .when(F.col("trip_distance") < 10, "4) 5-10 mi")
                     .otherwise("5) 10+ mi")))

# 2.5 join zone names (pickup + dropoff)
pu = zones.select(F.col("LocationID").alias("PULocationID"),
                  F.col("Borough").alias("PU_Borough"), F.col("Zone").alias("PU_Zone"))
do = zones.select(F.col("LocationID").alias("DOLocationID"),
                  F.col("Zone").alias("DO_Zone"))
df = df.join(pu, "PULocationID", "left").join(do, "DOLocationID", "left").cache()

rows_after = df.count()
print(f"\nRows after cleaning : {rows_after:,}")
print(f"Kept {rows_after / rows_before:.2%}, removed {rows_before - rows_after:,}")

# save cleaning report + cleaned data (pandas -> no winutils / pyarrow needed)
with open(LOGS / "04_cleaning_summary.txt", "w", encoding="utf-8") as f:
    f.write(f"rows_before,{rows_before}\nrows_after,{rows_after}\n")
    for name, n in report:
        f.write(f"{name},{n}\n")
df.toPandas().to_csv(OUT_CSV, index=False)
print("Saved:", OUT_CSV)

# =============================================================== 3. SQL EDA
df.createOrReplaceTempView("trips")

queries = {
    "overview": """
        SELECT COUNT(*) AS trips,
               ROUND(AVG(trip_distance),2) AS avg_miles,
               ROUND(AVG(duration_min),2)  AS avg_minutes,
               ROUND(AVG(fare_amount),2)   AS avg_fare,
               ROUND(AVG(tip_pct),2)       AS avg_tip_pct,
               ROUND(SUM(total_amount),0)  AS revenue
        FROM trips""",
    "by_hour": """
        SELECT pickup_hour, COUNT(*) AS trips, ROUND(AVG(fare_amount),2) AS avg_fare
        FROM trips GROUP BY pickup_hour ORDER BY pickup_hour""",
    "by_day": """
        SELECT pickup_day, day_num, COUNT(*) AS trips
        FROM trips GROUP BY pickup_day, day_num ORDER BY day_num""",
    "daily": """
        SELECT pickup_date, COUNT(*) AS trips, ROUND(SUM(total_amount),0) AS revenue
        FROM trips GROUP BY pickup_date ORDER BY pickup_date""",
    "payment": """
        SELECT CASE payment_type WHEN 1 THEN 'Credit card' WHEN 2 THEN 'Cash'
                                 WHEN 3 THEN 'No charge'   WHEN 4 THEN 'Dispute'
                                 ELSE 'Other' END AS payment,
               COUNT(*) AS trips, ROUND(AVG(tip_pct),2) AS avg_tip_pct
        FROM trips GROUP BY payment ORDER BY trips DESC""",
    "top_zones": """
        SELECT PU_Zone, COUNT(*) AS trips
        FROM trips WHERE PU_Zone IS NOT NULL
        GROUP BY PU_Zone ORDER BY trips DESC LIMIT 10""",
    "top_routes": """
        SELECT CONCAT(PU_Zone, ' -> ', DO_Zone) AS route, COUNT(*) AS trips
        FROM trips WHERE PU_Zone IS NOT NULL AND DO_Zone IS NOT NULL
        GROUP BY PU_Zone, DO_Zone ORDER BY trips DESC LIMIT 10""",
    "borough": """
        SELECT PU_Borough, COUNT(*) AS trips,
               ROUND(AVG(fare_amount),2)   AS avg_fare,
               ROUND(AVG(trip_distance),2) AS avg_miles
        FROM trips WHERE PU_Borough IS NOT NULL
        GROUP BY PU_Borough ORDER BY trips DESC""",
    "distance": """
        SELECT distance_bucket, COUNT(*) AS trips,
               ROUND(AVG(fare_amount),2) AS avg_fare
        FROM trips GROUP BY distance_bucket ORDER BY distance_bucket""",
    "weekend": """
        SELECT pickup_hour, is_weekend, COUNT(*) AS trips
        FROM trips GROUP BY pickup_hour, is_weekend ORDER BY pickup_hour""",
    "speed": """
        SELECT pickup_hour, ROUND(AVG(speed_mph),2) AS avg_speed
        FROM trips GROUP BY pickup_hour ORDER BY pickup_hour""",
    "passengers": """
        SELECT CAST(passenger_count AS INT) AS passengers, COUNT(*) AS trips
        FROM trips GROUP BY passengers ORDER BY passengers""",
}

res = {}
for name, sql in queries.items():
    print(f"\n--- {name} ---")
    sdf = spark.sql(sql)
    sdf.show(30, truncate=False)
    res[name] = sdf.toPandas()

# =============================================================== 4. PLOTS
def save(fig, name):
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=150)
    plt.close(fig)
    print("Plot saved:", PLOTS / name)

# 1 trips by hour
d = res["by_hour"]
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(d["pickup_hour"], d["trips"], color="gold")
ax.set(title="Trips by Pickup Hour", xlabel="Hour", ylabel="Trips")
ax.set_xticks(range(24))
save(fig, "01_trips_by_hour.png")

# 2 trips by day of week
d = res["by_day"]
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(d["pickup_day"], d["trips"], color="steelblue")
ax.set(title="Trips by Day of Week", ylabel="Trips")
save(fig, "02_trips_by_day.png")

# 3 daily trend
d = res["daily"]
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(d["pickup_date"], d["trips"], marker="o", color="orangered")
ax.set(title="Daily Trips - January 2025", ylabel="Trips")
fig.autofmt_xdate()
save(fig, "03_daily_trips.png")

# 4 payment pie
d = res["payment"]
fig, ax = plt.subplots(figsize=(5, 5))
ax.pie(d["trips"], labels=d["payment"], autopct="%1.1f%%")
ax.set_title("Payment Types")
save(fig, "04_payment.png")

# 5 top pickup zones
d = res["top_zones"].iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(d["PU_Zone"], d["trips"], color="seagreen")
ax.set(title="Top 10 Pickup Zones", xlabel="Trips")
save(fig, "05_top_zones.png")

# 6 top routes
d = res["top_routes"].iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(d["route"], d["trips"], color="mediumpurple")
ax.set(title="Top 10 Routes", xlabel="Trips")
save(fig, "06_top_routes.png")

# 7 borough: trips + avg fare
d = res["borough"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(d["PU_Borough"], d["trips"], color="darkorange")
axes[0].set_title("Trips by Pickup Borough")
axes[1].bar(d["PU_Borough"], d["avg_fare"], color="tomato")
axes[1].set_title("Average Fare by Pickup Borough ($)")
for a in axes:
    plt.setp(a.get_xticklabels(), rotation=30)
save(fig, "07_borough.png")

# 8 distance buckets
d = res["distance"]
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(d["distance_bucket"], d["avg_fare"], color="skyblue")
ax.set(title="Average Fare by Trip Distance", ylabel="$")
save(fig, "08_distance_fare.png")

# 9 weekday vs weekend (share of each day type's trips)
d = res["weekend"]
fig, ax = plt.subplots(figsize=(8, 4))
for flag, label in ((False, "Weekday"), (True, "Weekend")):
    s = d[d["is_weekend"] == flag]
    ax.plot(s["pickup_hour"], s["trips"] / s["trips"].sum() * 100, marker="o", label=label)
ax.set(title="Hourly Demand: Weekday vs Weekend", xlabel="Hour", ylabel="% of trips")
ax.set_xticks(range(24))
ax.legend()
save(fig, "09_weekday_vs_weekend.png")

# 10 average speed by hour
d = res["speed"]
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(d["pickup_hour"], d["avg_speed"], marker="o", color="teal")
ax.set(title="Average Speed by Hour", xlabel="Hour", ylabel="mph")
ax.set_xticks(range(24))
save(fig, "10_speed_by_hour.png")

# 11 histograms (2% random sample so toPandas stays small)
pdf = (df.select("trip_distance", "fare_amount", "duration_min", "tip_pct")
         .sample(False, 0.02, seed=42).toPandas())
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
axes[0, 0].hist(pdf["trip_distance"].clip(upper=20), bins=50, color="#4dabf7")
axes[0, 0].set_title("Trip distance (mi, capped at 20)")
axes[0, 1].hist(pdf["fare_amount"].clip(upper=100), bins=50, color="#69db7c")
axes[0, 1].set_title("Fare ($, capped at 100)")
axes[1, 0].hist(pdf["duration_min"].clip(upper=90), bins=50, color="#ffa94d")
axes[1, 0].set_title("Duration (min, capped at 90)")
axes[1, 1].hist(pdf["tip_pct"].dropna().clip(upper=50), bins=50, color="#da77f2")
axes[1, 1].set_title("Tip % of fare (capped at 50)")
save(fig, "11_distributions.png")

# 12 correlation heatmap of numeric columns
corr = (df.select("trip_distance", "duration_min", "fare_amount",
                  "tip_amount", "total_amount", "passenger_count")
          .sample(False, 0.1, seed=42).toPandas().corr())
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)))
ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im)
ax.set_title("Correlation Matrix")
save(fig, "12_correlation.png")

spark.stop()
print("\nDone. Plots in:", PLOTS)