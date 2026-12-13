#!/usr/bin/env python3
"""
Build (and execute) the Phase 1-3 Jupyter notebooks so the submission has executed
notebooks with preserved cell outputs for the whole pipeline:

  notebooks/phase1_dataset_and_hdfs.ipynb
  notebooks/phase2_cleaning_eda.ipynb
  notebooks/phase3_mapreduce_vs_spark.ipynb
  (notebooks/phase4_mllib.ipynb is built by scripts/phase4/build_notebook.py)

  python scripts/build_notebooks.py --execute            # all three
  python scripts/build_notebooks.py --execute --only 2   # just phase 2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

SETUP = """import os, sys, json
from pathlib import Path
ROOT = Path.cwd()
while not (ROOT / "scripts").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import pandas as pd
pd.set_option("display.width", 200, "display.max_columns", 30)
from IPython.display import Image, display
print("Project root:", ROOT)"""


def phase1():
    c = [md("""# Phase 1 — Problem Definition, Dataset Acquisition & HDFS Storage
**Dataset:** NYC TLC Yellow Taxi Trip Records, January 2025 + Taxi Zone Lookup
* Trip data: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet
* Zone lookup: https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv
* Landing page: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

This notebook re-verifies the dataset profile from the raw Parquet file (size, schema, nulls, anomalies),
then shows the HDFS storage evidence captured by `scripts/02_upload_to_hdfs.sh`."""),
         code(SETUP),
         md("## 1. Size check against the project minimum (500k rows / 200 MB)"),
         code("""import pyarrow.parquet as pq
raw = ROOT / "data/raw/yellow_tripdata_2025-01.parquet"
meta = pq.ParquetFile(raw).metadata
prof = json.loads((ROOT / "logs/dataset_profile.json").read_text())
print(f"Parquet rows    : {meta.num_rows:,}  (minimum 500,000 -> {meta.num_rows/5e5:.2f}x)")
print(f"Parquet columns : {meta.num_columns}")
print(f"Parquet size    : {raw.stat().st_size/2**20:.2f} MB")
print("CSV export size : 370.12 MB (388,095,947 bytes, see logs/01_dataset_verification.log)")"""),
         md("## 2. Schema, missing values and anomalies (Veracity)"),
         code("""df = pd.read_parquet(raw)
print(df.dtypes.to_string())
nulls = df.isna().sum(); nulls = nulls[nulls > 0]
pd.DataFrame({"nulls": nulls, "pct": (100 * nulls / len(df)).round(2)})"""),
         code("""checks = {
    "fare_amount <= 0": (df.fare_amount <= 0).sum(),
    "total_amount <= 0": (df.total_amount <= 0).sum(),
    "trip_distance <= 0": (df.trip_distance <= 0).sum(),
    "trip_distance > 100 mi": (df.trip_distance > 100).sum(),
    "passenger_count == 0": (df.passenger_count == 0).sum(),
    "dropoff before pickup": (df.tpep_dropoff_datetime < df.tpep_pickup_datetime).sum(),
    "pickup outside Jan 2025": ((df.tpep_pickup_datetime < "2025-01-01") | (df.tpep_pickup_datetime >= "2025-02-01")).sum(),
    "exact duplicate rows": df.duplicated().sum(),
}
pd.DataFrame({"rows": checks}).assign(pct=lambda t: (100 * t.rows / len(df)).round(3))"""),
         code("""print("payment_type distribution:")
print(df.payment_type.value_counts().rename({1:"Credit card",2:"Cash",3:"No charge",4:"Dispute",0:"Flex fare / unknown",5:"Unknown"}).to_string())
print("\\nRaw trip_distance mean vs median:", round(df.trip_distance.mean(), 2), "vs", df.trip_distance.median())
print("CBD congestion fee charged on", f"{(df.cbd_congestion_fee > 0).mean():.2%}", "of trips")
zones = pd.read_csv(ROOT / "data/lookup/taxi_zone_lookup.csv")
print("Zone lookup:", len(zones), "zones,", zones.Borough.nunique(), "boroughs; PU id match:",
      f"{df.PULocationID.isin(zones.LocationID).mean():.2%}")
del df"""),
         md("## 3. HDFS storage structure and health (captured on the Hadoop 3.4.2 cluster)"),
         code("""for f in ["03_hdfs_ls.txt", "04_hdfs_du.txt"]:
    print(f"===== {f} =====")
    print((ROOT / "logs/sections" / f).read_text())
fsck = (ROOT / "logs/sections/05_hdfs_fsck.txt").read_text().splitlines()
print("===== fsck summary =====")
print("\\n".join(l for l in fsck if any(k in l for k in ["Status", "Total blocks", "Missing", "Corrupt", "Total size", "Number of data-nodes"])))"""),
         code("""for f in sorted((ROOT / "screenshots").glob("0*.png")):
    print(f.name); display(Image(filename=str(f), width=900))"""),
         md("""## 4. Summary
* 3,475,226 rows × 20 columns (6.95× the 500k minimum); 370.12 MB as CSV (3 HDFS blocks of 128 MB) and 56.42 MB as Parquet.
* 15.54 % of rows have nulls in five columns — exactly the `payment_type = 0` flex-fare group, so they are flagged and imputed in Phase 2 rather than dropped.
* Veracity problems (negative fares, zero/absurd distances, reversed timestamps) skew raw means (distance mean 5.86 mi vs median 1.67 mi) and are removed in Phase 2.
* HDFS fsck: HEALTHY, 6 blocks, 0 missing/corrupt. No Spark session is used in this notebook.""")]
    return c


def phase2():
    c = [md("""# Phase 2 — Distributed Cleaning, Preprocessing & Exploratory Data Analysis (PySpark)
All processing runs in **PySpark DataFrames / Spark SQL** on the full 3.48 M-row January 2025 file.
The logic lives in `scripts/04_pyspark_cleaning_eda.py`; this notebook calls its functions step by step so each result is visible.
Only small aggregated results are converted to pandas for plotting."""),
         code(SETUP + """
import importlib
eda = importlib.import_module("scripts.04_pyspark_cleaning_eda")
from scripts.phase4.spark_utils import build_spark_session
spark = build_spark_session("Phase2_Notebook", driver_memory="6g")
spark.conf.set("spark.sql.session.timeZone", "UTC")
print("Spark", spark.version)"""),
         md("## 1. Load raw data (Parquet) and the zone lookup"),
         code("""raw, zones = eda.load(spark)
print(f"raw rows: {raw.count():,}  columns: {len(raw.columns)}")
raw.printSchema()
print("Null counts:", eda.null_counts(raw))"""),
         code("""before = eda.profile(eda.add_duration(raw), "raw")
pd.DataFrame({k: v for k, v in before.items() if isinstance(v, dict)}).T"""),
         md("""## 2. Cleaning
* **Missing values:** the 540k-row null block is the `payment_type = 0` (flex fare) group → kept, flagged `is_flex_fare`, passenger_count imputed with the median (1), surcharges filled with 0.
* **Inconsistencies:** `store_and_fwd_flag` trimmed/upper-cased (null → `U`), RatecodeID 99 → 1.
* **Invalid records:** 10 domain rules, counted as a waterfall (each row charged to the first rule it fails).
* **Duplicates:** exact duplicates, then business-key duplicates (vendor, timestamps, zones, amount)."""),
         code("""clean_df, audit = eda.clean(raw)
pd.DataFrame(audit["waterfall"])"""),
         md("## 3. Feature engineering + broadcast join with the zone lookup"),
         code("""df = eda.engineer(clean_df, zones).cache()
audit["profile_before"] = before
audit["profile_after"] = eda.profile(df, "cleaned")
print(f"cleaned rows: {df.count():,} ({100*df.count()/audit['rows_before']:.2f}% retained)")
df.select("pickup_date","pickup_hour","pickup_day","is_weekend","time_band","tip_pct","fare_per_mile",
          "is_airport","cbd_charged","distance_bucket","PU_Borough","PU_Zone","DO_Zone").show(5, truncate=False)"""),
         code("""pd.DataFrame({k: v for k, v in audit["profile_after"].items() if isinstance(v, dict)}).T"""),
         md("## 4. Outliers (IQR) and statistical analysis"),
         code("""audit["iqr_outliers_flagged"] = eda.iqr_outliers(df)
pd.DataFrame(audit["iqr_outliers_flagged"]).T"""),
         code("""stats = eda.statistics(df)
audit["statistics"] = stats
display(pd.DataFrame(stats["pearson_correlation"]))
pd.DataFrame({"skewness": stats["skewness"], "kurtosis": stats["kurtosis"]})"""),
         md("## 5. Spark SQL exploratory analysis (aggregations, filters, joins, window functions)"),
         code("""res = eda.run_sql(spark, df, show=False)
for name in ["overview", "borough", "day_of_week", "top_zone_per_borough", "distance_bucket"]:
    print(f"--- {name} ---"); display(res[name])"""),
         code("""for name in ["cbd_pre_post", "cbd_pre_post_weekday_matched", "cbd_by_pickup_borough", "cbd_top_corridors"]:
    print(f"--- {name} ---"); display(res[name])"""),
         code("""for name in ["payment", "tip_by_distance", "tip_airport_vs_city", "tip_by_borough", "top_routes", "zone_flow_imbalance"]:
    print(f"--- {name} ---"); display(res[name])"""),
         md("## 6. Visualisations"),
         code("""sample_pdf = (df.select("trip_distance","fare_amount","duration_min","tip_pct","payment_type")
                .sample(False, 0.02, seed=42).toPandas())
saved = eda.make_plots(res, audit, stats, sample_pdf)
for f in saved:
    print(f); display(Image(filename=str(ROOT / "screenshots/phase2" / f), width=850))"""),
         md("""## 7. Interpretation
See `docs/phase2_report_section.md` for the full write-up. Main points:
* Cleaning keeps ~93 % of trips; removing invalid rows pulls the mean distance from 5.86 mi to ~3.2 mi.
* Demand peaks at 17-18 h on weekdays; weekends shift to late night. Speeds fall to their minimum in the weekday afternoon peak.
* Manhattan is ~90 % of pickups, but airports (JFK, LaGuardia) are the top two revenue zones.
* From Jan 5 roughly 3 in 4 trips pay the $0.75 CBD fee; average rider cost rises by about that amount.
* Credit-card trips are the only ones with recorded tips; tip % is highest on short trips."""),
         code("""df.unpersist()
spark.stop()
print("Spark session stopped cleanly.")""")]
    return c


def phase3():
    c = [md("""# Phase 3 — Hadoop MapReduce vs PySpark: Correctness & Performance
**Task (answers Q5):** per pickup zone, count valid trips and sum revenue / fare / tip / distance, with the same 5 validity filters in every engine.

1. Run all four implementations live on the 10k sample: Hadoop-Streaming scripts (`mapper.py | sort | combiner.py | reducer.py`), Pandas, PySpark RDD and PySpark DataFrame.
2. Check that they agree, and that they match the committed HDFS Hadoop Streaming output.
3. Present the full benchmark (10k → 3.48 M rows) that was run on the Hadoop 3.4.2 HDFS cluster (`scripts/phase3/run_benchmarks.py`)."""),
         code(SETUP + """
import subprocess, time
SAMPLE = ROOT / "data/sample/yellow_tripdata_2025-01_sample_10k.csv"
OUT = ROOT / "outputs/phase3/notebook_10k"; OUT.mkdir(parents=True, exist_ok=True)
for f in ["mapper.py", "combiner.py", "reducer.py"]:
    print(f"===== scripts/phase3/{f} =====")
    print((ROOT / "scripts/phase3" / f).read_text()[:1400])"""),
         md("## 1. Hadoop Streaming logic, simulated locally (map → sort/shuffle → combine → reduce)"),
         code("""def run_mr(path):
    t0 = time.perf_counter()
    py = sys.executable
    lines = path.read_text().splitlines(keepends=True)
    mapped = subprocess.run([py, "scripts/phase3/mapper.py"], input="".join(lines), capture_output=True, text=True, check=True).stdout
    shuffled = "".join(sorted(mapped.splitlines(keepends=True)))           # Hadoop sort phase
    combined = subprocess.run([py, "scripts/phase3/combiner.py"], input=shuffled, capture_output=True, text=True, check=True).stdout
    reduced = subprocess.run([py, "scripts/phase3/reducer.py"], input="".join(sorted(combined.splitlines(keepends=True))),
                             capture_output=True, text=True, check=True).stdout
    print(f"map records: {len(mapped.splitlines()):,} -> combiner records: {len(combined.splitlines()):,} "
          f"-> reducer keys: {len(reduced.splitlines()):,}  ({time.perf_counter()-t0:.2f}s)")
    return reduced
reduced = run_mr(SAMPLE)
print(reduced[:300])"""),
         code("""def parse_reducer(text):
    rows = []
    for line in text.strip().splitlines():
        key, val = line.split("\\t")
        v = val.split(",")
        rows.append({"PULocationID": int(key), "trip_count": int(v[0]), "total_revenue": float(v[1])})
    return pd.DataFrame(rows).sort_values("PULocationID").reset_index(drop=True)
mr_local = parse_reducer(reduced)
mr_hdfs = pd.read_csv(ROOT / "outputs/phase3/10k/hadoop_streaming_result.csv")
m = mr_local.merge(mr_hdfs[["PULocationID","trip_count","total_revenue"]], on="PULocationID", suffixes=("_local","_hdfs"))
print("zones:", len(mr_local), "| trips:", mr_local.trip_count.sum())
print("max |revenue diff| vs HDFS run:", (m.total_revenue_local - m.total_revenue_hdfs).abs().max().round(6),
      "| trip counts equal:", bool((m.trip_count_local == m.trip_count_hdfs).all()))"""),
         md("## 2. Pandas, PySpark RDD and PySpark DataFrame on the same input"),
         code("""from scripts.phase3.task_pandas import run_pandas_task
from scripts.phase3.task_pyspark_rdd import run_pyspark_rdd_task
from scripts.phase3.task_pyspark_df import run_pyspark_df_task
from scripts.phase4.spark_utils import configure_spark_env
configure_spark_env()
metrics = [run_pandas_task(SAMPLE, OUT / "pandas.csv"),
           run_pyspark_rdd_task(SAMPLE, OUT / "pyspark_rdd.csv"),
           run_pyspark_df_task(SAMPLE, OUT / "pyspark_df.csv")]
pd.DataFrame(metrics)[["engine","valid_trips","active_zones","total_revenue","compute_seconds","elapsed_seconds"]]"""),
         code("""res = {"hadoop_streaming": mr_local}
for e in ["pandas", "pyspark_rdd", "pyspark_df"]:
    res[e] = pd.read_csv(OUT / f"{e}.csv")[["PULocationID","trip_count","total_revenue"]]
base = res["hadoop_streaming"].set_index("PULocationID")
rows = []
for e, d in res.items():
    d = d.set_index("PULocationID").reindex(base.index)
    rows.append({"engine": e, "zones": len(d), "trips": int(d.trip_count.sum()),
                 "revenue": round(d.total_revenue.sum(), 2),
                 "max_abs_revenue_diff_vs_MR": round((d.total_revenue - base.total_revenue).abs().max(), 6),
                 "counts_identical": bool((d.trip_count == base.trip_count).all())})
pd.DataFrame(rows)"""),
         md("## 3. Full benchmark on HDFS (Hadoop 3.4.2, 12-core machine): 10k → 3.48 M rows"),
         code("""bench = pd.read_csv(ROOT / "outputs/phase3/benchmark_results.csv")
display(bench.pivot(index="size_label", columns="engine", values="elapsed_seconds")
             .reindex(["10k","100k","500k","1M","full_3.48M"]))
corr = json.loads((ROOT / "outputs/phase3/correctness_verification.json").read_text())
pd.DataFrame([{"size": s, "engine": r["engine"], "passed": r["passed"], "zones": r["active_zones_cand"],
               "valid_trips": r["total_valid_trips"], "max_revenue_diff": r["max_abs_diff"]["total_revenue"]}
              for s, rs in corr.items() for r in rs])"""),
         code("""log = (ROOT / "logs/phase3/hadoop_streaming_1M.log").read_text().splitlines()
print("\\n".join(l for l in log if any(k in l for k in ["Map input records", "Map output records", "Combine input",
      "Combine output", "Reduce input records", "Map output materialized bytes", "completed successfully"])))"""),
         code("""for f in sorted((ROOT / "screenshots/phase3").glob("*.png")):
    print(f.name); display(Image(filename=str(f), width=850))"""),
         md("""## 4. Interpretation
* **Correctness:** all four engines give identical trip counts and revenue per zone (max difference $0.000000) at every size.
* **Speed at this scale:** Pandas is fastest (0.48 s on 3.48 M rows) because the data fits in RAM and there is no JVM or task scheduling overhead. Spark has a fixed ~1.5-2 s overhead; Hadoop Streaming pays for process start-up, text parsing in Python and disk-based shuffle.
* **Scaling:** Spark throughput rises ~300× from 10k to 3.48 M rows (overhead amortised) while Pandas memory grows linearly (786 MB peak for one month). Beyond one machine's RAM (a full year ≈ 40 M rows) only the distributed engines scale out.
* **Combiner:** pre-aggregating on the map side cut shuffle volume by 99.8 % (25.5 MB → 51 KB on 1 M rows)."""),
         code("""from pyspark.sql import SparkSession
spark = SparkSession.getActiveSession()
if spark is not None:
    spark.stop()
print("No Spark session left running (task scripts call spark.stop() themselves).")""")]
    return c


BUILDERS = {"1": ("phase1_dataset_and_hdfs.ipynb", phase1), "2": ("phase2_cleaning_eda.ipynb", phase2),
            "3": ("phase3_mapreduce_vs_spark.ipynb", phase3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--only", choices=list(BUILDERS), nargs="*")
    a = ap.parse_args()
    NB_DIR.mkdir(exist_ok=True)
    for key in a.only or BUILDERS:
        name, fn = BUILDERS[key]
        nb = nbf.v4.new_notebook()
        nb.cells = fn()
        nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        if a.execute:
            from nbclient import NotebookClient
            print("executing", name, flush=True)
            NotebookClient(nb, timeout=3600, kernel_name="python3",
                           resources={"metadata": {"path": str(NB_DIR)}}).execute()
        nbf.write(nb, NB_DIR / name)
        print("wrote", NB_DIR / name, "(executed)" if a.execute else "")


if __name__ == "__main__":
    main()
