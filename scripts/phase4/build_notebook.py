#!/usr/bin/env python3
"""
Phase 4 — Build (and optionally execute) the Phase 4 MLlib Jupyter notebook.

  python scripts/phase4/build_notebook.py            # build only
  python scripts/phase4/build_notebook.py --execute  # build + execute, preserving cell outputs

Execution starts Spark (needs a local socket), so run it from a normal terminal.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent.parent
NB_PATH = ROOT / "notebooks" / "phase4_mllib.ipynb"


def md(t):
    return nbf.v4.new_markdown_cell(t)


def code(t):
    return nbf.v4.new_code_cell(t)


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    c = []
    c.append(md("""# Phase 4 — Advanced Analytics with PySpark MLlib
**NYC TLC Yellow Taxi, January 2025** · Track chosen: **Machine Learning using MLlib**

* **Task A (regression, Q6):** predict `total_amount` from non-leaking trip features — Linear Regression vs Random Forest vs GBT (+ mean baseline).
* **Task B (classification, Q3):** predict a generous tip (≥ 20 % of fare) on credit-card trips — Logistic Regression vs Random Forest vs GBT.

The notebook (1) starts Spark, (2) inspects the cleaned MLlib dataset, (3) trains and compares two regression algorithms **live** on a 10 % sample of the cleaned data, (4) shows the saved **full-data** results from `scripts/phase4/*.py`, and (5) stops Spark cleanly."""))
    c.append(code("""import os, sys, json
from pathlib import Path
ROOT = Path.cwd()
while not (ROOT / "scripts").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import pandas as pd
pd.set_option("display.width", 200, "display.max_columns", 30)
from scripts.phase4.spark_utils import build_spark_session, configure_spark_env
print("Project root:", ROOT)
print(configure_spark_env())
spark = build_spark_session("Phase4_Notebook", driver_memory="4g")
print("Spark", spark.version)"""))
    c.append(md("## 1. Cleaned MLlib dataset (output of `prepare_mllib_dataset.py`)"))
    c.append(code("""audit = json.loads((ROOT/"outputs/phase4/cleaning_and_feature_audit.json").read_text())
print(f"raw rows {audit['raw_rows']:,} -> cleaned {audit['cleaned_rows']:,} ({audit['retention_pct']}% retained)")
pd.DataFrame(audit["cleaning_waterfall"])"""))
    c.append(code("""from pyspark.sql import functions as F
df = spark.read.parquet(str(ROOT/"data/processed/yellow_tripdata_2025-01_mllib.parquet"))
print("rows:", df.count(), "| columns:", len(df.columns))
df.printSchema()
df.select("trip_distance","duration_min","speed_mph","fare_amount","total_amount").summary().show()"""))
    c.append(md("""## 2. Live MLlib pipeline on a 10 % sample
Same design as the production scripts: **split first**, fit Imputer → StringIndexer → OneHotEncoder → VectorAssembler → StandardScaler **only on the training split**, and exclude every monetary component of `total_amount` (leakage guard)."""))
    c.append(code("""from scripts.phase4.spark_utils import assert_no_target_leakage
from scripts.phase4.train_fare_regression import (RAW_NUMERIC_INPUTS, ASSEMBLED_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES, FORBIDDEN_FARE_LEAK_COLS, evaluate_predictions)
print(assert_no_target_leakage(RAW_NUMERIC_INPUTS + CATEGORICAL_FEATURES, FORBIDDEN_FARE_LEAK_COLS, "notebook_fare"))

from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor

data = df.sample(False, 0.10, seed=42).withColumn("label", F.col("total_amount"))
train_raw, test_raw = data.randomSplit([0.8, 0.2], seed=42)
idx = [f"{c}_idx" for c in CATEGORICAL_FEATURES]; ohe = [f"{c}_ohe" for c in CATEGORICAL_FEATURES]
pipe = Pipeline(stages=[
    Imputer(inputCols=["passenger_count"], outputCols=["passenger_count_imp"], strategy="median"),
    StringIndexer(inputCols=CATEGORICAL_FEATURES, outputCols=idx, handleInvalid="keep"),
    OneHotEncoder(inputCols=idx, outputCols=ohe, handleInvalid="keep"),
    VectorAssembler(inputCols=ASSEMBLED_NUMERIC_FEATURES + ohe, outputCol="raw_features", handleInvalid="keep"),
    StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=False)])
fm = pipe.fit(train_raw)
train = fm.transform(train_raw).select("features","label").cache()
test = fm.transform(test_raw).select("features","label").cache()
print("train rows:", train.count(), "| test rows:", test.count())"""))
    c.append(code("""import time
rows = []
for name, est in [("Linear Regression", LinearRegression(regParam=0.001, elasticNetParam=0.0, maxIter=100, standardization=False)),
                  ("Random Forest", RandomForestRegressor(numTrees=20, maxDepth=8, minInstancesPerNode=25, seed=42))]:
    t0 = time.perf_counter(); m = est.fit(train); sec = time.perf_counter() - t0
    r = evaluate_predictions(m.transform(test)); r.update(model=name, train_seconds=round(sec, 2)); rows.append(r)
pd.DataFrame(rows)[["model","rmse","mae","r2","within_5usd_pct","train_seconds"]]"""))
    c.append(md("## 3. Full-data results (3.23 M cleaned trips; 2.59 M train / 0.65 M test)"))
    c.append(code("""pd.read_csv(ROOT/"outputs/phase4/regression_model_comparison.csv").drop(columns=["hyperparameters"])"""))
    c.append(code("""pd.read_csv(ROOT/"outputs/phase4/classification_model_comparison.csv").drop(columns=["hyperparameters"])"""))
    c.append(code("""from IPython.display import Image, display
for f in sorted((ROOT/"screenshots/phase4").glob("*.png")):
    print(f.name); display(Image(filename=str(f)))"""))
    c.append(md("""## 4. Interpretation
* **Trip distance dominates** fares (GBT importance 0.71); duration is second. Tree ensembles beat the linear model (RMSE \\$4.41 vs \\$5.22, R² 0.953 vs 0.934) because airport flat fares and rate codes are non-linear.
* **Hardest segment:** airport trips (RMSE ≈ \\$10, only ~61 % within \\$5) — flat fares, tolls and surcharges not in the feature set.
* **Tip classification is weak** (AUC-ROC ≈ 0.62; accuracy 78.1 % vs 76.5 % majority baseline): tipping is behavioural and not explained by trip features alone.
* Adding data helps GBT but not the linear model (learning curve), while linear training stays ~1 s."""))
    c.append(code("""spark.stop()
print("Spark session stopped cleanly.")"""))
    nb.cells = c
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    nb = build()
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if a.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbf.write(nb, NB_PATH)
    print("wrote", NB_PATH, "(executed)" if a.execute else "(not executed)")


if __name__ == "__main__":
    main()
