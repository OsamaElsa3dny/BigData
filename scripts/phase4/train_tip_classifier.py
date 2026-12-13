#!/usr/bin/env python3
"""
Phase 4 (Team 4) — PySpark MLlib Generous-Tip Classification (Q3 / Q6).

Problem: for Credit-Card trips (the only payment type that records tips), predict
whether the passenger tips >= 20% of the metered fare (`is_generous_tip`).
Features: trip kinematics, cyclical time, zone/borough/service-zone, vendor, rate code,
CBD policy window and the metered `fare_amount` (known before the tip decision).
Excluded (leakage): tip_amount, tip_pct, total_amount, is_generous_tip.

Models compared on one identical 80/20 split (seed=42):
  Logistic Regression (tuned), Random Forest Classifier, GBT Classifier.
Metrics: AUC-ROC, AUC-PR, accuracy, weighted F1, precision/recall of the positive class.
Always calls spark.stop() in a finally block.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase4.spark_utils import (  # noqa: E402
    assert_no_target_leakage,
    build_spark_session,
    configure_spark_env,
    extract_feature_names,
)

CLEAN_PARQUET_FULL = PROJECT_ROOT / "data" / "processed" / "yellow_tripdata_2025-01_mllib.parquet"
CLEAN_PARQUET_SAMPLE = PROJECT_ROOT / "data" / "processed" / "yellow_tripdata_2025-01_mllib_sample10k.parquet"
HDFS_CLEAN_PARQUET = "hdfs://localhost:9000/bigdata_project/processed/yellow_tripdata_2025-01_mllib.parquet"
OUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "phase4"
LOG_DIR_DEFAULT = PROJECT_ROOT / "logs" / "phase4"

NUMERIC_INPUTS = [
    "trip_distance", "duration_min", "speed_mph", "passenger_count", "fare_amount",
    "hour_sin", "hour_cos", "is_weekend", "is_rush_hour", "is_night_tariff",
    "is_post_cbd_rollout", "is_same_borough", "is_same_zone", "is_airport_trip",
    "is_manhattan_core",
]
ASSEMBLED_NUMERIC = ["passenger_count_imp" if c == "passenger_count" else c for c in NUMERIC_INPUTS]
CATEGORICAL = ["PU_Borough", "DO_Borough", "PU_service_zone", "DO_service_zone", "ratecode_cat", "vendor_cat"]
FORBIDDEN = {"tip_amount", "tip_pct", "is_generous_tip", "total_amount", "payment_cat", "payment_type"}


def run_tip_classifier(mode="full", master="local[*]", driver_memory="6g",
                       out_dir=OUT_DIR_DEFAULT, log_dir=LOG_DIR_DEFAULT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_sample10k" if mode == "sample" else ""
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    leak = assert_no_target_leakage(NUMERIC_INPUTS + CATEGORICAL, FORBIDDEN, "Q3_Generous_Tip_Classification")
    configure_spark_env()
    t_all = time.perf_counter()
    spark = build_spark_session(f"Phase4_MLlib_Tip_Classifier_{mode}", master, driver_memory)

    from pyspark.ml import Pipeline
    from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
    from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
    from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
    from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
    from pyspark.sql import functions as F

    try:
        log("=" * 84)
        log("PHASE 4 (TEAM 4) — MLLIB GENEROUS-TIP CLASSIFICATION (CREDIT-CARD TRIPS)")
        log(f"Timestamp    : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
        log(f"Mode         : {mode} | Spark {spark.version}")
        log(f"Leakage Check: PASS ({leak['num_input_feature_columns']} input columns)")
        log("=" * 84)

        path = HDFS_CLEAN_PARQUET if mode == "hdfs" else str(CLEAN_PARQUET_SAMPLE if mode == "sample" else CLEAN_PARQUET_FULL)
        df = (spark.read.parquet(path).filter(F.col("payment_type") == 1)
              .withColumn("label", F.col("is_generous_tip").cast("double")))
        n_all = df.count()
        pos_rate = df.agg(F.mean("label")).collect()[0][0]
        log(f"\n[1] CREDIT-CARD COHORT: {n_all:,} trips | generous-tip (>=20%) rate = {pos_rate * 100:.2f}%")

        train_raw, test_raw = df.randomSplit([0.8, 0.2], seed=42)
        idx = [f"{c}_idx" for c in CATEGORICAL]
        ohe = [f"{c}_ohe" for c in CATEGORICAL]
        pipe = Pipeline(stages=[
            Imputer(inputCols=["passenger_count"], outputCols=["passenger_count_imp"], strategy="median"),
            StringIndexer(inputCols=CATEGORICAL, outputCols=idx, handleInvalid="keep"),
            OneHotEncoder(inputCols=idx, outputCols=ohe, handleInvalid="keep", dropLast=True),
            VectorAssembler(inputCols=ASSEMBLED_NUMERIC + ohe, outputCol="raw_features", handleInvalid="keep"),
            StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=False),
        ])
        fm = pipe.fit(train_raw)
        cols = ["features", "raw_features", "label"]
        train = fm.transform(train_raw).select(*cols).cache()
        test = fm.transform(test_raw).select(*cols).cache()
        n_train, n_test = train.count(), test.count()
        names = extract_feature_names(train, "raw_features")
        dim = len(names) if names else int(train.first()["features"].size)
        majority = max(pos_rate, 1 - pos_rate)
        log(f"[2] SPLIT: train={n_train:,} test={n_test:,} | feature dim={dim} | majority-class baseline accuracy={majority * 100:.2f}%")

        roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
        pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")

        def metrics(pred) -> dict:
            mc = lambda m: MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName=m).evaluate(pred)
            return {
                "auc_roc": round(roc.evaluate(pred), 4), "auc_pr": round(pr.evaluate(pred), 4),
                "accuracy": round(mc("accuracy"), 4), "f1_weighted": round(mc("f1"), 4),
                "precision_pos": round(mc("precisionByLabel"), 4) if False else round(
                    MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction",
                                                      metricName="precisionByLabel", metricLabel=1.0).evaluate(pred), 4),
                "recall_pos": round(MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction",
                                                                      metricName="recallByLabel", metricLabel=1.0).evaluate(pred), 4),
            }

        records, preds = [], {}

        def fit_eval(model_id, name, est, hp):
            t0 = time.perf_counter()
            m = est.fit(train)
            tr = time.perf_counter() - t0
            t1 = time.perf_counter()
            p = m.transform(test).cache()
            p.count()
            inf = max(time.perf_counter() - t1, 1e-4)
            mt = metrics(p)
            rec = {"model_id": model_id, "model_name": name, "hyperparameters": hp,
                   "train_seconds": round(tr, 3), "inference_seconds": round(inf, 3), **mt}
            records.append(rec)
            preds[model_id] = (m, p)
            log(f"  - {name}: AUC-ROC={mt['auc_roc']:.4f} AUC-PR={mt['auc_pr']:.4f} Acc={mt['accuracy']:.4f} "
                f"F1={mt['f1_weighted']:.4f} P+={mt['precision_pos']:.4f} R+={mt['recall_pos']:.4f} | train {tr:.1f}s")
            return m

        log("\n[3] LOGISTIC REGRESSION (TrainValidationSplit grid on AUC-ROC)")
        lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=100, standardization=False)
        grid = ParamGridBuilder().addGrid(lr.regParam, [0.001, 0.01, 0.1]).addGrid(lr.elasticNetParam, [0.0, 0.5]).build()
        tvs = TrainValidationSplit(estimator=lr, estimatorParamMaps=grid, evaluator=roc, trainRatio=0.8, seed=42)
        t0 = time.perf_counter()
        tv_model = tvs.fit(train)
        lr_sec = time.perf_counter() - t0
        best = tv_model.bestModel
        t1 = time.perf_counter()
        p = best.transform(test).cache(); p.count()
        inf = max(time.perf_counter() - t1, 1e-4)
        mt = metrics(p)
        records.append({"model_id": "logistic_regression", "model_name": "Logistic Regression (tuned)",
                        "hyperparameters": f"regParam={best.getRegParam()}, elasticNetParam={best.getElasticNetParam()}",
                        "train_seconds": round(lr_sec, 3), "inference_seconds": round(inf, 3), **mt})
        preds["logistic_regression"] = (best, p)
        log(f"  - Logistic Regression: AUC-ROC={mt['auc_roc']:.4f} AUC-PR={mt['auc_pr']:.4f} Acc={mt['accuracy']:.4f} "
            f"F1={mt['f1_weighted']:.4f} | best regParam={best.getRegParam()} enet={best.getElasticNetParam()} | {lr_sec:.1f}s")

        small = mode == "sample"
        log("\n[4] RANDOM FOREST CLASSIFIER")
        rf_m = fit_eval("random_forest", "Random Forest Classifier",
                        RandomForestClassifier(featuresCol="features", labelCol="label",
                                               numTrees=20 if small else 30, maxDepth=8 if small else 10,
                                               minInstancesPerNode=10 if small else 25, seed=42),
                        f"numTrees={20 if small else 30}, maxDepth={8 if small else 10}")
        log("\n[5] GBT CLASSIFIER")
        gbt_m = fit_eval("gbt", "GBT Classifier",
                         GBTClassifier(featuresCol="features", labelCol="label",
                                       maxIter=20 if small else 30, maxDepth=5 if small else 6, stepSize=0.1,
                                       minInstancesPerNode=10 if small else 25, seed=42),
                         f"maxIter={20 if small else 30}, maxDepth={5 if small else 6}")

        winner = max(records, key=lambda r: r["auc_roc"])["model_id"]
        log(f"\n[6] WINNING CLASSIFIER BY AUC-ROC: {winner}")

        names = names if len(names) == dim else [f"feature_{i}" for i in range(dim)]
        fi = pd.DataFrame({
            "feature_name": names,
            "gbt_importance": [round(float(v), 6) for v in gbt_m.featureImportances.toArray()],
            "rf_importance": [round(float(v), 6) for v in rf_m.featureImportances.toArray()],
            "lr_std_coefficient": [round(float(v), 6) for v in preds["logistic_regression"][0].coefficients.toArray()],
        }).sort_values("gbt_importance", ascending=False)
        fi.to_csv(out_dir / f"classification_feature_importance{suffix}.csv", index=False)
        log("\n[7] TOP 10 FEATURES\n" + fi.head(10).to_string(index=False))

        # confusion matrix + ROC curve points for winner
        wp = preds[winner][1]
        cm = (wp.groupBy("label", "prediction").count().toPandas()
              .rename(columns={"count": "n"}).sort_values(["label", "prediction"]))
        cm.to_csv(out_dir / f"classification_confusion_matrix{suffix}.csv", index=False)
        from pyspark.ml.functions import vector_to_array
        sc = (wp.withColumn("p1", vector_to_array("probability")[1]).select("label", "p1")
              .sample(False, min(1.0, 20000 / max(n_test, 1)), seed=42).limit(20000).toPandas())
        sc.to_csv(out_dir / f"classification_scores_sample{suffix}.csv", index=False)

        for _, (_, pdf) in preds.items():
            pdf.unpersist()
        train.unpersist(); test.unpersist()

        comp = pd.DataFrame(records)
        comp.to_csv(out_dir / f"classification_model_comparison{suffix}.csv", index=False)
        log("\n[8] FINAL CLASSIFICATION COMPARISON\n" + comp.to_string(index=False))
        total = time.perf_counter() - t_all
        log(f"\nCompleted tip classification in {total:.2f}s.")
        payload = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                   "task": "Generous tip (>=20%) classification on credit-card trips", "mode": mode,
                   "spark_version": spark.version, "cohort_rows": int(n_all), "train_rows": int(n_train),
                   "test_rows": int(n_test), "positive_rate": round(float(pos_rate), 4),
                   "majority_baseline_accuracy": round(float(majority), 4), "feature_dimension": dim,
                   "leakage_audit": leak, "winning_model_id": winner, "models": records,
                   "elapsed_seconds": round(total, 3)}
        (out_dir / f"classification_metrics{suffix}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        (log_dir / f"03_tip_classification{suffix}.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return payload
    finally:
        spark.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 4C: MLlib generous-tip classification")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--sample", action="store_true")
    g.add_argument("--hdfs", action="store_true")
    ap.add_argument("--master", default="local[*]")
    ap.add_argument("--driver-memory", default="6g")
    a = ap.parse_args()
    run_tip_classifier("sample" if a.sample else ("hdfs" if a.hdfs else "full"), a.master, a.driver_memory)


if __name__ == "__main__":
    main()
