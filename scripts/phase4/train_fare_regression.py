#!/usr/bin/env python3
"""
Phase 4 (Team 4 / Roles A & B) — PySpark MLlib Trip Total Fare Prediction (Q6)

Problem Definition:
  Predict total passenger trip charge (`total_amount`, USD) from strictly non-leaking
  physical trip kinematics, cyclical temporal encodings, January 2025 CBD congestion
  policy window, vendor/payment/rate metadata, and pickup/dropoff zone lookup attributes.
  All 9 monetary component columns (`fare_amount`, `tip_amount`, `tolls_amount`, `extra`,
  `mta_tax`, `improvement_surcharge`, `congestion_surcharge`, `Airport_fee`,
  `cbd_congestion_fee`) are programmatically excluded to prevent target leakage.

MLlib Pipeline & Models Compared on Identical 80/20 Train/Test Split (seed=42):
  - Feature Pipeline (fit strictly on train split):
      Imputer (median) -> StringIndexer (handleInvalid='keep') -> OneHotEncoder
      -> VectorAssembler -> StandardScaler (withStd=True, withMean=False)
  - Baseline: Training-Mean Constant Predictor
  - Algorithm 1: ElasticNet Regularized Linear Regression (tuned via TrainValidationSplit)
  - Algorithm 2: Random Forest Regressor (30 trees, maxDepth=10)
  - Algorithm 3: Gradient-Boosted Tree Regressor (GBTRegressor, 30 boosting iterations, maxDepth=6)

Always calls `spark.stop()` cleanly in a `finally:` block.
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

RAW_NUMERIC_INPUTS = [
    "trip_distance",
    "duration_min",
    "speed_mph",
    "passenger_count",
    "is_flex_fare_missing_meta",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "is_rush_hour",
    "is_night_tariff",
    "is_post_cbd_rollout",
    "is_same_borough",
    "is_same_zone",
    "is_airport_trip",
    "is_manhattan_core",
]

ASSEMBLED_NUMERIC_FEATURES = [
    "passenger_count_imp" if c == "passenger_count" else c for c in RAW_NUMERIC_INPUTS
]

CATEGORICAL_FEATURES = [
    "PU_Borough",
    "DO_Borough",
    "PU_service_zone",
    "DO_service_zone",
    "ratecode_cat",
    "payment_cat",
    "vendor_cat",
]

FORBIDDEN_FARE_LEAK_COLS = {
    "total_amount",
    "fare_amount",
    "tip_amount",
    "tip_pct",
    "is_generous_tip",
    "tolls_amount",
    "extra",
    "mta_tax",
    "improvement_surcharge",
    "congestion_surcharge",
    "congestion_surcharge_clean",
    "Airport_fee",
    "Airport_fee_clean",
    "cbd_congestion_fee",
    "cbd_congestion_fee_clean",
}


def evaluate_predictions(pred_df, label_col: str = "label", pred_col: str = "prediction") -> dict[str, float]:
    """Compute RMSE, MAE, R2, and within-$2 / within-$5 accuracy in a single distributed pass."""
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.sql import functions as F

    rmse = RegressionEvaluator(labelCol=label_col, predictionCol=pred_col, metricName="rmse").evaluate(pred_df)
    mae = RegressionEvaluator(labelCol=label_col, predictionCol=pred_col, metricName="mae").evaluate(pred_df)
    r2 = RegressionEvaluator(labelCol=label_col, predictionCol=pred_col, metricName="r2").evaluate(pred_df)

    tol_row = pred_df.select(
        (F.abs(F.col(label_col) - F.col(pred_col)) <= 2.0).cast("double").alias("w2"),
        (F.abs(F.col(label_col) - F.col(pred_col)) <= 5.0).cast("double").alias("w5"),
    ).agg(
        (F.mean("w2") * 100.0).alias("within_2usd_pct"),
        (F.mean("w5") * 100.0).alias("within_5usd_pct"),
    ).collect()[0]

    return {
        "rmse": round(float(rmse), 4),
        "mae": round(float(mae), 4),
        "r2": round(float(r2), 4),
        "within_2usd_pct": round(float(tol_row["within_2usd_pct"]), 2),
        "within_5usd_pct": round(float(tol_row["within_5usd_pct"]), 2),
    }


def run_fare_regression(
    mode: str = "full",
    master: str = "local[*]",
    driver_memory: str = "6g",
    out_dir: Path = OUT_DIR_DEFAULT,
    log_dir: Path = LOG_DIR_DEFAULT,
    run_scaling: bool = True,
) -> dict:
    """Train, tune, evaluate, and interpret 3 PySpark MLlib regression algorithms for Q6."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_sample10k" if mode == "sample" else ""
    log_path = log_dir / f"02_fare_regression{suffix}.log"

    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    # Programmatic leak guard before Spark even starts
    leak_audit = assert_no_target_leakage(
        feature_cols=RAW_NUMERIC_INPUTS + CATEGORICAL_FEATURES,
        forbidden_cols=FORBIDDEN_FARE_LEAK_COLS,
        task_name="Q6_Trip_Total_Fare_Regression",
    )

    env_info = configure_spark_env()
    t_all = time.perf_counter()
    spark = build_spark_session(
        app_name=f"Phase4_MLlib_Fare_Regression_{mode}",
        master=master,
        driver_memory=driver_memory,
    )

    from pyspark.ml import Pipeline
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.ml.feature import (
        Imputer,
        OneHotEncoder,
        StandardScaler,
        StringIndexer,
        VectorAssembler,
    )
    from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
    from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
    from pyspark.sql import functions as F

    try:
        log("=" * 84)
        log("PHASE 4 (TEAM 4) — MLLIB TRIP TOTAL FARE REGRESSION PIPELINE (ANSWERING Q6)")
        log(f"Timestamp    : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
        log(f"Mode         : {mode}")
        log(f"Spark Version: {spark.version}")
        log(f"Leakage Check: PASS ({leak_audit['num_input_feature_columns']} verified non-leaking input cols)")
        log("=" * 84)

        if mode == "hdfs":
            input_path = HDFS_CLEAN_PARQUET
        elif mode == "sample":
            input_path = str(CLEAN_PARQUET_SAMPLE)
        else:
            input_path = str(CLEAN_PARQUET_FULL)

        df = spark.read.parquet(input_path).withColumn("label", F.col("total_amount").cast("double"))
        total_rows = df.count()
        log(f"\n[1] LOADED CLEANED DATASET: {input_path} ({total_rows:,} rows)")

        # Deterministic 80/20 train/test split BEFORE fitting any MLlib feature transformer
        train_raw, test_raw = df.randomSplit([0.8, 0.2], seed=42)

        idx_cols = [f"{c}_idx" for c in CATEGORICAL_FEATURES]
        ohe_cols = [f"{c}_ohe" for c in CATEGORICAL_FEATURES]

        imputer = Imputer(
            inputCols=["passenger_count"],
            outputCols=["passenger_count_imp"],
            strategy="median",
        )
        indexer = StringIndexer(
            inputCols=CATEGORICAL_FEATURES,
            outputCols=idx_cols,
            handleInvalid="keep",
        )
        encoder = OneHotEncoder(
            inputCols=idx_cols,
            outputCols=ohe_cols,
            handleInvalid="keep",
            dropLast=True,
        )
        assembler = VectorAssembler(
            inputCols=ASSEMBLED_NUMERIC_FEATURES + ohe_cols,
            outputCol="raw_features",
            handleInvalid="keep",
        )
        scaler = StandardScaler(
            inputCol="raw_features",
            outputCol="features",
            withStd=True,
            withMean=False,
        )

        feature_pipeline = Pipeline(stages=[imputer, indexer, encoder, assembler, scaler])

        log("\n[2] FITTING MLLIB FEATURE PIPELINE STRICTLY ON TRAINING SPLIT (80%, seed=42)")
        t_feat = time.perf_counter()
        feat_model = feature_pipeline.fit(train_raw)

        keep_cols = [
            "features",
            "raw_features",
            "label",
            "trip_distance",
            "duration_min",
            "PU_Borough",
            "DO_Borough",
            "is_airport_trip",
            "is_manhattan_core",
            "is_post_cbd_rollout",
            "payment_cat",
            "ratecode_cat",
        ]
        train_vec = feat_model.transform(train_raw).select(*keep_cols).cache()
        test_vec = feat_model.transform(test_raw).select(*keep_cols).cache()

        n_train = train_vec.count()
        n_test = test_vec.count()
        feat_elapsed = time.perf_counter() - t_feat

        feature_names = extract_feature_names(train_vec, "raw_features")
        vec_dim = len(feature_names) if feature_names else int(train_vec.first()["features"].size)
        imputed_median = float(feat_model.stages[0].surrogateDF.collect()[0][0])

        log(f"  - Train Rows               : {n_train:,} ({n_train / total_rows * 100:.2f}%)")
        log(f"  - Test Rows                : {n_test:,} ({n_test / total_rows * 100:.2f}%)")
        log(f"  - Train-Only Median Imputed passenger_count: {imputed_median:.2f}")
        log(f"  - Assembled Vector Dim     : {vec_dim} features ({len(ASSEMBLED_NUMERIC_FEATURES)} numeric + {vec_dim - len(ASSEMBLED_NUMERIC_FEATURES)} OHE)")
        log(f"  - Feature Prep & Cache Time: {feat_elapsed:.2f}s")

        model_records: list[dict] = []

        # ------------------------------------------------------------------ Baseline: Mean Predictor
        train_mean = float(train_vec.agg(F.mean("label")).collect()[0][0])
        base_test_pred = test_vec.withColumn("prediction", F.lit(train_mean))
        base_test_metrics = evaluate_predictions(base_test_pred)
        model_records.append({
            "model_id": "baseline_mean",
            "model_name": "Baseline (Train Mean Predictor)",
            "hyperparameters": f"constant=${train_mean:.2f}",
            "train_rmse": round(float(train_vec.agg(F.stddev_pop("label")).collect()[0][0]), 4),
            "test_rmse": base_test_metrics["rmse"],
            "test_mae": base_test_metrics["mae"],
            "test_r2": base_test_metrics["r2"],
            "within_2usd_pct": base_test_metrics["within_2usd_pct"],
            "within_5usd_pct": base_test_metrics["within_5usd_pct"],
            "train_seconds": 0.01,
            "inference_seconds": 0.01,
            "inference_rows_per_sec": round(n_test / 0.01, 1),
        })
        log(
            f"\n[3] BASELINE MEAN PREDICTOR (${train_mean:.2f}) -> "
            f"Test RMSE=${base_test_metrics['rmse']:.4f} | MAE=${base_test_metrics['mae']:.4f} | R2={base_test_metrics['r2']:.4f}"
        )

        # ------------------------------------------------------------------ Algorithm 1: Tuned ElasticNet LinearRegression
        log("\n[4] TRAINING ALGORITHM 1: ELASTICNET LINEAR REGRESSION (TrainValidationSplit 3x3 Grid)")
        lr = LinearRegression(
            featuresCol="features",
            labelCol="label",
            predictionCol="prediction",
            maxIter=100,
            standardization=False,  # Already standardized by MLlib StandardScaler stage
        )
        param_grid = (
            ParamGridBuilder()
            .addGrid(lr.regParam, [0.001, 0.01, 0.1])
            .addGrid(lr.elasticNetParam, [0.0, 0.5, 1.0])
            .build()
        )
        rmse_evaluator = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")
        tvs = TrainValidationSplit(
            estimator=lr,
            estimatorParamMaps=param_grid,
            evaluator=rmse_evaluator,
            trainRatio=0.8,
            seed=42,
            parallelism=2,
        )
        t_lr = time.perf_counter()
        tvs_model = tvs.fit(train_vec)
        lr_train_sec = time.perf_counter() - t_lr
        best_lr = tvs_model.bestModel
        best_reg = float(best_lr.getRegParam())
        best_enet = float(best_lr.getElasticNetParam())

        lr_train_metrics = evaluate_predictions(best_lr.transform(train_vec))
        t_inf = time.perf_counter()
        lr_test_pred = best_lr.transform(test_vec).cache()
        _ = lr_test_pred.count()
        lr_inf_sec = max(time.perf_counter() - t_inf, 1e-4)
        lr_test_metrics = evaluate_predictions(lr_test_pred)

        lr_grid_details = [
            {
                "regParam": float(pm[lr.regParam]),
                "elasticNetParam": float(pm[lr.elasticNetParam]),
                "validation_rmse": round(float(metric), 4),
            }
            for pm, metric in zip(param_grid, tvs_model.validationMetrics)
        ]

        model_records.append({
            "model_id": "linear_regression_elasticnet",
            "model_name": "Linear Regression (ElasticNet Tuned)",
            "hyperparameters": f"regParam={best_reg}, elasticNetParam={best_enet}, maxIter=100",
            "train_rmse": lr_train_metrics["rmse"],
            "test_rmse": lr_test_metrics["rmse"],
            "test_mae": lr_test_metrics["mae"],
            "test_r2": lr_test_metrics["r2"],
            "within_2usd_pct": lr_test_metrics["within_2usd_pct"],
            "within_5usd_pct": lr_test_metrics["within_5usd_pct"],
            "train_seconds": round(lr_train_sec, 3),
            "inference_seconds": round(lr_inf_sec, 3),
            "inference_rows_per_sec": round(n_test / lr_inf_sec, 1),
        })
        log(
            f"  - Best Params: regParam={best_reg}, elasticNetParam={best_enet} | Train Time={lr_train_sec:.2f}s\n"
            f"  - Train RMSE=${lr_train_metrics['rmse']:.4f} | Test RMSE=${lr_test_metrics['rmse']:.4f} | "
            f"Test MAE=${lr_test_metrics['mae']:.4f} | Test R2={lr_test_metrics['r2']:.4f} | "
            f"Within $5={lr_test_metrics['within_5usd_pct']:.2f}%"
        )

        # ------------------------------------------------------------------ Algorithm 2: Random Forest Regressor
        rf_trees = 20 if mode == "sample" else 30
        rf_depth = 8 if mode == "sample" else 10
        log(f"\n[5] TRAINING ALGORITHM 2: RANDOM FOREST REGRESSOR (numTrees={rf_trees}, maxDepth={rf_depth})")
        rf = RandomForestRegressor(
            featuresCol="features",
            labelCol="label",
            predictionCol="prediction",
            numTrees=rf_trees,
            maxDepth=rf_depth,
            minInstancesPerNode=10 if mode == "sample" else 25,
            subsamplingRate=0.75,
            featureSubsetStrategy="auto",
            seed=42,
        )
        t_rf = time.perf_counter()
        rf_model = rf.fit(train_vec)
        rf_train_sec = time.perf_counter() - t_rf

        rf_train_metrics = evaluate_predictions(rf_model.transform(train_vec))
        t_inf = time.perf_counter()
        rf_test_pred = rf_model.transform(test_vec).cache()
        _ = rf_test_pred.count()
        rf_inf_sec = max(time.perf_counter() - t_inf, 1e-4)
        rf_test_metrics = evaluate_predictions(rf_test_pred)

        model_records.append({
            "model_id": "random_forest_regressor",
            "model_name": "Random Forest Regressor",
            "hyperparameters": f"numTrees={rf_trees}, maxDepth={rf_depth}, subsamplingRate=0.75",
            "train_rmse": rf_train_metrics["rmse"],
            "test_rmse": rf_test_metrics["rmse"],
            "test_mae": rf_test_metrics["mae"],
            "test_r2": rf_test_metrics["r2"],
            "within_2usd_pct": rf_test_metrics["within_2usd_pct"],
            "within_5usd_pct": rf_test_metrics["within_5usd_pct"],
            "train_seconds": round(rf_train_sec, 3),
            "inference_seconds": round(rf_inf_sec, 3),
            "inference_rows_per_sec": round(n_test / rf_inf_sec, 1),
        })
        log(
            f"  - Train Time={rf_train_sec:.2f}s | Train RMSE=${rf_train_metrics['rmse']:.4f} | "
            f"Test RMSE=${rf_test_metrics['rmse']:.4f} | Test MAE=${rf_test_metrics['mae']:.4f} | "
            f"Test R2={rf_test_metrics['r2']:.4f} | Within $5={rf_test_metrics['within_5usd_pct']:.2f}%"
        )

        # ------------------------------------------------------------------ Algorithm 3: Gradient-Boosted Tree Regressor
        gbt_iter = 20 if mode == "sample" else 30
        gbt_depth = 5 if mode == "sample" else 6
        log(f"\n[6] TRAINING ALGORITHM 3: GRADIENT-BOOSTED TREE REGRESSOR (maxIter={gbt_iter}, maxDepth={gbt_depth})")
        gbt = GBTRegressor(
            featuresCol="features",
            labelCol="label",
            predictionCol="prediction",
            maxIter=gbt_iter,
            maxDepth=gbt_depth,
            stepSize=0.1,
            minInstancesPerNode=10 if mode == "sample" else 25,
            subsamplingRate=0.8,
            seed=42,
        )
        t_gbt = time.perf_counter()
        gbt_model = gbt.fit(train_vec)
        gbt_train_sec = time.perf_counter() - t_gbt

        gbt_train_metrics = evaluate_predictions(gbt_model.transform(train_vec))
        t_inf = time.perf_counter()
        gbt_test_pred = gbt_model.transform(test_vec).cache()
        _ = gbt_test_pred.count()
        gbt_inf_sec = max(time.perf_counter() - t_inf, 1e-4)
        gbt_test_metrics = evaluate_predictions(gbt_test_pred)

        model_records.append({
            "model_id": "gbt_regressor",
            "model_name": "Gradient-Boosted Tree Regressor (GBT)",
            "hyperparameters": f"maxIter={gbt_iter}, maxDepth={gbt_depth}, stepSize=0.1",
            "train_rmse": gbt_train_metrics["rmse"],
            "test_rmse": gbt_test_metrics["rmse"],
            "test_mae": gbt_test_metrics["mae"],
            "test_r2": gbt_test_metrics["r2"],
            "within_2usd_pct": gbt_test_metrics["within_2usd_pct"],
            "within_5usd_pct": gbt_test_metrics["within_5usd_pct"],
            "train_seconds": round(gbt_train_sec, 3),
            "inference_seconds": round(gbt_inf_sec, 3),
            "inference_rows_per_sec": round(n_test / gbt_inf_sec, 1),
        })
        log(
            f"  - Train Time={gbt_train_sec:.2f}s | Train RMSE=${gbt_train_metrics['rmse']:.4f} | "
            f"Test RMSE=${gbt_test_metrics['rmse']:.4f} | Test MAE=${gbt_test_metrics['mae']:.4f} | "
            f"Test R2={gbt_test_metrics['r2']:.4f} | Within $5={gbt_test_metrics['within_5usd_pct']:.2f}%"
        )

        # Select winning algorithm by lowest Test RMSE among ML models
        ml_candidates = [
            ("linear_regression_elasticnet", lr_test_metrics["rmse"], lr_test_pred),
            ("random_forest_regressor", rf_test_metrics["rmse"], rf_test_pred),
            ("gbt_regressor", gbt_test_metrics["rmse"], gbt_test_pred),
        ]
        best_model_id, best_rmse, best_pred_df = min(ml_candidates, key=lambda x: x[1])
        log(f"\n[7] WINNING REGRESSION MODEL: {best_model_id} (Test RMSE=${best_rmse:.4f})")

        # ------------------------------------------------------------------ Feature Importances & Linear Coefficients
        names = feature_names if len(feature_names) == vec_dim else [f"feature_{i}" for i in range(vec_dim)]
        lr_coefs = best_lr.coefficients.toArray().tolist()
        rf_imps = rf_model.featureImportances.toArray().tolist()
        gbt_imps = gbt_model.featureImportances.toArray().tolist()

        fi_df = pd.DataFrame({
            "feature_idx": list(range(vec_dim)),
            "feature_name": names,
            "gbt_importance": [round(float(v), 6) for v in gbt_imps],
            "rf_importance": [round(float(v), 6) for v in rf_imps],
            "lr_std_coefficient": [round(float(v), 6) for v in lr_coefs],
            "lr_abs_std_coefficient": [round(abs(float(v)), 6) for v in lr_coefs],
        }).sort_values("gbt_importance", ascending=False)
        fi_df.to_csv(out_dir / f"regression_feature_importance{suffix}.csv", index=False)

        log("\n[8] TOP 10 FEATURES (GBT IMPORTANCE VS RF IMPORTANCE VS STANDARDIZED LR COEF)")
        log(fi_df.head(10).to_string(index=False))

        # ------------------------------------------------------------------ Subgroup Error Analysis (Best Model)
        subgroup_tagged = (
            best_pred_df
            .withColumn(
                "corridor_segment",
                F.when(F.col("is_airport_trip") == 1.0, F.lit("Airport Corridor (JFK/LGA/EWR)"))
                 .when(F.col("is_manhattan_core") == 1.0, F.lit("Manhattan Core (Non-Airport)"))
                 .otherwise(F.lit("Outer-Borough Local")),
            )
            .withColumn(
                "cbd_policy_window",
                F.when(F.col("is_post_cbd_rollout") == 1.0, F.lit("Post-Jan 5 CBD Fee Active"))
                 .otherwise(F.lit("Pre-Jan 5 Baseline (Jan 1-4)")),
            )
            .withColumn("sq_err", F.pow(F.col("label") - F.col("prediction"), 2))
            .withColumn("abs_err", F.abs(F.col("label") - F.col("prediction")))
            .withColumn("within_5", (F.abs(F.col("label") - F.col("prediction")) <= 5.0).cast("double"))
        )

        subgroup_rows: list[dict] = []
        for group_col, dimension_label in [
            ("corridor_segment", "Geography / Corridor"),
            ("cbd_policy_window", "CBD Congestion Policy"),
            ("payment_cat", "Payment Category"),
        ]:
            agg_rows = (
                subgroup_tagged.groupBy(group_col)
                .agg(
                    F.count("*").alias("test_trips"),
                    F.mean("label").alias("mean_actual_usd"),
                    F.mean("prediction").alias("mean_pred_usd"),
                    F.sqrt(F.mean("sq_err")).alias("rmse_usd"),
                    F.mean("abs_err").alias("mae_usd"),
                    (F.mean("within_5") * 100.0).alias("within_5usd_pct"),
                )
                .orderBy(F.desc("test_trips"))
                .collect()
            )
            for r in agg_rows:
                subgroup_rows.append({
                    "dimension": dimension_label,
                    "segment": str(r[group_col]),
                    "test_trips": int(r["test_trips"]),
                    "mean_actual_usd": round(float(r["mean_actual_usd"]), 2),
                    "mean_pred_usd": round(float(r["mean_pred_usd"]), 2),
                    "rmse_usd": round(float(r["rmse_usd"]), 4),
                    "mae_usd": round(float(r["mae_usd"]), 4),
                    "within_5usd_pct": round(float(r["within_5usd_pct"]), 2),
                })

        sub_df = pd.DataFrame(subgroup_rows)
        sub_df.to_csv(out_dir / f"regression_subgroup_analysis{suffix}.csv", index=False)

        # ------------------------------------------------------------------ Export Prediction Sample for Plots
        sample_frac = min(1.0, 5000.0 / max(n_test, 1))
        joined_preds = (
            best_pred_df
            .select(
                "label",
                F.col("prediction").alias("best_pred"),
                (F.col("label") - F.col("prediction")).alias("residual"),
                "trip_distance",
                "duration_min",
                "is_airport_trip",
                "payment_cat",
            )
            .sample(withReplacement=False, fraction=sample_frac, seed=42)
            .limit(5000)
            .toPandas()
        )
        joined_preds.to_csv(out_dir / f"regression_predictions_sample{suffix}.csv", index=False)

        # Uncache prediction frames before optional scaling curve
        lr_test_pred.unpersist()
        rf_test_pred.unpersist()
        gbt_test_pred.unpersist()

        # ------------------------------------------------------------------ Multi-Size MLlib Training Scalability Curve
        scaling_rows: list[dict] = []
        if run_scaling and mode != "sample" and n_train >= 1_000_000:
            log("\n[9] MULTI-SIZE MLLIB TRAINING SCALABILITY & LEARNING CURVE (10k -> FULL TRAIN)")
            slice_targets = [
                ("10k", 10_000),
                ("100k", 100_000),
                ("500k", 500_000),
                ("1M", 1_000_000),
                ("full_train", n_train),
            ]
            for s_label, target_n in slice_targets:
                if target_n >= n_train:
                    sub_train = train_vec
                    actual_n = n_train
                else:
                    frac = min(1.0, (target_n * 1.05) / n_train)
                    sub_train = train_vec.sample(False, frac, seed=42).limit(target_n).cache()
                    actual_n = sub_train.count()

                # Linear Regression scaling
                t0_s = time.perf_counter()
                lr_s_model = LinearRegression(
                    featuresCol="features",
                    labelCol="label",
                    regParam=best_reg,
                    elasticNetParam=best_enet,
                    maxIter=100,
                    standardization=False,
                ).fit(sub_train)
                lr_s_sec = time.perf_counter() - t0_s
                lr_s_eval = evaluate_predictions(lr_s_model.transform(test_vec))

                # GBT Regressor scaling
                t0_g = time.perf_counter()
                gbt_s_model = GBTRegressor(
                    featuresCol="features",
                    labelCol="label",
                    maxIter=20,
                    maxDepth=6,
                    stepSize=0.1,
                    minInstancesPerNode=25,
                    subsamplingRate=0.8,
                    seed=42,
                ).fit(sub_train)
                gbt_s_sec = time.perf_counter() - t0_g
                gbt_s_eval = evaluate_predictions(gbt_s_model.transform(test_vec))

                if target_n < n_train:
                    sub_train.unpersist()

                for alg_name, tr_sec, ev in [
                    ("Linear Regression (ElasticNet)", lr_s_sec, lr_s_eval),
                    ("GBT Regressor (20 trees, depth 6)", gbt_s_sec, gbt_s_eval),
                ]:
                    scaling_rows.append({
                        "slice_label": s_label,
                        "train_rows": int(actual_n),
                        "algorithm": alg_name,
                        "train_seconds": round(tr_sec, 3),
                        "rows_per_sec": round(actual_n / max(tr_sec, 1e-4), 1),
                        "test_rmse": ev["rmse"],
                        "test_mae": ev["mae"],
                        "test_r2": ev["r2"],
                    })
                log(
                    f"  - Train Slice {s_label:<10} ({actual_n:>9,} rows) | "
                    f"LR: {lr_s_sec:5.2f}s (RMSE=${lr_s_eval['rmse']:.4f}, R2={lr_s_eval['r2']:.4f}) | "
                    f"GBT: {gbt_s_sec:5.2f}s (RMSE=${gbt_s_eval['rmse']:.4f}, R2={gbt_s_eval['r2']:.4f})"
                )

            pd.DataFrame(scaling_rows).to_csv(out_dir / "mllib_scaling_curve.csv", index=False)

        train_vec.unpersist()
        test_vec.unpersist()

        comp_df = pd.DataFrame(model_records)
        comp_df.to_csv(out_dir / f"regression_model_comparison{suffix}.csv", index=False)

        total_elapsed = time.perf_counter() - t_all
        log("\n[10] FINAL REGRESSION MODEL COMPARISON TABLE")
        log(comp_df.to_string(index=False))
        log(f"\nCompleted Phase 4 Fare Regression pipeline in {total_elapsed:.2f}s.")

        payload = {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "task": "Q6 — Trip Total Fare Regression (total_amount, USD)",
            "mode": mode,
            "spark_version": spark.version,
            "input_parquet": input_path,
            "total_rows": int(total_rows),
            "train_rows": int(n_train),
            "test_rows": int(n_test),
            "train_mean_target_usd": round(train_mean, 4),
            "imputed_passenger_count_median": imputed_median,
            "feature_vector_dimension": int(vec_dim),
            "leakage_audit": leak_audit,
            "lr_tuning_grid": lr_grid_details,
            "lr_intercept": round(float(best_lr.intercept), 4),
            "winning_model_id": best_model_id,
            "models": model_records,
            "subgroup_analysis": subgroup_rows,
            "scaling_curve": scaling_rows,
            "elapsed_seconds": round(total_elapsed, 3),
        }

        (out_dir / f"regression_metrics{suffix}.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return payload
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4B: PySpark MLlib Total Fare Regression (Q6)")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--sample", action="store_true", help="Run on 10k sample cleaned Parquet")
    grp.add_argument("--hdfs", action="store_true", help="Read cleaned Parquet from HDFS")
    parser.add_argument("--master", default="local[*]", help="Spark master URL")
    parser.add_argument("--driver-memory", default="6g", help="Spark driver memory")
    parser.add_argument("--skip-scaling", action="store_true", help="Skip multi-size scaling curve")
    args = parser.parse_args()

    mode = "sample" if args.sample else ("hdfs" if args.hdfs else "full")
    run_fare_regression(
        mode=mode,
        master=args.master,
        driver_memory=args.driver_memory,
        run_scaling=not args.skip_scaling,
    )


if __name__ == "__main__":
    main()
