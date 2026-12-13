# Phase 4 — Advanced Analytics: Machine Learning with PySpark MLlib

> **Track chosen:** Machine Learning using MLlib (all numbers below come from `outputs/phase4/` and `logs/phase4/`, produced by the scripts in `scripts/phase4/` on the full January 2025 dataset, Spark 4.3.0, local[*], JDK 21).

---

## 4.1 ML Problem Definitions (answering Q6 and Q3)

| Task | Type | Target | Cohort |
|---|---|---|---|
| **A — Trip fare prediction (Q6)** | Regression | `total_amount` (USD) | 3,232,635 cleaned trips |
| **B — Generous-tip prediction (Q3)** | Binary classification | `is_generous_tip` = tip ≥ 20 % of `fare_amount` | 2,418,553 credit-card trips (the only payment type that records tips) |

**Why it matters:** an accurate fare model supports upfront price estimates, anomaly/fraud flagging and revenue forecasting; a tip model could support driver-incentive and dispatch decisions.

## 4.2 Data Preparation & Feature Engineering (`prepare_mllib_dataset.py`)

A distributed PySpark cleaning waterfall (stricter than the Phase 3 benchmark filter because the ML target must be clean) reduced **3,475,226 → 3,232,635 rows (93.02 % retained)**:

| Step | Removed |
|---|---:|
| Pickup outside January 2025 | 22 |
| Duration outside [1, 180] min | 41,488 |
| Distance outside (0, 100] mi | 64,507 |
| Invalid fare / total / tip / tolls / extra | 127,668 |
| Implausible speed (outside [0.5, 100] mph) | 8,906 |

Effect of cleaning (Q4): mean trip distance fell from **5.86 mi to 3.18 mi** (median 1.70 mi); mean total amount moved from \$25.61 to \$26.78 (median \$20.35) because negative and reversal records were removed.

**Features:** distance, duration, speed, passenger count (invalid 0/>6 → null, median-imputed **on the training split only**), cyclical hour (sin/cos), weekend / rush-hour / night-tariff flags, **post-Jan 5 CBD policy flag**, same-zone / same-borough / airport / Manhattan flags, plus categoricals (pickup & dropoff borough and service zone, rate code, payment type, vendor) via StringIndexer → OneHotEncoder, and a `is_flex_fare_missing_meta` flag preserving the 15.54 % structural-null signal. Lookup-table joins use a broadcast join on both pickup and dropoff zones.

**Leakage control:** all nine monetary components of the fare (`fare_amount`, `tip_amount`, `tolls_amount`, `extra`, `mta_tax`, `improvement_surcharge`, `congestion_surcharge`, `Airport_fee`, `cbd_congestion_fee`) are excluded from the regression inputs, enforced by an assertion in code (`assert_no_target_leakage`). Without this, `total_amount` is an accounting identity of its parts and R² would be trivially ≈ 1. The tip classifier excludes `tip_amount`, `tip_pct` and `total_amount`; `fare_amount` is allowed because it is known before the tip decision.

**MLlib pipeline:** Imputer → StringIndexer → OneHotEncoder → VectorAssembler → StandardScaler, fitted only on the 80 % training split (seed 42); identical split for every model. Regression vector: 63 features (15 numeric + 48 one-hot). Train/test: **2,585,567 / 647,068**.

## 4.3 Task A — Fare Regression Results

| Model | Hyper-parameters | Test RMSE | Test MAE | Test R² | Within \$5 | Train time |
|---|---|---:|---:|---:|---:|---:|
| Baseline (train mean \$26.78) | — | \$20.27 | \$12.69 | −0.000 | 24.6 % | — |
| Linear Regression (ElasticNet, TrainValidationSplit 3×3 grid) | regParam 0.001, elasticNet 0.0 | \$5.22 | \$2.61 | 0.934 | 88.9 % | 15.8 s |
| **Random Forest** | 30 trees, depth 10 | **\$4.41** | \$2.13 | **0.953** | 91.9 % | 48.0 s |
| GBT Regressor | 30 iterations, depth 6 | \$4.43 | \$2.12 | 0.952 | 91.3 % | 62.7 s |

*Figures:* `screenshots/phase4/01_regression_model_comparison.png`, `02_predicted_vs_actual_and_residuals.png`.

**Interpretation.** Every model removes ≥ 74 % of the baseline error. The two tree ensembles are statistically indistinguishable (RMSE differs by \$0.02) and clearly beat the linear model (−15.5 % RMSE) because airport flat fares, negotiated rate codes and distance/duration interactions are non-linear. Train and test RMSE are close for all models (e.g. RF 4.39 vs 4.41), so there is no over-fitting.

**Feature importance** (`03_regression_feature_importance.png`): trip distance dominates (GBT 0.708, RF 0.420), followed by duration (0.080 / 0.142); an unknown dropoff borough, the `Flex_Unknown` rate code and the JFK rate code come next (each < 0.03).

**Error analysis by segment** (`04_regression_subgroup_error.png`, Random Forest):

| Segment | Test trips | RMSE | Within \$5 |
|---|---:|---:|---:|
| Manhattan core (non-airport) | 576,687 | \$3.24 | 95.3 % |
| Outer-borough local | 15,464 | \$7.87 | 77.5 % |
| **Airport corridor (JFK/LGA/EWR)** | 54,917 | **\$10.06** | **60.6 %** |
| Post-Jan 5 (CBD fee active) | 578,915 | \$4.28 | 92.3 % |
| Pre-Jan 5 | 68,153 | \$5.42 | 88.6 % |

The model is well calibrated overall (mean predicted \$21.94 vs actual \$21.95 in Manhattan) but weakest on airport trips, whose price depends on tolls and surcharges absent from the features.

## 4.4 Task B — Generous-Tip Classification Results

Positive-class rate **76.52 %** (majority-class accuracy baseline = 76.52 %). Train/test = 1,934,564 / 483,989.

| Model | AUC-ROC | AUC-PR | Accuracy | Weighted F1 | Precision (+) | Recall (+) | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (tuned) | 0.6150 | 0.8198 | 0.7804 | 0.7004 | 0.7777 | 0.9981 | 66.6 s |
| Random Forest | 0.6202 | 0.8235 | 0.7808 | 0.6991 | 0.7772 | 0.9999 | 30.7 s |
| **GBT Classifier** | **0.6271** | **0.8289** | 0.7808 | 0.6997 | 0.7775 | 0.9995 | 50.0 s |

*Figure:* `06_tip_classification_results.png`.

**Interpretation (honest assessment).** All three classifiers only marginally beat the majority baseline (accuracy 78.1 % vs 76.5 %) and have modest discrimination (AUC-ROC 0.62–0.63). The confusion matrix of the winner (TN 8,022 · FP 105,882 · FN 192 · TP 369,893) shows the models mostly predict “generous”. Conclusion: **tipping behaviour is largely *not* explained by trip characteristics**; the strongest signals are the rate code (Flex/Unknown) and fare amount. This is a valid negative result — better predictors (e.g. rider history, tip-prompt defaults) are not in the data. The high base rate (76.5 % of card trips tip ≥ 20 %) leaves little room for improvement; we did not test the cause (e.g. in-cab tip-prompt defaults), so this remains a hypothesis.

## 4.5 MLlib Scalability

Training on growing slices of the training set (`05_mllib_scaling_and_learning_curve.png`, `outputs/phase4/mllib_scaling_curve.csv`), evaluated on the same test set:

| Train rows | Linear Reg. time / RMSE | GBT (20 trees) time / RMSE |
|---:|---|---|
| 10,000 | 0.26 s / \$5.33 | 4.9 s / \$5.70 |
| 100,000 | 0.22 s / \$5.25 | 7.6 s / \$4.79 |
| 500,000 | 0.58 s / \$5.23 | 21.7 s / \$4.66 |
| 1,000,000 | 1.10 s / \$5.23 | 35.7 s / \$4.58 |
| 2,585,567 | 1.16 s / \$5.22 | 43.4 s / \$4.54 |

Linear regression saturates early (no gain beyond 100k rows) while GBT keeps improving with more data (RMSE −20 % from 10k to the full set) at near-linear cost, showing where distributed training pays off.

## 4.6 Reproducibility

```bash
python scripts/phase4/prepare_mllib_dataset.py --download-if-missing   # or --hdfs / --sample
python scripts/phase4/train_fare_regression.py
python scripts/phase4/train_tip_classifier.py
python scripts/phase4/generate_charts.py
python scripts/phase4/build_notebook.py --execute
```
Logs: `logs/phase4/`. Every script stops Spark with `spark.stop()` in a `finally` block. PySpark 4.x needs a full JDK 17/21 (with `jdk.incubator.vector`); `spark_utils.py` auto-discovers one, including a portable JDK unzipped into `.tools/`.

## 4.7 Limitations

- One month of one city; results may not generalise across seasons or cities.
- Single train/test split (no k-fold) and local[*] execution on one machine, so timings are not cluster timings.
- Phase 4 cleaning is stricter than the Phase 3 benchmark filter (93.02 % vs 93.62 % retained), by design.
- Airport fares are under-modelled (no toll/flat-fare features); tip model lacks behavioural features.
