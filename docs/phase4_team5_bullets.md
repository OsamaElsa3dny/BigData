# Phase 4 (Team 4) — Verified Bullet Notes & Figure Captions for Team 5

## Key numbers
- **Track:** MLlib. Tasks: fare regression (Q6) and generous-tip classification (Q3). Spark 4.3.0, local[*].
- **Cleaned dataset:** 3,232,635 / 3,475,226 rows (93.02 %); mean distance 5.86 → 3.18 mi.
- **Split:** 80/20, seed 42 → 2,585,567 train / 647,068 test; 63 features (15 numeric + 48 one-hot).
- **Regression (test):** baseline RMSE \$20.27 · Linear Reg \$5.22 (R² 0.934) · **Random Forest \$4.41 (R² 0.953, 91.9 % within \$5)** · GBT \$4.43 (R² 0.952).
- **Top features:** trip_distance (GBT 0.71), duration_min (0.08), rate code.
- **Weakest segment:** airport trips RMSE \$10.06 (60.6 % within \$5) vs Manhattan core \$3.24 (95.3 %).
- **Tip classifier:** 2,418,553 credit-card trips, 76.52 % generous. GBT best: AUC-ROC 0.627, AUC-PR 0.829, accuracy 78.08 % (baseline 76.52 %) → weak; tipping is mostly not explained by trip features.
- **Scalability:** GBT RMSE \$5.70 → \$4.54 from 10k → 2.59M rows (43 s); linear regression flat from 100k rows (~1 s).
- **Leakage guard:** all 9 fare components excluded from regression features (asserted in code).

## Insight candidates (for Section 3)
1. Distance and duration explain most of the fare; tree models cut error 15.5 % vs linear.
2. Airport corridor fares are hardest to predict (flat fares/tolls) → recommend adding toll/rate features.
3. Tip generosity is hardly predictable from trip data (AUC 0.63) → recommend behavioural/UX interventions (tip prompts) rather than trip-based targeting.
4. Post-Jan 5 CBD-fee trips are predicted with lower error than pre-rollout trips; fee is a stable add-on.
5. More data keeps helping non-linear models but not linear ones → justify distributed training.

## Figures (`screenshots/phase4/`)
1. `01_regression_model_comparison.png` — *RMSE, R² and within-\$5 accuracy for baseline, Linear Regression, Random Forest and GBT.*
2. `02_predicted_vs_actual_and_residuals.png` — *Random Forest predicted vs actual fare and residual distribution on a 5k test sample.*
3. `03_regression_feature_importance.png` — *Top-10 GBT/RF feature importances.*
4. `04_regression_subgroup_error.png` — *Error by corridor, CBD policy window and payment type.*
5. `05_mllib_scaling_and_learning_curve.png` — *MLlib training time and test RMSE versus training-set size.*
6. `06_tip_classification_results.png` — *Tip classifier metrics vs majority baseline, ROC curve and confusion matrix.*
7. `07_cleaning_waterfall.png` — *Rows removed per cleaning rule in the MLlib preparation.*
