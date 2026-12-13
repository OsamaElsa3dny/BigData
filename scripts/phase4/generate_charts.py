#!/usr/bin/env python3
"""Phase 4 — Generate MLlib result charts from saved outputs/phase4/ (no Spark needed)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "outputs" / "phase4"
PLOTS = ROOT / "screenshots" / "phase4"
PLOTS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.grid": True, "grid.alpha": 0.3})
C = {"lr": "#2563eb", "rf": "#059669", "gbt": "#d97706", "base": "#9ca3af"}
SHORT = {"baseline_mean": "Baseline\n(mean)", "linear_regression_elasticnet": "Linear Reg.\n(ElasticNet)",
         "random_forest_regressor": "Random\nForest", "gbt_regressor": "GBT\nRegressor"}
COLORS = {"baseline_mean": C["base"], "linear_regression_elasticnet": C["lr"],
          "random_forest_regressor": C["rf"], "gbt_regressor": C["gbt"]}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=160)
    plt.close(fig)
    print("saved", PLOTS / name)


def main():
    comp = pd.read_csv(OUT / "regression_model_comparison.csv")
    ml = comp[comp.model_id != "baseline_mean"]

    # 1 regression comparison
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    for a, col, title, fmt in [(ax[0], "test_rmse", "Test RMSE (USD, lower is better)", "${:.2f}"),
                               (ax[1], "test_r2", "Test R² (higher is better)", "{:.3f}"),
                               (ax[2], "within_5usd_pct", "Predictions within $5 of actual (%)", "{:.1f}%")]:
        vals = comp[col]
        bars = a.bar([SHORT[m] for m in comp.model_id], vals, color=[COLORS[m] for m in comp.model_id])
        for b, v in zip(bars, vals):
            a.text(b.get_x() + b.get_width() / 2, max(v, 0) , fmt.format(v), ha="center", va="bottom", fontsize=9, fontweight="bold")
        a.set_title(title, fontsize=10.5)
    save(fig, "01_regression_model_comparison.png")

    # 2 predicted vs actual + residuals
    p = pd.read_csv(OUT / "regression_predictions_sample.csv")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    lim = 150
    ax[0].scatter(p.label, p.best_pred, s=4, alpha=0.3, color=C["rf"])
    ax[0].plot([0, lim], [0, lim], "r--", lw=1.2, label="Perfect prediction")
    ax[0].set(xlim=(0, lim), ylim=(0, lim), xlabel="Actual total_amount ($)", ylabel="Predicted ($)",
              title="Random Forest: Predicted vs Actual (5k test sample)")
    ax[0].legend()
    ax[1].hist(p.residual.clip(-25, 25), bins=70, color=C["rf"], alpha=0.85)
    ax[1].axvline(0, color="r", ls="--")
    ax[1].set(xlabel="Residual: actual - predicted ($, clipped ±25)", ylabel="Trips",
              title=f"Residuals (median ${p.residual.median():.2f}, MAE ${p.residual.abs().mean():.2f})")
    save(fig, "02_predicted_vs_actual_and_residuals.png")

    # 3 feature importance
    fi = pd.read_csv(OUT / "regression_feature_importance.csv").sort_values("gbt_importance", ascending=False).head(10)
    fi = fi.iloc[::-1]
    y = np.arange(len(fi))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.barh(y - 0.2, fi.gbt_importance, height=0.4, color=C["gbt"], label="GBT importance")
    ax.barh(y + 0.2, fi.rf_importance, height=0.4, color=C["rf"], label="Random Forest importance")
    ax.set_yticks(y); ax.set_yticklabels(fi.feature_name)
    ax.set(xlabel="Feature importance", title="Top 10 Features for Total-Fare Prediction"); ax.legend()
    save(fig, "03_regression_feature_importance.png")

    # 4 subgroup analysis
    sg = pd.read_csv(OUT / "regression_subgroup_analysis.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    s = sg.iloc[::-1]
    lbl = [f"{a}\n{b}" if len(b) < 22 else f"{a}\n{b[:30]}" for a, b in zip(s.dimension.str.split(" /").str[0], s.segment)]
    ax[0].barh(lbl, s.rmse_usd, color="#0ea5e9")
    for i, v in enumerate(s.rmse_usd):
        ax[0].text(v + 0.1, i, f"${v:.2f}", va="center", fontsize=8)
    ax[0].set(xlabel="Test RMSE ($)", title="Error by Subgroup (Random Forest)")
    ax[0].tick_params(axis="y", labelsize=7.5)
    ax[1].barh(lbl, s.within_5usd_pct, color="#10b981")
    for i, v in enumerate(s.within_5usd_pct):
        ax[1].text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8)
    ax[1].set(xlabel="% within $5", title="Accuracy by Subgroup", xlim=(0, 110))
    ax[1].tick_params(axis="y", labelleft=False)
    save(fig, "04_regression_subgroup_error.png")

    # 5 scaling curve
    sc = pd.read_csv(OUT / "mllib_scaling_curve.csv")
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for alg, g in sc.groupby("algorithm"):
        col = C["lr"] if alg.startswith("Linear") else C["gbt"]
        ax[0].plot(g.train_rows / 1e6, g.train_seconds, marker="o", color=col, label=alg)
        ax[1].plot(g.train_rows / 1e6, g.test_rmse, marker="o", color=col, label=alg)
    ax[0].set(xlabel="Training rows (millions)", ylabel="Training time (s)", title="MLlib Training Time vs Data Size")
    ax[1].set(xlabel="Training rows (millions)", ylabel="Test RMSE ($)", title="Learning Curve (same 647k test set)")
    ax[0].legend(); ax[1].legend()
    save(fig, "05_mllib_scaling_and_learning_curve.png")

    # classification
    cc = pd.read_csv(OUT / "classification_model_comparison.csv")
    cm = pd.read_csv(OUT / "classification_confusion_matrix.csv")
    sc2 = pd.read_csv(OUT / "classification_scores_sample.csv")
    meta = json.loads((OUT / "classification_metrics.json").read_text())

    def roc(y, s):
        o = np.argsort(-s); y = y[o]
        tpr = np.cumsum(y) / y.sum(); fpr = np.cumsum(1 - y) / (1 - y).sum()
        return np.r_[0, fpr], np.r_[0, tpr]

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    names = cc.model_name.str.replace(" (tuned)", "", regex=False)
    x = np.arange(len(cc)); w = 0.27
    ax[0].bar(x - w, cc.auc_roc, w, label="AUC-ROC", color=C["lr"])
    ax[0].bar(x, cc.auc_pr, w, label="AUC-PR", color=C["rf"])
    ax[0].bar(x + w, cc.accuracy, w, label="Accuracy", color=C["gbt"])
    ax[0].axhline(meta["majority_baseline_accuracy"], color="r", ls="--", lw=1,
                  label=f"Majority baseline acc. ({meta['majority_baseline_accuracy']:.3f})")
    ax[0].set_xticks(x); ax[0].set_xticklabels(names, fontsize=8); ax[0].set_ylim(0, 1.3)
    ax[0].set_title("Tip Classifier Metrics"); ax[0].legend(fontsize=7.5, loc="upper center", ncol=2)
    fpr, tpr = roc(sc2.label.to_numpy(), sc2.p1.to_numpy())
    ax[1].plot(fpr, tpr, color=C["gbt"], lw=2, label=f"{meta['winning_model_id'].upper()} (AUC={cc.auc_roc.max():.3f})")
    ax[1].plot([0, 1], [0, 1], "k--", lw=1); ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC Curve (winner)")
    ax[1].legend()
    m = cm.pivot(index="label", columns="prediction", values="n").to_numpy()
    ax[2].imshow(m, cmap="Blues"); ax[2].grid(False)
    for i in range(2):
        for j in range(2):
            ax[2].text(j, i, f"{int(m[i, j]):,}", ha="center", va="center", fontsize=11, fontweight="bold",
                       color="white" if m[i, j] > m.max() / 2 else "black")
    ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["Pred: normal", "Pred: generous"])
    ax[2].set_yticks([0, 1]); ax[2].set_yticklabels(["Actual: normal", "Actual: generous"])
    ax[2].set_title("Confusion Matrix (winner, test set)")
    save(fig, "06_tip_classification_results.png")

    # 7 cleaning waterfall
    au = json.loads((OUT / "cleaning_and_feature_audit.json").read_text())
    wf = au["cleaning_waterfall"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    labs = [w["step"].split(". ", 1)[1][:38] for w in wf]
    ax.barh(labs[::-1], [w["removed"] for w in wf][::-1], color="#dc2626")
    for i, w in enumerate(wf[::-1]):
        ax.text(w["removed"] + 1500, i, f"{w['removed']:,}", va="center", fontsize=9)
    ax.set(xlabel="Rows removed", title=f"MLlib Dataset Cleaning Waterfall ({au['raw_rows']:,} -> {au['cleaned_rows']:,} rows, {au['retention_pct']:.2f}% kept)")
    save(fig, "07_cleaning_waterfall.png")


if __name__ == "__main__":
    main()
