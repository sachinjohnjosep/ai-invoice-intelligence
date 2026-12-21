"""Evaluation figures for the README and the Model Performance page.

All figures are computed on the untouched TEST quarter (2026-04 to 2026-06)
unless the title says otherwise.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay  # noqa: E402

from src import config  # noqa: E402
from src.evaluation import TARGET, recall_by_type, time_split  # noqa: E402
from src.explainability import describe, global_importance, make_explainer  # noqa: E402

sns.set_theme(style="whitegrid")
PREDICTIONS_PATH = config.PROJECT_ROOT / "reports" / "test_predictions.csv"
EXPERIMENTS_PATH = config.PROJECT_ROOT / "reports" / "isolation_forest_experiments.csv"


def _save(fig, name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=130)
    plt.close(fig)


def pr_curves(predictions: pd.DataFrame, test_scored: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for col in [c for c in predictions.columns if c.startswith("score_")]:
        PrecisionRecallDisplay.from_predictions(predictions[TARGET], predictions[col],
                                                name=col.removeprefix("score_"), ax=ax)
    PrecisionRecallDisplay.from_predictions(test_scored[TARGET], test_scored["isolation_forest_score"],
                                            name="Isolation Forest (no labels)", ax=ax, linestyle="--")
    baseline = predictions[TARGET].mean()
    ax.axhline(baseline, color="grey", linestyle=":", label=f"Random guess ({baseline:.1%})")
    ax.set_title("Precision-recall curves, test quarter")
    ax.legend(loc="lower left", fontsize=8)
    _save(fig, "pr_curves.png")


def confusion(test_scored: pd.DataFrame, model: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay.from_predictions(
        test_scored[TARGET], test_scored["model_flag"].astype(int), display_labels=["normal", "anomaly"],
        ax=axes[0], colorbar=False, cmap="Blues")
    axes[0].set_title(f"{model['name']} (threshold {model['threshold']:.2f})")
    ConfusionMatrixDisplay.from_predictions(
        test_scored[TARGET], (test_scored["risk_score"] >= 30).astype(int),
        display_labels=["normal", "anomaly"], ax=axes[1], colorbar=False, cmap="Oranges")
    axes[1].set_title("Risk score >= 30 (review required)")
    _save(fig, "confusion_matrices.png")


def shap_importance(test_scored: pd.DataFrame, model: dict) -> pd.DataFrame:
    importance = global_importance(model, test_scored, make_explainer(model))
    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["description"], top["mean_abs_shap"], color="#4C72B0")
    ax.set_xlabel("Mean |SHAP value| (impact on review score)")
    ax.set_title(f"Global feature impact ({model['name']}, test quarter)", loc="right")
    _save(fig, "shap_importance.png")
    return importance


def shap_beeswarm(test_scored: pd.DataFrame, model: dict) -> None:
    import shap

    from src.explainability import _transform, shap_values

    values = shap_values(model, test_scored, make_explainer(model))
    X = _transform(model, test_scored)
    order = values.abs().mean().sort_values(ascending=False).index[:12]
    shap.summary_plot(values[order].to_numpy(), X[order], feature_names=[describe(f) for f in order],
                      show=False, plot_size=(10, 6))
    fig = plt.gcf()
    plt.title("SHAP values per invoice (red = high feature value)")
    _save(fig, "shap_beeswarm.png")


def iforest_experiments() -> None:
    exp = pd.read_csv(EXPERIMENTS_PATH)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.lineplot(data=exp[exp["n_estimators"] == exp["n_estimators"].max()], x="contamination", y="f1",
                 hue="feature_set", style="scaled", marker="o", ax=ax)
    ax.set_title("Isolation Forest experiments (validation quarter)")
    ax.set_ylabel("F1 against synthetic labels")
    _save(fig, "isolation_forest_experiments.png")


def recall_heatmap(test_scored: pd.DataFrame) -> None:
    table = pd.DataFrame({
        "Isolation\nForest": recall_by_type(test_scored["anomaly_type"], test_scored["isolation_forest_flag"]),
        "Supervised\nmodel": recall_by_type(test_scored["anomaly_type"], test_scored["model_flag"]),
        "Duplicate\nrules": recall_by_type(test_scored["anomaly_type"], test_scored["duplicate_strength"].notna()),
        "Risk score\n>= 30": recall_by_type(test_scored["anomaly_type"], test_scored["risk_score"] >= 30),
    }).fillna(0)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.heatmap(table, annot=True, fmt=".0%", cmap="Greens", vmin=0, vmax=1, cbar=False, ax=ax)
    ax.set_title("Share of each anomaly scenario detected, test quarter")
    ax.set_ylabel("")
    _save(fig, "recall_by_scenario.png")


def risk_distribution(scored: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    label = scored["anomaly_indicator"].map({0: "normal (synthetic label)", 1: "anomaly (synthetic label)"})
    sns.histplot(x=scored["risk_score"], hue=label, bins=np.arange(0, 105, 5), ax=axes[0],
                 multiple="stack", palette={"normal (synthetic label)": "#9ecae1",
                                            "anomaly (synthetic label)": "#e6550d"})
    axes[0].set_yscale("log")
    for t in (30, 60):
        axes[0].axvline(t, color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Risk score distribution (all invoices, log scale)")
    axes[0].text(15, axes[0].get_ylim()[1] * 0.5, "Normal", ha="center")
    axes[0].text(45, axes[0].get_ylim()[1] * 0.5, "Review", ha="center")
    axes[0].text(80, axes[0].get_ylim()[1] * 0.5, "High risk", ha="center")
    thresholds = pd.DataFrame(json.loads(config.MODEL_RESULTS_PATH.read_text())["risk_scoring"]["test_thresholds"])
    axes[1].plot(thresholds["threshold"], thresholds["precision"], marker="o", label="precision")
    axes[1].plot(thresholds["threshold"], thresholds["recall"], marker="o", label="recall")
    axes[1].plot(thresholds["threshold"], thresholds["share_reviewed"] * 10, linestyle=":",
                 label="share of invoices reviewed (x10)")
    axes[1].set_xlabel("Review threshold (risk score)")
    axes[1].set_title("Choosing the threshold, test quarter")
    axes[1].legend(fontsize=8)
    _save(fig, "risk_thresholds.png")


def make_all_figures(scored: pd.DataFrame, model: dict) -> None:
    _, _, test = time_split(scored)
    predictions = pd.read_csv(PREDICTIONS_PATH)
    pr_curves(predictions, test)
    confusion(test, model)
    importance = shap_importance(test, model)
    importance.to_csv(config.PROJECT_ROOT / "reports" / "shap_importance.csv", index=False)
    shap_beeswarm(test, model)
    iforest_experiments()
    recall_heatmap(test)
    risk_distribution(scored)
