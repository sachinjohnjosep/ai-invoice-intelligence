"""Supervised models that learn which invoices need review.

Target: `anomaly_indicator` (synthetic label: 1 = one of the seven anomaly
scenarios). The model output is a *review priority score*, not a fraud
probability: it was trained on synthetic patterns and is not calibrated.

Models compared:
    Logistic Regression  - linear, needs scaled features, easy to interpret
    Decision Tree        - simple rules, prone to overfitting
    Random Forest        - many decorrelated trees, usually most robust

Procedure (no information from the test quarter is ever used before the end):
    1. Tune each model on TRAIN with time-series cross-validation (scoring: PR-AUC).
    2. Compare the tuned models on VALIDATION; pick the best by PR-AUC and
       choose its decision threshold (max F1) on validation.
    3. Refit the winner on TRAIN + VALIDATION and evaluate ONCE on TEST.

Run:
    python -m src.fraud_prediction
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import sklearn
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.evaluation import TARGET, best_f1_threshold, classification_metrics, recall_by_type, time_split
from src.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_preprocessor, prepare_dataset

MODEL_PATH = config.MODELS_DIR / "best_model.joblib"
PREDICTIONS_PATH = config.PROJECT_ROOT / "reports" / "test_predictions.csv"
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CANDIDATES = {
    "Logistic Regression": (
        LogisticRegression(class_weight="balanced", max_iter=5_000),
        {"model__C": [0.01, 0.1, 1.0, 10.0]},
        True,   # needs scaling
    ),
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=config.RANDOM_SEED),
        {"model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 5, 20]},
        False,
    ),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced_subsample", random_state=config.RANDOM_SEED, n_jobs=-1),
        {"model__n_estimators": [200, 400], "model__max_depth": [6, 12, None],
         "model__min_samples_leaf": [1, 5]},
        False,
    ),
}


def make_pipeline(estimator, scale: bool) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(scale=scale)), ("model", estimator)])


def tune(name: str, train: pd.DataFrame) -> GridSearchCV:
    estimator, grid, scale = CANDIDATES[name]
    search = GridSearchCV(
        make_pipeline(clone(estimator), scale), grid,
        scoring="average_precision", cv=TimeSeriesSplit(n_splits=4), n_jobs=-1, refit=True,
    )
    search.fit(train[MODEL_FEATURES], train[TARGET])
    return search


def feature_names(pipeline: Pipeline) -> list[str]:
    return list(pipeline.named_steps["prep"].get_feature_names_out())


def feature_importance(pipeline: Pipeline) -> pd.Series:
    """Impurity importance for trees, absolute coefficients for logistic regression."""
    model = pipeline.named_steps["model"]
    values = model.feature_importances_ if hasattr(model, "feature_importances_") else np.abs(model.coef_[0])
    return pd.Series(values, index=feature_names(pipeline)).sort_values(ascending=False)


def train_and_evaluate(prepared: pd.DataFrame) -> dict:
    train, validation, test = time_split(prepared)
    comparison, tuned = [], {}
    for name in CANDIDATES:
        search = tune(name, train)
        tuned[name] = search
        val_scores = search.predict_proba(validation[MODEL_FEATURES])[:, 1]
        threshold = best_f1_threshold(validation[TARGET], val_scores)
        val_metrics = classification_metrics(validation[TARGET], val_scores >= threshold, val_scores)
        comparison.append({
            "model": name, "cv_pr_auc": round(search.best_score_, 4),
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "threshold": round(threshold, 4), **{f"val_{k}": v for k, v in val_metrics.items()},
        })
    comparison_df = pd.DataFrame(comparison).sort_values("val_pr_auc", ascending=False)
    best_name = comparison_df.iloc[0]["model"]
    threshold = float(comparison_df.iloc[0]["threshold"])

    # Untouched test quarter: every model, refit on train + validation, scored once.
    train_val = pd.concat([train, validation])
    test_results, predictions = {}, test[["invoice_id", "invoice_date", "anomaly_type", TARGET]].copy()
    final_models = {}
    for row in comparison_df.itertuples():
        final = clone(tuned[row.model].best_estimator_).fit(train_val[MODEL_FEATURES], train_val[TARGET])
        final_models[row.model] = final
        scores = final.predict_proba(test[MODEL_FEATURES])[:, 1]
        flags = scores >= row.threshold
        test_results[row.model] = {
            **classification_metrics(test[TARGET], flags, scores),
            "recall_by_type": recall_by_type(test["anomaly_type"], flags).to_dict(),
        }
        predictions[f"score_{row.model}"] = scores

    best = final_models[best_name]
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": best, "name": best_name, "threshold": threshold, "features": MODEL_FEATURES,
                 "trained_on": f"invoices up to {config.VALIDATION_END_DATE}", "sklearn_version": sklearn.__version__}, MODEL_PATH, compress=3)
    predictions.to_csv(PREDICTIONS_PATH, index=False)

    return {
        "best_model": best_name,
        "threshold": threshold,
        "split": {"train": len(train), "validation": len(validation), "test": len(test),
                  "train_anomalies": int(train[TARGET].sum()), "validation_anomalies": int(validation[TARGET].sum()),
                  "test_anomalies": int(test[TARGET].sum())},
        "comparison": json.loads(comparison_df.to_json(orient="records")),
        "test": test_results,
        "feature_importance": feature_importance(best).round(4).head(20).to_dict(),
    }


def load_model(path: Path = MODEL_PATH) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Train it with: python -m src.fraud_prediction")
    return joblib.load(path)


def predict_review_score(bundle: dict, prepared: pd.DataFrame) -> pd.DataFrame:
    """Model score (0-1, NOT a calibrated probability) and whether it passes the review threshold."""
    missing = set(bundle["features"]) - set(prepared.columns)
    if missing:
        raise ValueError(f"missing feature columns: {sorted(missing)}")
    scores = bundle["model"].predict_proba(prepared[bundle["features"]])[:, 1]
    return pd.DataFrame({"model_score": scores, "model_flag": scores >= bundle["threshold"]},
                        index=prepared.index)


def main() -> None:
    raw = pd.read_csv(config.RAW_DATA_DIR / "invoices.csv", dtype={"invoice_number": str})
    results = train_and_evaluate(prepare_dataset(raw))

    stored = json.loads(config.MODEL_RESULTS_PATH.read_text()) if config.MODEL_RESULTS_PATH.exists() else {}
    stored["supervised"] = results
    config.MODEL_RESULTS_PATH.write_text(json.dumps(stored, indent=2))

    print(f"Split: {results['split']}")
    print("\nValidation comparison (model selection):")
    for r in results["comparison"]:
        print(f"  {r['model']:<20} PR-AUC {r['val_pr_auc']:.3f}  F1 {r['val_f1']:.3f}  "
              f"precision {r['val_precision']:.3f}  recall {r['val_recall']:.3f}")
    print(f"\nSelected: {results['best_model']} (threshold {results['threshold']:.3f})")
    print("\nUntouched test quarter:")
    for name, m in results["test"].items():
        print(f"  {name:<20} PR-AUC {m['pr_auc']:.3f}  F1 {m['f1']:.3f}  precision {m['precision']:.3f}  "
              f"recall {m['recall']:.3f}  FPR {m['false_positive_rate']:.3%}")
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
