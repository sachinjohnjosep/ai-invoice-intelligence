"""Unsupervised anomaly detection with Isolation Forest.

Isolation Forest in one sentence: it builds many random trees that split the
data at random points; unusual invoices are isolated in very few splits, so a
short average path length means "unusual".

It is trained WITHOUT labels. The synthetic labels are only used afterwards
to measure how many known anomalies it ranks as unusual.

Output wording: an Isolation Forest flag means "unusual transaction",
never "fraud".

Run experiments and save the final model:
    python -m src.anomaly_detection
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import joblib
import sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.evaluation import TARGET, classification_metrics, recall_by_type, time_split
from src.preprocessing import NUMERIC_FEATURES, prepare_dataset

MODEL_PATH = config.MODELS_DIR / "isolation_forest.joblib"
EXPERIMENTS_PATH = config.PROJECT_ROOT / "reports" / "isolation_forest_experiments.csv"

# Feature combinations to compare.
FEATURE_SETS = {
    "amount_only": ["log_total_amount", "amount_vs_supplier_median"],
    "amount_tax_time": [
        "log_total_amount", "amount_vs_supplier_median", "vat_rate_deviation",
        "total_difference_abs", "is_weekend", "is_public_holiday", "is_round_amount",
    ],
    "all_features": NUMERIC_FEATURES,
}


def build_isolation_forest(features: list[str], n_estimators: int = 300, contamination: float = 0.05,
                           scale: bool = True, seed: int = config.RANDOM_SEED) -> Pipeline:
    numeric = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric.append(("scale", StandardScaler()))
    prep = ColumnTransformer([("numeric", Pipeline(numeric), features)])
    forest = IsolationForest(n_estimators=n_estimators, contamination=contamination,
                             random_state=seed, n_jobs=-1)
    return Pipeline([("prep", prep), ("forest", forest)])


def unusualness_score(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Higher = more unusual. (scikit-learn's score_samples is the opposite.)"""
    return -model.score_samples(df)


def is_unusual(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """True where the forest's own contamination threshold calls the invoice an outlier."""
    return model.predict(df) == -1


def run_experiments(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """Grid over contamination, number of trees, feature set and scaling. Evaluated on validation."""
    rows = []
    grid = itertools.product([0.02, 0.05, 0.08, 0.12], [100, 300], list(FEATURE_SETS), [True, False])
    for contamination, n_estimators, feature_set, scale in grid:
        model = build_isolation_forest(FEATURE_SETS[feature_set], n_estimators, contamination, scale)
        model.fit(train)  # no labels involved
        m = classification_metrics(validation[TARGET], is_unusual(model, validation),
                                   unusualness_score(model, validation))
        rows.append({"feature_set": feature_set, "contamination": contamination,
                     "n_estimators": n_estimators, "scaled": scale, **m})
    return pd.DataFrame(rows).sort_values(["pr_auc", "f1"], ascending=False).reset_index(drop=True)


def train_and_evaluate(prepared: pd.DataFrame) -> dict:
    train, validation, test = time_split(prepared)
    experiments = run_experiments(train, validation)
    best = experiments.iloc[0]

    # Final model: chosen settings, refit on train + validation, judged once on test.
    final = build_isolation_forest(FEATURE_SETS[best["feature_set"]], int(best["n_estimators"]),
                                   float(best["contamination"]), bool(best["scaled"]))
    final.fit(pd.concat([train, validation]))
    flags = is_unusual(final, test)
    test_metrics = classification_metrics(test[TARGET], flags, unusualness_score(final, test))

    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": final, "features": FEATURE_SETS[best["feature_set"]],
                 "settings": best[["feature_set", "contamination", "n_estimators", "scaled"]].to_dict(), "sklearn_version": sklearn.__version__},
                MODEL_PATH, compress=3)
    EXPERIMENTS_PATH.parent.mkdir(exist_ok=True)
    experiments.to_csv(EXPERIMENTS_PATH, index=False)

    return {
        "settings": {k: (v.item() if hasattr(v, "item") else v)
                     for k, v in best[["feature_set", "contamination", "n_estimators", "scaled"]].items()},
        "validation": {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()
                       if k not in ("feature_set", "contamination", "n_estimators", "scaled")},
        "test": test_metrics,
        "test_recall_by_type": recall_by_type(test["anomaly_type"], flags).to_dict(),
    }


def load_isolation_forest(path: Path = MODEL_PATH) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Train it with: python -m src.anomaly_detection")
    return joblib.load(path)


def main() -> None:
    raw = pd.read_csv(config.RAW_DATA_DIR / "invoices.csv", dtype={"invoice_number": str})
    results = train_and_evaluate(prepare_dataset(raw))

    stored = json.loads(config.MODEL_RESULTS_PATH.read_text()) if config.MODEL_RESULTS_PATH.exists() else {}
    stored["isolation_forest"] = results
    config.MODEL_RESULTS_PATH.write_text(json.dumps(stored, indent=2))

    print("Best settings (chosen on validation):", results["settings"])
    print("Test set:", {k: results["test"][k] for k in ("precision", "recall", "f1", "pr_auc")})
    print("Recall by anomaly type (test):")
    for name, value in results["test_recall_by_type"].items():
        print(f"  {name:<32}{value:.0%}")
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
