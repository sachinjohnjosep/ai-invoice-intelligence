"""Supervised models, evaluation helpers and the saved model."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src import config
from src.evaluation import TARGET, best_f1_threshold, classification_metrics, recall_by_type, time_split
from src.fraud_prediction import MODEL_FEATURES, feature_importance, load_model, make_pipeline, predict_review_score


@pytest.fixture(scope="module")
def split(small_prepared):
    return time_split(small_prepared)


@pytest.fixture(scope="module")
def forest_bundle(split):
    train, _, _ = split
    pipe = make_pipeline(RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                                random_state=0, n_jobs=-1), scale=False)
    pipe.fit(train[MODEL_FEATURES], train[TARGET])
    return {"model": pipe, "threshold": 0.5, "features": MODEL_FEATURES, "name": "Random Forest"}


# --- split -------------------------------------------------------------------------

def test_time_split_is_chronological_and_complete(small_prepared, split):
    train, val, test = split
    assert len(train) + len(val) + len(test) == len(small_prepared)
    assert train["invoice_date"].max() < val["invoice_date"].min()
    assert val["invoice_date"].max() < test["invoice_date"].min()
    assert not set(train["invoice_id"]) & set(test["invoice_id"])


def test_every_split_contains_anomalies(split):
    assert all(part[TARGET].sum() > 0 for part in split)


def test_no_label_in_model_features():
    assert not {"anomaly_indicator", "duplicate_indicator", "anomaly_type", "invoice_id"} & set(MODEL_FEATURES)


# --- metrics -----------------------------------------------------------------------

def test_classification_metrics_by_hand():
    y_true = [1, 1, 0, 0, 0, 1]
    y_pred = [1, 0, 1, 0, 0, 1]
    m = classification_metrics(y_true, y_pred, y_score=[0.9, 0.2, 0.7, 0.1, 0.3, 0.8])
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 2, 1)
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert m["recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert m["false_positive_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert m["false_negative_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert 0 <= m["pr_auc"] <= 1


def test_metrics_when_nothing_is_flagged():
    m = classification_metrics([0, 1, 0], [0, 0, 0])
    assert m["precision"] == 0 and m["recall"] == 0 and m["false_negative_rate"] == 1


def test_best_f1_threshold_separates_perfect_scores():
    threshold = best_f1_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert 0.2 < threshold <= 0.8


def test_recall_by_type_ignores_normal_invoices():
    types = pd.Series(["none", "incorrect_tax", "incorrect_tax", "inflated_amount"])
    result = recall_by_type(types, [1, 1, 0, 1])
    assert result["incorrect_tax"] == 0.5 and result["inflated_amount"] == 1.0
    assert "none" not in result.index


# --- models ------------------------------------------------------------------------

def test_random_forest_beats_random_guessing(forest_bundle, split):
    _, _, test = split
    scores = predict_review_score(forest_bundle, test)["model_score"]
    m = classification_metrics(test[TARGET], scores >= 0.5, scores)
    assert m["pr_auc"] > 3 * test[TARGET].mean()


def test_logistic_regression_pipeline_trains(split):
    train, _, test = split
    pipe = make_pipeline(LogisticRegression(class_weight="balanced", max_iter=2000), scale=True)
    pipe.fit(train[MODEL_FEATURES], train[TARGET])
    proba = pipe.predict_proba(test[MODEL_FEATURES])[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()
    assert len(feature_importance(pipe)) == len(pipe.named_steps["prep"].get_feature_names_out())


def test_predict_review_score_output(forest_bundle, small_prepared):
    out = predict_review_score(forest_bundle, small_prepared.head(20))
    assert list(out.columns) == ["model_score", "model_flag"]
    assert out["model_score"].between(0, 1).all()


def test_predict_requires_all_features(forest_bundle, small_prepared):
    with pytest.raises(ValueError, match="missing feature columns"):
        predict_review_score(forest_bundle, small_prepared.drop(columns=["amount_vs_supplier_median"]))


def test_predictions_with_missing_history(forest_bundle, small_prepared):
    row = small_prepared.head(1).copy()
    row[["payment_history", "days_since_previous_invoice", "amount_vs_supplier_median"]] = np.nan
    assert np.isfinite(predict_review_score(forest_bundle, row)["model_score"]).all()


def test_missing_model_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.fraud_prediction"):
        load_model(tmp_path / "nope.joblib")


def test_saved_model_is_usable(small_prepared):
    path = config.MODELS_DIR / "best_model.joblib"
    if not path.exists():
        pytest.skip("no saved model yet (run python -m src.pipeline)")
    bundle = load_model()
    import sklearn

    if bundle.get("sklearn_version") != sklearn.__version__:
        pytest.skip("saved model was trained with another scikit-learn version")
    out = predict_review_score(bundle, small_prepared)
    assert out["model_score"][small_prepared[TARGET] == 1].mean() > out["model_score"][small_prepared[TARGET] == 0].mean()
