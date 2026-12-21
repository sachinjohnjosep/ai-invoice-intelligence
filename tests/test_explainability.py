"""SHAP explanations add up and are readable."""
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.evaluation import TARGET
from src.explainability import describe, explain_invoice, explanation_sentences, global_importance, make_explainer, shap_values
from src.fraud_prediction import MODEL_FEATURES, make_pipeline


@pytest.fixture(scope="module")
def bundle(small_prepared):
    pipe = make_pipeline(RandomForestClassifier(n_estimators=50, random_state=0, max_depth=6), scale=False)
    pipe.fit(small_prepared[MODEL_FEATURES], small_prepared[TARGET])
    return {"model": pipe, "features": MODEL_FEATURES, "threshold": 0.5, "name": "Random Forest"}


def test_shap_values_add_up_to_prediction(bundle, small_prepared):
    sample = small_prepared.head(25)
    explainer = make_explainer(bundle)
    values = shap_values(bundle, sample, explainer)
    base = np.atleast_1d(explainer.expected_value)[-1]
    predicted = bundle["model"].predict_proba(sample[MODEL_FEATURES])[:, 1]
    assert np.allclose(base + values.sum(axis=1), predicted, atol=1e-6)


def test_explain_single_invoice(bundle, small_prepared):
    row = small_prepared[small_prepared["anomaly_type"] == "inflated_amount"].head(1)
    explanation = explain_invoice(bundle, row, top=5)
    assert len(explanation) == 5
    assert set(explanation["effect"]) <= {"increases review score", "decreases review score"}
    assert explanation["contribution"].abs().is_monotonic_decreasing
    sentences = explanation_sentences(explanation)
    assert all(s.endswith("review score.") for s in sentences)


def test_explain_requires_exactly_one_row(bundle, small_prepared):
    with pytest.raises(ValueError):
        explain_invoice(bundle, small_prepared.head(2))


def test_global_importance_has_plain_names(bundle, small_prepared):
    importance = global_importance(bundle, small_prepared.head(300))
    assert importance["mean_abs_shap"].is_monotonic_decreasing
    assert not importance["description"].str.contains("_").all()


def test_describe_missing_indicator():
    assert describe("missingindicator_payment_history").startswith("No history available")
