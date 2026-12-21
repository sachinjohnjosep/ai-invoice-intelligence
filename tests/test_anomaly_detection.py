"""Isolation Forest module."""
import numpy as np
import pytest

from src.anomaly_detection import FEATURE_SETS, build_isolation_forest, is_unusual, unusualness_score


@pytest.fixture(scope="module")
def forest(small_prepared):
    model = build_isolation_forest(FEATURE_SETS["all_features"], n_estimators=100, contamination=0.08)
    return model.fit(small_prepared)


def test_trained_without_labels():
    for features in FEATURE_SETS.values():
        assert not {"anomaly_indicator", "duplicate_indicator", "anomaly_type"} & set(features)


def test_outputs_have_one_value_per_invoice(forest, small_prepared):
    assert unusualness_score(forest, small_prepared).shape == (len(small_prepared),)
    assert is_unusual(forest, small_prepared).dtype == bool


def test_flag_rate_close_to_contamination(forest, small_prepared):
    assert is_unusual(forest, small_prepared).mean() == pytest.approx(0.08, abs=0.02)


def test_anomalies_score_higher_on_average(forest, small_prepared):
    scores = unusualness_score(forest, small_prepared)
    labels = small_prepared["anomaly_indicator"].to_numpy()
    assert scores[labels == 1].mean() > scores[labels == 0].mean()


def test_inflated_amounts_rank_as_unusual(forest, small_prepared):
    scores = unusualness_score(forest, small_prepared)
    inflated = (small_prepared["anomaly_type"] == "inflated_amount").to_numpy()
    assert np.median(scores[inflated]) > np.quantile(scores, 0.9)


def test_handles_missing_history_values(forest, small_prepared):
    row = small_prepared.head(1).copy()
    row["days_since_previous_invoice"] = np.nan
    row["payment_history"] = np.nan
    assert np.isfinite(unusualness_score(forest, row)).all()


def test_reproducible(small_prepared):
    a = build_isolation_forest(FEATURE_SETS["amount_only"], n_estimators=50).fit(small_prepared)
    b = build_isolation_forest(FEATURE_SETS["amount_only"], n_estimators=50).fit(small_prepared)
    assert np.allclose(unusualness_score(a, small_prepared), unusualness_score(b, small_prepared))
