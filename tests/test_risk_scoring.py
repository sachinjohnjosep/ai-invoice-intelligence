"""Risk score: indicators, points, categories, explanations, thresholds."""
import json

import numpy as np
import pandas as pd
import pytest

from src.risk_scoring import (
    HIGH, NORMAL, REVIEW, RiskConfig, categorise, evaluate_thresholds, explain_in_words, score_invoices,
)


def base_row(**overrides) -> dict:
    row = {
        "invoice_id": "INV-1", "invoice_number": "RE-2026-0001", "invoice_date": pd.Timestamp("2026-03-02"),
        "invoice_amount": 1000.0, "tax_amount": 190.0, "total_amount": 1190.0,
        "implied_vat_rate": 0.19, "tax_difference": 0.0, "total_difference": 0.0, "validation_issues": "",
        "amount_vs_supplier_median": 1.0, "vat_rate_changed": 0, "number_format_changed": 0,
        "is_weekend": 0, "is_public_holiday": 0, "is_round_amount": 0,
        "burst_ratio_14d": 1.0, "invoices_last_14_days": 1, "supplier_transaction_frequency": 3,
        "duplicate_strength": None, "duplicate_reason": None,
        "isolation_forest_flag": False, "model_flag": False, "model_score": 0.05, "isolation_forest_score": 0.4,
        "anomaly_indicator": 0,
    }
    row.update(overrides)
    return row


def score(*rows, cfg=RiskConfig()) -> pd.DataFrame:
    return score_invoices(pd.DataFrame(list(rows)), cfg)


def test_clean_invoice_is_normal_with_no_reasons():
    out = score(base_row()).iloc[0]
    assert out["risk_score"] == 0 and out["risk_category"] == NORMAL and out["risk_reasons"] == []


def test_high_duplicate_alone_requires_review():
    out = score(base_row(duplicate_strength="high", duplicate_reason="Same invoice number as INV-0.")).iloc[0]
    assert out["risk_score"] == 45 and out["risk_category"] == REVIEW
    assert out["is_potential_duplicate"]
    assert "Potential duplicate" in out["risk_reasons"][0]


def test_inflated_amount_reason_mentions_ratio_and_usual_amount():
    out = score(base_row(amount_vs_supplier_median=5.0, invoice_amount=5000.0)).iloc[0]
    assert out["risk_score"] == 25
    assert "5.0x" in out["risk_reasons"][0] and "1,000.00 EUR" in out["risk_reasons"][0]
    assert out["is_unusual_transaction"]


def test_moderately_high_amount_gets_fewer_points():
    assert score(base_row(amount_vs_supplier_median=2.2)).iloc[0]["risk_score"] == 10


def test_tax_errors():
    wrong_rate = score(base_row(tax_amount=160.0, implied_vat_rate=0.16, tax_difference=-30.0,
                                validation_issues="VAT rate is not 7% or 19%")).iloc[0]
    assert wrong_rate["risk_score"] == 30 and "not 7 % or 19 %" in wrong_rate["risk_reasons"][0]
    both = score(base_row(validation_issues="VAT rate is not 7% or 19%; total is not net + tax",
                          implied_vat_rate=0.16, tax_difference=-30.0, total_difference=50.0)).iloc[0]
    assert both["risk_score"] == 60 and both["risk_category"] == HIGH


def test_valid_but_unusual_vat_rate():
    out = score(base_row(vat_rate_changed=1, implied_vat_rate=0.07)).iloc[0]
    assert out["risk_score"] == 15 and "normally charges" in out["risk_reasons"][0]


def test_weak_indicators_alone_stay_normal():
    out = score(base_row(is_weekend=1, is_round_amount=1)).iloc[0]
    assert out["risk_score"] == 15 and out["risk_category"] == NORMAL


def test_burst_indicator_needs_enough_invoices():
    assert score(base_row(burst_ratio_14d=8.0, invoices_last_14_days=4)).iloc[0]["risk_score"] == 20
    assert score(base_row(burst_ratio_14d=8.0, invoices_last_14_days=1)).iloc[0]["risk_score"] == 0


def test_model_signals():
    out = score(base_row(model_flag=True, model_score=0.91, isolation_forest_flag=True)).iloc[0]
    assert out["risk_score"] == 35
    assert any("model score 0.91" in r for r in out["risk_reasons"])


def test_score_is_capped_at_100():
    out = score(base_row(duplicate_strength="high", duplicate_reason="x", amount_vs_supplier_median=9.0,
                         validation_issues="VAT rate is not 7% or 19%; total is not net + tax",
                         number_format_changed=1, model_flag=True, model_score=0.99)).iloc[0]
    assert out["risk_score"] == 100 and out["risk_category"] == HIGH


def test_reasons_sorted_by_points_and_json_matches():
    out = score(base_row(is_round_amount=1, model_flag=True, model_score=0.8)).iloc[0]
    points = [i["points"] for i in json.loads(out["explanation_json"])]
    assert points == sorted(points, reverse=True)


@pytest.mark.parametrize("value, expected", [(0, NORMAL), (29, NORMAL), (30, REVIEW), (59, REVIEW),
                                             (60, HIGH), (100, HIGH)])
def test_category_boundaries(value, expected):
    assert categorise(value) == expected


def test_thresholds_are_configurable():
    cfg = RiskConfig(review_threshold=10, high_risk_threshold=20)
    assert score(base_row(is_weekend=1, is_round_amount=1), cfg=cfg).iloc[0]["risk_category"] == REVIEW


def test_invalid_threshold_order_rejected():
    with pytest.raises(ValueError):
        score(base_row(), cfg=RiskConfig(review_threshold=70, high_risk_threshold=60))


def test_explanation_text_never_claims_fraud():
    out = score(base_row(duplicate_strength="high", duplicate_reason="Same number.")).iloc[0]
    text = explain_in_words(out)
    assert "not evidence of fraud" in text
    assert "1. Potential duplicate" in text


def test_evaluate_thresholds():
    rows = [base_row(invoice_id=f"I{i}", anomaly_indicator=int(i < 3)) for i in range(10)]
    scored = score(*rows)
    scored.loc[:2, "risk_score"] = 80
    table = evaluate_thresholds(scored, thresholds=[30, 90])
    first = table.iloc[0]
    assert first["precision"] == 1.0 and first["recall"] == 1.0 and first["invoices_to_review"] == 3
    assert np.isnan(table.iloc[1]["precision"])
