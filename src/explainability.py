"""Explainable AI: why did the model give an invoice a high review score?

Two levels:
* Global: which features matter most overall (SHAP mean |value| and the
  model's own feature importance).
* Local: for ONE invoice, which features pushed its score up or down
  (SHAP values), translated into plain language.

SHAP in one sentence: it splits a model's output for one invoice into
contributions per feature, so that  base value + sum(contributions) = output.

A SHAP explanation describes what the MODEL relied on. It is not evidence
that the invoice is fraudulent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

FEATURE_DESCRIPTIONS = {
    "log_total_amount": "Invoice size (gross amount)",
    "amount_vs_supplier_median": "Amount compared with this supplier's usual amount",
    "implied_vat_rate": "VAT rate on the invoice",
    "vat_rate_deviation": "Deviation of VAT from the legal 7 % / 19 % rates",
    "vat_rate_changed": "VAT rate differs from this supplier's usual rate",
    "total_difference_abs": "Total does not equal net + VAT",
    "is_weekend": "Issued on a weekend",
    "is_public_holiday": "Issued on a public holiday",
    "is_round_amount": "Round amount",
    "day_of_month": "Day of the month",
    "payment_terms_days": "Payment terms (days)",
    "number_format_changed": "Invoice number format differs from the supplier's usual format",
    "supplier_invoice_count": "Number of earlier invoices from this supplier",
    "days_since_previous_invoice": "Days since the supplier's previous invoice",
    "supplier_transaction_frequency": "Invoices from this supplier in the previous 90 days",
    "frequency_vs_supplier_norm": "Current invoice frequency compared with the supplier's usual rhythm",
    "invoices_last_14_days": "Invoices from this supplier in the previous 14 days",
    "burst_ratio_14d": "Recent 14-day invoice count compared with the supplier's long-run rate",
    "payment_history": "Share of earlier invoices paid on time",
    "duplicate_score": "Duplicate match strength (0 none, 3 high)",
    "payment_status_paid": "Payment status: paid",
    "payment_status_pending": "Payment status: pending",
    "payment_status_overdue": "Payment status: overdue",
}


def describe(feature: str) -> str:
    if feature.startswith("missingindicator_"):
        base = feature.removeprefix("missingindicator_")
        return f"No history available for: {FEATURE_DESCRIPTIONS.get(base, base).lower()}"
    return FEATURE_DESCRIPTIONS.get(feature, feature)


def _transform(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    pipeline = bundle["model"]
    prep = pipeline.named_steps["prep"]
    matrix = prep.transform(df[bundle["features"]])
    matrix = matrix.toarray() if hasattr(matrix, "toarray") else matrix
    return pd.DataFrame(matrix, columns=prep.get_feature_names_out(), index=df.index)


def make_explainer(bundle: dict, background: pd.DataFrame | None = None):
    """TreeExplainer for tree models (exact and fast), LinearExplainer for logistic regression."""
    model = bundle["model"].named_steps["model"]
    if hasattr(model, "feature_importances_"):
        return shap.TreeExplainer(model)
    if background is None:
        raise ValueError("a background sample is required for non-tree models")
    return shap.LinearExplainer(model, _transform(bundle, background))


def shap_values(bundle: dict, df: pd.DataFrame, explainer=None) -> pd.DataFrame:
    """SHAP contribution of every (transformed) feature to the positive-class output, per invoice."""
    explainer = explainer or make_explainer(bundle, df)
    X = _transform(bundle, df)
    values = explainer.shap_values(X)
    if isinstance(values, list):            # older shap: one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:                    # newer shap: (rows, features, classes)
        values = values[:, :, 1]
    return pd.DataFrame(values, columns=X.columns, index=df.index)


def global_importance(bundle: dict, df: pd.DataFrame, explainer=None) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, with plain-language names."""
    values = shap_values(bundle, df, explainer).abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"feature": values.index, "description": [describe(f) for f in values.index],
                         "mean_abs_shap": values.to_numpy().round(4)})


def explain_invoice(bundle: dict, invoice: pd.DataFrame, explainer=None, top: int = 6) -> pd.DataFrame:
    """Top features that pushed ONE invoice's model score up or down."""
    if len(invoice) != 1:
        raise ValueError("explain_invoice expects exactly one invoice (one row)")
    contributions = shap_values(bundle, invoice, explainer).iloc[0]
    values = _transform(bundle, invoice).iloc[0]
    raw = invoice.iloc[0]
    rows = []
    for feature in contributions.abs().sort_values(ascending=False).index[:top]:
        if feature == "log_total_amount":          # show euros, not the log
            shown = raw["total_amount"]
        elif feature.startswith("missingindicator_"):
            shown = "yes" if values[feature] == 1 else "no"
        else:
            shown = raw[feature] if feature in raw.index else values[feature]
        if isinstance(shown, float) and np.isnan(shown):
            shown = "not available"
        rows.append({
            "feature": feature, "description": describe(feature),
            "value": shown, "contribution": round(float(contributions[feature]), 4),
            "effect": "increases review score" if contributions[feature] > 0 else "decreases review score",
        })
    return pd.DataFrame(rows)


def explanation_sentences(explanation: pd.DataFrame) -> list[str]:
    """Plain-language list for a finance manager."""
    sentences = []
    for r in explanation.itertuples():
        value = r.value
        if isinstance(value, (float, np.floating)):
            value = f"{value:,.2f}"
        direction = "raised" if r.contribution > 0 else "lowered"
        sentences.append(f"{r.description} (value {value}) {direction} the review score.")
    return sentences
