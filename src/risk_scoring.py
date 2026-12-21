"""Transparent invoice risk scoring.

Combines every signal into one score from 0 to 100 using simple, visible
points. A finance user can see exactly which indicators added how many points.

    score = sum of points of all triggered indicators, capped at 100

    0-29   Normal invoice
    30-59  Review required
    60-100 High-risk invoice   (high priority review)

The score is a PRIORITY for human review. It is not a probability of fraud
and it is not calibrated: a score of 80 does not mean "80 % likely fraud".
Thresholds and points live in RiskConfig and can be changed and re-evaluated
(see evaluate_thresholds).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src import config

NORMAL, REVIEW, HIGH = "Normal invoice", "Review required", "High-risk invoice"


@dataclass(frozen=True)
class RiskConfig:
    # Category thresholds
    review_threshold: int = 30
    high_risk_threshold: int = 60
    # Points per indicator
    duplicate_high: int = 45
    duplicate_medium: int = 30
    duplicate_low: int = 15
    amount_very_high: int = 25        # >= amount_very_high_ratio x supplier median
    amount_high: int = 10             # >= amount_high_ratio x supplier median
    amount_very_high_ratio: float = 3.0
    amount_high_ratio: float = 2.0
    tax_error: int = 30               # VAT not 7 %/19 %, or total != net + tax
    vat_rate_changed: int = 15
    number_format_changed: int = 15
    non_working_day: int = 10
    round_amount: int = 5
    frequency_spike: int = 20
    burst_ratio: float = 4.0          # recent 14-day count vs supplier's long-run rate
    burst_min_invoices: int = 3
    isolation_forest: int = 10
    model_flag: int = 25


DEFAULT_CONFIG = RiskConfig()


def _eur(value: float) -> str:
    return f"{value:,.2f} EUR"


def _indicators(row: pd.Series, cfg: RiskConfig) -> list[dict]:
    """All triggered indicators for one invoice, each with points and a plain-language reason."""
    found: list[dict] = []

    def add(code: str, points: int, reason: str, group: str) -> None:
        found.append({"code": code, "points": points, "reason": reason, "group": group})

    strength = row.get("duplicate_strength")
    if isinstance(strength, str):
        points = {"high": cfg.duplicate_high, "medium": cfg.duplicate_medium, "low": cfg.duplicate_low}[strength]
        add(f"duplicate_{strength}", points, f"Potential duplicate ({strength} match). {row['duplicate_reason']}",
            "Potential duplicate")

    ratio = row.get("amount_vs_supplier_median")
    if pd.notna(ratio) and ratio >= cfg.amount_high_ratio:
        usual = row["invoice_amount"] / ratio
        very = ratio >= cfg.amount_very_high_ratio
        add("amount_high", cfg.amount_very_high if very else cfg.amount_high,
            f"Net amount {_eur(row['invoice_amount'])} is {ratio:.1f}x this supplier's usual amount "
            f"(median of earlier invoices {_eur(usual)}).", "Unusual transaction")

    issues = str(row.get("validation_issues") or "")
    if "VAT rate" in issues:
        add("tax_rate_invalid", cfg.tax_error,
            f"VAT of {_eur(row['tax_amount'])} is {row['implied_vat_rate']:.1%} of the net amount, "
            f"not 7 % or 19 % (difference {_eur(row['tax_difference'])}).", "Tax calculation")
    if "total is not net + tax" in issues:
        add("total_mismatch", cfg.tax_error,
            f"Total {_eur(row['total_amount'])} is not net + VAT "
            f"(difference {_eur(row['total_difference'])}).", "Tax calculation")
    if row.get("vat_rate_changed") == 1 and "VAT rate" not in issues:
        add("vat_rate_changed", cfg.vat_rate_changed,
            f"VAT rate {row['implied_vat_rate']:.0%} differs from the rate this supplier normally charges.",
            "Tax calculation")

    if row.get("number_format_changed") == 1:
        add("number_format_changed", cfg.number_format_changed,
            f"Invoice number '{row['invoice_number']}' does not follow this supplier's usual numbering format.",
            "Supplier behaviour")
    if row.get("is_weekend") == 1 or row.get("is_public_holiday") == 1:
        day = "a public holiday" if row.get("is_public_holiday") == 1 else "a weekend"
        add("non_working_day", cfg.non_working_day,
            f"Issued on {day} ({pd.Timestamp(row['invoice_date']):%a %d.%m.%Y}).", "Submission pattern")
    if row.get("is_round_amount") == 1:
        add("round_amount", cfg.round_amount, f"Round net amount ({_eur(row['invoice_amount'])}).",
            "Submission pattern")

    burst = row.get("burst_ratio_14d")
    recent = row.get("invoices_last_14_days")
    if pd.notna(burst) and burst >= cfg.burst_ratio and recent >= cfg.burst_min_invoices:
        add("frequency_spike", cfg.frequency_spike,
            f"Supplier sent {int(recent)} other invoices in the previous 14 days, "
            f"{burst:.1f}x its usual rate.", "Unusual transaction")

    if row.get("isolation_forest_flag"):
        add("isolation_forest", cfg.isolation_forest,
            "Statistically unusual compared with all other invoices (anomaly detection model).",
            "Unusual transaction")
    if row.get("model_flag"):
        add("model_flag", cfg.model_flag,
            f"Resembles invoices that needed review in historical data (model score {row['model_score']:.2f}).",
            "ML model")
    return sorted(found, key=lambda i: -i["points"])


def categorise(score: float, cfg: RiskConfig = DEFAULT_CONFIG) -> str:
    if score >= cfg.high_risk_threshold:
        return HIGH
    if score >= cfg.review_threshold:
        return REVIEW
    return NORMAL


def score_invoices(scored: pd.DataFrame, cfg: RiskConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """Add risk_score, risk_category, indicator flags and explanations.

    Expects prepared features plus model columns: isolation_forest_score,
    isolation_forest_flag, model_score, model_flag (from src.pipeline).
    """
    if cfg.review_threshold >= cfg.high_risk_threshold:
        raise ValueError("review_threshold must be below high_risk_threshold")
    out = scored.copy()
    indicators = [_indicators(row, cfg) for _, row in out.iterrows()]
    out["risk_score"] = [min(100, sum(i["points"] for i in inds)) for inds in indicators]
    out["risk_category"] = out["risk_score"].map(lambda s: categorise(s, cfg))
    out["is_potential_duplicate"] = out["duplicate_strength"].notna()
    out["is_unusual_transaction"] = [any(i["group"] == "Unusual transaction" for i in inds) for inds in indicators]
    out["risk_reasons"] = [[i["reason"] for i in inds] for inds in indicators]
    out["explanation_json"] = [json.dumps(inds, ensure_ascii=False) for inds in indicators]
    return out


def explain_in_words(row: pd.Series, max_reasons: int = 5) -> str:
    """Text block for a finance manager."""
    reasons = row["risk_reasons"] if isinstance(row["risk_reasons"], list) else json.loads(row["risk_reasons"])
    if not reasons:
        return f"{row['risk_category']} (score {row['risk_score']:.0f}/100): no risk indicators triggered."
    lines = [f"{row['risk_category']} (score {row['risk_score']:.0f}/100). Flagged because:"]
    lines += [f"{n}. {reason}" for n, reason in enumerate(reasons[:max_reasons], start=1)]
    lines.append("These are indicators for review, not evidence of fraud.")
    return "\n".join(lines)


def evaluate_thresholds(scored: pd.DataFrame, thresholds=range(10, 95, 5), target: str = "anomaly_indicator"):
    """Precision / recall / workload if every invoice with score >= t is reviewed."""
    y = scored[target].astype(int)
    rows = []
    for t in thresholds:
        flagged = scored["risk_score"] >= t
        tp = int((flagged & (y == 1)).sum())
        rows.append({
            "threshold": t, "invoices_to_review": int(flagged.sum()),
            "share_reviewed": round(flagged.mean(), 4),
            "precision": round(tp / flagged.sum(), 4) if flagged.sum() else np.nan,
            "recall": round(tp / max(y.sum(), 1), 4),
        })
    return pd.DataFrame(rows)


def config_as_dict(cfg: RiskConfig = DEFAULT_CONFIG) -> dict:
    return asdict(cfg)
