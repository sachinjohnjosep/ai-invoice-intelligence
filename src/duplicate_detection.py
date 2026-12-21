"""Duplicate invoice detection.

Finds *potential duplicates*: pairs of invoices from the same supplier that
look like the same bill submitted twice. A match is a reason for a human to
look, never proof of fraud: suppliers resend invoices by mistake, issue
corrected copies, or bill identical recurring fees legitimately.

Rules (strongest first):

| Rule                          | Same supplier and ...                                   | Strength |
|-------------------------------|---------------------------------------------------------|----------|
| exact_duplicate               | same normalised number, same amount, same date          | high     |
| same_number_similar_amount    | same normalised number, amount within tolerance          | high     |
| same_number_different_amount  | same normalised number, amount differs more              | medium   |
| similar_number_same_amount    | number differs by one character, same amount, close dates| medium   |
| same_amount_short_interval    | different number, identical amount, within N days        | low      |

The same invoice number from two *different* suppliers is never a match:
suppliers number their invoices independently.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

RULE_STRENGTH = {
    "exact_duplicate": "high",
    "same_number_similar_amount": "high",
    "same_number_different_amount": "medium",
    "similar_number_same_amount": "medium",
    "same_amount_short_interval": "low",
}
RULE_PRIORITY = list(RULE_STRENGTH)  # order = priority when a pair matches several rules

_NON_ALPHANUMERIC = re.compile(r"[\W_]+")


@dataclass(frozen=True)
class DuplicateSettings:
    amount_tolerance: float = 0.02       # 2 % relative difference counts as "similar amount"
    same_amount_cents: float = 0.005     # identical to the cent (half-cent guards against float noise)
    max_days_apart: int = 30             # for the fuzzy and same-amount rules
    max_edit_distance: int = 1           # for "similar number"


def normalise_invoice_number(value) -> str:
    """Canonical form for comparing invoice numbers.

    Uppercase and keep only letters and digits, so that
    'RE-2026-114', 'RE 2026/114' and 're2026114' all become 'RE2026114'.
    Missing values become '' (and are never matched).
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).upper()
    return _NON_ALPHANUMERIC.sub("", text)


def _relative_difference(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a - b).abs() / np.maximum(a.abs(), b.abs()).replace(0, np.nan)


def _candidate_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """All ordered pairs (earlier a, later b) of invoices from the same supplier."""
    cols = ["invoice_id", "supplier_id", "invoice_number", "invoice_number_normalised",
            "invoice_date", "total_amount"]
    base = df[cols].sort_values(["invoice_date", "invoice_id"]).reset_index(drop=True)
    base["_order"] = np.arange(len(base))
    pairs = base.merge(base, on="supplier_id", suffixes=("_a", "_b"))
    return pairs[pairs["_order_a"] < pairs["_order_b"]].drop(columns=["_order_a", "_order_b"])


def detect_duplicate_pairs(df: pd.DataFrame, settings: DuplicateSettings = DuplicateSettings()) -> pd.DataFrame:
    """Return one row per matching pair with the rule, strength and a readable reason.

    Required columns: invoice_id, supplier_id, invoice_number, invoice_date, total_amount.
    """
    required = {"invoice_id", "supplier_id", "invoice_number", "invoice_date", "total_amount"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns for duplicate detection: {sorted(missing)}")

    work = df.copy()
    work["invoice_date"] = pd.to_datetime(work["invoice_date"])
    work["invoice_number_normalised"] = work["invoice_number"].map(normalise_invoice_number)
    pairs = _candidate_pairs(work)
    if pairs.empty:
        return _empty_result()

    pairs["days_apart"] = (pairs["invoice_date_b"] - pairs["invoice_date_a"]).dt.days.abs()
    pairs["amount_diff_pct"] = _relative_difference(pairs["total_amount_a"], pairs["total_amount_b"])

    has_number = pairs["invoice_number_normalised_a"] != ""
    same_number = has_number & (pairs["invoice_number_normalised_a"] == pairs["invoice_number_normalised_b"])
    same_amount = (pairs["total_amount_a"] - pairs["total_amount_b"]).abs() < settings.same_amount_cents
    similar_amount = pairs["amount_diff_pct"] <= settings.amount_tolerance
    close_in_time = pairs["days_apart"] <= settings.max_days_apart

    # Edit distance is only computed for the few pairs where it can matter.
    fuzzy_candidates = has_number & ~same_number & same_amount & close_in_time
    similar_number = pd.Series(False, index=pairs.index)
    if fuzzy_candidates.any():
        sub = pairs.loc[fuzzy_candidates]
        distances = [
            Levenshtein.distance(a, b)
            for a, b in zip(sub["invoice_number_normalised_a"], sub["invoice_number_normalised_b"])
        ]
        similar_number.loc[fuzzy_candidates] = np.array(distances) <= settings.max_edit_distance

    conditions = [
        same_number & same_amount & (pairs["days_apart"] == 0),
        same_number & similar_amount,
        same_number,
        similar_number,
        ~same_number & same_amount & close_in_time,
    ]
    pairs["rule"] = np.select(conditions, RULE_PRIORITY, default="")
    matches = pairs[pairs["rule"] != ""].copy()
    if matches.empty:
        return _empty_result()

    matches["strength"] = matches["rule"].map(RULE_STRENGTH)
    matches["reason"] = [_reason(r) for r in matches.itertuples()]
    result = matches[_RESULT_COLUMNS]
    return result.sort_values(["invoice_date_b", "invoice_id_b"]).reset_index(drop=True)


_RESULT_COLUMNS = [
    "invoice_id_a", "invoice_id_b", "supplier_id", "invoice_number_a", "invoice_number_b",
    "invoice_date_a", "invoice_date_b", "total_amount_a", "total_amount_b",
    "days_apart", "amount_diff_pct", "rule", "strength", "reason",
]


def _empty_result() -> pd.DataFrame:
    return pd.DataFrame(columns=_RESULT_COLUMNS)


def _reason(r) -> str:
    """Plain-language explanation for a finance user."""
    when = "on the same day" if r.days_apart == 0 else f"{r.days_apart} days apart"
    if r.rule == "exact_duplicate":
        return (f"Same invoice number ({r.invoice_number_b} / {r.invoice_number_a}), "
                f"same amount and same date as {r.invoice_id_a}.")
    if r.rule == "same_number_similar_amount":
        return (f"Same invoice number as {r.invoice_id_a} ({r.invoice_number_a}), "
                f"amount differs by {r.amount_diff_pct:.1%}, {when}.")
    if r.rule == "same_number_different_amount":
        return (f"Same invoice number as {r.invoice_id_a} ({r.invoice_number_a}) but the amount "
                f"differs by {r.amount_diff_pct:.0%}. Possibly a correction or credit note.")
    if r.rule == "similar_number_same_amount":
        return (f"Invoice number {r.invoice_number_b} is almost identical to {r.invoice_number_a} "
                f"({r.invoice_id_a}), same amount, {when}.")
    return (f"Same amount ({r.total_amount_b:,.2f} EUR) as {r.invoice_id_a} from the same supplier "
            f"{when}, under a different invoice number. May be a legitimate recurring charge.")


def flag_potential_duplicates(df: pd.DataFrame, pairs: pd.DataFrame | None = None,
                              settings: DuplicateSettings = DuplicateSettings()) -> pd.DataFrame:
    """Add flag columns to the invoices. The LATER invoice of each pair is flagged.

    New columns: is_potential_duplicate, duplicate_of, duplicate_rule,
    duplicate_strength, duplicate_reason. If an invoice matches several
    earlier invoices, the strongest rule wins.
    """
    if pairs is None:
        pairs = detect_duplicate_pairs(df, settings)
    out = df.copy()
    out["invoice_number_normalised"] = out["invoice_number"].map(normalise_invoice_number)
    if pairs.empty:
        out["is_potential_duplicate"] = False
        for col in ("duplicate_of", "duplicate_rule", "duplicate_strength", "duplicate_reason"):
            out[col] = None
        return out

    ranked = pairs.assign(_priority=pairs["rule"].map(RULE_PRIORITY.index))
    best = ranked.sort_values(["_priority", "days_apart"]).drop_duplicates("invoice_id_b")
    best = best.set_index("invoice_id_b")
    ids = out["invoice_id"]
    out["is_potential_duplicate"] = ids.isin(best.index)
    out["duplicate_of"] = ids.map(best["invoice_id_a"])
    out["duplicate_rule"] = ids.map(best["rule"])
    out["duplicate_strength"] = ids.map(best["strength"])
    out["duplicate_reason"] = ids.map(best["reason"])
    return out
