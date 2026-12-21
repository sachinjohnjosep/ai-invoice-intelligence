"""Day 6-7 tests for duplicate detection, including the edge cases from the project brief."""
import numpy as np
import pandas as pd
import pytest

from src.duplicate_detection import (
    DuplicateSettings, detect_duplicate_pairs, flag_potential_duplicates, normalise_invoice_number,
)


def inv(invoice_id, number, supplier="SUP-1", date="2026-03-02", total=1190.00):
    return {"invoice_id": invoice_id, "supplier_id": supplier, "invoice_number": number,
            "invoice_date": pd.Timestamp(date), "total_amount": total}


def rules(rows) -> list[str]:
    return list(detect_duplicate_pairs(pd.DataFrame(rows))["rule"])


# --- normalisation -------------------------------------------------------------

@pytest.mark.parametrize("raw", ["RE-2026-114", "RE 2026/114", "re2026114", " re_2026.114 ", "RE–2026–114"])
def test_brief_example_normalises_identically(raw):
    assert normalise_invoice_number(raw) == "RE2026114"


@pytest.mark.parametrize("raw", [None, np.nan, "", "  -/ "])
def test_empty_numbers_normalise_to_empty(raw):
    assert normalise_invoice_number(raw) == ""


def test_leading_zeros_are_kept():
    # 'INV000086' and 'INV86' may be different documents; we do not guess.
    assert normalise_invoice_number("INV000086") != normalise_invoice_number("INV86")


# --- detection: the five cases from the brief -----------------------------------

def test_exact_duplicate():
    assert rules([inv("A", "RE-2026-114"), inv("B", "RE-2026-114")]) == ["exact_duplicate"]


def test_different_formatting_same_invoice():
    assert rules([inv("A", "RE-2026-114"), inv("B", "re 2026/114", date="2026-03-09")]) == [
        "same_number_similar_amount"
    ]


def test_same_number_different_suppliers_is_not_a_duplicate():
    assert rules([inv("A", "RE-2026-114", supplier="SUP-1"), inv("B", "RE-2026-114", supplier="SUP-2")]) == []


def test_similar_but_different_numbers_with_different_amounts_not_flagged():
    # Consecutive invoice numbers are normal business.
    assert rules([inv("A", "RE-2026-114", total=1190.0), inv("B", "RE-2026-115", total=870.5)]) == []


def test_similar_number_with_same_amount_flagged():
    assert rules([inv("A", "RE-2026-114"), inv("B", "RE-2026-115", date="2026-03-05")]) == [
        "similar_number_same_amount"
    ]


def test_slightly_different_amount_same_number():
    assert rules([inv("A", "RE-2026-114", total=1190.00), inv("B", "RE-2026-114", total=1199.00)]) == [
        "same_number_similar_amount"
    ]


def test_same_number_very_different_amount_is_medium():
    pairs = detect_duplicate_pairs(pd.DataFrame([inv("A", "RE-1", total=1000.0), inv("B", "RE-1", total=250.0)]))
    assert list(pairs["rule"]) == ["same_number_different_amount"]
    assert pairs["strength"].iloc[0] == "medium"


def test_same_amount_different_number_within_window():
    assert rules([inv("A", "RE-2026-114"), inv("B", "RE-2026-190", date="2026-03-20")]) == [
        "same_amount_short_interval"
    ]


def test_same_amount_far_apart_not_flagged():
    assert rules([inv("A", "RE-2026-114"), inv("B", "RE-2026-190", date="2026-06-20")]) == []


def test_missing_invoice_numbers_never_match_each_other():
    assert "exact_duplicate" not in rules([inv("A", None, total=10.0), inv("B", "", total=20.0)])


def test_custom_settings():
    rows = [inv("A", "RE-1", total=1000.0), inv("B", "RE-1", total=1040.0)]
    assert rules(rows) == ["same_number_different_amount"]
    loose = detect_duplicate_pairs(pd.DataFrame(rows), DuplicateSettings(amount_tolerance=0.05))
    assert list(loose["rule"]) == ["same_number_similar_amount"]


def test_missing_columns_raise_clear_error():
    with pytest.raises(ValueError, match="missing columns"):
        detect_duplicate_pairs(pd.DataFrame([{"invoice_id": "A"}]))


def test_empty_input():
    empty = pd.DataFrame(columns=["invoice_id", "supplier_id", "invoice_number", "invoice_date", "total_amount"])
    assert detect_duplicate_pairs(empty).empty


# --- flagging -------------------------------------------------------------------

def test_only_the_later_invoice_is_flagged_with_reason():
    df = pd.DataFrame([inv("A", "RE-2026-114"), inv("B", "re 2026 114", date="2026-03-04")])
    flagged = flag_potential_duplicates(df).set_index("invoice_id")
    assert not flagged.loc["A", "is_potential_duplicate"]
    assert flagged.loc["B", "is_potential_duplicate"]
    assert flagged.loc["B", "duplicate_of"] == "A"
    assert "Same invoice number" in flagged.loc["B", "duplicate_reason"]
    assert "fraud" not in flagged.loc["B", "duplicate_reason"].lower()


def test_strongest_rule_wins():
    df = pd.DataFrame([
        inv("A", "RE-9", date="2026-03-01"),              # same amount, other number
        inv("B", "RE-1", date="2026-03-02"),              # original
        inv("C", "RE-1", date="2026-03-02"),              # exact duplicate of B, same amount as A
    ])
    flagged = flag_potential_duplicates(df).set_index("invoice_id")
    assert flagged.loc["C", "duplicate_rule"] == "exact_duplicate"
    assert flagged.loc["C", "duplicate_of"] == "B"


# --- on the synthetic dataset ---------------------------------------------------

def test_finds_all_injected_duplicates():
    from src.data_generation import generate_invoices

    data = generate_invoices(n_invoices=5_000, anomaly_share=0.05, seed=21)
    flagged = flag_potential_duplicates(data)
    true_dups = flagged["duplicate_indicator"] == 1
    high = flagged["duplicate_strength"] == "high"
    recall = (true_dups & high).sum() / true_dups.sum()
    precision = (true_dups & high).sum() / high.sum()
    assert recall > 0.95 and precision > 0.95
