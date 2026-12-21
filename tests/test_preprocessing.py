"""Day 5 tests: cleaning, validation and feature engineering."""
import numpy as np
import pandas as pd
import pytest

from src.data_generation import generate_invoices
from src.preprocessing import (
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features, build_preprocessor, clean_invoices,
    invoice_number_shape, parse_amount, parse_date, prepare_dataset, standardise_supplier_name,
    validate_invoices,
)


def make_invoice(**overrides) -> dict:
    row = {
        "invoice_id": "INV-1", "supplier_id": "SUP-1", "supplier_name": "Muster GmbH",
        "invoice_number": "RE-2026-0001", "invoice_date": "2026-02-10", "due_date": "2026-03-12",
        "payment_status": "paid", "invoice_amount": 100.0, "tax_amount": 19.0, "total_amount": 119.0,
        "payment_history": np.nan, "supplier_transaction_frequency": 0, "days_since_previous_invoice": np.nan,
    }
    row.update(overrides)
    return row


def validated(**overrides) -> pd.Series:
    return validate_invoices(clean_invoices(pd.DataFrame([make_invoice(**overrides)]))).iloc[0]


# --- parsing -----------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("1.234,56", 1234.56), ("1,234.56", 1234.56), ("1234,5", 1234.5), ("€ 1.234,56", 1234.56),
    ("EUR 99", 99.0), ("1.000.000", 1_000_000.0), (42, 42.0), ("-15,00", -15.0),
])
def test_parse_amount(text, expected):
    assert parse_amount(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", [None, "", "abc", np.nan])
def test_parse_amount_invalid_gives_nan(text):
    assert np.isnan(parse_amount(text))


@pytest.mark.parametrize("text", ["2026-02-10", "10.02.2026", "10/02/2026", "10.02.26"])
def test_parse_date_formats(text):
    assert parse_date(text) == pd.Timestamp("2026-02-10")


def test_parse_date_invalid_is_nat():
    assert pd.isna(parse_date("not a date"))
    assert pd.isna(parse_date(None))


@pytest.mark.parametrize("raw, expected", [
    ("  muster   gmbh ", "muster GmbH"), ("Schmidt Kg", "Schmidt KG"), ("Bau AG & Co. kg", "Bau AG & Co. KG"),
])
def test_standardise_supplier_name(raw, expected):
    assert standardise_supplier_name(raw) == expected


def test_invoice_number_shape():
    assert invoice_number_shape("RE-2026-0446") == "AA-9999-9999"
    assert invoice_number_shape("re 2026/0446") == "AA 9999/9999"


# --- cleaning ----------------------------------------------------------------

def test_clean_handles_messy_row():
    df = pd.DataFrame([make_invoice(supplier_name=" muster gmbh", invoice_amount="1.000,00",
                                    tax_amount="190,00", total_amount="1.190,00",
                                    invoice_date="10.02.2026", payment_status=" PAID ")])
    row = clean_invoices(df).iloc[0]
    assert row["supplier_name"] == "muster GmbH"
    assert row["invoice_amount"] == 1000.0
    assert row["invoice_date"] == pd.Timestamp("2026-02-10")
    assert row["payment_status"] == "paid"


def test_clean_removes_exact_copies_only():
    df = pd.DataFrame([make_invoice(), make_invoice(), make_invoice(invoice_id="INV-2")])
    assert len(clean_invoices(df)) == 2


# --- validation --------------------------------------------------------------

def test_valid_invoice_passes():
    row = validated()
    assert row["is_valid"] and row["validation_issues"] == ""


def test_reduced_vat_is_valid():
    assert validated(tax_amount=7.0, total_amount=107.0)["is_valid"]


def test_wrong_vat_rate_flagged():
    row = validated(tax_amount=16.0, total_amount=116.0)
    assert "VAT rate" in row["validation_issues"]


def test_wrong_total_flagged():
    row = validated(total_amount=150.0)
    assert "total is not net + tax" in row["validation_issues"]


def test_rounding_cent_is_tolerated():
    assert validated(invoice_amount=33.33, tax_amount=6.33, total_amount=39.66)["is_valid"]


@pytest.mark.parametrize("field", ["supplier_name", "invoice_number", "invoice_date", "total_amount"])
def test_missing_required_field_flagged(field):
    row = validated(**{field: None})
    assert "missing required field" in row["validation_issues"]
    assert not row["is_valid"]


def test_negative_amount_and_due_before_invoice():
    row = validated(invoice_amount=-100.0, tax_amount=0.0, total_amount=-100.0, due_date="2026-01-01")
    assert "net amount not positive" in row["validation_issues"]
    assert "due date before invoice date" in row["validation_issues"]


# --- features ----------------------------------------------------------------

@pytest.fixture(scope="module")
def prepared() -> pd.DataFrame:
    return prepare_dataset(generate_invoices(n_invoices=3_000, anomaly_share=0.05, seed=9))


def test_all_features_present(prepared):
    assert set(NUMERIC_FEATURES + CATEGORICAL_FEATURES).issubset(prepared.columns)
    assert len(prepared) == 3_000


def test_no_label_is_a_feature():
    assert not {"anomaly_indicator", "duplicate_indicator", "anomaly_type"} & set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)


def test_supplier_median_uses_only_the_past():
    rows = [make_invoice(invoice_id=f"I{i}", invoice_date=f"2026-01-0{i}", invoice_amount=a,
                         tax_amount=round(a * 0.19, 2), total_amount=round(a * 1.19, 2))
            for i, a in [(1, 100.0), (2, 100.0), (3, 1000.0)]]
    feats = build_features(validate_invoices(clean_invoices(pd.DataFrame(rows))))
    ratios = feats.set_index("invoice_id")["amount_vs_supplier_median"]
    assert np.isnan(ratios["I1"])          # no history yet
    assert ratios["I2"] == pytest.approx(1.0)
    assert ratios["I3"] == pytest.approx(10.0)  # judged against the PAST median only


def test_future_invoices_do_not_change_past_features(prepared):
    raw = generate_invoices(n_invoices=3_000, anomaly_share=0.05, seed=9)
    cutoff = raw["invoice_date"].quantile(0.5)
    early = prepare_dataset(raw[raw["invoice_date"] <= cutoff])
    full = prepared[prepared["invoice_date"] <= cutoff]
    cols = ["invoice_id", "amount_vs_supplier_median", "vat_rate_changed", "number_format_changed"]
    merged = early[cols].merge(full[cols], on="invoice_id", suffixes=("_early", "_full"))
    for c in cols[1:]:
        assert np.allclose(merged[f"{c}_early"], merged[f"{c}_full"], equal_nan=True), c


def test_preprocessor_outputs_finite_matrix(prepared):
    matrix = build_preprocessor().fit_transform(prepared)
    assert matrix.shape[0] == len(prepared)
    assert np.isfinite(np.asarray(matrix, dtype=float)).all()


def test_features_separate_some_anomalies(prepared):
    weekend = prepared[prepared["is_weekend"] + prepared["is_public_holiday"] > 0]
    assert (weekend["anomaly_type"] == "unusual_submission_pattern").mean() > 0.9
