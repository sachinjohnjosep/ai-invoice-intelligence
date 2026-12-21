"""Day 4 tests: every anomaly scenario is present, labelled and behaves as documented."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.anomaly_injection import SCENARIO_MIX, plan_anomalies, reformat_invoice_number
from src.data_generation import generate_invoices
from src.duplicate_detection import normalise_invoice_number


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return generate_invoices(n_invoices=10_000, anomaly_share=0.05)


def rows(data, scenario):
    return data[data["anomaly_type"] == scenario]


def test_exact_size_and_share(data):
    assert len(data) == 10_000
    assert data["anomaly_indicator"].mean() == pytest.approx(0.05, abs=0.002)


def test_all_seven_scenarios_present(data):
    assert set(SCENARIO_MIX) == set(data.loc[data["anomaly_indicator"] == 1, "anomaly_type"])


def test_labels_consistent(data):
    assert (data.loc[data["anomaly_type"] == "none", "anomaly_indicator"] == 0).all()
    assert (data.loc[data["anomaly_type"] != "none", "anomaly_indicator"] == 1).all()
    # duplicate_indicator is set only for duplicate submissions
    dup = data["duplicate_indicator"] == 1
    assert (data.loc[dup, "anomaly_type"] == "duplicate_submission").all()


def test_no_anomalies_by_default():
    assert generate_invoices(n_invoices=300, n_suppliers=10)["anomaly_indicator"].sum() == 0


def test_reproducible():
    a = generate_invoices(n_invoices=2_000, anomaly_share=0.05, seed=3)
    b = generate_invoices(n_invoices=2_000, anomaly_share=0.05, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_every_duplicate_has_an_original(data):
    norm = data.assign(norm=data["invoice_number"].map(normalise_invoice_number))
    originals = norm[norm["duplicate_indicator"] == 0]
    keys = set(zip(originals["supplier_id"], originals["norm"]))
    dups = norm[norm["duplicate_indicator"] == 1]
    assert all(k in keys for k in zip(dups["supplier_id"], dups["norm"]))


def test_incorrect_tax_breaks_arithmetic(data):
    """Every incorrect-tax row is wrong in at least one checkable way."""
    normal = data[data["anomaly_indicator"] == 0]
    usual_rate = (normal["tax_amount"] / normal["invoice_amount"]).round(2).groupby(normal["supplier_id"]).agg(
        lambda r: r.mode().iloc[0]
    )
    bad = rows(data, "incorrect_tax")
    expected_tax = bad["invoice_amount"] * bad["supplier_id"].map(usual_rate)
    tax_wrong = ~np.isclose(bad["tax_amount"], expected_tax, atol=0.01)
    total_wrong = ~np.isclose(bad["invoice_amount"] + bad["tax_amount"], bad["total_amount"], atol=0.01)
    assert (tax_wrong | total_wrong).all()


def test_normal_rows_have_correct_tax(data):
    normal = data[data["anomaly_indicator"] == 0]
    rate = (normal["tax_amount"] / normal["invoice_amount"]).round(2)
    assert rate.isin([config.REDUCED_VAT_RATE, config.STANDARD_VAT_RATE]).all()


def test_unusual_submission_on_weekend_or_holiday(data):
    dates = rows(data, "unusual_submission_pattern")["invoice_date"]
    holidays = {"01-01", "05-01", "10-03", "12-25", "12-26"}
    assert ((dates.dt.day_of_week >= 5) | dates.dt.strftime("%m-%d").isin(holidays)).all()


def test_inflated_amounts_are_large(data):
    inflated = rows(data, "inflated_amount")
    normal = data[data["anomaly_indicator"] == 0]
    supplier_median = normal.groupby("supplier_id")["invoice_amount"].median()
    ratio = inflated["invoice_amount"] / inflated["supplier_id"].map(supplier_median)
    assert ratio.median() > 3


def test_bursts_are_dense(data):
    bursts = rows(data, "unusual_frequency")
    span = bursts.groupby("supplier_id")["invoice_date"].agg(lambda d: (d.max() - d.min()).days)
    assert (span <= 30).all()


def test_plan_counts():
    plan = plan_anomalies(10_000, 0.05)
    assert plan.total == pytest.approx(500, abs=10)
    assert plan_anomalies(10_000, 0.0).total == 0


@pytest.mark.parametrize("seed", range(20))
def test_reformatted_numbers_normalise_to_same_value(seed):
    rng = np.random.default_rng(seed)
    for number in ["RE-2026-0446", "INV000223", "2025/00012", "R20250485", "RG 2025 042"]:
        assert normalise_invoice_number(reformat_invoice_number(number, rng)) == normalise_invoice_number(number)
