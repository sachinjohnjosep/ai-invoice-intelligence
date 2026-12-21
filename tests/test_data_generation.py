"""Day 1 tests for the synthetic data generator."""
import numpy as np
import pandas as pd
import pytest

from src.data_generation import LABEL_COLUMNS, generate_invoices, split_features_and_labels


@pytest.fixture(scope="module")
def invoices() -> pd.DataFrame:
    return generate_invoices(n_invoices=500, n_suppliers=20, seed=7)


def test_same_seed_gives_identical_data():
    a = generate_invoices(n_invoices=50, n_suppliers=5, seed=1)
    b = generate_invoices(n_invoices=50, n_suppliers=5, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_gives_different_data():
    a = generate_invoices(n_invoices=50, n_suppliers=5, seed=1)
    b = generate_invoices(n_invoices=50, n_suppliers=5, seed=2)
    assert not a.equals(b)


def test_row_count_and_unique_ids(invoices):
    assert len(invoices) == 500
    assert invoices["invoice_id"].is_unique


def test_amounts_are_positive_and_tax_is_consistent(invoices):
    assert (invoices["invoice_amount"] > 0).all()
    assert np.allclose(invoices["invoice_amount"] + invoices["tax_amount"],
                       invoices["total_amount"], atol=0.01)
    vat_rate = (invoices["tax_amount"] / invoices["invoice_amount"]).round(2)
    assert vat_rate.isin([0.07, 0.19]).all()


def test_due_date_after_invoice_date(invoices):
    assert (invoices["due_date"] > invoices["invoice_date"]).all()


def test_first_invoice_per_supplier_has_no_history(invoices):
    first = invoices.sort_values("invoice_id").groupby("supplier_id").head(1)  # ids are chronological
    assert first["days_since_previous_invoice"].isna().all()
    assert (first["supplier_transaction_frequency"] == 0).all()


def test_labels_are_split_from_features(invoices):
    features, labels = split_features_and_labels(invoices)
    assert not set(LABEL_COLUMNS) & set(features.columns)
    assert list(labels.columns) == ["invoice_id", *LABEL_COLUMNS]


@pytest.mark.parametrize("n_invoices, n_suppliers", [(0, 5), (5, 0), (-1, 3)])
def test_invalid_sizes_raise(n_invoices, n_suppliers):
    with pytest.raises(ValueError):
        generate_invoices(n_invoices=n_invoices, n_suppliers=n_suppliers)


# --- Day 3: full dataset realism ------------------------------------------

from src import config  # noqa: E402
from src.data_generation import business_day_weights, describe_dataset  # noqa: E402


@pytest.fixture(scope="module")
def full_dataset() -> pd.DataFrame:
    return generate_invoices()  # 10,000 invoices, default seed


def test_full_dataset_size_and_period(full_dataset):
    assert len(full_dataset) == 10_000
    assert full_dataset["invoice_date"].min() >= pd.Timestamp(config.DATA_START_DATE)
    assert full_dataset["invoice_date"].max() <= pd.Timestamp(config.DATA_END_DATE)
    assert (full_dataset["invoice_date"].dt.day_of_week < 5).all()  # no weekends


def test_day_weights_are_probabilities():
    days = pd.bdate_range(config.DATA_START_DATE, config.DATA_END_DATE)
    weights = business_day_weights(days)
    assert len(weights) == len(days)
    assert (weights > 0).all()
    assert weights.sum() == pytest.approx(1.0)


def test_december_busier_than_august(full_dataset):
    per_month = full_dataset["invoice_date"].dt.month.value_counts()
    assert per_month[12] > 1.5 * per_month[8]


def test_few_suppliers_send_many_invoices(full_dataset):
    counts = full_dataset["supplier_id"].value_counts()
    assert counts.iloc[0] > 5 * counts.median()


def test_invoice_numbers_unique_per_supplier(full_dataset):
    # Day 4 will inject duplicates on purpose; normal data must have none.
    assert not full_dataset.duplicated(["supplier_id", "invoice_number"]).any()


def test_describe_dataset_mentions_key_facts(full_dataset):
    summary = describe_dataset(full_dataset)
    assert "10,000" in summary and "VAT rates" in summary
