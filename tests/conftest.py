"""Shared fixtures: a small prepared dataset with anomalies, built once per test session."""
import pandas as pd
import pytest

from src.data_generation import generate_invoices
from src.preprocessing import prepare_dataset


@pytest.fixture(scope="session")
def small_raw() -> pd.DataFrame:
    return generate_invoices(n_invoices=2_500, n_suppliers=40, seed=123, anomaly_share=0.08)


@pytest.fixture(scope="session")
def small_prepared(small_raw) -> pd.DataFrame:
    return prepare_dataset(small_raw)
