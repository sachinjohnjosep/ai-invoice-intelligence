"""Day 1 tests for the SQLite schema and access layer."""
import sqlite3

import pytest

from database.database import (
    connect, init_database, insert_invoice_dataset, list_tables, load_invoices,
)
from src.data_generation import LABEL_COLUMNS, generate_invoices

EXPECTED_TABLES = {
    "suppliers", "invoices", "invoice_features", "ground_truth_labels",
    "risk_assessments", "reviews", "extraction_results",
}


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.db"
    init_database(path)
    return path


def test_all_tables_created(db_path):
    assert EXPECTED_TABLES.issubset(list_tables(db_path))


def test_init_is_idempotent(db_path):
    init_database(db_path)  # second run must not fail
    assert EXPECTED_TABLES.issubset(list_tables(db_path))


def test_round_trip_without_labels(db_path):
    df = generate_invoices(n_invoices=25, n_suppliers=4, seed=3)
    assert insert_invoice_dataset(df, db_path) == 25
    loaded = load_invoices(db_path)
    assert len(loaded) == 25
    assert not set(LABEL_COLUMNS) & set(loaded.columns)  # no leakage into app data
    assert loaded["total_amount"].sum() == pytest.approx(df["total_amount"].sum())
    with connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM ground_truth_labels").fetchone()[0] == 25


def test_invalid_payment_status_rejected(db_path):
    with connect(db_path) as conn:
        conn.execute("INSERT INTO suppliers (supplier_id, supplier_name) VALUES ('S1', 'Test GmbH')")
    with pytest.raises(sqlite3.IntegrityError), connect(db_path) as conn:
        conn.execute(
            "INSERT INTO invoices (invoice_id, supplier_id, invoice_number, invoice_date, "
            "invoice_amount, tax_amount, total_amount, payment_status) "
            "VALUES ('I1', 'S1', 'RE-1', '2026-01-01', 100, 19, 119, 'fraud')"
        )


def test_unknown_supplier_rejected_by_foreign_key(db_path):
    with pytest.raises(sqlite3.IntegrityError), connect(db_path) as conn:
        conn.execute(
            "INSERT INTO invoices (invoice_id, supplier_id, invoice_number, invoice_date, "
            "invoice_amount, tax_amount, total_amount) "
            "VALUES ('I1', 'NOPE', 'RE-1', '2026-01-01', 100, 19, 119)"
        )


def test_negative_amount_rejected(db_path):
    with connect(db_path) as conn:
        conn.execute("INSERT INTO suppliers (supplier_id, supplier_name) VALUES ('S1', 'Test GmbH')")
    with pytest.raises(sqlite3.IntegrityError), connect(db_path) as conn:
        conn.execute(
            "INSERT INTO invoices (invoice_id, supplier_id, invoice_number, invoice_date, "
            "invoice_amount, tax_amount, total_amount) "
            "VALUES ('I1', 'S1', 'RE-1', '2026-01-01', -5, 0, -5)"
        )
