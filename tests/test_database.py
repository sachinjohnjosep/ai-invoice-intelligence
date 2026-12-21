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


# --- Day 2: search, approval workflow, rebuild ------------------------------

from database.database import (  # noqa: E402
    add_review, build_demo_database, get_invoice, get_review_history,
    load_labels, reset_database, search_invoices, table_counts,
)


@pytest.fixture
def filled_db(db_path):
    insert_invoice_dataset(generate_invoices(n_invoices=200, n_suppliers=10, seed=11), db_path)
    return db_path


def test_new_invoice_is_pending_review(filled_db):
    invoice = get_invoice("INV-000001", filled_db)
    assert invoice["review_status"] == "pending_review"


def test_get_unknown_invoice_returns_none(filled_db):
    assert get_invoice("INV-999999", filled_db) is None


def test_search_without_filters_returns_everything(filled_db):
    assert len(search_invoices(filled_db)) == 200


def test_search_filters_are_combined(filled_db):
    result = search_invoices(
        filled_db, payment_statuses=["paid"], date_from="2025-06-01",
        date_to="2025-12-31", min_total=500,
    )
    assert len(result) > 0
    assert (result["payment_status"] == "paid").all()
    assert result["invoice_date"].between("2025-06-01", "2025-12-31").all()
    assert (result["total_amount"] >= 500).all()


def test_text_search_is_case_insensitive(filled_db):
    name = get_invoice("INV-000001", filled_db)["supplier_name"]
    result = search_invoices(filled_db, text=name.lower()[:5])
    assert "INV-000001" in set(result["invoice_id"])


def test_search_treats_quotes_as_plain_text(filled_db):
    # A classic SQL-injection string must simply find nothing, not break the query.
    assert search_invoices(filled_db, text="x' OR '1'='1").empty


def test_latest_review_decides_status(filled_db):
    add_review("INV-000001", "further_review", "anna", "check order", filled_db)
    add_review("INV-000001", "approved", "ben", db_path=filled_db)
    assert get_invoice("INV-000001", filled_db)["review_status"] == "approved"
    history = get_review_history("INV-000001", filled_db)
    assert list(history["decision"]) == ["further_review", "approved"]
    assert len(search_invoices(filled_db, review_statuses=["approved"])) == 1


@pytest.mark.parametrize(
    "invoice_id, decision, reviewer, comment",
    [
        ("INV-000001", "fraud", "anna", "x"),          # unknown decision
        ("INV-000001", "approved", "  ", None),        # missing reviewer
        ("INV-000001", "rejected", "anna", None),      # rejection without reason
        ("INV-999999", "approved", "anna", None),      # unknown invoice
    ],
)
def test_invalid_reviews_rejected(filled_db, invoice_id, decision, reviewer, comment):
    with pytest.raises(ValueError):
        add_review(invoice_id, decision, reviewer, comment, filled_db)
    assert get_review_history("INV-000001", filled_db).empty


def test_labels_only_via_load_labels(filled_db):
    labels = load_labels(filled_db)
    assert len(labels) == 200
    assert "anomaly_indicator" not in search_invoices(filled_db).columns


def test_reset_and_build(tmp_path):
    path = tmp_path / "demo.db"
    counts = build_demo_database(50, path)
    assert counts["invoices"] == 50 and counts["reviews"] == 0
    reset_database(path)
    assert table_counts(path)["invoices"] == 0


def test_csv_load_matches_csv(tmp_path):
    from database.database import load_csv_into_database

    csv_path = tmp_path / "invoices.csv"
    df = generate_invoices(n_invoices=120, n_suppliers=8, seed=5)
    df.to_csv(csv_path, index=False)
    db = tmp_path / "from_csv.db"
    counts = load_csv_into_database(csv_path, db)
    assert counts["invoices"] == 120
    loaded = load_invoices(db).set_index("invoice_id").sort_index()
    original = df.set_index("invoice_id").sort_index()
    assert (loaded["invoice_number"] == original["invoice_number"]).all()
    assert loaded["total_amount"].to_numpy() == pytest.approx(original["total_amount"].to_numpy())
    assert loaded["days_since_previous_invoice"].isna().sum() == original["days_since_previous_invoice"].isna().sum()


def test_csv_load_missing_file_gives_clear_error(tmp_path):
    from database.database import load_csv_into_database

    with pytest.raises(FileNotFoundError, match="python -m src.data_generation"):
        load_csv_into_database(tmp_path / "nope.csv", tmp_path / "x.db")
