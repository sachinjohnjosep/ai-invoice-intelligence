"""SQLite access layer.

All SQL lives here, so the rest of the project (notebooks, models, Streamlit
app) never builds SQL strings itself. Values are always passed as query
parameters (?), never formatted into the SQL string: this prevents SQL
injection and quoting bugs.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from src import config
from src.data_generation import LABEL_COLUMNS

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

INVOICE_COLUMNS = [
    "invoice_id", "supplier_id", "invoice_number", "invoice_date", "due_date",
    "invoice_amount", "tax_amount", "total_amount", "payment_status",
]
FEATURE_COLUMNS = [
    "invoice_id", "payment_history", "supplier_transaction_frequency",
    "days_since_previous_invoice",
]


def get_connection(db_path: str | Path = config.DATABASE_PATH) -> sqlite3.Connection:
    """Open a connection with foreign-key checks switched on."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")  # SQLite has them OFF by default
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def connect(db_path: str | Path = config.DATABASE_PATH) -> Iterator[sqlite3.Connection]:
    """Transaction + cleanup: commit on success, roll back on error, always close."""
    conn = get_connection(db_path)
    try:
        with conn:  # commits or rolls back
            yield conn
    finally:
        conn.close()


def init_database(db_path: str | Path = config.DATABASE_PATH) -> None:
    """Create all tables and indexes (safe to run repeatedly)."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with connect(db_path) as conn:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))


def _to_sql_rows(df: pd.DataFrame, columns: list[str]) -> list[tuple]:
    """Convert a DataFrame slice to plain Python tuples SQLite understands."""
    out = df[columns].copy()
    for col in out.select_dtypes(include="datetime").columns:
        out[col] = out[col].dt.strftime("%Y-%m-%d")
    out = out.astype(object).where(out.notna(), None)  # NaN -> NULL
    return list(out.itertuples(index=False, name=None))


def insert_invoice_dataset(df: pd.DataFrame, db_path: str | Path = config.DATABASE_PATH) -> int:
    """Store a generated dataset across suppliers / invoices / features / labels.

    Runs in a single transaction: either everything is inserted or nothing.
    Returns the number of invoices inserted.
    """
    suppliers = df[["supplier_id", "supplier_name"]].drop_duplicates("supplier_id")
    with connect(db_path) as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO suppliers (supplier_id, supplier_name) VALUES (?, ?)",
            _to_sql_rows(suppliers, ["supplier_id", "supplier_name"]),
        )
        conn.executemany(
            f"INSERT INTO invoices ({', '.join(INVOICE_COLUMNS)}) "
            f"VALUES ({', '.join('?' * len(INVOICE_COLUMNS))})",
            _to_sql_rows(df, INVOICE_COLUMNS),
        )
        conn.executemany(
            f"INSERT INTO invoice_features ({', '.join(FEATURE_COLUMNS)}) "
            f"VALUES ({', '.join('?' * len(FEATURE_COLUMNS))})",
            _to_sql_rows(df, FEATURE_COLUMNS),
        )
        if set(LABEL_COLUMNS).issubset(df.columns):
            label_cols = ["invoice_id", *LABEL_COLUMNS]
            conn.executemany(
                f"INSERT INTO ground_truth_labels ({', '.join(label_cols)}) "
                f"VALUES ({', '.join('?' * len(label_cols))})",
                _to_sql_rows(df, label_cols),
            )
    return len(df)


def load_invoices(db_path: str | Path = config.DATABASE_PATH) -> pd.DataFrame:
    """Invoices joined with supplier names and features. Labels are NOT included."""
    query = """
        SELECT i.invoice_id, i.supplier_id, s.supplier_name, i.invoice_number,
               i.invoice_date, i.due_date, i.payment_status,
               i.invoice_amount, i.tax_amount, i.total_amount,
               f.payment_history, f.supplier_transaction_frequency,
               f.days_since_previous_invoice
        FROM invoices i
        JOIN suppliers s USING (supplier_id)
        LEFT JOIN invoice_features f USING (invoice_id)
        ORDER BY i.invoice_date, i.invoice_id
    """
    with connect(db_path) as conn:
        df = pd.read_sql_query(query, conn, parse_dates=["invoice_date", "due_date"])
    return df


def list_tables(db_path: str | Path = config.DATABASE_PATH) -> list[str]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    return [r["name"] for r in rows]


if __name__ == "__main__":
    init_database()
    print(f"Database ready at {config.DATABASE_PATH}")
    print("Tables:", ", ".join(list_tables()))
