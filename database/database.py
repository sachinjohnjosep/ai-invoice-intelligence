"""SQLite access layer.

All SQL lives here, so the rest of the project (notebooks, models, Streamlit
app) never builds SQL strings itself. Values are always passed as query
parameters (?), never formatted into the SQL string: this prevents SQL
injection and quoting bugs.
"""
from __future__ import annotations

import argparse
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from src import config
from src.data_generation import LABEL_COLUMNS, generate_invoices

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

INVOICE_COLUMNS = [
    "invoice_id", "supplier_id", "invoice_number", "invoice_date", "due_date",
    "invoice_amount", "tax_amount", "total_amount", "payment_status",
]
REVIEW_DECISIONS = ("approved", "rejected", "further_review")
PAYMENT_STATUSES = ("paid", "pending", "overdue")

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


def reset_database(db_path: str | Path = config.DATABASE_PATH) -> None:
    """Delete the database file (if any) and create an empty schema."""
    Path(db_path).unlink(missing_ok=True)
    init_database(db_path)


def table_counts(db_path: str | Path = config.DATABASE_PATH) -> dict[str, int]:
    """Number of rows per table, useful as a quick sanity check."""
    tables = list_tables(db_path)
    with connect(db_path) as conn:
        # Table names come from sqlite_master (not user input), so the f-string is safe.
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}


# --- Reading invoices ------------------------------------------------------

_INVOICE_SELECT = """
    SELECT i.invoice_id, i.supplier_id, s.supplier_name, i.invoice_number,
           i.invoice_date, i.due_date, i.payment_status, i.currency,
           i.invoice_amount, i.tax_amount, i.total_amount, i.source,
           f.payment_history, f.supplier_transaction_frequency,
           f.days_since_previous_invoice,
           rs.review_status
    FROM invoices i
    JOIN suppliers s USING (supplier_id)
    LEFT JOIN invoice_features f USING (invoice_id)
    LEFT JOIN invoice_review_status rs USING (invoice_id)
"""


def get_invoice(invoice_id: str, db_path: str | Path = config.DATABASE_PATH) -> dict | None:
    """One invoice as a dictionary, or None if it does not exist."""
    with connect(db_path) as conn:
        row = conn.execute(_INVOICE_SELECT + " WHERE i.invoice_id = ?", (invoice_id,)).fetchone()
    return dict(row) if row else None


def search_invoices(
    db_path: str | Path = config.DATABASE_PATH,
    *,
    text: str | None = None,
    supplier_ids: list[str] | None = None,
    payment_statuses: list[str] | None = None,
    review_statuses: list[str] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    min_total: float | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Filter invoices. Every argument is optional; None means "no filter".

    `text` searches invoice id, invoice number and supplier name
    (case-insensitive). Dates are ISO strings 'YYYY-MM-DD' and inclusive.
    This is the query behind the dashboard's Invoice Management page.
    """
    conditions: list[str] = []
    params: list = []

    if text:
        conditions.append(
            "(i.invoice_id LIKE ? OR i.invoice_number LIKE ? OR s.supplier_name LIKE ?)"
        )
        params += [f"%{text.strip()}%"] * 3
    for column, values in (
        ("i.supplier_id", supplier_ids),
        ("i.payment_status", payment_statuses),
        ("rs.review_status", review_statuses),
    ):
        if values:
            # One "?" per value: the values themselves never touch the SQL text.
            conditions.append(f"{column} IN ({', '.join('?' * len(values))})")
            params += list(values)
    if date_from:
        conditions.append("i.invoice_date >= ?")
        params.append(date_from)
    if date_to:
        conditions.append("i.invoice_date <= ?")
        params.append(date_to)
    if min_total is not None:
        conditions.append("i.total_amount >= ?")
        params.append(min_total)

    query = _INVOICE_SELECT
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY i.invoice_date DESC, i.invoice_id DESC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(int(limit))

    with connect(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params,
                                 parse_dates=["invoice_date", "due_date"])


def load_labels(db_path: str | Path = config.DATABASE_PATH) -> pd.DataFrame:
    """Synthetic ground truth. Use ONLY for model evaluation, never as a feature."""
    with connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM ground_truth_labels ORDER BY invoice_id", conn)


# --- Approval workflow -------------------------------------------------------

def add_review(
    invoice_id: str,
    decision: str,
    reviewer: str,
    comment: str | None = None,
    db_path: str | Path = config.DATABASE_PATH,
) -> int:
    """Record a human decision. Returns the new review_id.

    Raises ValueError with a readable message for bad input, so the dashboard
    can show it to the user instead of crashing.
    """
    if decision not in REVIEW_DECISIONS:
        raise ValueError(f"decision must be one of {REVIEW_DECISIONS}, got {decision!r}")
    if not reviewer or not reviewer.strip():
        raise ValueError("reviewer name is required")
    if decision in ("rejected", "further_review") and not (comment and comment.strip()):
        # Business rule: a rejection or escalation must say why (audit trail).
        raise ValueError(f"a comment is required when the decision is '{decision}'")

    with connect(db_path) as conn:
        exists = conn.execute("SELECT 1 FROM invoices WHERE invoice_id = ?", (invoice_id,)).fetchone()
        if not exists:
            raise ValueError(f"invoice {invoice_id!r} does not exist")
        cursor = conn.execute(
            "INSERT INTO reviews (invoice_id, decision, reviewer, comment) VALUES (?, ?, ?, ?)",
            (invoice_id, decision, reviewer.strip(), comment.strip() if comment else None),
        )
        return cursor.lastrowid


def get_review_history(invoice_id: str, db_path: str | Path = config.DATABASE_PATH) -> pd.DataFrame:
    """All decisions for one invoice, oldest first."""
    with connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT review_id, decision, reviewer, comment, reviewed_at "
            "FROM reviews WHERE invoice_id = ? ORDER BY review_id",
            conn, params=[invoice_id],
        )


# --- Risk assessments ----------------------------------------------------------

RISK_COLUMNS = [
    "invoice_id", "risk_score", "risk_category", "is_potential_duplicate", "is_unusual_transaction",
    "isolation_forest_score", "model_score", "explanation_json", "model_version",
]


def save_risk_assessments(scored: pd.DataFrame, model_version: str,
                          db_path: str | Path = config.DATABASE_PATH) -> int:
    """Append one assessment per invoice (history is kept; the view shows the latest)."""
    out = scored.copy()
    out["model_version"] = model_version
    out["is_potential_duplicate"] = out["is_potential_duplicate"].astype(int)
    out["is_unusual_transaction"] = out["is_unusual_transaction"].astype(int)
    with connect(db_path) as conn:
        conn.executemany(
            f"INSERT INTO risk_assessments ({', '.join(RISK_COLUMNS)}) "
            f"VALUES ({', '.join('?' * len(RISK_COLUMNS))})",
            _to_sql_rows(out, RISK_COLUMNS),
        )
    return len(out)


def load_dashboard_data(db_path: str | Path = config.DATABASE_PATH) -> pd.DataFrame:
    """Invoices with features, latest risk assessment and review status (no labels)."""
    query = _INVOICE_SELECT.replace(
        "LEFT JOIN invoice_review_status rs USING (invoice_id)",
        "LEFT JOIN invoice_review_status rs USING (invoice_id) "
        "LEFT JOIN latest_risk_assessment ra USING (invoice_id)",
    ).replace(
        "rs.review_status",
        "rs.review_status, rs.last_reviewer, rs.last_comment, rs.last_reviewed_at, "
        "ra.risk_score, ra.risk_category, ra.is_potential_duplicate, ra.is_unusual_transaction, "
        "ra.isolation_forest_score, ra.model_score, ra.explanation_json, ra.model_version, ra.assessed_at",
    )
    with connect(db_path) as conn:
        return pd.read_sql_query(query + " ORDER BY i.invoice_date, i.invoice_id", conn,
                                 parse_dates=["invoice_date", "due_date"])


# --- New invoices (PDF upload / manual entry) -------------------------------------

def find_supplier_id(supplier_name: str, db_path: str | Path = config.DATABASE_PATH) -> str | None:
    """Exact (case-insensitive, trimmed) name match against supplier master data."""
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT supplier_id FROM suppliers WHERE lower(trim(supplier_name)) = lower(trim(?))",
            (supplier_name,),
        ).fetchone()
    return row["supplier_id"] if row else None


def list_suppliers(db_path: str | Path = config.DATABASE_PATH) -> pd.DataFrame:
    with connect(db_path) as conn:
        return pd.read_sql_query("SELECT supplier_id, supplier_name FROM suppliers ORDER BY supplier_name", conn)


def next_id(prefix: str, table: str, column: str, width: int,
            db_path: str | Path = config.DATABASE_PATH) -> str:
    with connect(db_path) as conn:
        row = conn.execute(f"SELECT MAX({column}) FROM {table} WHERE {column} LIKE ?", (f"{prefix}%",)).fetchone()
    last = int(row[0].removeprefix(prefix)) if row[0] else 0
    return f"{prefix}{last + 1:0{width}d}"


def add_invoice(invoice: dict, source: str = "pdf_upload",
                db_path: str | Path = config.DATABASE_PATH) -> str:
    """Insert one invoice (creating the supplier if new). Returns the new invoice_id.

    `invoice` needs supplier_name, invoice_number, invoice_date, invoice_amount,
    tax_amount, total_amount; due_date and supplier_id are optional.
    """
    required = ["supplier_name", "invoice_number", "invoice_date", "invoice_amount", "tax_amount", "total_amount"]
    missing = [f for f in required if invoice.get(f) in (None, "") or pd.isna(invoice.get(f))]
    if missing:
        raise ValueError(f"cannot save invoice, missing: {', '.join(missing)}")
    supplier_id = invoice.get("supplier_id") or find_supplier_id(invoice["supplier_name"], db_path)
    invoice_id = next_id("INV-", "invoices", "invoice_id", 6, db_path)
    with connect(db_path) as conn:
        if supplier_id is None:
            supplier_id = next_id("SUP-", "suppliers", "supplier_id", 4, db_path)
            conn.execute("INSERT INTO suppliers (supplier_id, supplier_name) VALUES (?, ?)",
                         (supplier_id, invoice["supplier_name"].strip()))
        due = invoice.get("due_date")
        conn.execute(
            "INSERT INTO invoices (invoice_id, supplier_id, invoice_number, invoice_date, due_date, "
            "invoice_amount, tax_amount, total_amount, payment_status, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)",
            (invoice_id, supplier_id, str(invoice["invoice_number"]).strip(),
             pd.Timestamp(invoice["invoice_date"]).strftime("%Y-%m-%d"),
             pd.Timestamp(due).strftime("%Y-%m-%d") if due not in (None, "") and pd.notna(due) else None,
             float(invoice["invoice_amount"]), float(invoice["tax_amount"]), float(invoice["total_amount"]), source),
        )
    return invoice_id


def save_features(features: pd.DataFrame, db_path: str | Path = config.DATABASE_PATH) -> None:
    """Insert or replace history features for the given invoices."""
    with connect(db_path) as conn:
        conn.executemany(
            f"INSERT OR REPLACE INTO invoice_features ({', '.join(FEATURE_COLUMNS)}) "
            f"VALUES ({', '.join('?' * len(FEATURE_COLUMNS))})",
            _to_sql_rows(features, FEATURE_COLUMNS),
        )


def save_extraction(file_name: str, method: str, confidence: float, extracted: dict,
                    needs_manual_review: bool, invoice_id: str | None = None,
                    db_path: str | Path = config.DATABASE_PATH) -> int:
    import json

    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO extraction_results (invoice_id, file_name, method, confidence, extracted_json, "
            "needs_manual_review) VALUES (?, ?, ?, ?, ?, ?)",
            (invoice_id, file_name, method, round(float(confidence), 3),
             json.dumps(extracted, default=str, ensure_ascii=False), int(needs_manual_review)),
        )
        return cur.lastrowid


def load_extractions(db_path: str | Path = config.DATABASE_PATH) -> pd.DataFrame:
    with connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM extraction_results ORDER BY extraction_id DESC", conn)


def review_overview(db_path: str | Path = config.DATABASE_PATH) -> pd.DataFrame:
    """All reviews with invoice context, newest first (audit trail)."""
    with connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT r.review_id, r.invoice_id, s.supplier_name, i.total_amount, r.decision, r.reviewer, "
            "r.comment, r.reviewed_at FROM reviews r JOIN invoices i USING (invoice_id) "
            "JOIN suppliers s USING (supplier_id) ORDER BY r.review_id DESC", conn)


# --- Command line ------------------------------------------------------------

def build_demo_database(
    n_invoices: int,
    db_path: str | Path = config.DATABASE_PATH,
    seed: int = config.RANDOM_SEED,
) -> dict[str, int]:
    """Reset the database and fill it with freshly generated invoices."""
    reset_database(db_path)
    insert_invoice_dataset(generate_invoices(n_invoices=n_invoices, seed=seed), db_path)
    return table_counts(db_path)


def load_csv_into_database(
    csv_path: str | Path = config.RAW_DATA_DIR / "invoices.csv",
    db_path: str | Path = config.DATABASE_PATH,
) -> dict[str, int]:
    """Reset the database and load a generated CSV, so the CSV and the DB are identical."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Create it first with: python -m src.data_generation"
        )
    df = pd.read_csv(csv_path, parse_dates=["invoice_date", "due_date"],
                     dtype={"invoice_number": str})
    reset_database(db_path)
    insert_invoice_dataset(df, db_path)
    return table_counts(db_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or rebuild the invoice database")
    parser.add_argument("--reset", action="store_true",
                        help="delete the database and rebuild it with generated invoices")
    parser.add_argument("--n-invoices", type=int, default=1_000)
    parser.add_argument("--from-csv", metavar="PATH",
                        help="reset the database and load this CSV instead of generating data")
    parser.add_argument("--db", default=str(config.DATABASE_PATH))
    args = parser.parse_args()

    if args.from_csv:
        counts = load_csv_into_database(args.from_csv, args.db)
    elif args.reset:
        counts = build_demo_database(args.n_invoices, args.db)
    else:
        init_database(args.db)
        counts = table_counts(args.db)
    print(f"Database ready at {args.db}")
    for table, n in counts.items():
        print(f"  {table:<22}{n:>8,} rows")


if __name__ == "__main__":
    main()
