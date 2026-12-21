"""Cleaning, validation and feature engineering for invoice data.

Works for both sources of invoices:
* the synthetic CSV (clean, but with anomalies), and
* invoices extracted from PDFs in Week 3 (messy text, German number formats,
  missing fields).

Pipeline
--------
    raw  ->  clean_invoices()  ->  validate_invoices()  ->  build_features()
                                                              |
                                  build_preprocessor()  <-----+  (scikit-learn)

Leakage rules
-------------
* Supplier "history" features use only invoices dated BEFORE the current one
  (sorted by date, shift(1) / expanding windows).
* Label columns are never used here except to be carried along untouched.
* Statistics that need fitting (median for imputation, scaling) live in the
  scikit-learn preprocessor, which is fitted on the training split only.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

REQUIRED_FIELDS = ["supplier_name", "invoice_number", "invoice_date", "invoice_amount", "total_amount"]
VALID_VAT_RATES = (config.REDUCED_VAT_RATE, config.STANDARD_VAT_RATE)
TEXT_COLUMNS = ["supplier_id", "supplier_name", "invoice_number", "payment_status"]
AMOUNT_COLUMNS = ["invoice_amount", "tax_amount", "total_amount"]
DATE_COLUMNS = ["invoice_date", "due_date"]

# Legal-form spellings seen on German invoices -> one canonical form.
LEGAL_FORMS = {
    r"\bgmbh\b": "GmbH", r"\bag\b": "AG", r"\bkg\b": "KG", r"\bkgaa\b": "KGaA",
    r"\bohg\b": "OHG", r"\bgbr\b": "GbR", r"\bug\b": "UG", r"\bmbh\b": "mbH",
    r"\be\.\s?k\.": "e.K.",
}

# --- Parsing helpers -------------------------------------------------------------

def parse_amount(value) -> float:
    """Turn '1.234,56 €', '1,234.56', 'EUR 99' or 99.0 into a float (NaN if impossible).

    Rule for ambiguous separators: the LAST '.' or ',' is the decimal mark if
    it is followed by exactly 1-2 digits (German '1.234,56' and English
    '1,234.56' both work); otherwise separators are thousands marks.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = re.sub(r"[^\d,.\-]", "", str(value))
    if not re.search(r"\d", text):
        return np.nan
    match = re.search(r"[.,](\d{1,2})$", text)
    if match:
        whole = re.sub(r"[.,]", "", text[: match.start()])
        text = f"{whole}.{match.group(1)}"
    else:
        text = re.sub(r"[.,]", "", text)
    try:
        return float(text)
    except ValueError:
        return np.nan


def parse_date(value) -> pd.Timestamp:
    """Parse ISO ('2026-02-10'), German ('10.02.2026') and slash ('10/02/2026', day first)."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value == "":
        return pd.NaT
    if isinstance(value, pd.Timestamp):
        return value
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d.%m.%y", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            return pd.to_datetime(text, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(text, dayfirst=True, errors="coerce")


def standardise_supplier_name(name) -> str | float:
    """Trim, collapse whitespace and unify legal forms: ' muster  gmbh ' -> 'muster GmbH'."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return np.nan
    text = re.sub(r"\s+", " ", str(name)).strip()
    if not text:
        return np.nan
    for pattern, canonical in LEGAL_FORMS.items():
        text = re.sub(pattern, canonical, text, flags=re.IGNORECASE)
    return text


def invoice_number_shape(number) -> str:
    """Pattern of an invoice number: letters -> A, digits -> 9. 'RE-2026-0446' -> 'AA-9999-9999'."""
    if number is None or (isinstance(number, float) and np.isnan(number)):
        return ""
    return re.sub(r"\d", "9", re.sub(r"[A-Za-z]", "A", str(number)))


# --- Step 1: cleaning ------------------------------------------------------------

def clean_invoices(df: pd.DataFrame) -> pd.DataFrame:
    """Consistent types and formats. Does not drop rows: problems are flagged in validation."""
    out = df.copy()
    for col in TEXT_COLUMNS:
        if col in out:
            out[col] = out[col].map(
                lambda v: np.nan if pd.isna(v) or str(v).strip() == "" else re.sub(r"\s+", " ", str(v)).strip()
            )
    if "supplier_name" in out:
        out["supplier_name"] = out["supplier_name"].map(standardise_supplier_name)
    if "payment_status" in out:
        out["payment_status"] = out["payment_status"].str.lower()
    for col in AMOUNT_COLUMNS:
        if col in out:
            out[col] = out[col].map(parse_amount).astype(float)
    for col in DATE_COLUMNS:
        if col in out:
            out[col] = pd.to_datetime(out[col].map(parse_date))
    # Exact copies of a whole row (same id and all fields) are export errors, not duplicates
    # in the business sense, so they are removed here. Business duplicates have their own module.
    if "invoice_id" in out:
        out = out.drop_duplicates()
    return out.reset_index(drop=True)


# --- Step 2: validation ----------------------------------------------------------

def nearest_valid_vat_rate(rate: pd.Series) -> pd.Series:
    rates = np.array(VALID_VAT_RATES)
    idx = np.abs(rate.to_numpy()[:, None] - rates[None, :]).argmin(axis=1)
    return pd.Series(rates[idx], index=rate.index).where(rate.notna())


def validate_invoices(df: pd.DataFrame, tolerance: float = 0.01) -> pd.DataFrame:
    """Add validation columns. A failed check means "needs attention", not "fraud".

    New columns: implied_vat_rate, tax_difference, total_difference,
    validation_issues (semicolon-separated text) and is_valid.
    """
    out = df.copy()
    net, tax, total = out["invoice_amount"], out.get("tax_amount"), out["total_amount"]
    out["implied_vat_rate"] = (tax / net).where(net > 0)
    expected_tax = (net * nearest_valid_vat_rate(out["implied_vat_rate"])).round(2)
    out["tax_difference"] = (tax - expected_tax).round(2)
    out["total_difference"] = (total - (net + tax)).round(2)

    checks = {
        "missing required field": out[REQUIRED_FIELDS].isna().any(axis=1),
        "net amount not positive": ~(net > 0) & net.notna(),
        "tax amount missing": tax.isna(),
        "VAT rate is not 7% or 19%": out["tax_difference"].abs() > tolerance,
        "total is not net + tax": out["total_difference"].abs() > tolerance,
        "due date before invoice date": out["due_date"] < out["invoice_date"],
        "invoice date in the future": out["invoice_date"] > pd.Timestamp(config.REFERENCE_DATE),
    }
    issues = pd.DataFrame(checks)
    out["validation_issues"] = issues.apply(lambda r: "; ".join(issues.columns[r.to_numpy()]), axis=1)
    out["is_valid"] = ~issues.any(axis=1)
    return out


# --- Step 3: feature engineering -------------------------------------------------

NUMERIC_FEATURES = [
    "log_total_amount",
    "amount_vs_supplier_median",
    "implied_vat_rate",
    "vat_rate_deviation",
    "vat_rate_changed",
    "total_difference_abs",
    "is_weekend",
    "is_public_holiday",
    "is_round_amount",
    "day_of_month",
    "payment_terms_days",
    "number_format_changed",
    "supplier_invoice_count",
    "days_since_previous_invoice",
    "supplier_transaction_frequency",
    "frequency_vs_supplier_norm",
    "invoices_last_14_days",
    "burst_ratio_14d",
    "payment_history",
    "duplicate_score",
]
CATEGORICAL_FEATURES = ["payment_status"]


def _previous_supplier_stat(df: pd.DataFrame, column: str, stat: str) -> pd.Series:
    """Statistic over each supplier's EARLIER invoices only (NaN for the first)."""
    grouped = df.groupby("supplier_id", sort=False)[column]
    return grouped.transform(lambda s: getattr(s.shift(1).expanding(), stat)())


def _changed_from_previous_mode(df: pd.DataFrame, column: str) -> pd.Series:
    """1 if the value differs from the most common value in the supplier's earlier invoices."""
    result = pd.Series(0, index=df.index, dtype=int)
    for _, group in df.groupby("supplier_id", sort=False):
        counts: dict = {}
        for idx, value in group[column].items():
            if counts:
                usual = max(counts, key=counts.get)
                result.at[idx] = int(value != usual)
            counts[value] = counts.get(value, 0) + 1
    return result


def _count_previous_within(df: pd.DataFrame, days: int) -> pd.Series:
    """Per invoice: number of the supplier's earlier invoices dated within the last `days` days.

    Expects df sorted by supplier and date.
    """
    result = pd.Series(0, index=df.index, dtype=int)
    for _, group in df.groupby("supplier_id", sort=False):
        values = group["invoice_date"].to_numpy(dtype="datetime64[D]")
        left = np.searchsorted(values, values - np.timedelta64(days, "D"), side="left")
        result.loc[group.index] = np.arange(len(values)) - left
    return result


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features. Input: cleaned (and ideally validated) invoices with supplier_id."""
    out = df.copy()
    if "implied_vat_rate" not in out:
        out = validate_invoices(out)
    out = out.sort_values(["supplier_id", "invoice_date", "invoice_id"], kind="stable")

    out["log_total_amount"] = np.log1p(out["total_amount"].clip(lower=0))
    previous_median = _previous_supplier_stat(out, "invoice_amount", "median")
    out["amount_vs_supplier_median"] = (out["invoice_amount"] / previous_median).round(4)

    out["vat_rate_deviation"] = (out["implied_vat_rate"] - nearest_valid_vat_rate(out["implied_vat_rate"])).abs()
    out["_vat_rounded"] = out["implied_vat_rate"].round(2)
    out["vat_rate_changed"] = _changed_from_previous_mode(out, "_vat_rounded")
    out["total_difference_abs"] = out["total_difference"].abs()

    holidays = pd.to_datetime(config.GERMAN_PUBLIC_HOLIDAYS)
    out["is_weekend"] = (out["invoice_date"].dt.day_of_week >= 5).astype(int)
    out["is_public_holiday"] = out["invoice_date"].isin(holidays).astype(int)
    out["is_round_amount"] = ((out["invoice_amount"] % 100).abs() < 0.005).astype(int)
    out["day_of_month"] = out["invoice_date"].dt.day
    out["payment_terms_days"] = (out["due_date"] - out["invoice_date"]).dt.days

    out["_number_shape"] = out["invoice_number"].map(invoice_number_shape)
    out["number_format_changed"] = _changed_from_previous_mode(out, "_number_shape")
    out["supplier_invoice_count"] = out.groupby("supplier_id").cumcount()

    # Is this supplier currently much busier than its own normal rhythm?
    typical_frequency = _previous_supplier_stat(out, "supplier_transaction_frequency", "median")
    out["frequency_vs_supplier_norm"] = (
        (out["supplier_transaction_frequency"] + 1) / (typical_frequency + 1)
    ).round(3)

    # Short-term bursts: earlier invoices in the last 14 days vs. what this
    # supplier's long-run rate would predict for 14 days.
    out["invoices_last_14_days"] = _count_previous_within(out, days=14)
    first_date = out.groupby("supplier_id")["invoice_date"].transform("min")
    history_days = (out["invoice_date"] - first_date).dt.days.clip(lower=14)
    expected_14d = out["supplier_invoice_count"] * 14 / history_days
    out["burst_ratio_14d"] = (out["invoices_last_14_days"] / expected_14d.clip(lower=0.25)).round(3)

    out = out.drop(columns=["_vat_rounded", "_number_shape"])
    return out.sort_values(["invoice_date", "invoice_id"]).reset_index(drop=True)


def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    """scikit-learn transformer: impute (+ missing indicators), scale, one-hot encode.

    Missing history values get the training median PLUS a 0/1 "was missing"
    column, because "first invoice of this supplier" is itself informative.
    Tree models don't need scaling; pass scale=False for them.
    """
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


DUPLICATE_SCORE = {"high": 3, "medium": 2, "low": 1}


def add_duplicate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run duplicate detection and add its flags plus a numeric `duplicate_score` (0-3).

    Only EARLIER invoices can make an invoice a potential duplicate, so this
    feature is leakage-safe as well.
    """
    from src.duplicate_detection import flag_potential_duplicates

    out = flag_potential_duplicates(df)
    out["duplicate_score"] = out["duplicate_strength"].map(DUPLICATE_SCORE).fillna(0).astype(int)
    return out


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Full chain used by notebooks, models and the app."""
    return add_duplicate_features(build_features(validate_invoices(clean_invoices(df))))


# --- Data quality report -----------------------------------------------------------

def data_quality_report(raw: pd.DataFrame, prepared: pd.DataFrame, duplicate_pairs: pd.DataFrame) -> str:
    """Markdown report. Label columns are only summarised in their own section."""
    lines = ["# Data quality report", "",
             f"Source: synthetic dataset, {len(raw):,} rows, {raw.shape[1]} columns. "
             f"Reference date {config.REFERENCE_DATE}.", ""]

    lines += ["## Completeness", "", "| Column | Missing | Share | Why |", "|---|---|---|---|"]
    why = {
        "payment_history": "supplier has no earlier paid invoice yet (expected)",
        "days_since_previous_invoice": "first invoice of the supplier (expected)",
    }
    for col, n in raw.isna().sum().items():
        if n:
            lines.append(f"| `{col}` | {n:,} | {n / len(raw):.1%} | {why.get(col, 'investigate')} |")
    lines += ["", f"Exact duplicate rows (export errors): {raw.duplicated().sum():,}", ""]

    lines += ["## Validation checks", "", "| Issue | Invoices |", "|---|---|"]
    issue_counts = (prepared["validation_issues"].str.split("; ").explode().loc[lambda s: s != ""]
                    .value_counts())
    for issue, n in issue_counts.items():
        lines.append(f"| {issue} | {n:,} |")
    lines += ["", f"Invoices passing all checks: {prepared['is_valid'].sum():,} "
                  f"({prepared['is_valid'].mean():.1%})", ""]

    lines += ["## Potential duplicates", "", "| Rule | Strength | Pairs |", "|---|---|---|"]
    for (rule, strength), n in duplicate_pairs.groupby(["rule", "strength"]).size().items():
        lines.append(f"| {rule} | {strength} | {n:,} |")
    lines += ["", "Same invoice number used by different suppliers (not duplicates): "
              f"{_shared_numbers_across_suppliers(raw):,} numbers", ""]

    stats = prepared[["invoice_amount", "tax_amount", "total_amount", "amount_vs_supplier_median"]].describe()
    lines += ["## Amounts (EUR)", "", "| Statistic | " + " | ".join(f"`{c}`" for c in stats.columns) + " |",
              "|---" * (len(stats.columns) + 1) + "|"]
    for stat, row in stats.iterrows():
        lines.append(f"| {stat} | " + " | ".join(f"{v:,.2f}" for v in row) + " |")
    lines.append("")

    lines += ["## Unusual patterns (feature flags)", "", "| Flag | Invoices |", "|---|---|"]
    for col in ["is_weekend", "is_public_holiday", "is_round_amount", "vat_rate_changed", "number_format_changed"]:
        lines.append(f"| `{col}` | {int(prepared[col].sum()):,} |")
    lines.append(f"| amount > 3x supplier median | {int((prepared['amount_vs_supplier_median'] > 3).sum()):,} |")
    lines.append("")

    if "anomaly_type" in raw:
        lines += ["## Synthetic ground truth (evaluation only, never a model input)", "",
                  "| Anomaly type | Invoices |", "|---|---|"]
        for name, n in raw["anomaly_type"].value_counts().items():
            lines.append(f"| {name} | {n:,} |")
        lines.append("")
    return "\n".join(lines)


def _shared_numbers_across_suppliers(df: pd.DataFrame) -> int:
    from src.duplicate_detection import normalise_invoice_number

    norm = df.assign(n=df["invoice_number"].map(normalise_invoice_number))
    return int((norm.groupby("n")["supplier_id"].nunique() > 1).sum())


def main() -> None:
    from src.duplicate_detection import detect_duplicate_pairs

    parser = argparse.ArgumentParser(description="Clean, validate and engineer features")
    parser.add_argument("--input", default=str(config.RAW_DATA_DIR / "invoices.csv"))
    parser.add_argument("--output", default=str(config.PROCESSED_DATA_DIR / "invoices_prepared.csv"))
    parser.add_argument("--report", default=str(config.PROJECT_ROOT / "reports" / "data_quality_report.md"))
    args = parser.parse_args()

    if not Path(args.input).exists():
        raise SystemExit(f"{args.input} not found. Run first: python -m src.data_generation")
    raw = pd.read_csv(args.input, dtype={"invoice_number": str})
    prepared = prepare_dataset(raw)
    pairs = detect_duplicate_pairs(prepared)  # pair view for the report

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(args.output, index=False)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(data_quality_report(raw, prepared, pairs), encoding="utf-8")

    print(f"Prepared {len(prepared):,} invoices with {len(NUMERIC_FEATURES)} numeric features -> {args.output}")
    print(f"Invoices passing all validation checks: {prepared['is_valid'].mean():.1%}")
    print(f"Potential duplicate pairs: {len(pairs):,}")
    print(f"Data quality report -> {args.report}")


if __name__ == "__main__":
    main()
