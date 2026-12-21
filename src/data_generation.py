"""Synthetic invoice data generation.

Day 1 scope: generate *normal* invoices with realistic supplier behaviour.
Controlled anomaly scenarios (duplicates, inflated amounts, wrong tax, ...)
are injected on Days 3-4 by separate functions, so every anomaly can be
documented and switched on or off individually.

Design decisions
----------------
* Every supplier gets a hidden "profile" (typical amount, VAT rate, payment
  terms, activity level). Invoices are then sampled from that profile, which
  creates supplier-specific patterns that the models can learn later.
* History-based features (days since previous invoice, frequency, payment
  history) are computed only from *earlier* invoices of the same supplier.
  Using future invoices would be data leakage.
* Ground-truth label columns are listed in LABEL_COLUMNS and must never be
  used as model inputs. `split_features_and_labels` separates them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

from src import config

# Columns that describe the synthetic "truth". Never feed these to a model.
LABEL_COLUMNS = ["duplicate_indicator", "anomaly_indicator", "anomaly_type"]

# Different suppliers format invoice numbers differently. This variety is
# what the duplicate detector will have to normalise on Day 6.
INVOICE_NUMBER_FORMATS = [
    "RE-{year}-{seq:04d}",    # German "Rechnung"
    "INV{seq:06d}",
    "{year}/{seq:05d}",
    "R{year}{seq:04d}",
    "RG {year} {seq:03d}",
]

SUPPLIER_CATEGORIES = {
    # category: (median net amount in EUR, VAT rate)
    "Office supplies": (350, config.STANDARD_VAT_RATE),
    "IT services": (4_500, config.STANDARD_VAT_RATE),
    "Consulting": (8_000, config.STANDARD_VAT_RATE),
    "Logistics": (1_800, config.STANDARD_VAT_RATE),
    "Facility management": (2_500, config.STANDARD_VAT_RATE),
    "Catering": (900, config.REDUCED_VAT_RATE),
    "Printed media": (600, config.REDUCED_VAT_RATE),
}


def generate_suppliers(n_suppliers: int, rng: np.random.Generator, fake: Faker) -> pd.DataFrame:
    """Create supplier master data plus a hidden behavioural profile."""
    categories = rng.choice(list(SUPPLIER_CATEGORIES), size=n_suppliers)
    medians = np.array([SUPPLIER_CATEGORIES[c][0] for c in categories], dtype=float)

    suppliers = pd.DataFrame(
        {
            "supplier_id": [f"SUP-{i:04d}" for i in range(1, n_suppliers + 1)],
            "supplier_name": [fake.unique.company() for _ in range(n_suppliers)],
            "supplier_category": categories,
            "vat_rate": [SUPPLIER_CATEGORIES[c][1] for c in categories],
            # Each supplier varies around its category median (log-normal,
            # because money amounts are positive and right-skewed).
            "typical_amount": np.round(medians * rng.lognormal(0, 0.5, n_suppliers), 2),
            "payment_terms_days": rng.choice(config.PAYMENT_TERMS_DAYS, size=n_suppliers),
            # Probability that *we* pay this supplier on time.
            "on_time_rate": rng.beta(9, 1.5, size=n_suppliers),
            # Pareto weights: a few suppliers send many invoices, most send few
            # (typical accounts-payable pattern).
            "activity_weight": rng.pareto(1.5, size=n_suppliers) + 1,
            "invoice_number_format": rng.choice(INVOICE_NUMBER_FORMATS, size=n_suppliers),
            "first_sequence_number": rng.integers(1, 500, size=n_suppliers),
        }
    )
    return suppliers


def working_days() -> pd.DatetimeIndex:
    """Mon-Fri in the data period, without German public holidays."""
    days = pd.bdate_range(config.DATA_START_DATE, config.DATA_END_DATE)
    return days[~days.isin(pd.to_datetime(config.GERMAN_PUBLIC_HOLIDAYS))]


def roll_to_working_day(dates: pd.Series) -> pd.Series:
    """Move weekend/holiday dates forward to the next working day (stays within the period)."""
    days = working_days()
    positions = np.searchsorted(days.to_numpy(), pd.to_datetime(dates).to_numpy())
    positions = np.minimum(positions, len(days) - 1)
    return pd.Series(days[positions], index=dates.index)


def business_day_weights(days: pd.DatetimeIndex) -> np.ndarray:
    """Sampling probability for each business day.

    weight = month seasonality x month-end boost x yearly growth trend,
    normalised to sum to 1 so it can be passed to rng.choice(p=...).
    """
    seasonality = days.month.map(config.MONTHLY_SEASONALITY).to_numpy(dtype=float)

    # Rank of each day counted from the end of its month: 0 = last business day.
    month_key = days.to_period("M")
    days_from_month_end = (
        pd.Series(1, index=days).groupby(month_key).cumcount(ascending=False).to_numpy()
    )
    month_end = np.where(days_from_month_end < 3, config.MONTH_END_BOOST, 1.0)

    years_elapsed = (days - days[0]).days.to_numpy() / 365.25
    growth = (1 + config.ANNUAL_GROWTH_RATE) ** years_elapsed

    weights = seasonality * month_end * growth
    return weights / weights.sum()


def _rolling_count_previous(dates: pd.Series, window_days: int) -> np.ndarray:
    """For each date, count earlier dates within the previous `window_days`."""
    values = dates.to_numpy(dtype="datetime64[D]")
    window_start = values - np.timedelta64(window_days, "D")
    # Number of earlier invoices with date >= window_start (array is sorted).
    left = np.searchsorted(values, window_start, side="left")
    return np.arange(len(values)) - left


def _add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add features that depend only on each supplier's *previous* invoices."""
    df = df.sort_values(["supplier_id", "invoice_date"], kind="stable").copy()
    grouped = df.groupby("supplier_id", sort=False)

    df["days_since_previous_invoice"] = grouped["invoice_date"].diff().dt.days

    df["supplier_transaction_frequency"] = np.concatenate(
        [_rolling_count_previous(g["invoice_date"], 90) for _, g in grouped]
    )

    # Share of earlier *paid* invoices of this supplier that were paid on time.
    # shift(1) excludes the current invoice -> no leakage from the present.
    # "_paid_on_time" is 1/0 for paid invoices and NaN for unpaid ones;
    # expanding().mean() ignores the NaNs.
    df["payment_history"] = grouped["_paid_on_time"].transform(
        lambda s: s.shift(1).expanding().mean()
    ).round(3)
    return df


def assign_payment_status(
    due_dates: pd.Series, on_time_rate: pd.Series, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Payment status at the fixed reference date, plus a hidden paid-on-time flag.

    Returns (payment_status, paid_on_time) where paid_on_time is 1/0 for paid
    invoices and NaN otherwise.
    """
    n = len(due_dates)
    reference = pd.Timestamp(config.REFERENCE_DATE)
    is_due = (due_dates < reference).to_numpy()
    paid_on_time = rng.random(n) < on_time_rate.to_numpy()
    paid_late = ~paid_on_time & (rng.random(n) < 0.85)
    paid_early_if_not_due = rng.random(n) < 0.35
    status = np.select(
        [is_due & (paid_on_time | paid_late), is_due, paid_early_if_not_due],
        ["paid", "overdue", "paid"],
        default="pending",
    )
    flag = np.where(status == "paid", paid_on_time.astype(float), np.nan)
    return status, flag


def format_invoice_number(fmt: str, date: pd.Timestamp, seq: int) -> str:
    return fmt.format(year=date.year, seq=seq)


def generate_invoices(
    n_invoices: int = 10_000,
    n_suppliers: int = config.N_SUPPLIERS,
    seed: int = config.RANDOM_SEED,
    anomaly_share: float = 0.0,
) -> pd.DataFrame:
    """Generate `n_invoices` synthetic invoices.

    anomaly_share=0.0 (default) gives only normal invoices. With e.g. 0.05,
    about 5 % of the final rows are controlled anomaly scenarios, see
    `src/anomaly_injection.py` and docs/anomaly_scenarios.md.
    The same `seed` always produces exactly the same dataset.
    """
    if n_invoices < 1 or n_suppliers < 1:
        raise ValueError("n_invoices and n_suppliers must be positive integers")
    if not 0 <= anomaly_share < 0.5:
        raise ValueError("anomaly_share must be between 0 and 0.5")

    # Imported here to avoid a circular import (anomaly_injection uses helpers above).
    from src.anomaly_injection import inject_after_numbering, inject_before_numbering, plan_anomalies

    rng = np.random.default_rng(seed)
    fake = Faker("de_DE")
    fake.seed_instance(seed)

    suppliers = generate_suppliers(n_suppliers, rng, fake)
    plan = plan_anomalies(n_invoices, anomaly_share)
    n_base = n_invoices - plan.rows_added

    # 1. Assign each invoice to a supplier according to its activity weight.
    weights = suppliers["activity_weight"] / suppliers["activity_weight"].sum()
    supplier_idx = rng.choice(len(suppliers), size=n_base, p=weights)
    df = suppliers.iloc[supplier_idx].reset_index(drop=True)

    # 2. Invoice dates: business days only, with seasonality and growth.
    business_days = working_days()
    day_weights = business_day_weights(business_days)
    df["invoice_date"] = business_days[rng.choice(len(business_days), size=n_base, p=day_weights)]
    df["due_date"] = df["invoice_date"] + pd.to_timedelta(df["payment_terms_days"], unit="D")

    # 3. Amounts: net amount varies around the supplier's typical amount.
    df["invoice_amount"] = np.round(df["typical_amount"] * rng.lognormal(0, 0.25, n_base), 2)
    df["tax_amount"] = np.round(df["invoice_amount"] * df["vat_rate"], 2)
    df["total_amount"] = np.round(df["invoice_amount"] + df["tax_amount"], 2)

    # 4. Payment status relative to a fixed reference date (reproducible).
    df["payment_status"], df["_paid_on_time"] = assign_payment_status(
        df["due_date"], df["on_time_rate"], rng
    )

    # 5. Ground-truth labels: normal by default. Phase 1 of the anomaly
    #    scenarios runs before numbering so injected invoices get normal numbers.
    df["duplicate_indicator"] = 0
    df["anomaly_indicator"] = 0
    df["anomaly_type"] = "none"
    if plan.total > 0:
        df = inject_before_numbering(df, suppliers, plan, rng)

    # 6. Supplier-specific, sequential invoice numbers (in date order).
    df = df.sort_values(["supplier_id", "invoice_date"], kind="stable").reset_index(drop=True)
    seq = df.groupby("supplier_id").cumcount() + df["first_sequence_number"]
    df["invoice_number"] = [
        format_invoice_number(fmt, d, s)
        for fmt, d, s in zip(df["invoice_number_format"], df["invoice_date"], seq)
    ]
    if plan.total > 0:
        df = inject_after_numbering(df, plan, rng)
    df["duplicate_indicator"] = df["duplicate_indicator"].astype(int)
    df["anomaly_indicator"] = df["anomaly_indicator"].astype(int)

    # 7. History-based features (computed AFTER injection, because in reality
    #    an injected invoice is part of the supplier history), then a global
    #    chronological invoice_id.
    df = _add_history_features(df)
    df = df.sort_values(["invoice_date", "supplier_id"], kind="stable").reset_index(drop=True)
    df["invoice_id"] = [f"INV-{i:06d}" for i in range(1, len(df) + 1)]

    output_columns = [
        "invoice_id", "supplier_id", "supplier_name", "invoice_number",
        "invoice_date", "due_date", "payment_status",
        "invoice_amount", "tax_amount", "total_amount",
        "payment_history", "supplier_transaction_frequency", "days_since_previous_invoice",
        *LABEL_COLUMNS,
    ]
    return df[output_columns]


def split_features_and_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (features, labels). Labels keep invoice_id so they can be joined back."""
    labels = df[["invoice_id", *LABEL_COLUMNS]].copy()
    features = df.drop(columns=LABEL_COLUMNS)
    return features, labels


def describe_dataset(df: pd.DataFrame) -> str:
    """Plain-text sanity summary printed after generation."""
    amounts = df["total_amount"]
    vat = (df["tax_amount"] / df["invoice_amount"]).round(2).value_counts(normalize=True)
    status = df["payment_status"].value_counts(normalize=True)
    per_supplier = df["supplier_id"].value_counts()
    top10_share = per_supplier.head(10).sum() / len(df)
    lines = [
        f"Invoices:          {len(df):,}",
        f"Suppliers:         {df['supplier_id'].nunique():,} "
        f"(top 10 send {top10_share:.0%} of invoices)",
        f"Date range:        {df['invoice_date'].min():%Y-%m-%d} to {df['invoice_date'].max():%Y-%m-%d}",
        f"Total value:       {amounts.sum():,.2f} {config.CURRENCY}",
        f"Gross amount:      median {amounts.median():,.2f} | 95th pct {amounts.quantile(0.95):,.2f}"
        f" | max {amounts.max():,.2f}",
        "VAT rates:         " + " | ".join(f"{r:.0%}: {s:.1%}" for r, s in vat.items()),
        "Payment status:    " + " | ".join(f"{k}: {v:.1%}" for k, v in status.items()),
        "Missing values:    " + (", ".join(f"{c} {n}" for c, n in df.isna().sum().items() if n) or "none"),
        f"Anomalies:         {int(df['anomaly_indicator'].sum()):,} labelled "
        f"({df['anomaly_indicator'].mean():.1%}), of which "
        f"{int(df['duplicate_indicator'].sum()):,} duplicate submissions",
    ]
    types = df.loc[df["anomaly_indicator"] == 1, "anomaly_type"].value_counts()
    lines += [f"  - {name:<32}{count:>5}" for name, count in types.items()]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic invoices")
    parser.add_argument("--n-invoices", type=int, default=10_000)
    parser.add_argument("--n-suppliers", type=int, default=config.N_SUPPLIERS)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--anomaly-share", type=float, default=config.ANOMALY_SHARE,
                        help="share of anomalous invoices (0 = only normal invoices)")
    parser.add_argument("--output", default=str(config.RAW_DATA_DIR / "invoices.csv"))
    args = parser.parse_args()

    invoices = generate_invoices(args.n_invoices, args.n_suppliers, args.seed, args.anomaly_share)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    invoices.to_csv(args.output, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(invoices.head())
    print(f"\nSaved {len(invoices):,} invoices to {args.output}\n")
    print(describe_dataset(invoices))


if __name__ == "__main__":
    main()
