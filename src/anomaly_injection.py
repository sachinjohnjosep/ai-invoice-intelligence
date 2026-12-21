"""Controlled anomaly scenarios for the synthetic invoice dataset.

Each scenario is a small, documented function. Together they turn ~5 % of the
dataset into "known anomalies" so that we can later measure how well the
detectors find them. Full description: docs/anomaly_scenarios.md.

Important wording: these are *anomalies* (unusual or erroneous invoices), not
confirmed fraud. Some would be honest mistakes in reality (wrong VAT rate, a
supplier sending the same invoice twice), which is exactly why the system
routes them to a human reviewer instead of judging them.

Two kinds of scenario:
* ADDING scenarios create new rows (duplicates, repeated invoices, bursts).
* MODIFYING scenarios change existing normal rows (amount, tax, date, ...).

Scenarios run in two phases around invoice numbering, so that injected
invoices get realistic numbers (see inject_before_numbering / inject_after_numbering).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.data_generation import (
    INVOICE_NUMBER_FORMATS, assign_payment_status, format_invoice_number, roll_to_working_day, working_days,
)

# Share of all anomalies per scenario (sums to 1).
SCENARIO_MIX = {
    "duplicate_submission": 0.30,
    "inflated_amount": 0.15,
    "repeated_invoice": 0.10,
    "unusual_frequency": 0.12,
    "incorrect_tax": 0.12,
    "unusual_submission_pattern": 0.10,
    "inconsistent_supplier_behaviour": 0.11,
}
ADDING_SCENARIOS = ("duplicate_submission", "repeated_invoice", "unusual_frequency")
BURST_SIZE = 6                 # invoices per unusual-frequency burst


@dataclass(frozen=True)
class AnomalyPlan:
    counts: dict[str, int]

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def rows_added(self) -> int:
        return sum(self.counts[s] for s in ADDING_SCENARIOS)


def plan_anomalies(n_invoices: int, anomaly_share: float) -> AnomalyPlan:
    """How many invoices of each scenario to create."""
    n_total = int(round(n_invoices * anomaly_share))
    counts = {name: int(round(n_total * share)) for name, share in SCENARIO_MIX.items()}
    # Bursts come in whole groups.
    counts["unusual_frequency"] = (counts["unusual_frequency"] // BURST_SIZE) * BURST_SIZE
    return AnomalyPlan(counts)


# --- Helpers -------------------------------------------------------------------

def reformat_invoice_number(number: str, rng: np.random.Generator) -> str:
    """Write the same invoice number differently, as a re-keyed duplicate would be.

    'RE-2026-0446' -> 're-2026-0446' | 'RE 2026 0446' | 'RE/2026/0446' | 'RE20260446'
    """
    variant = rng.integers(0, 5)
    if variant == 0:
        return number                                  # exact copy
    if variant == 1:
        return number.lower()
    separators = [" ", "/", ""]
    sep = separators[variant - 2]
    out = number.replace("-", sep).replace("/", sep).replace(" ", sep)
    return out if out != number else number.lower()


def _recalculate(df: pd.DataFrame, idx, rng: np.random.Generator) -> None:
    """Recompute due date, correct tax/total and payment status for rows `idx`."""
    df.loc[idx, "due_date"] = df.loc[idx, "invoice_date"] + pd.to_timedelta(
        df.loc[idx, "payment_terms_days"], unit="D"
    )
    df.loc[idx, "invoice_amount"] = df.loc[idx, "invoice_amount"].round(2)
    df.loc[idx, "tax_amount"] = (df.loc[idx, "invoice_amount"] * df.loc[idx, "vat_rate"]).round(2)
    df.loc[idx, "total_amount"] = (df.loc[idx, "invoice_amount"] + df.loc[idx, "tax_amount"]).round(2)
    status, flag = assign_payment_status(df.loc[idx, "due_date"], df.loc[idx, "on_time_rate"], rng)
    df.loc[idx, "payment_status"] = status
    df.loc[idx, "_paid_on_time"] = flag


def _label(df: pd.DataFrame, idx, scenario: str, duplicate: bool = False) -> None:
    df.loc[idx, "anomaly_indicator"] = 1
    df.loc[idx, "anomaly_type"] = scenario
    if duplicate:
        df.loc[idx, "duplicate_indicator"] = 1


def _clip_to_period(dates: pd.Series) -> pd.Series:
    """Keep shifted dates on working days inside the data period."""
    return roll_to_working_day(dates)


# --- Adding scenarios ------------------------------------------------------------

def add_duplicate_submissions(df, n, rng):
    """1. Same invoice submitted again: number re-typed, often same date and amount.

    70 % identical amount, 30 % a slightly different amount (0.1-2 %, e.g. a
    corrected copy). Date identical or 1-20 days later.
    """
    src = df.loc[df["anomaly_indicator"] == 0].sample(n, random_state=rng).copy()
    src["invoice_number"] = [reformat_invoice_number(x, rng) for x in src["invoice_number"]]
    shift_days = np.where(rng.random(n) < 0.4, 0, rng.integers(1, 21, n))
    src["invoice_date"] = _clip_to_period(src["invoice_date"] + pd.to_timedelta(shift_days, unit="D"))
    changed = rng.random(n) < 0.3
    factor = 1 + rng.choice([-1, 1], n) * rng.uniform(0.001, 0.02, n)
    src["invoice_amount"] = np.where(changed, src["invoice_amount"] * factor, src["invoice_amount"])
    src = src.reset_index(drop=True)
    _recalculate(src, src.index, rng)
    _label(src, src.index, "duplicate_submission", duplicate=True)
    return src


def add_repeated_invoices(df, n, rng):
    """3. Same supplier bills the same amount again, days later, under a NEW invoice number.

    The number is assigned later together with all other invoices, so it fits
    the supplier's normal sequence (no tell-tale numbers for the model to learn).
    """
    src = df.loc[df["anomaly_indicator"] == 0].sample(n, random_state=rng).copy()
    src["invoice_date"] = _clip_to_period(
        src["invoice_date"] + pd.to_timedelta(rng.integers(3, 31, n), unit="D")
    )
    src = src.reset_index(drop=True)
    _recalculate(src, src.index, rng)
    _label(src, src.index, "repeated_invoice")
    return src


def add_frequency_bursts(df, suppliers, n_rows, rng):
    """4. A normally quiet supplier suddenly sends BURST_SIZE invoices within ~10 days."""
    n_bursts = n_rows // BURST_SIZE
    if n_bursts == 0:
        return df.iloc[0:0].copy()
    quiet = suppliers.nsmallest(max(n_bursts * 3, 10), "activity_weight")
    chosen = quiet.sample(n_bursts, random_state=rng)
    business_days = working_days()
    frames = []
    for _, sup in chosen.iterrows():
        start = business_days[rng.integers(0, len(business_days) - 15)]
        dates = start + pd.to_timedelta(np.sort(rng.integers(0, 11, BURST_SIZE)), unit="D")
        burst = pd.DataFrame([sup] * BURST_SIZE).reset_index(drop=True)
        burst["invoice_date"] = _clip_to_period(pd.Series(dates)).to_numpy()
        burst["invoice_amount"] = sup["typical_amount"] * rng.lognormal(0, 0.25, BURST_SIZE)
        frames.append(burst)
    out = pd.concat(frames, ignore_index=True)
    out["duplicate_indicator"] = 0
    _recalculate(out, out.index, rng)
    _label(out, out.index, "unusual_frequency")
    return out


# --- Modifying scenarios ---------------------------------------------------------

def _pick_normal(df, n, rng):
    candidates = df.index[df["anomaly_indicator"] == 0]
    return rng.choice(candidates, size=n, replace=False)


def inflate_amounts(df, n, rng):
    """2. Amount 4-10x the supplier's typical amount (tax still calculated correctly)."""
    idx = _pick_normal(df, n, rng)
    df.loc[idx, "invoice_amount"] = df.loc[idx, "typical_amount"] * rng.uniform(4, 10, n)
    _recalculate(df, idx, rng)
    _label(df, idx, "inflated_amount")


def corrupt_tax(df, n, rng):
    """5. Incorrect tax: wrong VAT rate, tax on the gross amount, or total != net + tax."""
    idx = _pick_normal(df, n, rng)
    kind = rng.integers(0, 3, n)
    net = df.loc[idx, "invoice_amount"].to_numpy()
    rate = df.loc[idx, "vat_rate"].to_numpy()
    wrong_rate = np.where(rate == config.STANDARD_VAT_RATE, rng.choice([0.16, 0.07], n), 0.19)
    tax = np.select(
        [kind == 0, kind == 1],
        [net * wrong_rate, net * (1 + rate) * rate],     # wrong rate | tax on gross
        default=net * rate,                              # correct tax, but wrong total
    ).round(2)
    total = np.where(kind == 2, net + tax + rng.uniform(5, 200, n), net + tax).round(2)
    df.loc[idx, "tax_amount"] = tax
    df.loc[idx, "total_amount"] = total
    _label(df, idx, "incorrect_tax")


def unusual_submission(df, n, rng):
    """6. Issued on a weekend or public holiday, with a suspiciously round amount."""
    idx = _pick_normal(df, n, rng)
    dates = df.loc[idx, "invoice_date"]
    # Move to the Saturday or Sunday of the same week.
    weekend = dates + pd.to_timedelta(5 - dates.dt.day_of_week + rng.integers(0, 2, n), unit="D")
    end = pd.Timestamp(config.DATA_END_DATE)
    weekend = weekend.where(weekend <= end, weekend - pd.Timedelta(days=7))  # stay in period
    holidays = pd.to_datetime([f"{y}-{md}" for y in (2025, 2026) for md in ("01-01", "05-01", "10-03", "12-25", "12-26")])
    holidays = holidays[holidays <= pd.Timestamp(config.DATA_END_DATE)]
    use_holiday = rng.random(n) < 0.3
    df.loc[idx, "invoice_date"] = np.where(use_holiday, rng.choice(holidays, n), weekend)
    step = np.where(df.loc[idx, "typical_amount"] > 2_000, 1_000, 100)
    df.loc[idx, "invoice_amount"] = (
        np.maximum(np.round(df.loc[idx, "invoice_amount"] * rng.uniform(1.2, 2.0, n) / step), 1) * step
    )
    _recalculate(df, idx, rng)
    _label(df, idx, "unusual_submission_pattern")


def inconsistent_supplier(df, n, rng):
    """7. Invoice does not look like this supplier's usual invoices.

    Different invoice-number format, the other VAT rate and an amount at a
    different price level: the pattern of a fake invoice using a real
    supplier's name, or of changed supplier details.
    """
    idx = _pick_normal(df, n, rng)
    current = df.loc[idx, "invoice_number_format"].to_numpy()
    other_fmt = [rng.choice([f for f in INVOICE_NUMBER_FORMATS if f != c]) for c in current]
    df.loc[idx, "invoice_number"] = [
        format_invoice_number(fmt, d, int(rng.integers(1, 999)))
        for fmt, d in zip(other_fmt, df.loc[idx, "invoice_date"])
    ]
    df.loc[idx, "vat_rate"] = np.where(
        df.loc[idx, "vat_rate"] == config.STANDARD_VAT_RATE,
        config.REDUCED_VAT_RATE, config.STANDARD_VAT_RATE,
    )
    df.loc[idx, "invoice_amount"] = df.loc[idx, "invoice_amount"] * rng.choice([0.25, 3.0], n)
    _recalculate(df, idx, rng)
    _label(df, idx, "inconsistent_supplier_behaviour")


# --- Orchestration ---------------------------------------------------------------

def inject_before_numbering(
    df: pd.DataFrame, suppliers: pd.DataFrame, plan: AnomalyPlan, rng: np.random.Generator
) -> pd.DataFrame:
    """Phase 1, before invoice numbers exist: change amounts, tax and dates,
    and add repeated invoices and bursts (they then get normal sequence numbers)."""
    df = df.copy()
    c = plan.counts
    inflate_amounts(df, c["inflated_amount"], rng)
    corrupt_tax(df, c["incorrect_tax"], rng)
    unusual_submission(df, c["unusual_submission_pattern"], rng)
    added = [
        add_repeated_invoices(df, c["repeated_invoice"], rng),
        add_frequency_bursts(df, suppliers, c["unusual_frequency"], rng),
    ]
    return pd.concat([df, *added], ignore_index=True)


def inject_after_numbering(df: pd.DataFrame, plan: AnomalyPlan, rng: np.random.Generator) -> pd.DataFrame:
    """Phase 2, needs invoice numbers: foreign number formats and duplicate submissions."""
    df = df.copy()
    c = plan.counts
    inconsistent_supplier(df, c["inconsistent_supplier_behaviour"], rng)
    duplicates = add_duplicate_submissions(df, c["duplicate_submission"], rng)
    return pd.concat([df, duplicates], ignore_index=True)
