"""Central project configuration.

Every module imports paths, seeds and business constants from here, so a
change (for example a new VAT rate) only has to be made in one place.
"""
from pathlib import Path

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_INVOICES_DIR = DATA_DIR / "sample_invoices"
MODELS_DIR = PROJECT_ROOT / "models"
DATABASE_PATH = PROJECT_ROOT / "database" / "invoices.db"

# --- Reproducibility -------------------------------------------------------
RANDOM_SEED = 42

# --- Synthetic data settings ----------------------------------------------
# A German business context: EUR amounts and German VAT (Umsatzsteuer) rates.
CURRENCY = "EUR"
STANDARD_VAT_RATE = 0.19
REDUCED_VAT_RATE = 0.07
DATA_START_DATE = "2025-01-01"
DATA_END_DATE = "2026-06-30"
# Fixed "today" for payment statuses, so the dataset never changes with the
# real calendar date (important for reproducibility).
REFERENCE_DATE = "2026-07-15"
PAYMENT_TERMS_DAYS = (14, 30, 60)
N_SUPPLIERS = 150
ANOMALY_SHARE = 0.05           # ~5 % of invoices are controlled anomaly scenarios

# Relative invoice volume per calendar month (1.0 = average).
# Quarter-end months and December are busier (closing, budget spending),
# August is quiet (summer holidays in Germany).
MONTHLY_SEASONALITY = {
    1: 0.90, 2: 0.95, 3: 1.15, 4: 0.95, 5: 0.95, 6: 1.15,
    7: 0.90, 8: 0.70, 9: 1.15, 10: 1.00, 11: 1.05, 12: 1.30,
}
MONTH_END_BOOST = 1.5          # many suppliers bill in the last 3 business days of a month
ANNUAL_GROWTH_RATE = 0.10      # invoice volume grows ~10 % per year

# German nationwide public holidays in the data period (used as a feature).
GERMAN_PUBLIC_HOLIDAYS = [
    "2025-01-01", "2025-04-18", "2025-04-21", "2025-05-01", "2025-05-29", "2025-06-09",
    "2025-10-03", "2025-12-25", "2025-12-26",
    "2026-01-01", "2026-04-03", "2026-04-06", "2026-05-01", "2026-05-14", "2026-05-25",
]

# --- Modelling ------------------------------------------------------------------
# Time-based split: train on the past, choose models on the next quarter,
# report final results on the most recent quarter (never used before that).
TRAIN_END_DATE = "2025-12-31"
VALIDATION_END_DATE = "2026-03-31"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MODEL_RESULTS_PATH = PROJECT_ROOT / "reports" / "model_results.json"

# The company that RECEIVES the invoices (our side). Used to tell the buyer
# address apart from the supplier on PDF invoices.
COMPANY_NAME = "Nordlicht Handel GmbH"
COMPANY_ADDRESS = "Hafenstraße 12, 20457 Hamburg"
