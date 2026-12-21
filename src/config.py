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
