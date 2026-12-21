"""End-to-end pipeline: one command builds everything the dashboard needs.

    python -m src.pipeline            # data -> database -> models -> risk scores -> figures
    python -m src.pipeline --retrain  # force retraining of both models

Steps
    1. Generate the synthetic dataset (if data/raw/invoices.csv is missing)
    2. Load it into SQLite
    3. Clean, validate, engineer features, detect duplicates
    4. Train Isolation Forest + supervised models (if not trained yet)
    5. Score every invoice (risk score, category, reasons) and store it
    6. Evaluate risk thresholds on the untouched test quarter, save figures

Also provides score_new_invoice() for invoices uploaded through the app.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from database import database as db
from src import config
from src.anomaly_detection import MODEL_PATH as IFOREST_PATH, is_unusual, load_isolation_forest, unusualness_score
from src.evaluation import time_split
from src.fraud_prediction import MODEL_PATH as MODEL_PATH, load_model, predict_review_score
from src.preprocessing import prepare_dataset
from src.risk_scoring import DEFAULT_CONFIG, RiskConfig, config_as_dict, evaluate_thresholds, score_invoices

RAW_CSV = config.RAW_DATA_DIR / "invoices.csv"


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def ensure_dataset(path: Path = RAW_CSV) -> pd.DataFrame:
    if not path.exists():
        from src.data_generation import generate_invoices

        _log("Generating synthetic dataset ...")
        path.parent.mkdir(parents=True, exist_ok=True)
        generate_invoices(anomaly_share=config.ANOMALY_SHARE).to_csv(path, index=False)
    return pd.read_csv(path, dtype={"invoice_number": str})


def ensure_models(retrain: bool = False) -> tuple[dict, dict]:
    if retrain or not IFOREST_PATH.exists():
        from src import anomaly_detection

        _log("Training Isolation Forest (experiments + final model) ...")
        anomaly_detection.main()
    if retrain or not MODEL_PATH.exists():
        from src import fraud_prediction

        _log("Training supervised models (tuning + comparison) ...")
        fraud_prediction.main()
    return load_isolation_forest(), load_model()


def model_version(iforest: dict, model: dict) -> str:
    return f"{model['name']} + IsolationForest ({model.get('trained_on', 'n/a')})"


def apply_models(prepared: pd.DataFrame, iforest: dict, model: dict,
                 risk_config: RiskConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """Add model outputs and the rule-based risk score to prepared invoices."""
    out = prepared.copy()
    out["isolation_forest_score"] = unusualness_score(iforest["model"], out)
    out["isolation_forest_flag"] = is_unusual(iforest["model"], out)
    out = out.join(predict_review_score(model, out))
    return score_invoices(out, risk_config)


def build_all(retrain: bool = False, risk_config: RiskConfig = DEFAULT_CONFIG,
              db_path: Path = config.DATABASE_PATH, make_figures: bool = True) -> pd.DataFrame:
    raw = ensure_dataset()
    _log(f"Loading {len(raw):,} invoices into the database ...")
    db.reset_database(db_path)
    db.insert_invoice_dataset(raw.assign(invoice_date=pd.to_datetime(raw["invoice_date"]),
                                         due_date=pd.to_datetime(raw["due_date"])), db_path)

    _log("Cleaning, validating, building features, detecting duplicates ...")
    prepared = prepare_dataset(raw)
    iforest, model = ensure_models(retrain)

    _log("Scoring all invoices ...")
    scored = apply_models(prepared, iforest, model, risk_config)
    db.save_risk_assessments(scored, model_version(iforest, model), db_path)

    # Threshold evaluation on the untouched test quarter only.
    _, _, test = time_split(scored)
    thresholds = evaluate_thresholds(test)
    stored = json.loads(config.MODEL_RESULTS_PATH.read_text()) if config.MODEL_RESULTS_PATH.exists() else {}
    stored["risk_scoring"] = {
        "config": config_as_dict(risk_config),
        "test_thresholds": json.loads(thresholds.to_json(orient="records")),
        "test_category_counts": test["risk_category"].value_counts().to_dict(),
        "test_category_anomaly_rate": test.groupby("risk_category")["anomaly_indicator"].mean().round(4).to_dict(),
        "all_category_counts": scored["risk_category"].value_counts().to_dict(),
    }
    config.MODEL_RESULTS_PATH.write_text(json.dumps(stored, indent=2))

    if make_figures:
        from src.reporting import make_all_figures

        _log("Saving evaluation figures ...")
        make_all_figures(scored, model)

    counts = scored["risk_category"].value_counts()
    _log("Done. Risk categories: " + ", ".join(f"{k}: {v:,}" for k, v in counts.items()))
    return scored


# --- New invoices from the app ----------------------------------------------------

def _history_for_new_invoice(existing: pd.DataFrame, supplier_id: str, invoice_date: pd.Timestamp) -> dict:
    """History features for one new invoice, from the supplier's EARLIER invoices in the database."""
    past = existing[(existing["supplier_id"] == supplier_id) & (existing["invoice_date"] <= invoice_date)]
    if past.empty:
        return {"days_since_previous_invoice": np.nan, "supplier_transaction_frequency": 0,
                "payment_history": np.nan}
    last = past.sort_values("invoice_date").iloc[-1]
    window = past[past["invoice_date"] >= invoice_date - pd.Timedelta(days=90)]
    return {
        "days_since_previous_invoice": float((invoice_date - last["invoice_date"]).days),
        "supplier_transaction_frequency": int(len(window)),
        "payment_history": last["payment_history"],
    }


def score_new_invoice(invoice_id: str, db_path: Path = config.DATABASE_PATH,
                      risk_config: RiskConfig = DEFAULT_CONFIG) -> pd.Series:
    """Compute features and risk for an invoice already inserted with db.add_invoice()."""
    iforest, model = load_isolation_forest(), load_model()
    existing = db.load_invoices(db_path)
    new = existing[existing["invoice_id"] == invoice_id]
    if new.empty:
        raise ValueError(f"invoice {invoice_id} not found")
    row = new.iloc[0]
    others = existing[existing["invoice_id"] != invoice_id]
    history = _history_for_new_invoice(others, row["supplier_id"], row["invoice_date"])
    for key, value in history.items():
        existing.loc[existing["invoice_id"] == invoice_id, key] = value
    db.save_features(existing[existing["invoice_id"] == invoice_id], db_path)

    # Features like "usual VAT rate" need the supplier's history, so prepare with context.
    context = existing[existing["supplier_id"] == row["supplier_id"]]
    prepared = prepare_dataset(context)
    scored = apply_models(prepared, iforest, model, risk_config)
    result = scored[scored["invoice_id"] == invoice_id]
    db.save_risk_assessments(result, model_version(iforest, model), db_path)
    return result.iloc[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data, models and risk scores")
    parser.add_argument("--retrain", action="store_true", help="retrain both models")
    parser.add_argument("--no-figures", action="store_true", help="skip saving figures")
    args = parser.parse_args()
    build_all(retrain=args.retrain, make_figures=not args.no_figures)


if __name__ == "__main__":
    main()
