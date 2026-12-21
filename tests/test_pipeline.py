"""Integration: data -> database -> models -> risk scores -> new invoice -> review."""
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from database import database as db
from src.anomaly_detection import FEATURE_SETS, build_isolation_forest
from src.evaluation import TARGET
from src.fraud_prediction import MODEL_FEATURES, make_pipeline
from src.pipeline import _history_for_new_invoice, apply_models


@pytest.fixture(scope="module")
def models(small_prepared):
    iforest = build_isolation_forest(FEATURE_SETS["all_features"], n_estimators=50).fit(small_prepared)
    clf = make_pipeline(RandomForestClassifier(n_estimators=50, random_state=0), scale=False)
    clf.fit(small_prepared[MODEL_FEATURES], small_prepared[TARGET])
    return {"model": iforest}, {"model": clf, "threshold": 0.5, "features": MODEL_FEATURES, "name": "RF"}


@pytest.fixture(scope="module")
def scored(small_prepared, models):
    return apply_models(small_prepared, *models)


def test_every_invoice_gets_a_score_and_category(scored):
    assert scored["risk_score"].between(0, 100).all()
    assert scored["risk_category"].isin(["Normal invoice", "Review required", "High-risk invoice"]).all()


def test_flagged_invoices_are_mostly_anomalies(scored):
    flagged = scored["risk_category"] != "Normal invoice"
    assert scored.loc[flagged, TARGET].mean() > 0.7
    assert scored.loc[scored[TARGET] == 1, "risk_score"].mean() > 3 * scored.loc[scored[TARGET] == 0, "risk_score"].mean()


def test_database_round_trip_with_scores_and_reviews(tmp_path, small_raw, scored):
    path = tmp_path / "pipeline.db"
    db.init_database(path)
    db.insert_invoice_dataset(small_raw, path)
    db.save_risk_assessments(scored, "test-model", path)
    data = db.load_dashboard_data(path)
    assert len(data) == len(small_raw)
    assert data["risk_score"].notna().all()
    assert "anomaly_indicator" not in data.columns            # labels never reach the app

    top = data.sort_values("risk_score").iloc[-1]["invoice_id"]
    db.add_review(top, "rejected", "tester", "duplicate, already paid", path)
    assert db.get_invoice(top, path)["review_status"] == "rejected"
    assert len(db.review_overview(path)) == 1

    # Re-scoring appends; the view shows only the latest assessment.
    db.save_risk_assessments(scored.assign(risk_score=0.0, risk_category="Normal invoice"), "v2", path)
    assert (db.load_dashboard_data(path)["risk_score"] == 0).all()


def test_add_invoice_creates_supplier_and_ids(tmp_path, small_raw):
    path = tmp_path / "new.db"
    db.init_database(path)
    db.insert_invoice_dataset(small_raw.head(50), path)
    invoice = {"supplier_name": "Brand New Supplier GmbH", "invoice_number": "N-1", "invoice_date": "2026-06-01",
               "due_date": None, "invoice_amount": 100.0, "tax_amount": 19.0, "total_amount": 119.0}
    new_id = db.add_invoice(invoice, db_path=path)
    assert new_id == "INV-002501" or new_id.startswith("INV-")
    stored = db.get_invoice(new_id, path)
    assert stored["supplier_name"] == "Brand New Supplier GmbH" and stored["source"] == "pdf_upload"
    with pytest.raises(ValueError, match="missing"):
        db.add_invoice({**invoice, "invoice_number": ""}, db_path=path)


def test_history_for_new_invoice():
    existing = pd.DataFrame({
        "supplier_id": ["S1", "S1", "S2"],
        "invoice_date": pd.to_datetime(["2026-01-01", "2026-03-01", "2026-03-05"]),
        "payment_history": [1.0, 0.5, 0.9],
    })
    h = _history_for_new_invoice(existing, "S1", pd.Timestamp("2026-03-11"))
    assert h["days_since_previous_invoice"] == 10 and h["supplier_transaction_frequency"] == 2  # both within 90 days
    assert h["payment_history"] == 0.5
    new_supplier = _history_for_new_invoice(existing, "S9", pd.Timestamp("2026-03-11"))
    assert new_supplier["supplier_transaction_frequency"] == 0
