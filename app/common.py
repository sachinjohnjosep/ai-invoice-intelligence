"""Shared helpers for all dashboard pages: setup, cached data, login, styling."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from database import database as db  # noqa: E402
from src import config  # noqa: E402

CATEGORY_COLORS = {"Normal invoice": "#4C9F70", "Review required": "#F2A541", "High-risk invoice": "#D1495B"}
CATEGORY_ORDER = ["High-risk invoice", "Review required", "Normal invoice"]
DECISION_LABELS = {"approved": "Approved", "rejected": "Rejected", "further_review": "Further review",
                   "pending_review": "Pending review"}
DISCLAIMER = ("Risk scores and flags are **indicators for human review**, based on rules and models trained on "
              "**synthetic data**. They are not evidence of fraud. Only a reviewer can decide.")


@st.cache_resource(show_spinner="Preparing data and models (first start only, about a minute) ...")
def ensure_ready() -> bool:
    """Build database, models and scores if anything is missing (e.g. first start on a new machine)."""
    from src.pipeline import build_all

    models_ok = _models_usable()
    db_ready = config.DATABASE_PATH.exists() and "latest_risk_assessment" in _views()
    if not (models_ok and db_ready):
        figures_exist = (config.FIGURES_DIR / "pr_curves.png").exists()
        build_all(retrain=not models_ok, make_figures=not figures_exist)
    return True


def _models_usable() -> bool:
    """Saved models exist and were trained with this scikit-learn version (pickles are version-specific)."""
    import sklearn

    from src.anomaly_detection import load_isolation_forest
    from src.fraud_prediction import load_model

    try:
        return all(bundle.get("sklearn_version") == sklearn.__version__
                   for bundle in (load_model(), load_isolation_forest()))
    except Exception:
        return False


def _views() -> list[str]:
    try:
        with db.connect() as conn:
            return [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'view'")]
    except Exception:
        return []


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = db.load_dashboard_data()
    df["risk_reasons"] = df["explanation_json"].map(
        lambda s: [i["reason"] for i in json.loads(s)] if isinstance(s, str) else [])
    df["indicator_groups"] = df["explanation_json"].map(
        lambda s: sorted({i["group"] for i in json.loads(s)}) if isinstance(s, str) else [])
    df["month"] = df["invoice_date"].dt.to_period("M").dt.to_timestamp()
    df["review_status_label"] = df["review_status"].map(DECISION_LABELS)
    return df


@st.cache_data(show_spinner=False)
def load_results() -> dict:
    path = config.MODEL_RESULTS_PATH
    return json.loads(path.read_text()) if path.exists() else {}


def refresh() -> None:
    """Call after any write to the database."""
    load_data.clear()


def page_setup(title: str, icon: str = "🧾") -> pd.DataFrame:
    """Common header; returns the dashboard data."""
    ensure_ready()
    st.title(f"{icon} {title}")
    sidebar_login()
    return load_data()


# --- Access control (demo level) -----------------------------------------------------

def _access_code() -> str:
    try:
        return st.secrets["review_access_code"]
    except Exception:
        return os.environ.get("REVIEW_ACCESS_CODE", "review2026")


def sidebar_login() -> None:
    with st.sidebar:
        st.markdown("### Reviewer access")
        if st.session_state.get("reviewer"):
            st.success(f"Signed in as **{st.session_state['reviewer']}**")
            if st.button("Sign out"):
                st.session_state.pop("reviewer")
                st.rerun()
        else:
            with st.form("login", clear_on_submit=False):
                name = st.text_input("Name")
                code = st.text_input("Access code", type="password",
                                     help="Demo code: review2026 (set REVIEW_ACCESS_CODE to change it)")
                if st.form_submit_button("Sign in"):
                    if name.strip() and code == _access_code():
                        st.session_state["reviewer"] = name.strip()
                        st.rerun()
                    else:
                        st.error("Name and a valid access code are required.")
            st.caption("Viewing is open. Approving, rejecting and uploading require sign-in.")
        st.divider()
        st.caption("All data is synthetic. Portfolio project.")


def current_reviewer() -> str | None:
    return st.session_state.get("reviewer")


# --- Formatting ------------------------------------------------------------------------

def eur(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"€{value / 1_000_000:,.1f}M"
    return f"€{value:,.0f}" if abs(value) >= 1000 else f"€{value:,.2f}"


def category_badge(category: str) -> str:
    color = CATEGORY_COLORS.get(category, "#888")
    return f"<span style='background:{color};color:white;padding:2px 8px;border-radius:8px'>{category}</span>"


def invoice_detail(row: pd.Series, show_model_explanation: bool = True) -> None:
    """Detail card used on several pages."""
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"#### {row['invoice_id']} · {row['supplier_name']}")
        st.markdown(category_badge(row["risk_category"]) + f" &nbsp; **Risk score {row['risk_score']:.0f}/100**"
                    + f" &nbsp; Review status: **{row['review_status_label']}**", unsafe_allow_html=True)
        facts = pd.DataFrame({
            "Field": ["Invoice number", "Invoice date", "Due date", "Net amount", "VAT", "Total", "Payment status",
                      "Source"],
            "Value": [row["invoice_number"], f"{row['invoice_date']:%d.%m.%Y}",
                      f"{row['due_date']:%d.%m.%Y}" if pd.notna(row["due_date"]) else "-",
                      eur(row["invoice_amount"]), eur(row["tax_amount"]), eur(row["total_amount"]),
                      row["payment_status"], row["source"]],
        })
        st.dataframe(facts, hide_index=True, width="stretch")
    with right:
        st.markdown("**Why this score?**")
        if row["risk_reasons"]:
            for n, reason in enumerate(row["risk_reasons"], start=1):
                st.markdown(f"{n}. {reason}")
        else:
            st.markdown("No risk indicators triggered.")
        st.caption("Indicators for review, not evidence of fraud.")
    if show_model_explanation:
        with st.expander("Model explanation (SHAP)"):
            shap_chart(row["invoice_id"])


@st.cache_resource(show_spinner=False)
def _model_and_explainer():
    from src.explainability import make_explainer
    from src.fraud_prediction import load_model

    bundle = load_model()
    return bundle, make_explainer(bundle)


@st.cache_data(show_spinner=False)
def _prepared_for_supplier(supplier_id: str) -> pd.DataFrame:
    from src.preprocessing import prepare_dataset

    invoices = db.load_invoices()
    return prepare_dataset(invoices[invoices["supplier_id"] == supplier_id])


def shap_chart(invoice_id: str) -> None:
    import plotly.express as px

    from src.explainability import explain_invoice, explanation_sentences

    data = load_data()
    supplier = data.loc[data["invoice_id"] == invoice_id, "supplier_id"].iloc[0]
    prepared = _prepared_for_supplier(supplier)
    row = prepared[prepared["invoice_id"] == invoice_id]
    bundle, explainer = _model_and_explainer()
    explanation = explain_invoice(bundle, row, explainer, top=8)
    explanation["label"] = explanation["description"].str.slice(0, 60)
    fig = px.bar(explanation.iloc[::-1], x="contribution", y="label", orientation="h",
                 color=explanation.iloc[::-1]["contribution"] > 0,
                 color_discrete_map={True: "#D1495B", False: "#4C9F70"},
                 labels={"contribution": "Effect on model review score", "label": ""})
    fig.update_layout(showlegend=False, height=320, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")
    for sentence in explanation_sentences(explanation.head(4)):
        st.markdown(f"- {sentence}")
    st.caption(f"Model: {bundle['name']}. Red bars raised the model's review score, green bars lowered it. "
               "This shows what the model relied on, not proof of wrongdoing.")
