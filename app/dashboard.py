"""AI Invoice Intelligence dashboard.

Run from the project folder:
    streamlit run app/dashboard.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="AI Invoice Intelligence", page_icon="🧾", layout="wide")

pages = [
    st.Page("pages/1_overview.py", title="Overview", icon="📊", default=True),
    st.Page("pages/2_invoice_management.py", title="Invoice Management", icon="🗂️"),
    st.Page("pages/3_risk_analysis.py", title="Risk Analysis", icon="🚩"),
    st.Page("pages/4_model_performance.py", title="Model Performance", icon="📈"),
    st.Page("pages/5_approval_management.py", title="Approval Management", icon="✅"),
]
st.navigation(pages).run()
