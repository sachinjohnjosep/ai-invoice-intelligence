import plotly.express as px
import streamlit as st
from common import CATEGORY_COLORS, CATEGORY_ORDER, DISCLAIMER, eur, invoice_detail, page_setup

data = page_setup("Risk Analysis", "🚩")
st.caption(DISCLAIMER)

flagged = data[data["risk_category"] != "Normal invoice"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Flagged invoices", f"{len(flagged):,}", help="Review required + high-risk")
k2.metric("Flagged value", eur(flagged["total_amount"].sum()))
k3.metric("Potential duplicates", f"{int(data['is_potential_duplicate'].sum()):,}")
k4.metric("Unusual transactions", f"{int(data['is_unusual_transaction'].sum()):,}")

left, right = st.columns(2)
with left:
    st.subheader("Risk score distribution")
    fig = px.histogram(data, x="risk_score", color="risk_category", nbins=20, log_y=True,
                       color_discrete_map=CATEGORY_COLORS, category_orders={"risk_category": CATEGORY_ORDER})
    fig.update_layout(height=320, margin=dict(t=10, b=0), legend_title="", yaxis_title="Invoices (log)")
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("Supplier risk patterns")
    by_supplier = data.groupby("supplier_name").agg(
        invoices=("invoice_id", "count"), flagged=("risk_category", lambda s: (s != "Normal invoice").sum()),
        value=("total_amount", "sum"), avg_score=("risk_score", "mean")).reset_index()
    by_supplier["flag_rate"] = by_supplier["flagged"] / by_supplier["invoices"]
    fig = px.scatter(by_supplier, x="invoices", y="flag_rate", size="value", color="avg_score",
                     hover_name="supplier_name", color_continuous_scale="OrRd",
                     labels={"flag_rate": "Share of invoices flagged", "invoices": "Invoices", "avg_score": "Avg score"})
    fig.update_layout(height=320, margin=dict(t=10, b=0), yaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

st.subheader("Duplicate alerts")
duplicates = data[data["is_potential_duplicate"] == 1].copy()
duplicates["reason"] = duplicates["risk_reasons"].map(lambda r: next((x for x in r if "duplicate" in x.lower()), ""))
st.dataframe(duplicates.sort_values("risk_score", ascending=False)[
    ["invoice_id", "supplier_name", "invoice_number", "invoice_date", "total_amount", "risk_score", "reason"]],
    hide_index=True, width="stretch", height=240,
    column_config={"total_amount": st.column_config.NumberColumn("Total", format="€%.2f"),
                   "invoice_date": st.column_config.DateColumn("Date", format="DD.MM.YYYY"),
                   "reason": st.column_config.TextColumn("Reason", width="large")})

st.subheader("Flagged invoices")
a, b = st.columns([1, 3])
chosen = a.multiselect("Category", ["High-risk invoice", "Review required"],
                       default=["High-risk invoice", "Review required"])
groups = sorted({g for gs in flagged["indicator_groups"] for g in gs})
chosen_groups = b.multiselect("Indicator", groups)
view = flagged[flagged["risk_category"].isin(chosen)]
if chosen_groups:
    view = view[view["indicator_groups"].map(lambda gs: any(g in gs for g in chosen_groups))]
view = view.sort_values("risk_score", ascending=False)
view = view.assign(top_reason=view["risk_reasons"].map(lambda r: r[0] if r else ""),
                   indicators=view["indicator_groups"].map(", ".join))
event = st.dataframe(
    view[["invoice_id", "supplier_name", "invoice_date", "total_amount", "risk_score", "risk_category",
          "indicators", "top_reason", "review_status_label"]],
    hide_index=True, width="stretch", height=360, on_select="rerun", selection_mode="single-row",
    column_config={"total_amount": st.column_config.NumberColumn("Total", format="€%.2f"),
                   "invoice_date": st.column_config.DateColumn("Date", format="DD.MM.YYYY"),
                   "risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d"),
                   "top_reason": st.column_config.TextColumn("Main reason", width="large"),
                   "review_status_label": "Review status"})
if event.selection.rows:
    st.divider()
    invoice_detail(view.iloc[event.selection.rows[0]])
else:
    st.caption("Select an invoice to see its full explanation.")
