import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common import CATEGORY_COLORS, CATEGORY_ORDER, DISCLAIMER, eur, page_setup

data = page_setup("Invoice Overview")
st.caption(DISCLAIMER)

flagged = data[data["risk_category"] != "Normal invoice"]
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Total invoices", f"{len(data):,}")
c2.metric("Total invoice value", eur(data["total_amount"].sum()))
c3.metric("Pending payment", f"{(data['payment_status'] == 'pending').sum():,}",
          help="Payment status 'pending' (not yet due). Overdue invoices are counted separately.")
c4.metric("Potential duplicates", f"{int(data['is_potential_duplicate'].sum()):,}")
c5.metric("High-risk invoices", f"{(data['risk_category'] == 'High-risk invoice').sum():,}")
c6.metric("Awaiting review", f"{((data['review_status'] == 'pending_review') & (data['risk_category'] != 'Normal invoice')).sum():,}",
          help="Flagged invoices (review required or high risk) without a reviewer decision yet.")

st.subheader("Monthly invoice trends")
monthly = data.groupby("month").agg(invoices=("invoice_id", "count"), value=("total_amount", "sum"),
                                    flagged=("risk_category", lambda s: (s != "Normal invoice").sum())).reset_index()
fig = go.Figure()
fig.add_bar(x=monthly["month"], y=monthly["value"], name="Invoice value (EUR)", marker_color="#9ecae1", yaxis="y")
fig.add_scatter(x=monthly["month"], y=monthly["invoices"], name="Number of invoices", mode="lines+markers",
                yaxis="y2", line=dict(color="#08519c"))
fig.add_scatter(x=monthly["month"], y=monthly["flagged"], name="Flagged invoices", mode="lines+markers",
                yaxis="y2", line=dict(color="#D1495B", dash="dot"))
fig.update_layout(height=380, margin=dict(t=10, b=0), legend=dict(orientation="h", y=1.1),
                  yaxis=dict(title="EUR", rangemode="tozero"),
                  yaxis2=dict(title="Invoices", overlaying="y", side="right", rangemode="tozero", showgrid=False))
st.plotly_chart(fig, width="stretch")

left, middle, right = st.columns(3)
with left:
    st.subheader("Risk categories")
    counts = data["risk_category"].value_counts().reindex(CATEGORY_ORDER).reset_index()
    fig = px.pie(counts, names="risk_category", values="count", hole=0.55, color="risk_category",
                 color_discrete_map=CATEGORY_COLORS)
    fig.update_layout(height=300, margin=dict(t=10, b=0), showlegend=True, legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
with middle:
    st.subheader("Payment status")
    status = data["payment_status"].value_counts().reset_index()
    fig = px.bar(status, x="payment_status", y="count", color="payment_status",
                 color_discrete_map={"paid": "#4C9F70", "pending": "#F2A541", "overdue": "#D1495B"})
    fig.update_layout(height=300, margin=dict(t=10, b=0), showlegend=False, xaxis_title="", yaxis_title="Invoices")
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("Why invoices were flagged")
    groups = flagged["indicator_groups"].explode().value_counts().reset_index()
    groups.columns = ["indicator", "invoices"]
    fig = px.bar(groups, y="indicator", x="invoices", orientation="h", color_discrete_sequence=["#F2A541"])
    fig.update_layout(height=300, margin=dict(t=10, b=0), yaxis_title="", yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")

st.subheader("Highest-priority invoices awaiting review")
queue = flagged[flagged["review_status"] == "pending_review"].sort_values("risk_score", ascending=False).head(10)
st.dataframe(queue[["invoice_id", "supplier_name", "invoice_date", "total_amount", "risk_score", "risk_category"]],
             hide_index=True, width="stretch",
             column_config={"total_amount": st.column_config.NumberColumn("Total", format="€%.2f"),
                            "invoice_date": st.column_config.DateColumn("Date", format="DD.MM.YYYY"),
                            "risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100,
                                                                          format="%d")})
