import plotly.express as px
import streamlit as st
from common import DECISION_LABELS, current_reviewer, eur, invoice_detail, page_setup, refresh

from database import database as db

data = page_setup("Approval Management", "✅")
reviewer = current_reviewer()

flagged = data[data["risk_category"] != "Normal invoice"]
counts = flagged["review_status_label"].value_counts()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Awaiting review", f"{counts.get('Pending review', 0):,}")
c2.metric("Approved", f"{counts.get('Approved', 0):,}")
c3.metric("Rejected", f"{counts.get('Rejected', 0):,}")
c4.metric("Further review", f"{counts.get('Further review', 0):,}")

tab_queue, tab_all, tab_audit = st.tabs(["Review queue", "Any invoice", "Audit trail"])


def decision_form(row) -> None:
    if not reviewer:
        st.warning("Sign in with the reviewer access code (sidebar) to record decisions.")
        return
    with st.form(f"decision_{row['invoice_id']}", clear_on_submit=True):
        decision = st.radio("Decision", ["approved", "rejected", "further_review"], horizontal=True,
                            format_func=DECISION_LABELS.get)
        comment = st.text_area("Comment", placeholder="Required for rejection or further review, e.g. "
                                                      "'Duplicate of INV-004211, already paid.'")
        if st.form_submit_button("Record decision", type="primary"):
            try:
                db.add_review(row["invoice_id"], decision, reviewer, comment or None)
                refresh()
                st.success(f"{row['invoice_id']}: {DECISION_LABELS[decision]} by {reviewer}.")
                st.rerun()
            except ValueError as error:
                st.error(str(error))


with tab_queue:
    st.caption("Flagged invoices without a final decision, highest risk first. "
               "Includes invoices sent back for further review.")
    queue = flagged[flagged["review_status"].isin(["pending_review", "further_review"])]
    queue = queue.sort_values(["risk_score", "total_amount"], ascending=False)
    event = st.dataframe(
        queue[["invoice_id", "supplier_name", "invoice_date", "total_amount", "risk_score", "risk_category",
               "review_status_label"]],
        hide_index=True, width="stretch", height=320, on_select="rerun", selection_mode="single-row",
        column_config={"total_amount": st.column_config.NumberColumn("Total", format="€%.2f"),
                       "invoice_date": st.column_config.DateColumn("Date", format="DD.MM.YYYY"),
                       "risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100,
                                                                     format="%d"),
                       "review_status_label": "Status"})
    if event.selection.rows:
        row = queue.iloc[event.selection.rows[0]]
        st.divider()
        invoice_detail(row)
        history = db.get_review_history(row["invoice_id"])
        if not history.empty:
            st.markdown("**Earlier decisions**")
            st.dataframe(history, hide_index=True, width="stretch")
        decision_form(row)
    else:
        st.caption("Select an invoice to review it.")

with tab_all:
    invoice_id = st.text_input("Invoice id", placeholder="INV-000123").strip().upper()
    if invoice_id:
        match = data[data["invoice_id"] == invoice_id]
        if match.empty:
            st.error(f"{invoice_id} not found.")
        else:
            row = match.iloc[0]
            invoice_detail(row, show_model_explanation=False)
            decision_form(row)

with tab_audit:
    audit = db.review_overview()
    if audit.empty:
        st.caption("No decisions recorded yet.")
    else:
        st.dataframe(audit, hide_index=True, width="stretch",
                     column_config={"total_amount": st.column_config.NumberColumn("Total", format="€%.2f")})
        by_reviewer = audit.groupby(["reviewer", "decision"]).size().reset_index(name="decisions")
        fig = px.bar(by_reviewer, x="reviewer", y="decisions", color="decision", barmode="stack")
        fig.update_layout(height=260, margin=dict(t=10, b=0))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"{len(audit):,} decisions on invoices worth {eur(audit['total_amount'].sum())}. "
                   "Decisions are append-only: earlier ones stay visible.")
