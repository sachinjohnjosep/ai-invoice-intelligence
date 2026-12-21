import pandas as pd
import streamlit as st
from common import CATEGORY_ORDER, current_reviewer, eur, invoice_detail, page_setup, refresh

from database import database as db

data = page_setup("Invoice Management", "🗂️")
tab_search, tab_upload = st.tabs(["Search invoices", "Upload PDF invoice"])

# --- Search ----------------------------------------------------------------------------
with tab_search:
    f1, f2, f3 = st.columns([2, 2, 2])
    text = f1.text_input("Search", placeholder="Invoice id, invoice number or supplier")
    suppliers = f2.multiselect("Supplier", sorted(data["supplier_name"].unique()))
    min_date, max_date = data["invoice_date"].min().date(), data["invoice_date"].max().date()
    dates = f3.date_input("Invoice date", (min_date, max_date), min_value=min_date, max_value=max_date)
    f4, f5, f6 = st.columns(3)
    statuses = f4.multiselect("Payment status", ["paid", "pending", "overdue"])
    categories = f5.multiselect("Risk category", CATEGORY_ORDER)
    review = f6.multiselect("Review status", ["Pending review", "Approved", "Rejected", "Further review"])

    view = data
    if text:
        t = text.strip().lower()
        view = view[view["invoice_id"].str.lower().str.contains(t, regex=False)
                    | view["invoice_number"].str.lower().str.contains(t, regex=False)
                    | view["supplier_name"].str.lower().str.contains(t, regex=False)]
    if suppliers:
        view = view[view["supplier_name"].isin(suppliers)]
    if isinstance(dates, tuple) and len(dates) == 2:
        view = view[view["invoice_date"].between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))]
    if statuses:
        view = view[view["payment_status"].isin(statuses)]
    if categories:
        view = view[view["risk_category"].isin(categories)]
    if review:
        view = view[view["review_status_label"].isin(review)]

    view = view.sort_values("invoice_date", ascending=False)
    st.caption(f"{len(view):,} invoices · total {eur(view['total_amount'].sum())}. Select a row for details.")
    columns = ["invoice_id", "supplier_name", "invoice_number", "invoice_date", "due_date", "payment_status",
               "total_amount", "risk_score", "risk_category", "review_status_label"]
    event = st.dataframe(
        view[columns], hide_index=True, width="stretch", height=380, on_select="rerun", selection_mode="single-row",
        column_config={
            "invoice_date": st.column_config.DateColumn("Date", format="DD.MM.YYYY"),
            "due_date": st.column_config.DateColumn("Due", format="DD.MM.YYYY"),
            "total_amount": st.column_config.NumberColumn("Total", format="€%.2f"),
            "risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d"),
            "review_status_label": "Review status",
        })
    if event.selection.rows:
        st.divider()
        row = view.iloc[event.selection.rows[0]]
        invoice_detail(row)
        history = db.get_review_history(row["invoice_id"])
        if not history.empty:
            st.markdown("**Review history**")
            st.dataframe(history, hide_index=True, width="stretch")

# --- Upload ----------------------------------------------------------------------------
with tab_upload:
    from src.invoice_extraction import InvoiceExtractionError, extract_invoice, match_known_supplier, ocr_available

    st.markdown("Upload a PDF invoice. Fields are extracted automatically (text layer, or OCR for scans). "
                "**Check and correct every field before saving.**")
    if not ocr_available():
        st.info("Tesseract OCR is not installed here: scanned PDFs cannot be read automatically, "
                "text-based PDFs work. You can always type the fields manually.")
    if not current_reviewer():
        st.warning("Sign in (sidebar) to upload and save invoices.")
    uploaded = st.file_uploader("PDF invoice", type=["pdf"], disabled=not current_reviewer())

    if uploaded is not None:
        key = f"extraction_{uploaded.name}_{uploaded.size}"
        if key not in st.session_state:
            try:
                with st.spinner("Reading invoice ..."):
                    extracted = extract_invoice(uploaded.getvalue())
                    match_known_supplier(extracted, db.list_suppliers()["supplier_name"].tolist())
                    st.session_state[key] = extracted
            except InvoiceExtractionError as error:
                st.session_state[key] = error
        result = st.session_state[key]

        if isinstance(result, Exception):
            st.error(f"Could not read this file: {result}")
            result = None

        fields = result.fields if result else {}
        conf = result.confidence if result else {}
        if result:
            method = "PDF text layer" if result.method == "text" else "OCR (scanned document)"
            st.markdown(f"Extracted with **{method}** · overall confidence **{result.overall_confidence:.0%}**")
            for warning in result.warnings:
                st.warning(warning)
            if result.needs_manual_review:
                st.info("Please review the fields carefully: some are missing, uncertain or were read by OCR.")

        def label(name: str, title: str) -> str:
            c = conf.get(name, 0.0)
            icon = "🟢" if c >= 0.9 else "🟡" if c >= 0.6 else "🔴"
            return f"{icon} {title}" + ("" if c else " (not found)")

        known = db.list_suppliers()
        with st.form("confirm_invoice"):
            a, b = st.columns(2)
            supplier = a.text_input(label("supplier_name", "Supplier name"), value=fields.get("supplier_name") or "")
            match = known[known["supplier_name"].str.lower() == supplier.strip().lower()]
            a.caption(f"Known supplier {match.iloc[0]['supplier_id']}" if not match.empty
                      else "New supplier: will be created")
            number = b.text_input(label("invoice_number", "Invoice number"), value=fields.get("invoice_number") or "")
            c, d = st.columns(2)
            inv_date = c.date_input(label("invoice_date", "Invoice date"), value=fields.get("invoice_date"),
                                    format="DD.MM.YYYY")
            due_date = d.date_input(label("due_date", "Due date (optional)"), value=fields.get("due_date"),
                                    format="DD.MM.YYYY")
            e, f, g = st.columns(3)
            net = e.number_input(label("subtotal", "Net amount (EUR)"), value=fields.get("subtotal"), min_value=0.0,
                                 step=0.01, format="%.2f")
            tax = f.number_input(label("tax_amount", "VAT (EUR)"), value=fields.get("tax_amount"), min_value=0.0,
                                 step=0.01, format="%.2f")
            total = g.number_input(label("total_amount", "Total (EUR)"), value=fields.get("total_amount"),
                                   min_value=0.0, step=0.01, format="%.2f")
            submitted = st.form_submit_button("Save and score invoice", type="primary",
                                              disabled=not current_reviewer())

        if submitted:
            invoice = {"supplier_name": supplier, "invoice_number": number, "invoice_date": inv_date,
                       "due_date": due_date, "invoice_amount": net, "tax_amount": tax, "total_amount": total}
            missing = [k for k, v in invoice.items() if k != "due_date" and v in (None, "")]
            if missing:
                st.error("Please fill in: " + ", ".join(m.replace("_", " ") for m in missing))
            elif net + tax - total > 0.02 or total - (net + tax) > 0.02:
                st.warning("Net + VAT does not equal the total. The invoice is saved as entered and the "
                           "difference will count as a risk indicator.")
            if not missing:
                from src.pipeline import score_new_invoice

                try:
                    with st.spinner("Saving and scoring ..."):
                        invoice_id = db.add_invoice(invoice, source="pdf_upload")
                        corrected = result is not None and any(
                            str(result.as_invoice().get(k)) != str(v) for k, v in invoice.items())
                        db.save_extraction(uploaded.name, result.method if result else "text",
                                           result.overall_confidence if result else 0.0,
                                           {"extracted": result.as_invoice() if result else {},
                                            "saved": invoice, "manually_corrected": corrected},
                                           result.needs_manual_review if result else True, invoice_id)
                        scored = score_new_invoice(invoice_id)
                    refresh()
                    st.success(f"Saved as {invoice_id}. Risk score {scored['risk_score']:.0f}/100: "
                               f"**{scored['risk_category']}**.")
                    for n, reason in enumerate(scored["risk_reasons"], start=1):
                        st.markdown(f"{n}. {reason}")
                    if not scored["risk_reasons"]:
                        st.markdown("No risk indicators triggered.")
                    st.caption("Find it under Search invoices or in the Approval Management queue.")
                except Exception as error:  # show a readable message instead of a stack trace
                    st.error(f"The invoice could not be saved: {error}")

    with st.expander("Recent uploads"):
        extractions = db.load_extractions()
        if extractions.empty:
            st.caption("No uploads yet.")
        else:
            st.dataframe(extractions[["extraction_id", "invoice_id", "file_name", "method", "confidence",
                                      "needs_manual_review", "extracted_at"]], hide_index=True, width="stretch")
