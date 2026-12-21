"""Day 2 demo: search invoices and walk one invoice through the approval workflow.

Run after building the database:
    python -m database.database --reset
    python -m database.demo
"""
import pandas as pd

from database.database import add_review, get_invoice, get_review_history, search_invoices


def main() -> None:
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 8)
    show = ["invoice_id", "supplier_name", "invoice_number", "invoice_date",
            "payment_status", "total_amount", "review_status"]

    print("1) Overdue invoices above 5,000 EUR (newest first):")
    overdue = search_invoices(payment_statuses=["overdue"], min_total=5_000)
    print(overdue[show].head(), f"\n   -> {len(overdue)} invoices\n")

    print("2) Text search 'RE-2026' in Q1 2026:")
    hits = search_invoices(text="RE-2026", date_from="2026-01-01", date_to="2026-03-31")
    print(hits[show].head(), f"\n   -> {len(hits)} invoices\n")

    invoice_id = overdue["invoice_id"].iloc[0] if len(overdue) else hits["invoice_id"].iloc[0]
    print(f"3) Review workflow for {invoice_id}:")
    print("   status before:", get_invoice(invoice_id)["review_status"])
    add_review(invoice_id, "further_review", "demo.reviewer",
               "Amount is high for this supplier, ask procurement for the order.")
    add_review(invoice_id, "approved", "demo.manager", "Purchase order PO-1187 confirmed.")
    print("   status after: ", get_invoice(invoice_id)["review_status"])
    print(get_review_history(invoice_id).drop(columns="reviewed_at"))

    print("\n4) Invalid input is rejected with a readable message:")
    try:
        add_review(invoice_id, "rejected", "demo.manager")
    except ValueError as error:
        print("   ValueError:", error)


if __name__ == "__main__":
    main()
