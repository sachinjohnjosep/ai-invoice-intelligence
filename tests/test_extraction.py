"""PDF invoice extraction: several layouts, OCR, missing fields and bad files."""
import datetime as dt

import pytest

from src.invoice_extraction import (
    InvoiceExtractionError, extract_invoice, match_known_supplier, ocr_available, parse_fields,
)
from src.sample_invoices import InvoiceSpec, render_pdf


def spec(**overrides) -> InvoiceSpec:
    values = dict(file_name="t.pdf", layout="de_standard", supplier_name="Muster Bau GmbH",
                  supplier_address="Bahnhofstraße 1, 10115 Berlin", invoice_number="RE-2026-0042",
                  invoice_date="2026-03-02", due_date="2026-04-01", subtotal=1234.56, vat_rate=0.19)
    values.update(overrides)
    return InvoiceSpec(**values)


@pytest.mark.parametrize("layout", ["de_standard", "en_modern", "de_compact"])
def test_text_pdf_layouts(layout):
    s = spec(layout=layout)
    result = extract_invoice(render_pdf(s))
    f = result.fields
    assert result.method == "text"
    assert f["supplier_name"] == s.supplier_name
    assert f["invoice_number"] == s.invoice_number
    assert f["invoice_date"] == dt.date(2026, 3, 2)
    assert f["due_date"] == dt.date(2026, 4, 1)
    assert (f["subtotal"], f["tax_amount"], f["total_amount"]) == (1234.56, s.tax, s.total)
    assert result.overall_confidence >= 0.85
    assert not result.missing_fields


def test_large_amount_with_thousands_separator():
    result = extract_invoice(render_pdf(spec(layout="de_compact", subtotal=123456.78, vat_rate=0.07)))
    assert result.fields["subtotal"] == 123456.78


def test_missing_due_date_is_a_warning_not_an_error():
    result = extract_invoice(render_pdf(spec(due_date=None)))
    assert result.fields["due_date"] is None
    assert not result.missing_fields
    assert any("due date" in w.lower() for w in result.warnings)
    assert result.needs_manual_review


def test_wrong_vat_still_extracted_as_printed():
    result = extract_invoice(render_pdf(spec(subtotal=2000.0, tax_amount=320.0)))
    assert result.fields["tax_amount"] == 320.0 and result.fields["total_amount"] == 2320.0


def test_buyer_company_is_not_taken_as_supplier():
    result = extract_invoice(render_pdf(spec(layout="en_modern")))
    assert result.fields["supplier_name"] != "Nordlicht Handel GmbH"


@pytest.mark.skipif(not ocr_available(), reason="Tesseract OCR not installed")
def test_scanned_pdf_uses_ocr():
    s = spec(scanned=True)
    result = extract_invoice(render_pdf(s))
    assert result.method == "ocr"
    assert result.needs_manual_review                      # OCR results are always checked by a person
    assert result.fields["invoice_number"] == s.invoice_number
    assert result.fields["total_amount"] == s.total


def test_inconsistent_amounts_produce_warning():
    text = "Muster GmbH\nRechnungsnummer: A-1\nRechnungsdatum: 02.03.2026\nNettobetrag: 100,00\nMwSt 19 %: 19,00\nGesamtbetrag: 150,00"
    result = parse_fields(text)
    assert any("does not equal" in w for w in result.warnings)
    assert result.confidence["total_amount"] <= 0.6


def test_missing_tax_is_derived_from_net_and_total():
    text = "Muster GmbH\nInvoice No: X-7\nInvoice date: 2026-03-02\nSubtotal: 100.00\nTotal: 119.00"
    result = parse_fields(text)
    assert result.fields["tax_amount"] == 19.0
    assert result.confidence["tax_amount"] == 0.6


def test_text_without_invoice_fields():
    result = parse_fields("Dear customer, thank you for your visit.")
    assert set(result.missing_fields) >= {"invoice_number", "total_amount"}
    assert result.needs_manual_review


@pytest.mark.parametrize("data, message", [(b"", "empty"), (b"hello world", "not a PDF")])
def test_invalid_files_raise_readable_errors(data, message):
    with pytest.raises(InvoiceExtractionError, match=message):
        extract_invoice(data)


def test_encrypted_pdf_rejected():
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((50, 50), "Rechnung")
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="secret")
    with pytest.raises(InvoiceExtractionError, match="password"):
        extract_invoice(data)


def test_match_known_supplier_by_fuzzy_name():
    result = parse_fields("Muster  Bau GmbH.\nRechnungsnummer: A-1\nGesamtbetrag: 10,00")
    result.raw_text = "different text"
    assert match_known_supplier(result, ["Muster Bau GmbH", "Other AG"]) == "Muster Bau GmbH"
    assert result.confidence["supplier_name"] >= 0.9


def test_as_invoice_maps_field_names():
    result = extract_invoice(render_pdf(spec()))
    invoice = result.as_invoice()
    assert invoice["invoice_amount"] == 1234.56 and "subtotal" not in invoice
