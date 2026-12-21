"""Extract invoice fields from PDF files.

    PDF ──► text layer? ── yes ──► PyMuPDF text ─┐
                         └─ no ──► render page ──► Tesseract OCR ─┤
                                                                  ▼
                              regular expressions (German + English labels)
                                                                  ▼
                       fields + per-field confidence + warnings + "needs review"

Nothing here assumes one fixed layout: fields are found by their LABELS
("Rechnungsnummer", "Invoice No.", "Zahlbar bis", "Total", ...), wherever
they are on the page. Every result is meant to be checked and, if needed,
corrected by a person in the app before it is saved.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import config
from src.preprocessing import parse_amount

MAX_PAGES = 5
MIN_TEXT_CHARS = 40           # less text than this -> treat as scanned and use OCR
REQUIRED = ["supplier_name", "invoice_number", "invoice_date", "subtotal", "tax_amount", "total_amount"]
OPTIONAL = ["due_date"]
FIELDS = REQUIRED + OPTIONAL


class InvoiceExtractionError(Exception):
    """The file cannot be processed (not a PDF, encrypted, empty, ...)."""


class OCRUnavailableError(InvoiceExtractionError):
    """The PDF needs OCR but Tesseract is not installed."""


@dataclass
class ExtractionResult:
    fields: dict
    confidence: dict
    method: str                      # "text" or "ocr"
    raw_text: str
    warnings: list[str] = field(default_factory=list)

    @property
    def overall_confidence(self) -> float:
        return float(np.mean([self.confidence.get(f, 0.0) for f in REQUIRED]))

    @property
    def missing_fields(self) -> list[str]:
        return [f for f in REQUIRED if self.fields.get(f) in (None, "")]

    @property
    def needs_manual_review(self) -> bool:
        return bool(self.missing_fields) or self.overall_confidence < 0.85 or self.method == "ocr" or bool(self.warnings)

    def as_invoice(self) -> dict:
        """Field names as used by the database (subtotal -> invoice_amount)."""
        return {
            "supplier_name": self.fields.get("supplier_name"),
            "invoice_number": self.fields.get("invoice_number"),
            "invoice_date": self.fields.get("invoice_date"),
            "due_date": self.fields.get("due_date"),
            "invoice_amount": self.fields.get("subtotal"),
            "tax_amount": self.fields.get("tax_amount"),
            "total_amount": self.fields.get("total_amount"),
        }


# --- Text extraction ---------------------------------------------------------------

def _open_pdf(data: bytes):
    import pymupdf

    if not data:
        raise InvoiceExtractionError("The file is empty.")
    if not data[:1024].lstrip().startswith(b"%PDF"):
        raise InvoiceExtractionError("The file is not a PDF.")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # pymupdf raises several internal types
        raise InvoiceExtractionError(f"The PDF could not be opened ({exc}).") from exc
    if doc.needs_pass:
        raise InvoiceExtractionError("The PDF is password-protected.")
    if doc.page_count == 0:
        raise InvoiceExtractionError("The PDF has no pages.")
    return doc


def ocr_available() -> bool:
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _ocr_page(page, dpi: int = 300) -> str:
    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=dpi)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    languages = "deu+eng" if "deu" in pytesseract.get_languages(config="") else "eng"
    return pytesseract.image_to_string(image, lang=languages)


def extract_text(data: bytes) -> tuple[str, str]:
    """Return (text, method). Uses the PDF text layer, or OCR for scanned pages."""
    doc = _open_pdf(data)
    pages = list(doc)[:MAX_PAGES]
    text = "\n".join(page.get_text() for page in pages)
    if len(text.strip()) >= MIN_TEXT_CHARS:
        return text, "text"
    if not ocr_available():
        raise OCRUnavailableError(
            "This PDF is a scanned image and needs OCR, but Tesseract is not installed. "
            "Install it (see README) or enter the fields manually."
        )
    return "\n".join(_ocr_page(page) for page in pages), "ocr"


# --- Field parsing -------------------------------------------------------------------

_AMOUNT = r"(-?\d{1,3}(?:[.,\s]\d{3})*[.,]\d{2}|-?\d+[.,]\d{2})"
_MONTHS = {
    "januar": 1, "january": 1, "jan": 1, "februar": 2, "february": 2, "feb": 2, "märz": 3, "maerz": 3,
    "march": 3, "mar": 3, "april": 4, "apr": 4, "mai": 5, "may": 5, "juni": 6, "june": 6, "jun": 6,
    "juli": 7, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "oktober": 10, "october": 10, "okt": 10, "oct": 10, "november": 11, "nov": 11,
    "dezember": 12, "december": 12, "dez": 12, "dec": 12,
}
_DATE = (r"(\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{2,4}|\d{1,2}\.?\s+[A-Za-zäÄ]{3,9}\.?\s+\d{4}"
         r"|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})")
_SEP = r"[ \t]*[:#.]?[ \t]*"

LABELS = {
    "invoice_number": r"(?:rechnungs[- ]?(?:nummer|nr\.?)|rechnung\s+nr\.?|beleg[- ]?nr\.?|invoice\s*(?:no\.?|number|#|nr\.?))",
    "invoice_date": r"(?:rechnungsdatum|belegdatum|invoice\s+date|datum|date(?:\s+of\s+issue)?)",
    "due_date": r"(?:f[äa]llig(?:keitsdatum)?(?:\s+am)?|zahlbar\s+bis|zahlungsziel|due\s+date|payment\s+due)",
    "subtotal": r"(?:nettobetrag|summe\s+netto|zwischensumme|netto(?:summe)?|gesamt\s+netto|subtotal|net\s+amount|net\s+total)",
    "tax_amount": r"(?:mwst\.?|ust\.?|umsatzsteuer|mehrwertsteuer|vat|tax)(?:[ \t]*\(?[ \t]*\d{1,2}(?:[.,]\d+)?[ \t]*%[ \t]*\)?)?",
    "total_amount": r"(?:gesamtbetrag|rechnungsbetrag|gesamtsumme|bruttobetrag|summe\s+brutto|zu\s+zahlen(?:der\s+betrag)?|amount\s+due|total\s+due|total(?:\s+amount)?)",
}
LEGAL_FORM = re.compile(r"\b(GmbH|AG|KG|KGaA|OHG|GbR|UG|e\.\s?K\.|mbH|Ltd\.?|Inc\.?|LLC|SE)\b", re.IGNORECASE)
BUYER_MARKERS = re.compile(r"(rechnung\s+an|rechnungsempf[äa]nger|bill\s+to|kunde|customer|lieferadresse)", re.IGNORECASE)


def parse_text_date(text: str):
    text = text.strip().rstrip(".")
    match = re.match(r"(\d{1,2})\.?\s+([A-Za-zäÄ]{3,9})\.?\s+(\d{4})", text)
    if match and match.group(2).lower() in _MONTHS:
        return pd.Timestamp(int(match.group(3)), _MONTHS[match.group(2).lower()], int(match.group(1)))
    match = re.match(r"([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{4})", text)
    if match and match.group(1).lower() in _MONTHS:
        return pd.Timestamp(int(match.group(3)), _MONTHS[match.group(1).lower()], int(match.group(2)))
    from src.preprocessing import parse_date

    value = parse_date(text)
    return None if pd.isna(value) else value


def _find_labelled(text: str, label: str, value_pattern: str):
    """First value that follows the label on the same line or on the next line."""
    same_line = re.compile(rf"{label}{_SEP}{value_pattern}", re.IGNORECASE)
    next_line = re.compile(rf"{label}[ \t:]*\n[ \t]*{value_pattern}", re.IGNORECASE)
    for pattern in (same_line, next_line):
        match = pattern.search(text)
        if match:
            return match.group(match.lastindex)
    return None


def _find_last_labelled(text: str, label: str, value_pattern: str):
    """Last match: totals usually come at the end of an invoice."""
    matches = list(re.finditer(rf"{label}{_SEP}(?:€|EUR)?[ \t]*{value_pattern}", text, re.IGNORECASE))
    if not matches:
        matches = list(re.finditer(rf"{label}[ \t:]*\n[ \t]*(?:€|EUR)?[ \t]*{value_pattern}", text, re.IGNORECASE))
    return matches[-1].group(matches[-1].lastindex) if matches else None


def _supplier_name(text: str) -> tuple[str | None, float]:
    """Supplier = first line in the header with a legal form, outside the buyer address block."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    in_buyer_block = 0
    for line in lines[:25]:
        if BUYER_MARKERS.search(line):
            in_buyer_block = 4           # skip the next few lines (buyer address)
            continue
        if in_buyer_block:
            in_buyer_block -= 1
            continue
        if config.COMPANY_NAME.lower() in line.lower():
            continue
        if LEGAL_FORM.search(line) and len(line) <= 80:
            name = re.split(r"\s{3,}|\t", line)[0]          # drop text from a neighbouring column
            return re.sub(r"\s+", " ", name).strip(" .,;"), 0.85
    return (lines[0], 0.4) if lines else (None, 0.0)


def _clean_number(value: str | None) -> str | None:
    if not value:
        return None
    value = re.split(r"\s{2,}|\t", value.strip())[0]
    return value.strip(" .:,;") or None


def parse_fields(text: str, method: str = "text") -> ExtractionResult:
    found_conf = 0.95 if method == "text" else 0.8
    fields: dict = {}
    confidence: dict = {}
    warnings: list[str] = []

    fields["supplier_name"], confidence["supplier_name"] = _supplier_name(text)
    if method == "ocr":
        confidence["supplier_name"] *= 0.9

    number = _clean_number(_find_labelled(text, LABELS["invoice_number"], r"([A-Za-z0-9][A-Za-z0-9\-/._ ]{1,30})"))
    fields["invoice_number"], confidence["invoice_number"] = number, found_conf if number else 0.0

    for name in ("invoice_date", "due_date"):
        raw = _find_labelled(text, LABELS[name], _DATE)
        value = parse_text_date(raw) if raw else None
        fields[name] = value.date() if value is not None else None
        confidence[name] = found_conf if value is not None else 0.0
    if fields["invoice_date"] is None:            # fall back: first date in the document
        any_date = re.search(_DATE, text)
        value = parse_text_date(any_date.group(1)) if any_date else None
        if value is not None:
            fields["invoice_date"], confidence["invoice_date"] = value.date(), 0.5
            warnings.append("Invoice date found without a label; please check.")

    for name in ("subtotal", "tax_amount", "total_amount"):
        raw = _find_last_labelled(text, LABELS[name], _AMOUNT)
        value = parse_amount(raw) if raw else np.nan
        fields[name] = None if np.isnan(value) else round(value, 2)
        confidence[name] = found_conf if fields[name] is not None else 0.0

    if any(fields[n] is None for n in ("subtotal", "tax_amount", "total_amount")):
        _amounts_from_columns(text, fields, confidence, found_conf * 0.85)
    _reconcile_amounts(fields, confidence, warnings)
    if fields["due_date"] is None:
        warnings.append("No due date found (optional).")
    if fields["invoice_date"] and fields["due_date"] and fields["due_date"] < fields["invoice_date"]:
        warnings.append("Due date is before the invoice date.")
    return ExtractionResult(fields, confidence, method, text, warnings)


def _amounts_from_columns(text: str, fields: dict, confidence: dict, conf: float) -> None:
    """Fallback for two-column layouts that OCR reads as 'all labels, then all values'.

    Labels that stand alone on their lines are matched, in order, to the
    amount-only lines that follow the last of them.
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    labelled: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        for name in ("subtotal", "tax_amount", "total_amount"):
            if re.fullmatch(rf"{LABELS[name]}[ \t:]*", line, re.IGNORECASE):
                labelled.append((i, name))
                break
    if not labelled:
        return
    after = lines[labelled[-1][0] + 1:]
    amounts = [m.group(1) for l in after if (m := re.fullmatch(rf"(?:€|EUR)?\s*{_AMOUNT}\s*[-€:.A-Z]*", l))]
    if len(amounts) < len(labelled):
        return
    for (_, name), raw in zip(labelled, amounts[-len(labelled):]):
        if fields[name] is None:
            fields[name], confidence[name] = round(parse_amount(raw), 2), conf


def _reconcile_amounts(fields: dict, confidence: dict, warnings: list[str]) -> None:
    """Use net + tax = total to fill a missing amount or to raise confidence."""
    net, tax, total = fields["subtotal"], fields["tax_amount"], fields["total_amount"]
    if net is not None and tax is not None and total is not None:
        if abs(net + tax - total) <= 0.02:
            for f in ("subtotal", "tax_amount", "total_amount"):
                confidence[f] = 1.0
        else:
            warnings.append(f"Net + tax ({net + tax:,.2f}) does not equal the total ({total:,.2f}).")
            for f in ("subtotal", "tax_amount", "total_amount"):
                confidence[f] = min(confidence[f], 0.6)
    elif net is not None and total is not None and tax is None:
        fields["tax_amount"], confidence["tax_amount"] = round(total - net, 2), 0.6
        warnings.append("Tax amount was not found; calculated as total - net.")
    elif tax is not None and total is not None and net is None:
        fields["subtotal"], confidence["subtotal"] = round(total - tax, 2), 0.6
        warnings.append("Net amount was not found; calculated as total - tax.")
    elif net is not None and tax is not None and total is None:
        fields["total_amount"], confidence["total_amount"] = round(net + tax, 2), 0.6
        warnings.append("Total was not found; calculated as net + tax.")


def match_known_supplier(result: ExtractionResult, known_names: list[str], min_score: float = 88) -> str | None:
    """Compare the extracted supplier name with supplier master data (fuzzy).

    On a good match the canonical name is used and confidence is raised.
    Returns the matched name or None.
    """
    from rapidfuzz import fuzz, process

    name = result.fields.get("supplier_name")
    if not name or not known_names:
        return None
    text = result.raw_text.lower()
    # A known supplier whose exact name appears anywhere in the document is the strongest evidence.
    present = [k for k in known_names if len(k) > 3 and k.lower() in text
               and config.COMPANY_NAME.lower() != k.lower()]
    if present:
        best = max(present, key=len)
        result.fields["supplier_name"], result.confidence["supplier_name"] = best, 0.95
        return best
    match = process.extractOne(name, known_names, scorer=fuzz.token_sort_ratio)
    if match and match[1] >= min_score:
        result.fields["supplier_name"] = match[0]
        result.confidence["supplier_name"] = max(result.confidence["supplier_name"], 0.9)
        return match[0]
    return None


def extract_invoice(data: bytes) -> ExtractionResult:
    """Main entry point: PDF bytes in, fields + confidence out."""
    text, method = extract_text(data)
    result = parse_fields(text, method)
    if not any(result.fields.get(f) for f in ("invoice_number", "total_amount")):
        result.warnings.append("This does not look like an invoice: no invoice number or total found.")
    return result


def extract_invoice_file(path) -> ExtractionResult:
    with open(path, "rb") as handle:
        return extract_invoice(handle.read())
