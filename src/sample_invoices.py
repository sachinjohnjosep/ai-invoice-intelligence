"""Create a small set of synthetic PDF invoices for testing the extraction.

Layouts differ on purpose (German / English labels, label order, number
formats, a missing due date, a scanned image without a text layer), because
real invoices never follow one template.

    python -m src.sample_invoices      # writes data/sample_invoices/*.pdf + expected.json

If the synthetic dataset exists, some samples reuse real suppliers from it,
and one is a re-typed copy of an existing invoice, so uploading it in the
dashboard demonstrates duplicate detection.
"""
from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


@dataclass
class InvoiceSpec:
    file_name: str
    layout: str                 # "de_standard", "en_modern", "de_compact"
    supplier_name: str
    supplier_address: str
    invoice_number: str
    invoice_date: str           # ISO
    due_date: str | None
    subtotal: float
    vat_rate: float
    tax_amount: float | None = None   # None = calculated correctly
    scanned: bool = False
    note: str = ""

    @property
    def tax(self) -> float:
        return self.tax_amount if self.tax_amount is not None else round(self.subtotal * self.vat_rate, 2)

    @property
    def total(self) -> float:
        return round(self.subtotal + self.tax, 2)


def _de(amount: float) -> str:
    """German number format: 1.234,56"""
    return f"{amount:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _de_date(iso: str) -> str:
    return pd.Timestamp(iso).strftime("%d.%m.%Y")


def _lines(spec: InvoiceSpec) -> list[tuple[float, float, str, float]]:
    """(x, y, text, fontsize) for each line of the chosen layout."""
    rate = f"{spec.vat_rate * 100:.0f}"
    buyer = [config.COMPANY_NAME, *config.COMPANY_ADDRESS.split(", ")]
    if spec.layout == "de_standard":
        rows = [(50, 60, spec.supplier_name, 16), (50, 80, spec.supplier_address, 9),
                (50, 130, "Rechnung an:", 9), *[(50, 145 + 13 * i, t, 10) for i, t in enumerate(buyer)],
                (50, 230, "RECHNUNG", 18),
                (50, 260, f"Rechnungsnummer: {spec.invoice_number}", 10),
                (50, 275, f"Rechnungsdatum: {_de_date(spec.invoice_date)}", 10)]
        if spec.due_date:
            rows.append((50, 290, f"Zahlbar bis: {_de_date(spec.due_date)}", 10))
        rows += [(50, 340, "Pos.  Beschreibung                       Menge      Betrag", 10),
                 (50, 358, f"1     Leistungen laut Vereinbarung       1          {_de(spec.subtotal)} €", 10),
                 (300, 420, f"Nettobetrag:        {_de(spec.subtotal)} €", 10),
                 (300, 436, f"MwSt. {rate} %:          {_de(spec.tax)} €", 10),
                 (300, 456, f"Gesamtbetrag:       {_de(spec.total)} €", 11),
                 (50, 760, f"{spec.supplier_name} · {spec.supplier_address} · USt-IdNr. DE123456789", 7)]
    elif spec.layout == "en_modern":
        rows = [(50, 60, "INVOICE", 22), (400, 60, spec.supplier_name, 11), (400, 75, spec.supplier_address, 8),
                (50, 120, f"Invoice No.: {spec.invoice_number}", 10),
                (50, 135, f"Invoice date: {pd.Timestamp(spec.invoice_date):%B %d, %Y}", 10)]
        if spec.due_date:
            rows.append((50, 150, f"Payment due: {pd.Timestamp(spec.due_date):%B %d, %Y}", 10))
        rows += [(50, 190, "Bill to:", 9), *[(50, 205 + 13 * i, t, 10) for i, t in enumerate(buyer)],
                 (50, 300, "Description                                   Amount (EUR)", 10),
                 (50, 318, f"Consulting services                           {spec.subtotal:,.2f}", 10),
                 (320, 380, f"Subtotal: EUR {spec.subtotal:,.2f}", 10),
                 (320, 396, f"VAT ({rate}%): EUR {spec.tax:,.2f}", 10),
                 (320, 414, f"Total due: EUR {spec.total:,.2f}", 11)]
    else:  # de_compact: labels on their own line, values below
        rows = [(50, 60, spec.supplier_name, 13), (50, 76, spec.supplier_address, 8),
                (50, 120, "Kunde", 8), *[(50, 133 + 12 * i, t, 9) for i, t in enumerate(buyer)],
                (350, 120, "Rechnungs-Nr.", 8), (350, 132, spec.invoice_number, 10),
                (350, 152, "Datum", 8), (350, 164, _de_date(spec.invoice_date), 10)]
        if spec.due_date:
            rows += [(350, 184, "Fällig am", 8), (350, 196, _de_date(spec.due_date), 10)]
        rows += [(50, 260, "Artikel / Leistung                Summe", 9),
                 (50, 276, f"Lieferung Material               {_de(spec.subtotal)}", 9),
                 (300, 330, f"Summe netto {_de(spec.subtotal)} EUR", 9),
                 (300, 344, f"USt {rate}% {_de(spec.tax)} EUR", 9),
                 (300, 362, f"Rechnungsbetrag {_de(spec.total)} EUR", 10)]
    return rows


def render_pdf(spec: InvoiceSpec) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)  # A4
    for x, y, text, size in _lines(spec):
        page.insert_text((x, y), text, fontsize=size, fontname="helv")
    data = doc.tobytes()
    return _as_scan(data) if spec.scanned else data


def _as_scan(pdf_bytes: bytes) -> bytes:
    """Image-only PDF: slight rotation and noise, like a document scanner."""
    import pymupdf
    from PIL import Image, ImageFilter

    src = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pix = src[0].get_pixmap(dpi=250)
    image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
    image = image.rotate(0.6, expand=False, fillcolor=255).filter(ImageFilter.GaussianBlur(0.4))
    noise = np.random.default_rng(config.RANDOM_SEED).normal(0, 6, (image.height, image.width))
    image = Image.fromarray(np.clip(np.asarray(image, dtype=float) + noise, 0, 255).astype("uint8"))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)   # scanners produce JPEG-compressed images
    out = pymupdf.open()
    page = out.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=buffer.getvalue())
    return out.tobytes()


def default_specs() -> list[InvoiceSpec]:
    """Seven samples. Real suppliers and one real invoice are reused if the dataset exists."""
    suppliers = [("Schneider Bürotechnik GmbH", "Lindenallee 4, 50667 Köln"),
                 ("Bergmann IT-Services AG", "Rosenweg 18, 80331 München"),
                 ("Krüger Logistik KG", "Am Hafen 7, 28195 Bremen")]
    duplicate_source = None
    csv = config.RAW_DATA_DIR / "invoices.csv"
    if csv.exists():
        data = pd.read_csv(csv, dtype={"invoice_number": str})
        normal = data[(data["anomaly_indicator"] == 0)]
        names = normal["supplier_name"].value_counts().index[:3]
        suppliers = [(n, a) for n, (_, a) in zip(names, suppliers)]
        duplicate_source = normal[normal["supplier_name"] == names[0]].sort_values("invoice_date").iloc[-1]

    (s1, a1), (s2, a2), (s3, a3) = suppliers
    specs = [
        InvoiceSpec("01_de_standard.pdf", "de_standard", s1, a1, "RE-2026-0901", "2026-06-15", "2026-07-15",
                    1240.50, 0.19, note="German layout, everything correct"),
        InvoiceSpec("02_en_modern.pdf", "en_modern", s2, a2, "INV-77812", "2026-06-18", "2026-07-18",
                    8350.00, 0.19, note="English layout, month names"),
        InvoiceSpec("03_de_compact.pdf", "de_compact", s3, a3, "2026/00431", "2026-06-22", "2026-07-06",
                    12480.75, 0.07, note="Labels above values, reduced VAT, thousands separator"),
        InvoiceSpec("04_missing_due_date.pdf", "de_standard", s1, a1, "RE-2026-0902", "2026-06-24", None,
                    389.90, 0.19, note="No due date (optional field missing)"),
        InvoiceSpec("05_wrong_vat.pdf", "de_standard", s2, a2, "RE-2026-0555", "2026-06-25", "2026-07-25",
                    2000.00, 0.19, tax_amount=320.00, note="VAT 16 % instead of 19 %: should be flagged"),
        InvoiceSpec("06_scanned.pdf", "de_standard", s3, a3, "RG 2026 118", "2026-06-26", "2026-07-26",
                    945.20, 0.19, scanned=True, note="Image-only PDF: needs OCR"),
    ]
    if duplicate_source is not None:
        number = str(duplicate_source["invoice_number"])
        specs.append(InvoiceSpec(
            "07_possible_duplicate.pdf", "de_compact", s1, a1, number.lower().replace("-", " "),
            pd.Timestamp(duplicate_source["invoice_date"]).strftime("%Y-%m-%d"),
            pd.Timestamp(duplicate_source["due_date"]).strftime("%Y-%m-%d"),
            float(duplicate_source["invoice_amount"]), 0.0, tax_amount=float(duplicate_source["tax_amount"]),
            note=f"Re-typed copy of {duplicate_source['invoice_id']}: should be a potential duplicate"))
    return specs


def write_samples(directory: Path = config.SAMPLE_INVOICES_DIR, specs: list[InvoiceSpec] | None = None) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    specs = specs or default_specs()
    paths, expected = [], {}
    for spec in specs:
        path = directory / spec.file_name
        path.write_bytes(render_pdf(spec))
        paths.append(path)
        expected[spec.file_name] = {**asdict(spec), "tax_amount": spec.tax, "total_amount": spec.total}
    (directory / "expected.json").write_text(json.dumps(expected, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths


if __name__ == "__main__":
    for p in write_samples():
        print("wrote", p)
