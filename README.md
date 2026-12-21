# AI Invoice Intelligence and Fraud Detection

> Work in progress: portfolio project, built over four weeks.
> **All data in this repository is synthetic.** The system flags *anomalies for human review*; it never declares an invoice fraudulent.

## Business problem
Accounts-payable teams process thousands of invoices. Duplicate payments, inflated amounts and incorrect VAT cost money but are hard to spot manually. This project builds a decision-support tool that extracts invoice data from PDFs, scores each invoice for risk, explains why, and routes suspicious ones to a human reviewer.

## Risk vocabulary
| Label | Meaning |
|---|---|
| Normal invoice | No indicators triggered |
| Potential duplicate | Matches another invoice on normalised number / supplier / amount |
| Unusual transaction | Statistically unusual for this supplier (anomaly, **not** confirmed fraud) |
| Review required | Combined risk score above the review threshold |
| High-risk invoice | Combined risk score above the high-priority threshold |

## Architecture
```
PDF upload ─► extraction (PyMuPDF / Tesseract OCR) ─► validation ─┐
Synthetic generator ─► preprocessing ─────────────────────────────┤
                                                                  ▼
                                    SQLite (invoices, features, reviews)
                                                                  ▼
          duplicate detection + Isolation Forest + supervised model
                                                                  ▼
                        transparent risk score (0-100) + explanations
                                                                  ▼
                     Streamlit dashboard ─► human approve / reject / review
```

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m database.database --reset   # build the SQLite database with 1,000 generated invoices
python -m src.data_generation --n-invoices 5 --n-suppliers 3 --output data/raw/first_five_invoices.csv
pytest
```

## Progress
See [docs/progress.md](docs/progress.md). Column definitions: [docs/data_dictionary.md](docs/data_dictionary.md).

## Sections still to be written
Dataset description · Data processing · ML methodology · Model evaluation (real results only) · Screenshots · Limitations
