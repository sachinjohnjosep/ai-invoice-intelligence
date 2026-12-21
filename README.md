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
python -m src.data_generation                                  # 10,000 synthetic invoices -> data/raw/invoices.csv
python -m database.database --from-csv data/raw/invoices.csv   # load them into SQLite
python -m src.preprocessing                                    # clean, validate, features + data quality report
pytest
```

## Progress
See [docs/progress.md](docs/progress.md). Column definitions: [docs/data_dictionary.md](docs/data_dictionary.md).

## Dataset
10,000 synthetic invoices from 150 German suppliers (2025-01 to 2026-06, EUR, 19 %/7 % VAT), with seasonality and realistic supplier behaviour. 500 invoices (5 %) are controlled anomalies in seven scenarios. See [data dictionary](docs/data_dictionary.md) and [anomaly scenarios](docs/anomaly_scenarios.md).

## Duplicate detection
Invoice numbers are normalised (`RE-2026-114`, `RE 2026/114`, `re2026114` → `RE2026114`) and compared within the same supplier using five rules of decreasing strength. High-strength rules found all 150 injected duplicate submissions with no false alarms on this synthetic data ([findings](docs/findings_duplicate_detection.md)).

## Sections still to be written
ML methodology · Model evaluation (real results only) · Screenshots · Limitations
