# Progress tracker

| Day | Task | Status |
|---|---|---|
| 1 | Environment, repo, Colab, packages, DB schema, first 5 records | done (Tesseract + Colab to confirm on your laptop) |
| 2 | Database layer: search, approval workflow, rebuild command, data dictionary | done |
| 3 | Generate 10,000 records (seasonality, CSV, DB load, sanity charts) | done |
| 4 | Inject 7 anomaly scenarios (500 invoices, 5 %), documented | done |
| 5 | Cleaning, validation, leakage-safe features, sklearn preprocessor, data quality report | done |
| 6 | Invoice-number normalisation, 5 duplicate rules with reasons | done |
| 7 | Duplicate tests, notebook 03, findings | done |
| 8-9 | EDA notebook with business insights (notebook 02) | done |
| 10-11 | Isolation Forest + 64-configuration experiment grid (notebook 04) | done |
| 12-13 | Logistic Regression, Decision Tree, Random Forest with time-based CV and tuning (notebook 05) | done |
| 14 | Evaluation on the untouched test quarter, error analysis (notebook 06) | done |
| 15-16 | Transparent 0-100 risk score with configurable thresholds | done |
| 17 | SHAP global + per-invoice explanations in plain language | done |
| 18-19 | PDF text + Tesseract OCR extraction, confidence scores, manual correction, 7 sample PDFs | done |
| 20-21 | Streamlit dashboard (5 pages), approval workflow, audit trail | done |
| 22-24 | End-to-end pipeline command, error handling, app smoke tests | done |
| 25-27 | README with real results and screenshots, deployment guide | done |
| 28 | Deploy to Streamlit Community Cloud | done: https://ai-invoice-intelligence-aypyyhba4mfymqjnj4bugt.streamlit.app |

**Status:** 207 automated tests pass. Everything is reproducible with one command (`python -m src.pipeline`).
