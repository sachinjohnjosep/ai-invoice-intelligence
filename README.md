# AI Invoice Intelligence and Fraud Detection

A decision-support system for accounts-payable teams. It reads invoices from PDFs (including scans), checks them, gives each one a transparent 0-100 risk score with reasons in plain language, and routes suspicious invoices to a human reviewer who approves, rejects or escalates them.

**Live demo:** https://ai-invoice-intelligence-aypyyhba4mfymqjnj4bugt.streamlit.app (it may take a minute to wake up if nobody has used it recently)

> **All data in this repository is synthetic.** The system flags *invoices that need a human look*; it never declares an invoice fraudulent. The risk score is a prioritisation score, not a calibrated probability.

![Overview page](docs/images/overview.png)

## Contents
[Business problem](#business-problem) · [Architecture](#architecture) · [Technologies](#technologies) · [Dataset](#dataset) · [Data processing](#data-processing) · [Methodology](#machine-learning-methodology) · [Results](#model-evaluation) · [Risk score](#risk-score) · [Explainability](#explainability) · [PDF extraction](#pdf-and-ocr-extraction) · [Dashboard](#dashboard) · [Installation](#installation-windows) · [How to run](#how-to-run) · [Limitations](#limitations) · [Future work](#future-improvements)

## Business problem
Accounts-payable teams handle thousands of invoices a month. Duplicate payments, inflated amounts, wrong VAT and suppliers that suddenly behave differently cost money, but they are rare (here 5 %) and easy to miss by hand. Checking every invoice in detail is too expensive.

The goal is to **shrink the pile a person has to check**: find the few invoices that look wrong, say *why* they look wrong, and record what the reviewer decided. On the held-out test quarter, the risk score sends **4.9 % of invoices** to review and that small queue contains **96.6 % of the anomalies** (precision 97.7 %).

### Vocabulary used everywhere in the app
| Label | Meaning |
|---|---|
| Normal invoice | Risk score below the review threshold |
| Potential duplicate | Matches another invoice of the same supplier on normalised number, amount or date |
| Unusual transaction | Statistically unusual for this supplier (an anomaly, **not** confirmed fraud) |
| Review required | Risk score between the review and high-risk thresholds (default 30-59) |
| High-risk invoice | Risk score at or above the high-risk threshold (default 60-100) |

## Architecture
```
PDF upload ──► extraction (PyMuPDF text layer, Tesseract OCR for scans)
                   │  confidence per field, manual correction form
                   ▼
Synthetic generator ──► cleaning + validation ──► leakage-safe features
                                                   │
                                                   ▼
                                SQLite (suppliers, invoices, features,
                                risk_assessments, reviews, extractions)
                                                   │
          ┌───────────────────────┬────────────────┴───────────┐
          ▼                       ▼                            ▼
  duplicate rules (5)     Isolation Forest            Random Forest classifier
          └───────────────────────┴────────────┬───────────────┘
                                               ▼
                         transparent risk score 0-100 + reasons + SHAP
                                               ▼
                 Streamlit dashboard ──► approve / reject / further review
                                               ▼
                                      audit trail in SQLite
```

| Folder | Content |
|---|---|
| `src/` | data generation, anomaly injection, preprocessing, duplicate detection, models, risk scoring, SHAP, PDF extraction, end-to-end pipeline |
| `database/` | SQLite schema and data-access functions |
| `app/` | Streamlit dashboard (5 pages) |
| `notebooks/` | 6 executed notebooks: generation, EDA, duplicates, anomaly detection, training, evaluation |
| `models/` | trained models (`best_model.joblib`, `isolation_forest.joblib`) |
| `reports/` | metrics (`model_results.json`), figures, data quality report |
| `tests/` | 207 pytest tests |
| `docs/` | data dictionary, anomaly scenarios, findings, deployment guide |

## Technologies
Python 3.13 · Pandas · NumPy · Faker · scikit-learn · SHAP · PyMuPDF · Tesseract OCR (pytesseract) · RapidFuzz · SQLite · Streamlit · Plotly · Matplotlib · Seaborn · Pytest · Git/GitHub

## Dataset
**10,000 synthetic invoices** from 150 German suppliers, January 2025 to June 2026, total value €29.7 M. Generated with Faker (`de_DE`) and a fixed seed (42), so every run gives the same data.

Realism built in:
- EUR, German VAT rates 19 % and 7 % per supplier category, payment terms of 14, 30 or 60 days.
- Invoices only on working days (no weekends or German public holidays), monthly seasonality, a month-end peak and 10 % yearly growth.
- Each supplier has its own amount level, invoice rhythm, invoice-number format and payment behaviour.

**500 invoices (5 %) are controlled anomalies** in seven scenarios ([details](docs/anomaly_scenarios.md)):

| Scenario | Count | What it looks like |
|---|---|---|
| Duplicate submission | 150 | same invoice sent again, number re-typed (`RE-2026-114` vs `RE 2026/114`), sometimes a slightly different amount |
| Inflated amount | 75 | 4-10 × the supplier's usual amount |
| Incorrect tax | 60 | wrong VAT rate, VAT on the gross amount, or total ≠ net + VAT |
| Unusual frequency | 60 (10 bursts of 6) | a normally quiet supplier sends 6 invoices in about 10 days |
| Inconsistent supplier behaviour | 55 | new number format, the other VAT rate and a different price level at once |
| Repeated invoice | 50 | same amount re-billed 3-30 days later with a new number |
| Unusual submission pattern | 50 | weekend / holiday date, amount rounded to 100 or 1,000 |

Anomalies are injected *before* invoice numbers are assigned, so the number itself does not reveal the label (an early version leaked it). Labels live only in the `ground_truth_labels` table and are used for evaluation, never as features. Column definitions: [data dictionary](docs/data_dictionary.md).

## Data processing
`src/preprocessing.py`
1. **Cleaning:** amounts in German or English format (`1.234,56 €`, `1,234.56`), several date formats, supplier names standardised.
2. **Validation:** missing fields, negative amounts, total ≠ net + VAT, VAT rate not 7 %/19 %, due date before invoice date. 99.5 % of invoices pass ([report](reports/data_quality_report.md)).
3. **Features (20 numeric + payment status):** amount compared with the supplier's median, VAT deviation, VAT rate change, number-format change, weekend/holiday, round amount, 14-day burst ratio, days since previous invoice, duplicate score and more. **Every supplier-history feature uses only that supplier's earlier invoices**, so no information from the future leaks in.
4. **Preprocessor:** scikit-learn `ColumnTransformer` (median imputation with missing indicators, scaling where needed, one-hot encoding), fitted on training data only.

### Duplicate detection
`src/duplicate_detection.py` normalises invoice numbers (`RE-2026-114`, `RE 2026/114`, `re2026114` → `RE2026114`) and compares invoices **within the same supplier** with five rules, from strongest to weakest: exact duplicate, same number + similar amount, same number + different amount, number one edit away + same amount, same amount within 30 days. The rules found **all 150 duplicate submissions with no false alarms** at high strength ([findings](docs/findings_duplicate_detection.md)). The match strength becomes the `duplicate_score` feature.

## Machine learning methodology
- **Time-based split** (like real use: train on the past, judge on the future)
  - train: 2025 (6,504 invoices, 325 anomalies)
  - validation: Q1 2026 (1,739 invoices, 88 anomalies), used to choose models and thresholds
  - test: Q2 2026 (1,757 invoices, 87 anomalies), **touched once at the end**
- **Unsupervised:** Isolation Forest, needs no labels. 64 configurations tried (contamination × trees × feature set × scaling), chosen on validation PR-AUC.
- **Supervised:** Logistic Regression, Decision Tree and Random Forest with `class_weight="balanced"`, tuned with `GridSearchCV` + `TimeSeriesSplit(4)` on PR-AUC (average precision), which suits a 5 % positive class better than accuracy.
- **Decision threshold** chosen on validation (best F1), then the model is refit on train + validation and evaluated once on test.

## Model evaluation
Results on the **untouched test quarter** (87 anomalies among 1,757 invoices). Reproduced by `python -m src.pipeline --retrain`.

| Model | Validation PR-AUC | Test PR-AUC | Precision | Recall | F1 | False positives | Missed anomalies |
|---|---|---|---|---|---|---|---|
| **Random Forest** (chosen) | 0.984 | **0.990** | **1.000** | **0.943** | **0.970** | 0 | 5 |
| Decision Tree | 0.945 | 0.943 | 0.988 | 0.931 | 0.959 | 1 | 6 |
| Logistic Regression | 0.950 | 0.975 | 0.952 | 0.920 | 0.936 | 4 | 7 |
| Isolation Forest (no labels) | 0.542 | 0.382 | 0.276 | 0.736 | 0.401 | 168 | 23 |

Random Forest settings: 400 trees, max depth 12, threshold 0.575.

![Precision-recall curves](reports/figures/pr_curves.png)

**Recall per scenario (Random Forest, test):** 100 % for duplicates, repeated invoices, inflated amounts, unusual submission and inconsistent suppliers; 92 % for incorrect tax; **33 % for unusual frequency**. Frequency bursts are the hard case: a single invoice inside a burst looks normal, and the pattern only shows across several invoices.

![Recall by scenario](reports/figures/recall_by_scenario.png)

**Why such high scores?** The anomalies were injected by rules I wrote, so the features were designed with the scenarios in mind. Real invoice fraud is more varied and labels are scarce. The numbers show that the pipeline works end to end without leakage; they are **not** an estimate of performance on real company data. The Isolation Forest result (high recall, many false alarms) is closer to what to expect without labels.

## Risk score
`src/risk_scoring.py`. A points system that a reviewer can read and an auditor can check, instead of an opaque model output. Points add up and are capped at 100. All points and thresholds live in `RiskConfig` and can be changed.

| Indicator | Points |
|---|---|
| Potential duplicate (high / medium / low strength) | 45 / 30 / 15 |
| Amount ≥ 3 × / ≥ 2 × the supplier's median | 25 / 10 |
| Total ≠ net + VAT, or VAT rate not 7 %/19 % | 30 |
| VAT rate differs from the supplier's usual rate | 15 |
| Invoice-number format differs from the supplier's usual format | 15 |
| Frequency spike (14-day count ≥ 4 × normal, at least 3 invoices) | 20 |
| Weekend or public holiday | 10 |
| Round amount | 5 |
| Isolation Forest flags it as unusual | 10 |
| Random Forest flags it for review | 25 |

Categories: 0-29 Normal invoice, 30-59 Review required, 60-100 High-risk invoice.

| Threshold (test quarter) | Invoices to review | Share | Precision | Recall |
|---|---|---|---|---|
| 30 (review) | 86 | 4.9 % | 0.977 | 0.966 |
| 60 (high risk) | 59 | 3.4 % | 1.000 | 0.678 |

Across all 10,000 invoices: 9,507 Normal, 185 Review required, 308 High-risk.

![Risk thresholds](reports/figures/risk_thresholds.png)

## Explainability
- **Reasons in words** from the risk score, e.g. *"Potential duplicate (high match). Same invoice number as INV-004512 (RE-2026-114), amount differs by 0.8%, 6 days apart."* or *"Net amount €12,400.00 is 6.2x this supplier's usual amount (median of earlier invoices €2,000.00)"*.
- **SHAP** (`TreeExplainer`) for the Random Forest: global importance and a per-invoice chart with sentences such as *"Duplicate match strength (0 none, 3 high) (value 3) raised the review score."*

Most important features (mean |SHAP|): duplicate score, amount vs supplier median, VAT rate changed, number format changed, round amount.

![SHAP importance](reports/figures/shap_importance.png)

## PDF and OCR extraction
`src/invoice_extraction.py`
- Reads the PDF text layer with PyMuPDF. If a page has almost no text (a scan), it runs **Tesseract OCR** (German + English).
- Finds invoice number, dates, supplier, net, VAT and total with German and English labels (`Rechnungsnummer`, `Invoice No.`, `Nettobetrag`, `MwSt.` ...).
- Gives every field a **confidence score**; amounts are cross-checked (net + VAT = total), and the supplier is fuzzy-matched against known suppliers.
- Low-confidence or missing fields are marked for **manual correction** in the app before saving. Empty, broken, password-protected and non-PDF files give a clear error.
- `data/sample_invoices/` holds 7 test PDFs in three layouts, including a scanned one and a re-sent copy of a real dataset invoice. All 7 are extracted correctly in the tests.

## Dashboard
`streamlit run app/dashboard.py`

| Page | What it does |
|---|---|
| Overview | KPIs, invoices per category, monthly volume, top risk suppliers |
| Invoice Management | search and filter, invoice details, **PDF upload → extraction → correction → scoring** |
| Risk Analysis | risk distribution, reasons, SHAP chart for any invoice |
| Model Performance | test metrics, confusion matrices, PR curves, Isolation Forest experiments |
| Approval Management | review queue, approve / reject / further review with comment, audit trail |

| Risk analysis | PDF upload |
|---|---|
| ![Risk analysis](docs/images/risk_analysis.png) | ![PDF upload](docs/images/pdf_upload.png) |
| **Model performance** | **Approval management** |
| ![Model performance](docs/images/model_performance.png) | ![Approval](docs/images/approval.png) |

Reviewer actions need an access code (demo: `review2026`; set `REVIEW_ACCESS_CODE` or the Streamlit secret `review_access_code` to change it). This is a demo gate, not real authentication.

## Installation (Windows)
You need Python 3.11 or newer and Git. Open **cmd** and run one command at a time.

```
git clone https://github.com/sachinjohnjosep/ai-invoice-intelligence.git
```
```
cd ai-invoice-intelligence
```
```
python -m venv .venv
```
```
.venv\Scripts\activate
```
```
pip install -r requirements.txt
```

**Tesseract OCR** (only needed for scanned PDFs; text PDFs work without it): install it from the [UB Mannheim build](https://github.com/UB-Mannheim/tesseract/wiki), tick *German* under additional languages, and add `C:\Program Files\Tesseract-OCR` to your PATH. Check with:
```
tesseract --version
```

On macOS / Linux use `source .venv/bin/activate`, and `brew install tesseract tesseract-lang` or `sudo apt install tesseract-ocr tesseract-ocr-deu`.

## How to run
Build everything (data, database, features, scores, figures). Uses the trained models in `models/`:
```
python -m src.pipeline
```
Retrain all models from scratch (takes a few minutes):
```
python -m src.pipeline --retrain
```
Run the tests (207 tests):
```
pytest
```
Start the dashboard (opens http://localhost:8501):
```
streamlit run app/dashboard.py
```
The dashboard also builds the database by itself on first start if it is missing. Notebooks in `notebooks/` are executed with outputs and can be opened in Jupyter or Colab.

**Deployment:** the app runs on Streamlit Community Cloud ([live demo](https://ai-invoice-intelligence-aypyyhba4mfymqjnj4bugt.streamlit.app)); `packages.txt` installs Tesseract. See [docs/deployment.md](docs/deployment.md).

## Limitations
- **Synthetic data.** Anomalies follow rules I designed, so the models learn those rules. Scores on real invoices would be lower, and real fraud adapts.
- **Labels.** Real accounts-payable teams rarely have reliable fraud labels. Without them, only the duplicate rules, the Isolation Forest and the rule points of the risk score are usable; the supervised part would need reviewer decisions as labels over time.
- **Frequency bursts** are detected poorly per invoice (33 % recall). They need a supplier-level view.
- **The risk score is not a probability.** It ranks invoices for review; 80 does not mean "80 % fraud".
- **OCR** is tuned to the sample layouts; unusual layouts, handwriting or poor scans need manual correction.
- **SQLite and a shared access code** are fine for a demo, not for several users at once or real access control.

## Future improvements
- Learn from reviewer decisions (active learning) and monitor drift over time.
- Supplier-level burst detection and a supplier risk profile.
- Calibrated probabilities (e.g. isotonic calibration) if a probability is ever needed.
- Layout-aware extraction (e.g. a document-understanding model) for unknown invoice layouts.
- FastAPI service, PostgreSQL and Docker for a multi-user setup; proper login (SSO).

## Responsible use
This tool supports human reviewers. It does not prove fraud, and no invoice should be rejected or a supplier accused based on the score alone.
