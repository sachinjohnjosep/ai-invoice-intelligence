# Day 1 · Architecture, environment and first records

Goal for today: a working repository on your laptop **and** in Colab, every package installed, the database schema created, five synthetic invoices generated, and 16 passing tests.

---

## 1. The architecture in plain language

The system is a pipeline of small, independent modules. Each one does one job and can be tested alone.

| Layer | Module | Job | Week |
|---|---|---|---|
| Data | `src/data_generation.py` | Create realistic synthetic invoices with known anomalies | 1 |
| Data | `src/preprocessing.py` | Clean, validate, build features (scikit-learn pipeline) | 1-2 |
| Rules | `src/duplicate_detection.py` | Normalise invoice numbers and find potential duplicates | 1 |
| ML | `src/anomaly_detection.py` | Isolation Forest: "is this unusual?" (no labels used) | 2 |
| ML | `src/fraud_prediction.py` | Supervised classifiers trained on synthetic labels | 2 |
| Decision | `src/risk_scoring.py` | Combine all signals into a transparent 0-100 score + reasons | 2-3 |
| Input | `src/invoice_extraction.py` | PDF → text (PyMuPDF), scans → OCR (Tesseract), regex fields | 3 |
| Storage | `database/` | SQLite: invoices, features, scores, human reviews | 1, 3 |
| UI | `app/` | Streamlit dashboard and approval workflow | 3 |

Two design choices worth explaining in an interview:

1. **Labels live apart from features.** The synthetic "truth" columns (`duplicate_indicator`, `anomaly_indicator`, `anomaly_type`) sit in their own database table and are removed by `split_features_and_labels()` before any model sees the data. If a label (or something computed from it) leaks into the inputs, the model looks perfect in testing and is useless in reality.
2. **The model never has the last word.** Model scores go into `risk_assessments`; a human decision goes into `reviews`. Both are append-only, which gives an audit trail, something German finance teams (GoBD compliance) care about.

Small changes I made to your proposed structure, with reasons:

- `src/config.py`: one place for paths, the random seed and VAT rates.
- `database/schema.sql`: the SQL schema as a readable file instead of strings inside Python.
- `docs/`: day guides and the progress tracker. `reports/`: data quality report and evaluation charts later.
- `pytest.ini`: lets `pytest` import `src` and `database` without path hacks.

## 2. Development environment

| Where | Use it for |
|---|---|
| Laptop (VS Code or PyCharm + terminal) | Writing modules, tests, database, Streamlit app, Git |
| Google Colab | Notebooks: EDA, hyperparameter tuning, SHAP (heavier compute) |
| GitHub | The bridge: push from laptop, `git clone` in Colab |

Rule of thumb: **reusable logic goes in `src/`, notebooks only import and call it.** That keeps notebooks short and avoids copy-pasted code drifting apart.

Use **Python 3.11 or 3.12** locally (closest to Colab). Check with `python --version`.

---

## 3. Step 1: Create the project folder

Unzip `ai-invoice-intelligence.zip` where you keep your projects. Then create a virtual environment inside it.

macOS / Linux:
```bash
cd ai-invoice-intelligence
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):
```powershell
cd ai-invoice-intelligence
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```
If PowerShell blocks the script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and try again.

Your prompt should now start with `(.venv)`. **Why a venv?** Each project gets its own package versions, so this project can't break another one, and `requirements.txt` describes exactly what is needed.

## 4. Step 2: Install packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Tesseract is a separate program (pytesseract is only the Python wrapper). Install it now so Week 3 is not blocked:

| OS | Command |
|---|---|
| Windows | Installer from UB Mannheim: https://github.com/UB-Mannheim/tesseract/wiki (tick "German" under additional languages) |
| macOS | `brew install tesseract tesseract-lang` |
| Ubuntu | `sudo apt install tesseract-ocr tesseract-ocr-deu` |
| Colab | `!apt-get install -y -qq tesseract-ocr tesseract-ocr-deu` |

Verify:
```bash
python -c "import pandas, numpy, sklearn, faker, pymupdf, shap, streamlit, plotly, seaborn; print('All packages OK')"
tesseract --version
```
Expected: `All packages OK` and a line like `tesseract 5.x.x`. On Windows, if `tesseract` is not found, add `C:\Program Files\Tesseract-OCR` to your PATH and open a new terminal.

## 5. Step 3: Create the GitHub repository

1. On github.com → **New repository**, name `ai-invoice-intelligence`, **Public** (recruiters need to see it, and Colab can clone it without a token). Do **not** add a README, .gitignore or licence; we already have them.
2. In your project folder:

```bash
git init
git branch -M main
git add .
git commit -m "Day 1: project structure, database schema, synthetic invoice generator"
git remote add origin https://github.com/<your-username>/ai-invoice-intelligence.git
git push -u origin main
```

Check `git status` before committing: `.venv/`, `invoices.db` and the CSVs must **not** appear (`.gitignore` excludes them, because they can be regenerated from code with a fixed seed). Commit at least once per day with a message describing what changed; recruiters do read commit histories.

## 6. Step 4: Set up Google Colab

1. Go to https://colab.research.google.com → **File → Open notebook → GitHub** → paste your repo URL → open `notebooks/01_data_generation.ipynb`.
2. In the second cell replace `<your-username>`, then **Runtime → Run all**.

That cell clones the repo, installs `requirements.txt` and makes `src/` importable. Colab machines are temporary: anything not pushed to GitHub (or saved to Google Drive) is lost when the session ends. Workflow: edit code on the laptop → push → in Colab `!git pull`.

## 7. Step 5: The database schema

Run:
```bash
python -m database.database
```
Expected:
```
Database ready at .../ai-invoice-intelligence/database/invoices.db
Tables: extraction_results, ground_truth_labels, invoice_features, invoices, reviews, risk_assessments, suppliers
```

```
suppliers ──< invoices ──┬── invoice_features      (1:1, engineered features)
                         ├── ground_truth_labels   (1:1, synthetic only, evaluation only)
                         ├──< risk_assessments     (model + rule outputs, append-only)
                         ├──< reviews              (approve / reject / further_review)
                         └──< extraction_results   (PDF/OCR log, confidence, manual review flag)
```

What to notice in `database/schema.sql`:
- **CHECK constraints** reject impossible data at the door: negative amounts, unknown payment statuses, a risk score outside 0-100. Validation in Python is good; validation in the database as well is better.
- **Foreign keys** stop an invoice from pointing to a supplier that doesn't exist. SQLite has them off by default, so `get_connection()` switches them on.
- **Dates as ISO text (`YYYY-MM-DD`)**: SQLite has no date type, and ISO strings sort correctly.
- `risk_category` only allows `Normal invoice`, `Review required`, `High-risk invoice`. The word "fraud" cannot be stored as a system verdict; only a human `rejected` decision exists.
- `invoice_number_normalised` stays empty until Day 6.

## 8. Step 6: Generate the first five invoices

```bash
python -m src.data_generation --n-invoices 5 --n-suppliers 3 --output data/raw/first_five_invoices.csv
```

Expected output (supplier names can differ if your Faker version differs; ids, numbers, dates and amounts should match exactly):

```
   invoice_id supplier_id        supplier_name invoice_number invoice_date   due_date payment_status  invoice_amount  tax_amount  total_amount  payment_history  supplier_transaction_frequency  days_since_previous_invoice  duplicate_indicator  anomaly_indicator anomaly_type
0  INV-000001    SUP-0001               Dowerg      R20250485   2025-07-18 2025-08-17           paid          495.05       94.06        589.11              NaN                               0                          NaN                    0                  0         none
1  INV-000002    SUP-0001               Dowerg      R20260486   2026-01-08 2026-02-07           paid          415.60       78.96        494.56              1.0                               0                        174.0                    0                  0         none
2  INV-000003    SUP-0003  Hauffer AG & Co. KG   RE-2026-0446   2026-02-10 2026-04-11           paid          829.20      157.55        986.75              NaN                               0                          NaN                    0                  0         none
3  INV-000004    SUP-0001               Dowerg      R20260487   2026-02-11 2026-03-13           paid          675.46      128.34        803.80              1.0                               1                         34.0                    0                  0         none
4  INV-000005    SUP-0002         Weihmann GbR      INV000223   2026-05-19 2026-06-18           paid         1680.20      117.61       1797.81              NaN                               0                          NaN                    0                  0         none

Saved 5 invoices to data/raw/first_five_invoices.csv
```

How to read it, and the Data Science reasoning:

- **Supplier profiles.** Each supplier has a hidden category (IT services, catering, ...), a typical amount, VAT rate, payment terms and activity level. Invoices are sampled around that profile, so "unusual for *this* supplier" becomes something a model can learn. Weihmann GbR charges 7 % VAT (reduced rate, e.g. catering), the others 19 %.
- **Log-normal amounts.** Money is positive and right-skewed (many small invoices, few big ones). A normal distribution would produce negative invoices.
- **Pareto activity.** A few suppliers send most invoices, as in a real accounts-payable ledger.
- **Different invoice-number formats** (`R20250485`, `RE-2026-0446`, `INV000223`) are deliberate: the duplicate detector must normalise them on Day 6.
- **`NaN` is correct here.** A supplier's first invoice has no previous invoice, so `days_since_previous_invoice` and `payment_history` are missing. We handle that in preprocessing (Day 5) rather than invent a value now.
- **History features only look backwards.** Row 3 has `supplier_transaction_frequency = 1` because one earlier Dowerg invoice falls in its previous 90 days. Using later invoices would leak future information.
- **Fixed seed (42) and a fixed reference date** for payment status → the same dataset on every machine, every day.
- **All labels are 0 / `none`.** Anomaly scenarios are injected on Days 3-4.

Optional: load them into SQLite and read them back (labels are not returned by `load_invoices`, by design):
```bash
python -c "from src.data_generation import generate_invoices; from database.database import insert_invoice_dataset, load_invoices; insert_invoice_dataset(generate_invoices(5, 3)); print(load_invoices())"
```
Running it twice fails with `UNIQUE constraint failed: invoices.invoice_id`. That is the primary key doing its job. Delete `database/invoices.db` and run `python -m database.database` to start fresh.

## 9. Run the tests

```bash
pytest
```
Expected: `16 passed`. They check reproducibility, tax arithmetic, due dates, missing history, the label split, and that the database rejects bad statuses, negative amounts and unknown suppliers.

---

## Day 1 done when all of these are true

- [ ] `(.venv)` active, `All packages OK` printed, `tesseract --version` works
- [ ] Repo pushed to GitHub, no `.venv` or `.db` files in it
- [ ] Notebook 01 runs top to bottom in Colab
- [ ] `python -m database.database` lists 7 tables
- [ ] Five invoices printed, matching the expected output
- [ ] `pytest` → 16 passed

Send me your GitHub link (or any error message in full) and we move to Day 2.
