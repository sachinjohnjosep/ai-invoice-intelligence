# Days 3-7 · Dataset, anomalies, cleaning and duplicate detection (Week 1 complete)

This covers the rest of Week 1 in one go. Run the commands below one at a time in the Command Prompt, from your project folder, with `(.venv)` active. Every command shows the output you should see.

---

## Run it

### 1. Get the code
```
git pull
```

### 2. Make sure all packages are installed
```
pip install -r requirements.txt
```

### 3. Generate the 10,000-invoice dataset
```
python -m src.data_generation
```
Expected at the end:
```
Invoices:          10,000
Suppliers:         150 (top 10 send 24% of invoices)
Date range:        2025-01-01 to 2026-06-30
Total value:       29,721,144.63 EUR
Gross amount:      median 1,693.65 | 95th pct 9,581.51 | max 103,976.36
VAT rates:         19%: 70.0% | 7%: 29.8% | 23%: 0.1% | 16%: 0.1%
Payment status:    paid: 94.8% | pending: 3.1% | overdue: 2.1%
Missing values:    payment_history 153, days_since_previous_invoice 150
Anomalies:         500 labelled (5.0%), of which 150 duplicate submissions
  - duplicate_submission              150
  - inflated_amount                    75
  - incorrect_tax                      60
  - unusual_frequency                  60
  - inconsistent_supplier_behaviour    55
  - unusual_submission_pattern         50
  - repeated_invoice                   50
```

### 4. Load it into the database
```
python -m database.database --from-csv data/raw/invoices.csv
```
Expected: `invoices 10,000 rows`, `suppliers 150 rows`.

### 5. Clean, validate, build features, write the data quality report
```
python -m src.preprocessing
```
Expected:
```
Prepared 10,000 invoices with 17 numeric features -> ...\data\processed\invoices_prepared.csv
Invoices passing all validation checks: 99.5%
Potential duplicate pairs: 202
Data quality report -> ...\reports\data_quality_report.md
```
Open `reports\data_quality_report.md` in VS Code (Ctrl+Shift+V shows it formatted).

### 6. Run all tests
```
pytest
```
Expected: `134 passed` (takes ~10-20 seconds; some tests generate the full dataset).

### 7. Notebooks
Open in VS Code or Jupyter and **Run All**, or in Colab (File → Open notebook → GitHub → your repo):
- `notebooks/01_data_generation.ipynb`: dataset charts + one example of each anomaly
- `notebooks/03_duplicate_detection.ipynb`: how well the duplicate rules work

---

## What was built, day by day

### Day 3 · Full dataset (`src/data_generation.py`, `src/config.py`)
- Invoice dates follow **seasonality** (December busiest, August quietest), a **month-end billing peak** and **10 %/year growth**, on working days only (no weekends or German public holidays).
- **Why:** if every month looked the same, a model would never have to learn that 40 invoices in December is normal. Real data has rhythms; the detectors must cope with them.

### Day 4 · Seven anomaly scenarios (`src/anomaly_injection.py`, `docs/anomaly_scenarios.md`)
500 invoices (5 %): duplicates, inflated amounts, repeated invoices, frequency bursts, wrong tax, weekend/holiday round amounts, and invoices that don't match the supplier's usual style. The doc explains how each is generated and which feature should catch it.

**A leakage trap we avoided.** The first version gave injected invoices numbers like `RG 2025 9000`. A model would learn "number above 9000 = anomaly", a pattern that exists only because of how we generated the data. Now injected invoices are created *before* numbering, so they get normal sequence numbers. Interviewers love this kind of example: it shows you think about *how* a model could cheat.

### Day 5 · Preprocessing (`src/preprocessing.py`)
Three steps, used for the CSV now and for PDF uploads in Week 3:
1. **`clean_invoices`**: German amounts (`1.234,56 €` → 1234.56), German dates (`10.02.2026`), supplier name cleanup (`muster  gmbh` → `muster GmbH`), whitespace.
2. **`validate_invoices`**: missing fields, non-positive amounts, VAT not 7 %/19 %, total ≠ net + tax, due date before invoice date. Problems are *flagged*, never silently dropped.
3. **`build_features`**: 17 features such as `amount_vs_supplier_median`, `vat_rate_changed`, `number_format_changed`, `is_weekend`, `frequency_vs_supplier_norm` (full list in `docs/data_dictionary.md`).

Plus **`build_preprocessor()`**, a scikit-learn `ColumnTransformer` (median imputation with missing-value indicators, scaling, one-hot encoding). It is *fitted on the training data only* in Week 2, so test data never influences the medians or scaling.

**Leakage rule, tested:** every supplier-history feature uses only *earlier* invoices. `test_future_invoices_do_not_change_past_features` proves it: features for the first half of the data are identical whether or not the second half exists.

**Finding from the report:** the validation checks catch 47 of the 60 incorrect-tax invoices. The other 13 use a *valid* German rate, just the wrong one for that supplier (7 % instead of 19 %). Only the `vat_rate_changed` feature, which compares with the supplier's history, can see those. That's the argument for ML on top of rules.

### Day 6 · Duplicate detection (`src/duplicate_detection.py`)
- `normalise_invoice_number`: `RE-2026-114`, `RE 2026/114`, `re2026114` → `RE2026114`.
- Five rules, always within the **same supplier**, each with a strength and a plain-language reason:

| Rule | Strength |
|---|---|
| exact_duplicate (same number, amount, date) | high |
| same_number_similar_amount (≤ 2 % difference) | high |
| same_number_different_amount | medium |
| similar_number_same_amount (1 character different) | medium |
| same_amount_short_interval (≤ 30 days) | low |

- `flag_potential_duplicates` flags the *later* invoice and records which earlier invoice it matches.

### Day 7 · Tests and findings (`tests/test_duplicates.py`, notebook 03, `docs/findings_duplicate_detection.md`)
All five test cases from your brief are covered, plus edge cases (missing numbers, leading zeros, empty input). Results:
- High-strength rules: **150 of 150 duplicate submissions found, 0 false alarms**.
- All rules: also all 50 repeated invoices, 0 normal invoices flagged.
- Honest caveat (written in the findings): the rules were designed knowing how duplicates were generated, so this proves the logic works, not real-world performance.

---

## Week 1 deliverable checklist
- [ ] Step 3 summary matches
- [ ] Database has 10,000 invoices
- [ ] Data quality report opens
- [ ] `pytest` → 134 passed
- [ ] Notebooks 01 and 03 run
- [ ] Still open from Day 1: `tesseract --version` (needed in Week 3)

Paste the output of steps 3, 5 and 6 (or any error) and we start **Week 2: EDA, Isolation Forest and the supervised models**.
