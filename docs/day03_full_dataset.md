# Day 3 · The full 10,000-invoice dataset

Today we scale from 1,000 to 10,000 invoices, make the timing realistic, save the dataset as a CSV and load exactly that CSV into SQLite. Tomorrow we add the anomaly scenarios on top.

Windows Command Prompt, project folder, `(.venv)` active. One command at a time.

---

## 1. Get today's code

```
git pull
```

What changed:

| File | What's new |
|---|---|
| `src/config.py` | Monthly seasonality, month-end boost, yearly growth |
| `src/data_generation.py` | `business_day_weights()` for realistic dates, `describe_dataset()` summary |
| `database/database.py` | `--from-csv` option: load the CSV into the database |
| `notebooks/01_data_generation.ipynb` | 10,000 rows, four sanity-check charts, limitations section |
| tests | 8 new tests (37 total) |

## 2. Generate the dataset

```
python -m src.data_generation
```

Expected (after the first five rows):
```
Saved 10,000 invoices to C:\Users\...\data\raw\invoices.csv

Invoices:          10,000
Suppliers:         150 (top 10 send 24% of invoices)
Date range:        2025-01-01 to 2026-06-30
Total value:       28,793,879.96 EUR
Gross amount:      median 1,654.37 | 95th pct 9,355.62 | max 50,181.11
VAT rates:         19%: 70.5% | 7%: 29.5%
Payment status:    paid: 95.0% | pending: 3.2% | overdue: 1.8%
Missing values:    payment_history 153, days_since_previous_invoice 150
Anomalies:         0 labelled
```
Your numbers should match exactly. That's what the fixed seed guarantees. (The first five rows differ from Day 1, because invoice dates are now drawn differently.)

## 3. Load the CSV into the database

```
python -m database.database --from-csv data/raw/invoices.csv
```

Expected:
```
  ground_truth_labels     10,000 rows
  invoice_features        10,000 rows
  invoices                10,000 rows
  ...
  suppliers                  150 rows
```

**Why load from the CSV instead of generating again?** The CSV is the single source of truth. Notebooks read the CSV, the app reads the database, and both must contain the same invoices. Loading the CSV guarantees that; regenerating would only *probably* match.

## 4. Run the tests

```
pytest
```
Expected: `37 passed`. The full-dataset tests generate 10,000 invoices, so this run takes a few seconds longer.

## 5. Look at the data (notebook)

Open `notebooks/01_data_generation.ipynb` in VS Code (or Jupyter) and **Run All**. Or in Colab: File → Open notebook → GitHub → your repo → this notebook → Runtime → Run all. This also confirms Colab works (open item from Day 1).

You'll get four charts. What each one should show, and why we designed it that way:

| Chart | Expected shape | Why |
|---|---|---|
| Gross amount (log scale) | One wide hump from ~100 to ~50,000 EUR | Seven supplier categories with different price levels; log-normal noise per invoice |
| Invoices per supplier | One supplier with ~500, a steep drop, long flat tail ~20-50 | Pareto: in real accounts payable a few key suppliers dominate |
| Invoices per month | December highest (~800), August lowest (~330), 2026 a bit higher than 2025 | Year-end and quarter-end closing, summer holidays, business growth |
| Payment status | ~95 % paid | Most invoices are old enough to be settled at the reference date |

---

## The Data Science behind today

**Why seasonality matters for fraud detection.** If every month looked the same, a model could never confuse "busy December" with "unusual activity". Real data has these rhythms, and a good anomaly detector must learn that 40 invoices in December is normal while 40 in August might not be. We now give the models that challenge.

**How the dates are drawn.** Every business day gets a weight:

```
weight = month seasonality × month-end boost (1.5 for the last 3 business days) × growth (10 %/year)
```

The weights are normalised to sum to 1 and passed to `rng.choice(..., p=weights)`. This is weighted sampling: busy days are picked more often, but every business day stays possible.

**Why check charts before modelling.** A generator bug (for example negative amounts or every invoice on 1 January) would silently produce models that look great and mean nothing. "Look at your data first" is the cheapest bug detector in Data Science.

**Interview-ready limitation.** The notebook ends with the limits of synthetic financial data. The key sentence: *our evaluation scores show that the pipeline works, not how well it would catch real fraud*, because the models can only rediscover patterns we programmed.

---

## Day 3 done when
- [ ] Summary numbers match the ones above
- [ ] Database shows 10,000 invoices
- [ ] `pytest` shows 37 passed
- [ ] Notebook 01 runs and the four charts look as described (locally or in Colab)

Send me the summary output (or an error) and we go to Day 4: injecting the seven anomaly scenarios.
