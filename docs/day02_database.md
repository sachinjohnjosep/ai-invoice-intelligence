# Day 2 · Database layer and data dictionary

Day 1 already created the schema. Today we make the database **usable**: search invoices the way the dashboard will, record human review decisions, rebuild everything with one command, and document every column.

Commands are for the Windows Command Prompt, run from `C:\Users\<you>\ai-invoice-intelligence` with `(.venv)` active. Type them one at a time.

---

## 1. Get today's code

```
git pull
```
Expected: a list of changed files, ending with something like `8 files changed`.

What changed:

| File | What's new |
|---|---|
| `database/schema.sql` | View `invoice_review_status` |
| `database/database.py` | `search_invoices`, `get_invoice`, `add_review`, `get_review_history`, `load_labels`, `reset_database`, `--reset` command |
| `database/demo.py` | A walkthrough you can run |
| `tests/test_database.py` | 13 new tests |
| `docs/data_dictionary.md` | Every column and table explained |

## 2. Rebuild the database

Your old `invoices.db` was created before the new view existed, so rebuild it:

```
python -m database.database --reset
```
Expected:
```
Database ready at C:\Users\...\ai-invoice-intelligence\database\invoices.db
  extraction_results           0 rows
  ground_truth_labels      1,000 rows
  invoice_features         1,000 rows
  invoices                 1,000 rows
  reviews                      0 rows
  risk_assessments             0 rows
  suppliers                  150 rows
```
If you see `PermissionError` / "file is being used by another process": close anything that has the database open (DB Browser, a running notebook) and try again.

`--reset` deletes the file and regenerates 1,000 invoices with seed 42, so you can always get back to a clean, identical state. We use 1,000 for now; the full 10,000 come tomorrow.

## 3. Run the demo

```
python -m database.demo
```
Expected (first lines):
```
1) Overdue invoices above 5,000 EUR (newest first):
   invoice_id         supplier_name invoice_number invoice_date payment_status  total_amount   review_status
0  INV-000486  Sontag Säuberlich KG      R20250303   2025-09-29        overdue       6726.27  pending_review
...
   -> 5 invoices
```
and at the end:
```
3) Review workflow for INV-000486:
   status before: pending_review
   status after:  approved
...
4) Invalid input is rejected with a readable message:
   ValueError: a comment is required when the decision is 'rejected'
```
(As on Day 1, supplier names may differ with a different Faker version. Ids, numbers and amounts should match.)

Running the demo twice adds two more reviews to the same invoice. That is intended: reviews are an append-only history.

## 4. Run the tests

```
pytest
```
Expected: `29 passed`.

---

## What to understand from today's code

**1. Parameterised queries (the most important line of SQL you'll write).**
`search_invoices` builds its `WHERE` clause from the filters you pass, but values never go into the SQL text. They go into a separate `params` list and SQLite fills the `?` placeholders:

```python
conditions.append("i.invoice_date >= ?")
params.append(date_from)
```

If we wrote `f"... >= '{date_from}'"` instead, a search for `x' OR '1'='1` would change the meaning of the query (SQL injection). The test `test_search_treats_quotes_as_plain_text` proves that it doesn't. Interviewers like asking about this.

**2. A view instead of a status column.**
We could store `review_status` in `invoices` and update it after every review. Then two places hold the same fact and they can disagree. The view `invoice_review_status` calculates "latest review, else `pending_review`" every time it's read, so it can never be out of sync. On 10,000 rows this is instant.

**3. Business rules live in one function.**
`add_review` refuses an unknown decision, an empty reviewer name, an unknown invoice, and a rejection or escalation without a comment. It raises `ValueError` with a readable message, and the Streamlit page will later show that message instead of crashing. The database CHECK constraints are the second safety net.

**4. Labels are only reachable through `load_labels()`.**
`search_invoices` and `get_invoice` never return `anomaly_indicator`. The only way to get labels is a function whose name tells you it's for evaluation. That makes leakage a deliberate act instead of an accident.

**5. One command to reproduce everything.**
`--reset` means anyone cloning your repo (including a recruiter) can rebuild the exact database in seconds. That's why the `.db` file isn't in Git.

## Read the data dictionary

Open `docs/data_dictionary.md` on GitHub or in VS Code. Check you can answer:
- Why is `days_since_previous_invoice` missing for some rows, and why is that not an error?
- Which columns may a model use, and which must it never use?
- Why aren't the supplier profile attributes (like `typical_amount`) in the dataset?

---

## Also still open from Day 1
1. `tesseract --version` (install from the UB Mannheim link in the Day 1 guide, tick German)
2. Notebook 01 running in Colab

Neither blocks Day 3, but Tesseract is needed in Week 3.

## Day 2 done when
- [ ] `python -m database.database --reset` shows 1,000 invoices
- [ ] `python -m database.demo` ends with the ValueError line
- [ ] `pytest` shows 29 passed
- [ ] You can answer the three data dictionary questions

Tell me the results (or paste any error in full) and we move to Day 3: the full 10,000-invoice dataset.
