# Findings: duplicate detection (Day 7)

Run on the 10,000-invoice synthetic dataset (seed 42). Reproduce with `notebooks/03_duplicate_detection.ipynb`.

## Results

| Flag level | Invoices flagged | Duplicate submissions found (of 150) | Repeated invoices found (of 50) | Normal invoices flagged |
|---|---|---|---|---|
| High strength only | 150 | 150 (precision 100 %, recall 100 %) | 0 | 0 |
| High + medium | 182 | 150 | 31 | 0 |
| All rules | 201 | 150 | 50 | 0 |

The one remaining flag at "All rules" is two round-amount invoices from the same supplier on the same public holiday (both `unusual_submission_pattern`): a reasonable thing for a reviewer to see.

Rules that fired: `exact_duplicate` 52, `same_number_similar_amount` 98, `similar_number_same_amount` 32, `same_amount_short_interval` 20 pairs.

## What we learned

1. **Normalisation is what makes exact matching work.** 113 of 150 duplicates had their number re-typed (`RE-2026-0446` → `re 2026/0446`). Without normalisation, string equality would find only the 37 unchanged copies, a recall of 25 %.
2. **Supplier ID must be part of the key.** 2,692 normalised invoice numbers are used by more than one supplier (`INV000086` exists at several companies). Matching on number alone would create thousands of false alarms.
3. **"Same amount" must mean the same to the cent.** A first version accepted 0.1 % difference and flagged 80+ normal invoices from busy suppliers whose amounts were coincidentally close. Exact-to-the-cent removed all of them.
4. **Consecutive numbers are normal.** `RE-2026-0114` and `RE-2026-0115` differ by one character. The fuzzy rule therefore also requires an identical amount and dates within 30 days.
5. **Window length is a trade-off.** For the same-amount rule:

   | Window (days) | 7 | 14 | 30 | 60 | 90 |
   |---|---|---|---|---|---|
   | Repeated invoices found | 11 | 22 | 50 | 50 | 50 |
   | Other invoices flagged | 1 | 1 | 1 | 1 | 3 |

   30 days catches all repeated invoices in this data (they were generated 3-30 days apart, which is circular, see limitations).

## Limitations

- The rules were designed knowing how duplicates were generated, so perfect scores are expected and say little about real-world performance.
- Real data contains legitimate same-amount invoices (monthly rent, subscriptions). The low-strength rule would flag them. Remedy: a "known recurring charge" whitelist per supplier.
- Leading zeros are kept (`INV86` ≠ `INV000086`), which could miss some real duplicates.

## How this feeds the risk score

`is_potential_duplicate` and `duplicate_strength` become risk indicators (Week 2). A high-strength match will put an invoice into **Review required** at minimum. It is never labelled fraud: the reviewer sees the reason text, e.g.
*"Same invoice number as INV-000024 (INV000420), amount differs by 1.6 %, 12 days apart."*
