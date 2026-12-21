# Anomaly scenarios

The synthetic dataset contains **500 controlled anomalies (5 % of 10,000 invoices)**, created by `src/anomaly_injection.py` with seed 42. Each scenario mimics a pattern an accounts-payable team would want to review.

> These are **anomalies, not confirmed fraud.** Several scenarios are honest mistakes in real life (a supplier resending an invoice, a wrong VAT rate). That is why the system only prioritises invoices for human review.

| # | Scenario (`anomaly_type`) | Count | How it is generated | Real-world counterpart | Detectable through |
|---|---|---|---|---|---|
| 1 | `duplicate_submission` | 150 | Copy of an existing invoice. Number re-typed (lowercase, spaces, slashes or no separators); same date (40 %) or 1-20 days later; 30 % with a 0.1-2 % different amount | Same invoice entered twice, or resent and paid twice | Duplicate rules (Day 6) |
| 2 | `inflated_amount` | 75 | Net amount set to 4-10x the supplier's typical amount, tax calculated correctly | Overbilling, typo with an extra digit, fake invoice | `amount_vs_supplier_median` |
| 3 | `repeated_invoice` | 50 | Same supplier, identical amount, 3-30 days later, with a new (normal-looking) invoice number | Same service billed twice under a new number | Same-amount and similar-number rules |
| 4 | `unusual_frequency` | 60 (10 bursts of 6) | A normally quiet supplier sends 6 invoices within ~10 days | Invoice splitting to stay under approval limits, sudden supplier activity | `supplier_transaction_frequency`, `frequency_vs_supplier_norm` |
| 5 | `incorrect_tax` | 60 | One third each: wrong VAT rate (16 % or the other German rate), tax computed on the gross amount, total ≠ net + tax | Calculation errors, outdated rates (16 % was used in 2020) | Validation checks + `vat_rate_changed` |
| 6 | `unusual_submission_pattern` | 50 | Dated on a weekend or a public holiday, amount rounded up to a round 100 / 1,000 | Invoices created outside normal business processes | `is_weekend`, `is_public_holiday`, `is_round_amount` |
| 7 | `inconsistent_supplier_behaviour` | 55 | Different invoice-number format than the supplier normally uses, the other VAT rate, and an amount at a different price level (x0.25 or x3) | Fake invoice using a real supplier's name, or changed supplier details | `number_format_changed`, `vat_rate_changed`, amount ratio |

## Design rules

- **Phase 1 (before numbering):** amounts, tax, dates are changed; repeated invoices and bursts are added. They then receive normal sequential invoice numbers, so a model cannot cheat by spotting artificial numbers.
- **Phase 2 (after numbering):** foreign number formats and duplicate copies, which need the original number.
- Every anomaly starts from a *normal* invoice, so one invoice carries one scenario.
- History features (`days_since_previous_invoice`, frequency, payment history) are computed *after* injection, because in reality an anomalous invoice is part of the supplier's history.
- `duplicate_indicator = 1` only for scenario 1. The original invoice of a duplicate pair stays labelled normal: it is the second submission that should not be paid.

## Limitations

- Anomalies follow simple, fixed rules. Real fraud adapts, combines patterns and is much rarer (often < 0.1 %).
- Each scenario is detectable by design. High scores on this data prove the **pipeline works**, not that it would catch real fraud.
- No legitimate look-alikes are generated (recurring identical monthly fees, credit notes, partial invoices). In real data these would create more false positives, especially for the same-amount rule.
