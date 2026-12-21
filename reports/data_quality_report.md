# Data quality report

Source: synthetic dataset, 10,000 rows, 16 columns. Reference date 2026-07-15.

## Completeness

| Column | Missing | Share | Why |
|---|---|---|---|
| `payment_history` | 153 | 1.5% | supplier has no earlier paid invoice yet (expected) |
| `days_since_previous_invoice` | 150 | 1.5% | first invoice of the supplier (expected) |

Exact duplicate rows (export errors): 0

## Validation checks

| Issue | Invoices |
|---|---|
| total is not net + tax | 26 |
| VAT rate is not 7% or 19% | 21 |

Invoices passing all checks: 9,953 (99.5%)

## Potential duplicates

| Rule | Strength | Pairs |
|---|---|---|
| exact_duplicate | high | 52 |
| same_amount_short_interval | low | 20 |
| same_number_similar_amount | high | 98 |
| similar_number_same_amount | medium | 32 |

Same invoice number used by different suppliers (not duplicates): 2,692 numbers

## Amounts (EUR)

| Statistic | `invoice_amount` | `tax_amount` | `total_amount` | `amount_vs_supplier_median` |
|---|---|---|---|---|
| count | 10,000.00 | 10,000.00 | 10,000.00 | 9,850.00 |
| mean | 2,529.47 | 442.36 | 2,972.11 | 1.08 |
| std | 3,313.02 | 636.56 | 3,942.62 | 0.60 |
| min | 33.49 | 2.34 | 35.83 | 0.16 |
| 25% | 650.80 | 61.21 | 718.03 | 0.83 |
| 50% | 1,471.21 | 226.01 | 1,693.65 | 1.00 |
| 75% | 3,275.72 | 613.53 | 3,885.41 | 1.19 |
| max | 87,375.09 | 16,601.27 | 103,976.36 | 10.40 |

## Unusual patterns (feature flags)

| Flag | Invoices |
|---|---|
| `is_weekend` | 32 |
| `is_public_holiday` | 18 |
| `is_round_amount` | 51 |
| `vat_rate_changed` | 90 |
| `number_format_changed` | 96 |
| amount > 3x supplier median | 88 |

## Synthetic ground truth (evaluation only, never a model input)

| Anomaly type | Invoices |
|---|---|
| none | 9,500 |
| duplicate_submission | 150 |
| inflated_amount | 75 |
| incorrect_tax | 60 |
| unusual_frequency | 60 |
| inconsistent_supplier_behaviour | 55 |
| unusual_submission_pattern | 50 |
| repeated_invoice | 50 |
