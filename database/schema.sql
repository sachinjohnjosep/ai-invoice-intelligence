-- AI Invoice Intelligence: SQLite schema
-- Principles:
--   * Raw invoice facts, engineered features, ground-truth labels, model
--     outputs and human decisions live in SEPARATE tables.
--   * ground_truth_labels exists only for synthetic data and is never read by
--     the scoring pipeline (prevents label leakage into the app/models).
--   * Every model result and every review is appended, never overwritten,
--     so there is a full audit trail.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS suppliers (
    supplier_id     TEXT PRIMARY KEY,
    supplier_name   TEXT NOT NULL,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS invoices (
    invoice_id                 TEXT PRIMARY KEY,
    supplier_id                TEXT NOT NULL REFERENCES suppliers(supplier_id),
    invoice_number             TEXT NOT NULL,          -- exactly as printed on the invoice
    invoice_number_normalised  TEXT,                   -- filled by duplicate detection (Day 6)
    invoice_date               TEXT NOT NULL,          -- ISO 8601: YYYY-MM-DD
    due_date                   TEXT,
    currency                   TEXT NOT NULL DEFAULT 'EUR',
    invoice_amount             REAL NOT NULL CHECK (invoice_amount >= 0),  -- net amount
    tax_amount                 REAL NOT NULL CHECK (tax_amount >= 0),
    total_amount               REAL NOT NULL CHECK (total_amount >= 0),
    payment_status             TEXT NOT NULL DEFAULT 'pending'
                               CHECK (payment_status IN ('paid', 'pending', 'overdue')),
    source                     TEXT NOT NULL DEFAULT 'synthetic'
                               CHECK (source IN ('synthetic', 'pdf_upload', 'manual')),
    created_at                 TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_invoices_supplier_date ON invoices (supplier_id, invoice_date);
CREATE INDEX IF NOT EXISTS idx_invoices_number_norm   ON invoices (invoice_number_normalised);

-- Engineered, history-based features (recomputed when new invoices arrive).
CREATE TABLE IF NOT EXISTS invoice_features (
    invoice_id                      TEXT PRIMARY KEY REFERENCES invoices(invoice_id) ON DELETE CASCADE,
    payment_history                 REAL,      -- share of earlier invoices paid on time (NULL = no history)
    supplier_transaction_frequency  INTEGER,   -- invoices from same supplier in previous 90 days
    days_since_previous_invoice     REAL       -- NULL for a supplier's first invoice
);

-- Synthetic ground truth. Evaluation only. NEVER a model input.
CREATE TABLE IF NOT EXISTS ground_truth_labels (
    invoice_id           TEXT PRIMARY KEY REFERENCES invoices(invoice_id) ON DELETE CASCADE,
    duplicate_indicator  INTEGER NOT NULL CHECK (duplicate_indicator IN (0, 1)),
    anomaly_indicator    INTEGER NOT NULL CHECK (anomaly_indicator IN (0, 1)),
    anomaly_type         TEXT NOT NULL DEFAULT 'none'
);

-- Output of the risk scoring pipeline (Week 2-3). Append-only.
CREATE TABLE IF NOT EXISTS risk_assessments (
    assessment_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_id             TEXT NOT NULL REFERENCES invoices(invoice_id) ON DELETE CASCADE,
    risk_score             REAL NOT NULL CHECK (risk_score BETWEEN 0 AND 100),  -- rule-based, NOT a probability
    risk_category          TEXT NOT NULL CHECK (risk_category IN
                           ('Normal invoice', 'Review required', 'High-risk invoice')),
    is_potential_duplicate INTEGER NOT NULL DEFAULT 0 CHECK (is_potential_duplicate IN (0, 1)),
    is_unusual_transaction INTEGER NOT NULL DEFAULT 0 CHECK (is_unusual_transaction IN (0, 1)),
    isolation_forest_score REAL,
    model_score            REAL,              -- supervised model output
    explanation_json       TEXT,              -- reasons shown to the finance user
    model_version          TEXT,
    assessed_at            TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_risk_invoice ON risk_assessments (invoice_id);

-- Human decisions (approval workflow). Append-only audit trail.
CREATE TABLE IF NOT EXISTS reviews (
    review_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_id   TEXT NOT NULL REFERENCES invoices(invoice_id) ON DELETE CASCADE,
    decision     TEXT NOT NULL CHECK (decision IN ('approved', 'rejected', 'further_review')),
    reviewer     TEXT NOT NULL,
    comment      TEXT,
    reviewed_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_reviews_invoice ON reviews (invoice_id);

-- PDF / OCR extraction log (Week 3).
CREATE TABLE IF NOT EXISTS extraction_results (
    extraction_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_id           TEXT REFERENCES invoices(invoice_id) ON DELETE SET NULL,
    file_name            TEXT NOT NULL,
    method               TEXT NOT NULL CHECK (method IN ('text', 'ocr')),
    confidence           REAL CHECK (confidence BETWEEN 0 AND 1),
    extracted_json       TEXT,                 -- fields as extracted, before manual correction
    needs_manual_review  INTEGER NOT NULL DEFAULT 1 CHECK (needs_manual_review IN (0, 1)),
    extracted_at         TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Current approval status per invoice = its most recent review, or
-- 'pending_review' if nobody has reviewed it yet. A VIEW stores no data:
-- it is a saved query, so it can never get out of sync with `reviews`.
CREATE VIEW IF NOT EXISTS invoice_review_status AS
SELECT
    i.invoice_id,
    COALESCE(r.decision, 'pending_review') AS review_status,
    r.reviewer      AS last_reviewer,
    r.comment       AS last_comment,
    r.reviewed_at   AS last_reviewed_at
FROM invoices i
LEFT JOIN reviews r
       ON r.review_id = (SELECT MAX(r2.review_id)
                         FROM reviews r2
                         WHERE r2.invoice_id = i.invoice_id);

-- Most recent risk assessment per invoice.
CREATE VIEW IF NOT EXISTS latest_risk_assessment AS
SELECT ra.*
FROM risk_assessments ra
WHERE ra.assessment_id = (SELECT MAX(r2.assessment_id)
                          FROM risk_assessments r2
                          WHERE r2.invoice_id = ra.invoice_id);
