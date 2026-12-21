"""Shared evaluation helpers: leakage-safe data split and metrics.

Why a time-based split?
    A random split would put an invoice's duplicate copy, or other invoices
    of the same burst, in both training and test data, and would let the
    model learn from "the future". Splitting by date mimics reality: the model
    is trained on past invoices and judged on invoices it has never seen.

    train       2025-01-01 .. 2025-12-31   fit models, tune with time-series CV
    validation  2026-01-01 .. 2026-03-31   compare models, choose thresholds
    test        2026-04-01 .. 2026-06-30   untouched until the final evaluation
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score,
)

from src import config

TARGET = "anomaly_indicator"


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = pd.to_datetime(df["invoice_date"])
    train = df[dates <= config.TRAIN_END_DATE]
    validation = df[(dates > config.TRAIN_END_DATE) & (dates <= config.VALIDATION_END_DATE)]
    test = df[dates > config.VALIDATION_END_DATE]
    return (train.sort_values("invoice_date").reset_index(drop=True),
            validation.sort_values("invoice_date").reset_index(drop=True),
            test.sort_values("invoice_date").reset_index(drop=True))


def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    """Precision, recall, F1, PR-AUC, false positive / negative rates and the confusion matrix."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
    if y_score is not None:
        metrics["pr_auc"] = average_precision_score(y_true, y_score)
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in metrics.items()}


def best_f1_threshold(y_true, y_score) -> float:
    """Score threshold that maximises F1 (chosen on validation data only)."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def recall_by_type(anomaly_type: pd.Series, y_pred) -> pd.Series:
    """Share of each anomaly scenario that was flagged (normal invoices excluded)."""
    flagged = pd.Series(np.asarray(y_pred).astype(bool), index=anomaly_type.index)
    mask = anomaly_type != "none"
    return flagged[mask].groupby(anomaly_type[mask]).mean().round(3).sort_values(ascending=False)
