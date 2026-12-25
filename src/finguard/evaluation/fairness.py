"""Fairness audit for the credit model, using Fairlearn."""
from __future__ import annotations

import pandas as pd
from fairlearn.metrics import (MetricFrame, demographic_parity_difference,
                               equal_opportunity_difference, selection_rate,
                               true_positive_rate)


def fairness_report(y_true, y_pred, sensitive: pd.Series) -> dict:
    """y_pred = 1 means 'predicted to default' (i.e. rejected)."""
    frame = MetricFrame(
        metrics={"rejection_rate": selection_rate, "recall": true_positive_rate},
        y_true=y_true, y_pred=y_pred, sensitive_features=sensitive,
    )
    return {
        "by_group": frame.by_group.round(4).to_dict(),
        "demographic_parity_difference": float(
            demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive)),
        "equal_opportunity_difference": float(
            equal_opportunity_difference(y_true, y_pred, sensitive_features=sensitive)),
    }
