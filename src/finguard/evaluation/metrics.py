"""Metrics for imbalanced classification and credit risk."""
from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def pr_auc(y_true, y_score) -> float:
    return float(average_precision_score(y_true, y_score))


def roc_auc(y_true, y_score) -> float:
    return float(roc_auc_score(y_true, y_score))


def gini(y_true, y_score) -> float:
    return 2 * roc_auc(y_true, y_score) - 1


def ks_statistic(y_true, y_score) -> float:
    """Max distance between score distributions of defaulters and non-defaulters."""
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    return float(ks_2samp(y_score[y_true == 1], y_score[y_true == 0]).statistic)


def recall_at_fpr(y_true, y_score, max_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def expected_cost(y_true, y_score, amounts, threshold: float, review_cost: float) -> float:
    """Missed frauds cost their amount; each false alarm costs `review_cost`."""
    y_true, y_score, amounts = map(np.asarray, (y_true, y_score, amounts))
    flagged = y_score >= threshold
    missed = (~flagged) & (y_true == 1)
    false_alarms = flagged & (y_true == 0)
    return float(amounts[missed].sum() + false_alarms.sum() * review_cost)


def best_cost_threshold(y_true, y_score, amounts, review_cost: float,
                        grid: np.ndarray | None = None) -> tuple[float, float]:
    """Return (threshold, cost) that minimises expected cost."""
    grid = np.linspace(0.01, 0.99, 99) if grid is None else grid
    costs = [expected_cost(y_true, y_score, amounts, t, review_cost) for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])
