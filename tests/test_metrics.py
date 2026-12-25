import numpy as np

from finguard.evaluation import metrics as M


def test_perfect_model_scores():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert M.pr_auc(y, s) == 1.0
    assert M.roc_auc(y, s) == 1.0
    assert M.ks_statistic(y, s) == 1.0
    assert M.recall_at_fpr(y, s, 0.0) == 1.0


def test_expected_cost_counts_misses_and_false_alarms():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.1, 0.1])
    amounts = np.array([100, 5, 300, 5])
    # Threshold 0.5: catches the first fraud, misses the 300 one, one false alarm.
    assert M.expected_cost(y, s, amounts, 0.5, review_cost=10) == 300 + 10


def test_best_threshold_prefers_lower_cost():
    y = np.array([1, 0, 0, 0])
    s = np.array([0.6, 0.4, 0.2, 0.1])
    amounts = np.array([1000, 10, 10, 10])
    thr, cost = M.best_cost_threshold(y, s, amounts, review_cost=50)
    assert 0.4 < thr <= 0.6
    assert cost == 0
