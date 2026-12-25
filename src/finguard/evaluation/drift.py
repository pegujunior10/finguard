"""Population Stability Index (PSI) for data and score drift."""
from __future__ import annotations

import numpy as np


def psi(expected, actual, bins: int = 10) -> float:
    """PSI between a reference sample and a new sample.

    Rule of thumb: < 0.1 stable, 0.1-0.25 some shift, > 0.25 major shift.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
