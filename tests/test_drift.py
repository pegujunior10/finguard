import numpy as np

from finguard.evaluation.drift import psi


def test_psi_small_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 10_000)
    assert psi(ref, rng.normal(0, 1, 10_000)) < 0.02
    assert psi(ref, rng.normal(1.5, 1, 10_000)) > 0.25
