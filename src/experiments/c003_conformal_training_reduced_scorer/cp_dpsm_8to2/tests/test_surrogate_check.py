"""Properties of the soft set size (no GPU)."""

import numpy as np

from src.experiments.c003_conformal_training_reduced_scorer.cp_dpsm_8to2.surrogate_check import soft_size


def test_soft_size_approaches_the_real_set_size_as_the_temperature_shrinks():
    rng = np.random.default_rng(0)
    pi = rng.dirichlet(np.ones(20))
    q = 0.97
    hard = ((1 - pi) <= q).mean()
    assert abs(soft_size(pi, q, 1e-5) - hard) < 1e-6
    assert abs(soft_size(pi, q, 1e-4, log_space=True) - hard) < 1e-6


def test_a_wide_temperature_cannot_tell_a_peaked_trace_from_a_flat_one():
    flat = np.full(20, 0.05)
    peaked = np.array([0.81] + [0.01] * 19)
    q = 0.98                                  # real sets: all 20 steps against 1 step
    assert abs(soft_size(flat, q, 0.1) - soft_size(peaked, q, 0.1)) < 0.1
    assert soft_size(flat, q, 0.5, log_space=True) - soft_size(peaked, q, 0.5, log_space=True) > 0.4
