"""Properties of the whitened PCA and of the trace selection (no GPU, no model)."""

import numpy as np
import pytest
from sklearn.decomposition import PCA

from src.experiments.c003_conformal_training_reduced_scorer.cp_pca_inputs.build import blocks_of, select
from src.experiments.c003_conformal_training_reduced_scorer.cp_pca_inputs.pca import fit, transform
from src.experiments.c003_conformal_training_reduced_scorer.cp_pca_inputs.verify import identity_gap


def _data(n=600, d=24, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(n, d)) @ rng.normal(size=(d, d)) + rng.normal(size=d) * 5).astype(np.float32)


def test_fitting_rows_come_out_white():
    x = _data()
    z = transform(fit([x], 10), x).numpy()
    assert identity_gap(z) < 1e-4 and abs(z.mean(0)).max() < 1e-4


def test_streamed_fit_matches_sklearn_up_to_sign():
    x = _data()
    pca = fit([x[:100], x[100:350], x[350:]], 10)        # blocks of uneven size
    ref = PCA(n_components=10, whiten=True, svd_solver="full").fit(x.astype(np.float64))
    assert np.allclose(pca.eigvals.numpy(), ref.explained_variance_, rtol=1e-6)
    assert abs(pca.explained(10) - ref.explained_variance_ratio_.sum()) < 1e-6
    ours, theirs = transform(pca, x).numpy(), ref.transform(x.astype(np.float64))
    assert np.allclose(np.abs(ours), np.abs(theirs), atol=1e-3)


def test_smaller_reductions_are_prefixes_of_the_largest():
    x = _data()
    big, small = fit([x], 12), fit([x], 5)
    assert np.allclose(transform(big, x).numpy()[:, :5], transform(small, x).numpy(), atol=1e-5)


def test_held_out_rows_do_not_change_the_fit():
    """Only the rows passed to fit() matter: transforming other rows cannot leak into the components."""
    x, other = _data(seed=0), _data(seed=1) * 3
    a = fit([x], 8)
    transform(a, other)
    b = fit([x], 8)
    assert np.array_equal(a.components.numpy(), b.components.numpy())
    assert identity_gap(transform(a, other).numpy()) > 0.5      # other data is not white under this fit


def test_degenerate_directions_are_dropped_not_whitened():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 3)) @ rng.normal(size=(3, 20))      # rank 3 in 20 dimensions
    pca = fit([x], 10)
    assert len(pca.eigvals) == 3 and np.isfinite(transform(pca, x).numpy()).all()


def test_blocks_keep_every_step_in_order():
    rng = np.random.default_rng(0)
    traces = [rng.normal(size=(int(t), 4)) for t in rng.integers(1, 9, size=30)]
    assert np.array_equal(np.concatenate(list(blocks_of(traces, rows=16))), np.concatenate(traces))


def test_select_follows_reference_order_and_rejects_mismatches():
    meta = {"ids": np.array(["a", "b", "c", "d"]), "lengths": np.array([3, 4, 5, 6]), "y": np.array([0, 1, 2, 3])}
    ref = {"ids": np.array(["c", "a"]), "lengths": np.array([5, 3]), "y": np.array([2, 0])}
    assert select(meta, ref).tolist() == [2, 0]
    with pytest.raises(ValueError):
        select(meta, {**ref, "y": np.array([2, 1])})
    with pytest.raises(ValueError):
        select(meta, {**ref, "ids": np.array(["c", "z"])})
