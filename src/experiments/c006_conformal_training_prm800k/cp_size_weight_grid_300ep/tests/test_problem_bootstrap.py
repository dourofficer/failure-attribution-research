"""The bootstrap over problems of cp_size_weight_grid_300ep (C006): resampling by problem, the weighted split conformal
threshold against the plain one on the expanded multiset, the point values when nothing is resampled, and pairing."""

import json

import numpy as np
import pytest

from src.experiments.c006_conformal_training_prm800k.cp_size_weight_grid_300ep import bootstrap
from src.utils import cp_eval


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
def test_the_weighted_threshold_is_the_threshold_of_the_expanded_multiset(alpha):
    rng = np.random.default_rng(0)
    s = rng.random(37)
    w = rng.integers(0, 4, size=(50, 37))
    fast = bootstrap.weighted_threshold(s, w, alpha)
    slow = [cp_eval.calibrate(np.repeat(s, row), alpha) for row in w]
    assert np.array_equal(fast, np.array(slow))
    assert bootstrap.weighted_threshold(s, np.ones((1, 37), dtype=int), alpha)[0] == cp_eval.calibrate(s, alpha)


def test_draws_resample_problems_and_traces_of_a_problem_move_together():
    counts = bootstrap.draw_counts(5, 100, seed=3)
    assert counts.shape == (100, 5) and (counts.sum(axis=1) == 5).all()
    assert np.array_equal(counts, bootstrap.draw_counts(5, 100, seed=3))   # seeded
    problems = {"test": {"problem": np.array([0, 0, 1, 2, 2, 2]), "n_problems": 3, "y": np.zeros(6, int), "lengths": np.full(6, 3)},
                "cal": {"problem": np.array([0, 1, 1]), "n_problems": 2, "y": np.zeros(3, int), "lengths": np.full(3, 3)}}
    r = bootstrap.Resamples.build(problems, n=40, seed=0, resample_cal=True)
    assert (r.test_w[:, 0] == r.test_w[:, 1]).all() and (r.test_w[:, 3] == r.test_w[:, 5]).all()
    assert (r.cal_w[:, 1] == r.cal_w[:, 2]).all()


def _logits(rng, n, y):
    T = rng.integers(3, 9, size=n)
    return {"logits": [rng.normal(size=t).astype(np.float32) for t in T], "y": np.minimum(y, T - 1)}


def _setup(rng, n_cal=40, n_test=30):
    cal = _logits(rng, n_cal, rng.integers(0, 3, size=n_cal))
    test = _logits(rng, n_test, rng.integers(0, 3, size=n_test))
    problems = {"cal": {"problem": np.arange(n_cal) // 2, "n_problems": n_cal // 2, "y": cal["y"], "lengths": np.array([len(l) for l in cal["logits"]])},
                "test": {"problem": np.arange(n_test) // 3, "n_problems": n_test // 3, "y": test["y"], "lengths": np.array([len(l) for l in test["logits"]])}}
    return {"cal": cal, "test": test}, problems


def test_without_resampling_the_samples_are_the_point_values():
    rng = np.random.default_rng(1)
    logits, problems = _setup(rng)
    r = bootstrap.Resamples.build(problems, n=5, seed=0, resample_cal=False)
    r.test_w = np.ones_like(r.test_w)
    out = bootstrap.samples(r, logits, 0.1)
    sc = {k: [cp_eval.hps(cp_eval.softmax(l)) for l in logits[k]["logits"]] for k in ("cal", "test")}
    point = cp_eval.cal_then_eval(sc["cal"], logits["cal"]["y"], sc["test"], logits["test"]["y"], 0.1)
    assert np.allclose(out["coverage"], point["coverage"]) and np.allclose(out["size_rel"], point["size_rel"])


def test_paired_differences_of_a_checkpoint_with_itself_are_zero_and_intervals_are_ordered():
    rng = np.random.default_rng(2)
    logits, problems = _setup(rng)
    r = bootstrap.Resamples.build(problems, n=200, seed=0, resample_cal=True)
    a, b = bootstrap.samples(r, logits, 0.2), bootstrap.samples(r, logits, 0.2)
    assert np.array_equal(a["size_rel"] - b["size_rel"], np.zeros(200))
    lo, hi = bootstrap.interval(a["coverage"])
    assert 0 <= lo <= hi <= 1


def test_logits_in_another_order_than_the_cache_are_refused():
    rng = np.random.default_rng(3)
    logits, problems = _setup(rng)
    r = bootstrap.Resamples.build(problems, n=3, seed=0)
    bad = {**logits, "test": {"logits": logits["test"]["logits"][::-1], "y": logits["test"]["y"][::-1]}}
    if np.array_equal(bad["test"]["y"], logits["test"]["y"]) and [len(x) for x in bad["test"]["logits"]] == [len(x) for x in logits["test"]["logits"]]:
        pytest.skip("reversal left labels and lengths unchanged")
    with pytest.raises(ValueError):
        bootstrap.samples(r, bad, 0.1)


def test_split_problems_reads_cache_order_and_maps_traces_to_problems(tmp_path):
    emb = tmp_path / "emb"
    emb.mkdir()
    np.savez(emb / "chunk00000.npz", ids=np.array(["a", "b", "c"]), split=np.array(["test", "cal", "test"]), y=np.array([1, 0, 2]), lengths=np.array([3, 4, 5]))
    np.savez(emb / "chunk00001.npz", ids=np.array(["d", "e"]), split=np.array(["test", "val"]), y=np.array([0, 1]), lengths=np.array([2, 2]))
    jl = tmp_path / "splits.jsonl"
    jl.write_text("\n".join(json.dumps({"id": i, "task_id": t}) for i, t in [("a", "p1"), ("b", "p2"), ("c", "p3"), ("d", "p1"), ("e", "p4")]) + "\n")
    out = bootstrap.split_problems(emb, jl)
    assert out["test"]["ids"] == ["a", "c", "d"] and list(out["test"]["y"]) == [1, 2, 0] and list(out["test"]["lengths"]) == [3, 5, 2]
    assert list(out["test"]["problem"]) == [0, 1, 0] and out["test"]["n_problems"] == 2
    assert out["cal"]["n_problems"] == 1


def test_with_a_fixed_threshold_the_coverage_interval_is_that_of_the_shared_helper():
    from src.utils import cp_problems

    rng = np.random.default_rng(4)
    logits, problems = _setup(rng, n_cal=60, n_test=45)
    r = bootstrap.Resamples.build(problems, n=1000, seed=7, resample_cal=False)
    mine = bootstrap.interval(bootstrap.samples(r, logits, 0.1)["coverage"])
    theirs = cp_problems.bootstrap_coverage(cp_problems.conformal_hits(logits, 0.1), problems["test"]["problem"], n_boot=1000, seed=7)
    assert mine == pytest.approx(theirs, abs=1e-12)
