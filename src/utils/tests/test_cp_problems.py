"""Traces clustered by problem: nested problem subsets, test hits, problem bootstrap, cache order (no GPU)."""

import json

import numpy as np
import pytest

from src.utils import cp_eval
from src.utils.cp_data import load_cache
from src.utils.cp_problems import bootstrap_coverage, conformal_hits, n_kept, nested_problem_subset, problem_map, split_counts, split_ids, split_problems


def _problems(rng, n_problems=40):
    """A trace list where problems have 1 to 6 traces, interleaved."""
    probs = [f"p{i}" for i in range(n_problems) for _ in range(int(rng.integers(1, 7)))]
    rng.shuffle(probs)
    return probs


def test_subsets_are_nested_whole_problems_and_sized():
    rng = np.random.default_rng(0)
    probs = _problems(rng)
    n_p = len(set(probs))
    fracs = [0.05, 0.1, 0.2, 0.4, 0.8, 1.0]
    subsets = [nested_problem_subset(probs, f, seed=3) for f in fracs]
    for small, large in zip(subsets, subsets[1:]):
        assert set(small) <= set(large)                    # nested
    for f, idx in zip(fracs, subsets):
        kept = {probs[i] for i in idx}
        assert len(kept) == n_kept(n_p, f)
        # no problem is split: every trace of a kept problem is kept, no trace of another one
        assert sorted(idx) == [i for i, p in enumerate(probs) if p in kept]
        assert list(idx) == sorted(idx)                    # original order
    assert len(subsets[-1]) == len(probs)
    assert not np.array_equal(nested_problem_subset(probs, 0.4, seed=3), nested_problem_subset(probs, 0.4, seed=4))


def test_n_kept_rounds_and_floors_at_one():
    assert n_kept(5042, 0.1) == 504 and n_kept(5042, 0.4) == 2017 and n_kept(6, 0.05) == 1 and n_kept(6, 1.0) == 6
    with pytest.raises(ValueError):
        n_kept(10, 0.0)


def _logits(rng, n):
    out = []
    y = []
    for _ in range(n):
        T = int(rng.integers(4, 12))
        out.append(rng.normal(size=T).astype(np.float32))
        y.append(int(rng.integers(0, T)))
    return {"logits": out, "y": np.array(y)}


def test_hits_mean_is_the_test_coverage_of_cp_eval():
    rng = np.random.default_rng(1)
    logits = {"cal": _logits(rng, 80), "test": _logits(rng, 60)}
    for a in (0.05, 0.1, 0.2):
        sc = {s: [cp_eval.hps(cp_eval.softmax(l)) for l in logits[s]["logits"]] for s in logits}
        ref = cp_eval.cal_then_eval(sc["cal"], logits["cal"]["y"], sc["test"], logits["test"]["y"], a)
        assert conformal_hits(logits, a).mean() == pytest.approx(ref["coverage"])


def test_bootstrap_matches_a_slow_loop_and_holds_the_estimate():
    rng = np.random.default_rng(2)
    groups = np.array(_problems(rng, 30))
    hits = rng.random(len(groups)) < 0.85
    lo, hi = bootstrap_coverage(hits, groups, n_boot=500, seed=7)
    # slow version with the same draws
    uniq, g = np.unique(groups, return_inverse=True)
    draw = np.random.default_rng(7).integers(0, len(uniq), size=(500, len(uniq)))
    covs = []
    for row in draw:
        idx = np.concatenate([np.flatnonzero(g == j) for j in row])
        covs.append(hits[idx].mean())
    assert (lo, hi) == pytest.approx(tuple(np.quantile(covs, [0.025, 0.975])))
    assert lo <= hits.mean() <= hi
    assert bootstrap_coverage(hits, groups, n_boot=500, seed=7) == (lo, hi)


def test_bootstrap_by_problem_is_wider_when_problems_are_homogeneous():
    """All traces of a problem share their outcome: resampling problems sees 30 units, resampling traces many more."""
    rng = np.random.default_rng(3)
    groups = np.repeat([f"p{i}" for i in range(30)], 8)
    per_problem = rng.random(30) < 0.8
    hits = np.repeat(per_problem, 8)
    lo_p, hi_p = bootstrap_coverage(hits, groups, seed=0)
    lo_t, hi_t = bootstrap_coverage(hits, np.arange(len(hits)), seed=0)
    assert hi_p - lo_p > 1.5 * (hi_t - lo_t)


def test_split_ids_follow_the_cache_order_and_problem_map(tmp_path):
    rng = np.random.default_rng(4)
    rows = []
    for c in range(2):
        n = 7
        lengths = rng.integers(2, 5, size=n)
        ids = np.array([f"t{c}_{i}" for i in range(n)])
        split = np.array([["train_cls", "val", "test"][i % 3] for i in range(n)])
        y = np.array([int(rng.integers(0, L)) for L in lengths])
        np.savez(tmp_path / f"chunk{c:05d}.npz", ids=ids, split=split, y=y, lengths=lengths, layers=np.array([24]),
                 emb_L24=rng.normal(size=(int(lengths.sum()), 3)).astype(np.float16))
        rows += [{"id": str(t), "task_id": f"q{i // 2}", "split": str(s)} for i, (t, s) in enumerate(zip(ids, split))]
    cache = load_cache(tmp_path, 24)
    got = split_ids(tmp_path)
    for name, s in cache.items():
        assert got[name][0] == s.ids and list(got[name][1]) == s.y
    path = tmp_path / "splits.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    m = problem_map(path)
    assert m["t0_3"] == "q1" and len(m) == 14
    probs, y = split_problems(tmp_path, path, "test")
    assert probs == [m[i] for i in cache["test"].ids] and list(y) == cache["test"].y
    n_tr, n_pr = split_counts(tmp_path, path, ["train_cls", "val"])
    assert n_tr == len(cache["train_cls"]) + len(cache["val"]) and n_pr == len({m[i] for i in cache["train_cls"].ids + cache["val"].ids})
    path.write_text("\n".join(json.dumps(r) for r in rows[1:]) + "\n")     # t0_0 (a train_cls trace) loses its problem
    with pytest.raises(ValueError):
        split_problems(tmp_path, path, "train_cls")
