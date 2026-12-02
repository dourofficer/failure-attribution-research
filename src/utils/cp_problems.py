"""Traces clustered by problem (campaign C006, PRM800K): several traces share one problem, so subsets are drawn and
intervals are resampled by problem, never by trace.

Inputs
    splits_jsonl   the split file of a cp_step_embeddings experiment, one JSON line per trace with at least `id`
                   (the trace id, as in the embedding cache) and `task_id` (the problem)
    emb_dir        an embedding cache (chunk*.npz holding `ids`, `split` and `y`; see src/utils/cp_data.py)

Outputs
    problem_map()            {trace id: problem id}
    split_ids()              {split: (ids [n], y [n])} in the order cp_data.load_cache returns the traces, read from the
                             small arrays of the cache only (no activations are loaded)
    split_problems()         (the problem of each trace of one split in that order, y [n]); fails on a trace without one
    split_counts()           (traces, distinct problems) of the union of some splits
    nested_problem_subset()  indices of the traces whose problem is among the first k problems of one seeded
                             permutation of the distinct problems, k = max(1, floor(frac * P + 0.5)); the traces keep
                             their original order. For one seed and one list of traces, the subset at a smaller
                             fraction is contained in the subset at any larger one, and a problem is either kept with
                             all its traces or left out
    conformal_hits()         per test trace, whether the split-conformal set (threshold calibrated on `cal` at alpha,
                             score 1 - pi) contains the labelled step; the mean is the test coverage of cp_eval
    bootstrap_coverage()     (low, high) percentile interval of coverage over resampled problems: each of n_boot
                             resamples draws as many problems as there are, with replacement, and takes the share of
                             covered traces among all traces of the drawn problems. The calibration threshold is held
                             fixed, so the interval is the spread due to the test problems only
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from src.utils import cp_eval


def problem_map(splits_jsonl: Path) -> dict[str, str]:
    out = {}
    with Path(splits_jsonl).open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[str(r["id"])] = str(r["task_id"])
    return out


def split_ids(emb_dir: Path) -> dict[str, tuple[list[str], np.ndarray]]:
    files = sorted(Path(emb_dir).glob("chunk*.npz"))
    if not files:
        raise FileNotFoundError(f"no chunk*.npz in {emb_dir}")
    ids: dict[str, list[str]] = {}
    ys: dict[str, list[int]] = {}
    for path in files:
        z = np.load(path)
        for name, tid, y in zip(z["split"], z["ids"], z["y"]):
            ids.setdefault(str(name), []).append(str(tid))
            ys.setdefault(str(name), []).append(int(y))
    return {k: (ids[k], np.array(ys[k])) for k in ids}


def split_problems(emb_dir: Path, splits_jsonl: Path, split: str) -> tuple[list[str], np.ndarray]:
    ids, y = split_ids(emb_dir)[split]
    pmap = problem_map(splits_jsonl)
    missing = [i for i in ids if i not in pmap]
    if missing:
        raise ValueError(f"{len(missing)} {split} traces have no problem in {splits_jsonl}, e.g. {missing[0]}")
    return [pmap[i] for i in ids], y


def split_counts(emb_dir: Path, splits_jsonl: Path, names: list[str]) -> tuple[int, int]:
    sids = split_ids(emb_dir)
    pmap = problem_map(splits_jsonl)
    ids = [i for n in names for i in sids[n][0]]
    return len(ids), len({pmap[i] for i in ids})


def n_kept(n_problems: int, frac: float) -> int:
    if not 0 < frac <= 1:
        raise ValueError(f"fraction {frac} is not in (0, 1]")
    return max(1, math.floor(frac * n_problems + 0.5))


def nested_problem_subset(trace_problems: list[str], frac: float, seed: int = 0) -> np.ndarray:
    """trace_problems: the problem of each trace. Returns sorted trace indices (see the module docstring)."""
    problems = sorted(set(trace_problems))
    order = np.random.default_rng(seed).permutation(len(problems))
    keep = {problems[i] for i in order[: n_kept(len(problems), frac)]}
    return np.array([i for i, p in enumerate(trace_problems) if p in keep], dtype=np.int64)


def conformal_hits(logits: dict, alpha: float) -> np.ndarray:
    """logits: {split: {"logits": [array per trace], "y": array}} with `cal` and `test` (cp_sweep.load_logits)."""
    sc = {s: [cp_eval.hps(cp_eval.softmax(l)) for l in logits[s]["logits"]] for s in ("cal", "test")}
    q = cp_eval.calibrate(cp_eval.label_scores(sc["cal"], np.asarray(logits["cal"]["y"])), alpha)
    return np.array([bool(s[t] <= q) for s, t in zip(sc["test"], np.asarray(logits["test"]["y"]))])


def bootstrap_coverage(hits, groups, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """hits [n] bool, groups [n] the problem of each trace."""
    hits = np.asarray(hits, dtype=float)
    _, g = np.unique(np.asarray(groups), return_inverse=True)
    n_g = np.bincount(g).astype(float)
    hit_g = np.bincount(g, weights=hits)
    draw = np.random.default_rng(seed).integers(0, len(n_g), size=(n_boot, len(n_g)))
    cov = hit_g[draw].sum(1) / n_g[draw].sum(1)
    lo, hi = np.quantile(cov, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
