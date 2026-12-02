"""Bootstrap over problems for the split conformal test numbers of cp_size_weight_grid_300ep (campaign C006).

Several PRM800K traces share a problem, so traces are not independent: the resampling unit is the problem. One
resample draws, with replacement, as many problems as the split has, and keeps every trace of each drawn problem
(as often as the problem was drawn). With `resample_cal` the calibration problems are resampled the same way and the
threshold is recalibrated on each resample (split conformal: the ceil((1 - alpha)(m + 1))-th smallest label score of
the m resampled calibration traces); otherwise the threshold calibrated on the whole calibration split is kept. Test
coverage and relative set size are then the means over the resampled test traces. Every checkpoint is evaluated on
the same resamples (one draw per split, fixed by the seed), so the difference of two checkpoints is a paired
bootstrap.

Inputs
    <emb_dir>/chunk*.npz   the step-embedding cache of cp_step_embeddings_prm800k (keys ids, split, y, lengths are
                           read, not the activations); its order of traces within a split is the order of the saved
                           logits (cp_data.load_cache without split_of)
    <splits jsonl>         one line per trace with `id` and `task_id` (the problem)
    logits                 {split: {"logits": [array per trace], "y": array}} as read by cp_sweep.load_logits

Outputs
    split_problems()   {split: {"ids", "y", "lengths", "problem" (int code per trace), "n_problems"}}
    Resamples          the drawn problem counts of cal and test (shared by every checkpoint)
    samples()          {"coverage": [n], "size_rel": [n]} test metrics of one checkpoint on every resample
    interval()         the percentile interval of a sample at a level (default 95%)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.utils import cp_eval


def problem_codes(ids: list[str], task_of: dict[str, str]) -> tuple[np.ndarray, int]:
    """Integer problem code per trace (0..P-1, in sorted order of the problem ids, as np.unique numbers them) and P."""
    uniq, code = np.unique(np.array([task_of[i] for i in ids]), return_inverse=True)
    return code.astype(np.int64), len(uniq)


def read_task_map(path: Path, keep: set[str] | None = None) -> dict[str, str]:
    """Trace id -> task_id from the splits jsonl (only the ids in `keep`, when given)."""
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if keep is None or r["id"] in keep:
                out[r["id"]] = r["task_id"]
    return out


def split_problems(emb_dir: Path, splits_file: Path, names: tuple[str, ...] = ("cal", "test")) -> dict:
    """The traces of each named split in cache order, with their problem codes."""
    rows: dict[str, dict] = {n: {"ids": [], "y": [], "lengths": []} for n in names}
    files = sorted(Path(emb_dir).glob("chunk*.npz"))
    if not files:
        raise FileNotFoundError(f"no chunk*.npz in {emb_dir}")
    for path in files:
        z = np.load(path)
        for s, tid, y, n in zip(z["split"], z["ids"], z["y"], z["lengths"]):
            if str(s) in rows:
                rows[str(s)]["ids"].append(str(tid))
                rows[str(s)]["y"].append(int(y))
                rows[str(s)]["lengths"].append(int(n))
    task_of = read_task_map(splits_file, {i for r in rows.values() for i in r["ids"]})
    out = {}
    for n, r in rows.items():
        missing = [i for i in r["ids"] if i not in task_of]
        if missing:
            raise ValueError(f"{len(missing)} {n} traces have no task_id in {splits_file}, e.g. {missing[0]}")
        code, n_prob = problem_codes(r["ids"], task_of)
        out[n] = {"ids": r["ids"], "y": np.array(r["y"]), "lengths": np.array(r["lengths"]), "problem": code, "n_problems": n_prob}
    return out


def draw_counts(n_problems: int, n: int, seed: int) -> np.ndarray:
    """[n, n_problems]: how often each problem is drawn in each resample (n_problems draws with replacement). The
    draws are those of src/utils/cp_problems.bootstrap_coverage for the same seed, so with a fixed threshold the
    coverage intervals are identical to that helper's."""
    draw = np.random.default_rng(seed).integers(0, n_problems, size=(n, n_problems))
    return np.stack([np.bincount(row, minlength=n_problems) for row in draw])


@dataclass
class Resamples:
    """Trace weights [n, traces] of the cal and test splits on every resample (a trace's weight is the number of
    times its problem was drawn); cal_w is None when the calibration split is not resampled."""

    test_w: np.ndarray
    cal_w: np.ndarray | None
    cal_y: np.ndarray
    test_y: np.ndarray
    test_lengths: np.ndarray

    @classmethod
    def build(cls, problems: dict, n: int = 1000, seed: int = 0, resample_cal: bool = False) -> "Resamples":
        t, c = problems["test"], problems["cal"]
        test_w = draw_counts(t["n_problems"], n, seed)[:, t["problem"]]
        cal_w = draw_counts(c["n_problems"], n, seed + 1)[:, c["problem"]] if resample_cal else None
        return cls(test_w=test_w, cal_w=cal_w, cal_y=c["y"], test_y=t["y"], test_lengths=t["lengths"])

    def check(self, logits: dict) -> None:
        """The saved logits must list the same traces, in the same order, as the cache."""
        for name, y, lengths in (("cal", self.cal_y, None), ("test", self.test_y, self.test_lengths)):
            ly = np.asarray(logits[name]["y"])
            if len(ly) != len(y) or not np.array_equal(ly, y):
                raise ValueError(f"the {name} logits do not match the cache order (labels differ)")
            if lengths is not None and not np.array_equal([len(l) for l in logits[name]["logits"]], lengths):
                raise ValueError(f"the {name} logits do not match the cache order (lengths differ)")


def weighted_threshold(label_scores: np.ndarray, w: np.ndarray, alpha: float) -> np.ndarray:
    """[n] split conformal thresholds: per row of weights w [n, m], the ceil((1 - alpha)(M + 1))-th smallest label
    score of the multiset where score i appears w[b, i] times (M = its size); +inf when that rank exceeds M."""
    order = np.argsort(label_scores, kind="stable")
    s, cw = label_scores[order], np.cumsum(w[:, order], axis=1)
    total = cw[:, -1]
    k = np.ceil((1 - alpha) * (total + 1)).astype(np.int64)   # the same float expression as cp_eval.calibrate
    idx = np.argmax(cw >= k[:, None], axis=1)
    return np.where(k > total, np.inf, s[idx])


def samples(r: Resamples, logits: dict, alpha: float) -> dict:
    """Test coverage and relative set size of one checkpoint on every resample."""
    r.check(logits)
    cal_scores = [cp_eval.hps(cp_eval.softmax(l)) for l in logits["cal"]["logits"]]
    test_scores = [cp_eval.hps(cp_eval.softmax(l)) for l in logits["test"]["logits"]]
    cal_label = cp_eval.label_scores(cal_scores, r.cal_y)
    n = r.test_w.shape[0]
    if r.cal_w is None:
        q = np.full(n, cp_eval.calibrate(cal_label, alpha))
    else:
        q = weighted_threshold(cal_label, r.cal_w, alpha)
    test_label = cp_eval.label_scores(test_scores, r.test_y)
    flat = np.concatenate(test_scores)
    starts = np.concatenate([[0], np.cumsum(r.test_lengths)[:-1]])
    covered = test_label[None, :] <= q[:, None]                                          # [n, traces]
    uq, inv = np.unique(q, return_inverse=True)                                          # few distinct thresholds
    rel = np.stack([np.add.reduceat((flat <= v).astype(np.float64), starts) for v in uq]) / r.test_lengths[None, :]
    rel = rel[inv]
    w = r.test_w.astype(np.float64)
    tot = w.sum(axis=1)
    return {"coverage": (w * covered).sum(axis=1) / tot, "size_rel": (w * rel).sum(axis=1) / tot}


def interval(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.quantile(np.asarray(x, dtype=float), [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def n_resamples_note(r: Resamples, problems: dict) -> str:
    cal = f"{problems['cal']['n_problems']} calibration problems resampled and the threshold recalibrated" if r.cal_w is not None else "threshold calibrated once on the whole calibration split"
    return (f"{r.test_w.shape[0]} resamples of the {problems['test']['n_problems']} test problems ({len(r.test_y)} traces), {cal}; "
            f"seed fixed, the same resamples for every checkpoint (paired)")

