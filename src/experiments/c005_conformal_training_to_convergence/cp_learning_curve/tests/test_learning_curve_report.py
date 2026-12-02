"""Points of the learning curve: ordering by number of traces, the optional full-data point (no GPU)."""

import numpy as np

from src.experiments.c005_conformal_training_to_convergence.cp_learning_curve.report import alpha_markdown, curve, full_data_entry


def _e(n, size_best, size_last):
    blk = lambda s: {"0.1": {"epoch": 3, "val": {"size_rel": s, "top1": 0.4}, "test": {"size_rel": s, "coverage": 0.9}, "probe": {"top1": 0.4, "top5": 0.8}}}
    return {"n": n, "epochs": 200, "best_epoch": 3, "top1_epoch": 4, "best": blk(size_best), "best_top1": blk(size_best + 0.01), "best_size": blk(size_best - 0.05), "last": blk(size_last)}


def test_curve_is_sorted_by_traces_and_ends_with_the_full_data_point():
    arm = {"label": "MLP", "runs": {"4000": _e(4000, 0.5, 0.6), "1000": _e(1000, 0.7, 0.8)}, "full_data": None}
    assert curve(arm, "best", "0.1", "size_rel") == ([1000, 4000], [0.7, 0.5])
    ref = {"bb": {"ce_mlp": {**_e(10000, 0.45, 0.59), "convergence": {}}}}
    arm["full_data"] = full_data_entry(ref, "bb", "ce_mlp", 10000)
    assert curve(arm, "last", "0.1", "size_rel") == ([1000, 4000, 10000], [0.8, 0.6, 0.59])
    assert full_data_entry(None, "bb", "ce_mlp", 10000) is None and full_data_entry(ref, "bb", "ce_other", 10000) is None
    md = alpha_markdown({"lc_mlp": arm}, "0.1")
    assert md.index("| 1,000 |") < md.index("| 4,000 |") < md.index("10,000 (cp_ce_converged)")
    assert "| 0.650 (3) |" in md                                   # the set-size checkpoint stays visible beside the top-1 one
    xs, ys = curve(arm, "best_size", "0.1", "size_rel")
    assert xs == [1000, 4000, 10000] and np.allclose(ys, [0.65, 0.45, 0.4])
