"""Stability numbers and the ranking of cp_regularisation (no GPU)."""

import numpy as np

from src.experiments.c005_conformal_training_to_convergence.cp_regularisation.report import ranking, stability


def _history(top1, size, cls, val_loss):
    return [{"val_top1": t, "val_size_rel_a0.1": s, "cls": c, "val_loss": v} for t, s, c, v in zip(top1, size, cls, val_loss)]


def test_stability_numbers_on_a_known_history():
    top1 = [0.2, 0.4, 0.4, 0.3, 0.3, 0.35]
    size = [0.6, 0.5, 0.55, 0.7, 0.8, 0.75]
    cls = [2.0, 1.0, 0.5, 0.2, 0.1, 0.1]
    val = [2.1, 1.9, 2.0, 2.3, 2.5, 2.6]
    s = stability(_history(top1, size, cls, val), best_epoch=2, alphas=[0.1], window=3)
    t = s["top1"]
    assert t["peak"] == 0.4 and t["peak_epoch"] == 2 and t["last"] == 0.35       # ties: the earliest epoch
    assert np.isclose(t["tail_mean"], np.mean([0.3, 0.3, 0.35])) and np.isclose(t["drop"], 0.4 - t["tail_mean"])
    z = s["size"]["0.1"]
    assert z["min"] == 0.5 and z["min_epoch"] == 2 and np.isclose(z["rise"], np.mean([0.7, 0.8, 0.75]) - 0.5)
    assert np.isclose(z["tail_std"], np.std([0.7, 0.8, 0.75]))
    l = s["loss"]
    assert l["train_at_best"] == 1.0 and l["val_at_best"] == 1.9 and np.isclose(l["gap_at_best"], 0.9)
    assert np.isclose(l["gap_tail_mean"], np.mean([2.3 - 0.2, 2.5 - 0.1, 2.6 - 0.1]))
    # a window longer than the run uses the whole run
    assert stability(_history(top1, size, cls, val), 2, [0.1], window=50)["window"] == 6


def test_ranking_orders_by_rise_then_tail_std():
    def arm(rise, std):
        return {"label": "x", "runs": {"mlp": {"size": {"0.1": {"rise": rise, "tail_std": std}}}}}
    arms = {"a": arm(0.10, 0.01), "b": arm(0.02, 0.05), "c": arm(0.02, 0.01), "d": {"label": "y", "runs": {}}}
    assert ranking(arms, "mlp") == ["c", "b", "a"]
