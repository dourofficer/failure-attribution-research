"""The evaluation and convergence entries of the pilot's report."""

import numpy as np

from src.experiments.c005_conformal_training_to_convergence.cp_convergence_pilot.report import convergence, eval_checkpoint, run_entry, to_markdown
from src.utils import cp_eval


def _logits(n, rng, sharp):
    ls, y = [], []
    for _ in range(n):
        T = int(rng.integers(5, 15))
        t = int(rng.integers(0, T))
        l = rng.normal(size=T)
        l[t] += sharp
        ls.append(l.astype(np.float32)); y.append(t)
    return {"logits": ls, "y": np.array(y)}


def _splits(seed=0, sharp=2.0):
    rng = np.random.default_rng(seed)
    return {s: _logits(200, rng, sharp) for s in ("val", "cal", "test")}


def test_eval_matches_the_shared_protocols_and_rewards_a_sharper_scorer():
    d = _splits()
    out = eval_checkpoint(d, [0.1, 0.2])
    sc = {s: [cp_eval.hps(cp_eval.softmax(l)) for l in v["logits"]] for s, v in d.items()}
    assert out["0.1"]["val"] == cp_eval.two_fold(sc["val"], d["val"]["y"], 0.1, seed=0)
    direct = cp_eval.cal_then_eval(sc["cal"], d["cal"]["y"], sc["test"], d["test"]["y"], 0.2)
    assert out["0.2"]["test"]["size_rel"] == direct["size_rel"] and out["0.2"]["test"]["coverage"] == direct["coverage"]
    assert out["0.2"]["test"]["size_rel"] <= out["0.1"]["test"]["size_rel"]          # a larger alpha never gives larger sets
    assert out["0.1"]["probe"]["top1"] <= out["0.1"]["probe"]["top3"] <= out["0.1"]["probe"]["top8"]
    sharp = eval_checkpoint(_splits(sharp=6.0), [0.1])
    assert sharp["0.1"]["test"]["size_rel"] < out["0.1"]["test"]["size_rel"]


def test_entry_counts_epochs_from_one_and_skips_an_untrained_size_loss():
    hist = [{"cls": 1.0 / (e + 1), "size": 0.0} for e in range(30)]
    meta = {"hp": {"mode": "ce", "arch": "mlp"}, "history": hist, "best_epoch": 4, "last_epoch": 29}
    e = run_entry("ft_ce_mlp", {"init_from": {"arm": "ce_mlp"}}, "lbl", "finetune", meta, _splits(), _splits(), [0.1])
    assert e["best_epoch"] == 5 and e["last_epoch"] == 30 and e["epochs"] == 30 and e["parent"] == "ce_mlp"
    assert e["convergence"]["size"] is None and e["convergence"]["cls"]["rel_change"] is not None
    assert convergence([{"cls": 1.0, "size": 0.5}] * 20, "dpsm_half")["size"]["converged"]
    md = to_markdown({"bb": {"ft_ce_mlp": e}}, [0.1])
    assert "| lbl | best | 5 |" in md and "| lbl | last | 30 |" in md and "not trained" in md
