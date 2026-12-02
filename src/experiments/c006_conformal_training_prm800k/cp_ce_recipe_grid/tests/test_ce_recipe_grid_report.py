"""The measures of the cp_ce_recipe_grid report: epochs of validation-loss descent, the pre-drop convergence window, the
pass rule, the ranking, and one run entry end to end with its test hit rates and problem-bootstrap coverage intervals
(no GPU)."""

import json

import numpy as np
import pytest
import torch

from src.experiments.c006_conformal_training_prm800k.cp_ce_recipe_grid.report import (
    check_order, descent_epochs, figures, rank, recipe_text, run_entry, shown_recipes, eval_test, to_markdown, train_change, verdict)
from src.utils import cp_convergence as cv
from src.utils.cp_ckpt_report import eval_at
from src.utils.cp_problems import bootstrap_coverage, conformal_hits
from src.utils.cp_data import Split
from src.utils.cp_sweep import load_logits, save_run
from src.utils.cp_train import train

RULE = {"train_tol": 0.01, "min_descent": 10}

# ---------------------------------------------------------------- epochs of descent


def test_descent_is_the_epoch_of_the_minimum_on_v_shaped_curves():
    for m in (3, 7, 25, 60, 98):
        y = np.abs(np.arange(1, 101) - m) + 1.0          # falls until epoch m, rises after
        assert descent_epochs(y) == m
    for m in (1, 2):                                     # at the first epochs the end of the running mean may answer 1
        assert descent_epochs(np.abs(np.arange(1, 101) - m) + 1.0) <= 2


def test_descent_of_a_monotone_curve_and_of_a_flat_curve():
    assert descent_epochs(np.linspace(2, 1, 50)) == 50   # never turns: falls through the last epoch
    assert descent_epochs(np.linspace(1, 2, 50)) == 1    # rises from the first epoch
    assert descent_epochs(np.ones(30)) == 1              # ties: the earliest


def test_descent_ignores_a_one_epoch_dip_that_the_running_mean_absorbs():
    y = 1.0 + 0.03 * np.abs(np.arange(1, 101) - 30)      # minimum at epoch 30
    y[4] = 0.98                                          # one noisy epoch below the true minimum
    assert int(np.argmin(y)) + 1 == 5 and descent_epochs(y) == 30


def test_descent_is_invariant_to_shift_and_positive_scale():
    rng = np.random.default_rng(0)
    y = np.concatenate([np.linspace(3, 1, 40), np.linspace(1, 2, 60)]) + 0.05 * rng.normal(size=100)
    assert descent_epochs(y) == descent_epochs(2.5 * y + 7)


# ---------------------------------------------------------------- training-loss change


def _hist(cls):
    return [{"cls": float(c)} for c in cls]


def test_pre_drop_window_is_the_rule_on_the_epochs_before_the_first_drop():
    pre = 1.0 + 0.001 * np.sin(np.arange(250))          # flat at the peak rate
    post = np.linspace(1.0, 0.5, 250)                    # still moving after the drops
    cls = np.concatenate([pre, post])
    t = train_change(_hist(cls), {"schedule": "step", "lr_milestones": [250, 375]})
    assert t["rel_change"] == cv.relative_change(cls) and t["rel_change"] > 0.01
    assert t["pre_drop"]["epochs"] == 250
    assert t["pre_drop"]["rel_change"] == cv.relative_change(cls[:250]) and t["pre_drop"]["rel_change"] < 0.01
    assert t["pre_drop"]["abs_change"] == cv.absolute_change(cls[:250])
    # other schedules carry milestones in their config but have no drop
    for s in ("constant", "cosine"):
        assert train_change(_hist(cls), {"schedule": s, "lr_milestones": [250, 375]})["pre_drop"] is None


# ---------------------------------------------------------------- pass rule and ranking


def _entry(tag, rel, descent, vmin, gap, arch="mlp"):
    e = {"tag": tag, "arch": arch, "train": {"rel_change": rel}, "val_loss": {"descent_epochs": descent, "min": vmin, "gap": gap}}
    e.update(verdict(e, **RULE))
    return e


def test_pass_needs_both_a_flat_training_loss_and_ten_epochs_of_descent():
    assert _entry("a", 0.005, 10, 1, 0)["pass"]
    assert not _entry("b", 0.01, 50, 1, 0)["pass"]       # 1% is not below 1%
    assert not _entry("c", 0.0, 9, 1, 0)["pass"]
    assert not _entry("d", None, 50, 1, 0)["pass"]       # a history too short to measure
    v = _entry("e", 0.5, 3, 1, 0)
    assert not v["pass"] and not v["train_flat"] and not v["val_descends"]


def test_ranking_keeps_passing_runs_only_ordered_by_minimum_then_gap():
    es = [_entry("a", 0.001, 20, 0.9, 0.3), _entry("b", 0.001, 20, 0.8, 0.5), _entry("c", 0.001, 20, 0.8, 0.1),
          _entry("d", 0.5, 20, 0.1, 0.0), _entry("e", 0.001, 2, 0.2, 0.0)]
    assert [e["tag"] for e in rank(es)] == ["c", "b", "a"]
    r = rank(es)
    assert all(e["pass"] for e in r)
    assert all((x["val_loss"]["min"], x["val_loss"]["gap"]) <= (y["val_loss"]["min"], y["val_loss"]["gap"]) for x, y in zip(r, r[1:]))
    shown, fallback = shown_recipes(es, 2)
    assert [e["tag"] for e in shown] == ["c", "b"] and not fallback
    shown, fallback = shown_recipes([e for e in es if not e["pass"]], 5)   # none passes: the best by the same order
    assert [e["tag"] for e in shown] == ["d", "e"] and fallback


# ---------------------------------------------------------------- one run end to end


def _toy(n, rng, name):
    s = Split()
    for i in range(n):
        T = int(rng.integers(5, 12))
        t = int(rng.integers(0, T))
        e = rng.normal(size=(T, 8)).astype(np.float16)
        e[t, 0] += 1.5
        s.emb.append(torch.as_tensor(e)); s.y.append(t); s.ids.append(f"{name}{i}")
    return s


def test_run_entry_reads_the_history_and_both_checkpoints(tmp_path):
    rng = np.random.default_rng(0)
    splits = {n: _toy(80, rng, n) for n in ("train_cls", "train_size", "val", "cal", "test")}
    alphas = [0.05, 0.1, 0.2]
    hp = {"mode": "ce", "cls_splits": ["train_cls", "train_size"], "size_splits": [], "lr": 3e-3, "weight_decay": 0.5, "batch_size": 32, "epochs": 8,
          "alpha": 0.1, "width": 16, "dropout": 0.1, "arch": "mlp", "standardize": True, "input_dropout": 0.3, "schedule": "step", "lr_milestones": [4, 6],
          "lr_gamma": 0.1, "warmup_epochs": 2, "best_alphas": alphas, "best_top1": True, "best_val_loss": True, "log_val_loss": True, "save_last": True}
    out = train(splits, hp, 0, ["val", "cal", "test"])
    stem = tmp_path / "run"
    save_run(stem, hp, 0, out, splits)
    meta = json.loads((tmp_path / "run.json").read_text())
    problems = [f"p{i // 4}" for i in range(80)]           # 20 test problems of 4 traces each
    e = run_entry("run", stem, meta, alphas, {"train_tol": 0.01, "min_descent": 3}, problems, test_y=splits["test"].y)
    vl = [h["val_loss"] for h in out["history"]]
    assert e["val_loss"]["min_epoch"] == int(np.argmin(vl)) + 1 and e["val_loss"]["min"] == min(vl)
    assert abs(e["val_loss"]["gap"] - (vl[-1] - min(vl))) < 1e-12 and e["val_loss"]["gap"] >= 0
    assert e["val_top1"]["peak"] == max(h["val_top1"] for h in out["history"]) >= e["val_top1"]["last"]
    assert e["train"]["pre_drop"]["epochs"] == 4 and e["epochs"] == 8
    b = e["val_loss"]["min_epoch"] - 1
    assert e["val_size"]["min_loss"]["0.1"] == out["history"][b]["val_size_rel_a0.1"] and e["val_size"]["last"]["0.2"] == out["history"][-1]["val_size_rel_a0.2"]
    for ck, f in (("min_loss", "run.best_val_loss.npz"), ("last", "run.last.npz")):
        for a in alphas:   # the light test evaluation agrees with the shared checkpoint evaluation
            ref = eval_at(load_logits(tmp_path / f), a)["test"]
            assert all(abs(e["test"][ck][str(a)][k] - ref[k]) < 1e-12 for k in ("size_rel", "coverage", "size"))
    assert eval_test(load_logits(tmp_path / "run.last.npz"), [0.1])["0.1"].items() <= e["test"]["last"]["0.1"].items()
    for ck, f in (("min_loss", "run.best_val_loss.npz"), ("last", "run.last.npz")):
        lg = load_logits(tmp_path / f)
        h = e["test_hits"][ck]   # the hit rates of the shared checkpoint evaluation, non-decreasing in k
        assert h == {k: v for k, v in eval_at(lg, 0.1)["probe"].items() if k.startswith("top")}
        assert h["top1"] <= h["top3"] <= h["top5"] <= h["top8"] <= 1
        for a in alphas:
            t = e["test"][ck][str(a)]
            hits = conformal_hits(lg, a)   # one threshold, calibrated on cal: its mean is the reported coverage
            assert abs(hits.mean() - t["coverage"]) < 1e-12
            assert t["coverage_ci"] == list(bootstrap_coverage(hits, problems, 1000, 0, 0.95))   # 1,000 resamples, seed 0
            assert 0 <= t["coverage_ci"][0] <= t["coverage_ci"][1] <= 1
    assert recipe_text(e) == "peak rate 3e-3, step decay (×0.1 after epochs 4 and 6), weight decay 0.5, input dropout 0.3"
    md = to_markdown([e], alphas, {"mlp": "per-step MLP"}, {"train_tol": 0.01, "min_descent": 3}, ["x.png"])
    assert "## per-step MLP: all runs, training and validation loss" in md and "| 3e-3 | step decay (×0.1 after epochs 4 and 6) | 0.5 | 0.3 |" in md
    assert "at least 3 epochs of descent" in md
    assert "## per-step MLP: all runs, test top-k hit rates and coverage with its 95% interval over test problems" in md
    assert "over 1,000 bootstrap resamples of the test problems (seed 0;" in md
    lo, hi = e["test"]["last"]["0.1"]["coverage_ci"]
    assert f"| 3e-3 | step decay (×0.1 after epochs 4 and 6) | 0.5 | 0.3 | last | {e['test_hits']['last']['top1']:.3f} |" in md and f"({lo:.3f}–{hi:.3f})" in md
    names = figures([e], {"run": {k: np.array([h[k] for h in out["history"]]) for k in ("cls", "val_loss", "val_top1", "val_size_rel_a0.1")}},
                    {"mlp": "per-step MLP"}, 5, tmp_path / "plots")
    assert len(names) == 6 and all((tmp_path / "plots" / n).exists() for n in names)


def test_check_order_rejects_logits_out_of_step_with_the_problems():
    lg = {"test": {"logits": [np.zeros(3)] * 4, "y": np.array([0, 1, 2, 0])}}
    check_order("run", lg, ["a", "a", "b", "b"], np.array([0, 1, 2, 0]))
    with pytest.raises(SystemExit):
        check_order("run", lg, ["a", "a", "b"], None)                          # one trace short
    with pytest.raises(SystemExit):
        check_order("run", lg, ["a", "a", "b", "b"], np.array([0, 1, 0, 2]))   # same count, other order
