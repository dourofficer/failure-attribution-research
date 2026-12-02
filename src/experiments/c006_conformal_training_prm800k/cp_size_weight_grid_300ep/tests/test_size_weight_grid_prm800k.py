"""The run list of cp_size_weight_grid_300ep on PRM800K (counts, start checkpoints, settings per arm) and the report's
selection on validation and comparisons with the controls (no GPU)."""

import json

import numpy as np
import pytest

from src.experiments.c006_conformal_training_prm800k.cp_size_weight_grid_300ep.report import headline_markdown, headline_rows, select_by_val
from src.experiments.c006_conformal_training_prm800k.cp_size_weight_grid_300ep.runs import CONTROL, grid_runs

PARAMS = {
    "inputs": {"bb": {}},
    "base": {"mode": "ce", "epochs": 150, "save_last": True, "cls_splits": ["train_cls", "train_size"], "size_splits": []},
    "scorers": {"mlp": {"arch": "mlp", "lr": 3e-4, "schedule": "cosine", "weight_decay": 0.1, "input_dropout": 0.0},
                "transformer": {"arch": "transformer", "layers": 1, "lr": 1e-4, "schedule": "step", "weight_decay": 0.5, "input_dropout": 0.3}},
    "losses": {"logprob_tau0.5": {"size_space": "log", "tau": 0.5}, "prob_tau0.1": {"size_space": "prob", "tau": 0.1}, "prob_tau1": {"size_space": "prob", "tau": 1.0}},
    "methods": {"learned": {"mode": "dpsm_half", "gamma": 0.05, "q0": "exact"}, "inbatch": {"mode": "inbatch", "epoch_exact_q": True}},
    "grid": {"scorers": ["mlp", "transformer"], "losses": ["logprob_tau0.5", "prob_tau0.1", "prob_tau1"], "methods": ["learned", "inbatch"],
             "alphas": [0.05, 0.1, 0.2], "weights": [0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]},
}


def _params(tmp_path, tag=None):
    for arm in ("ce_mlp", "ce_transformer"):
        (tmp_path / "ce" / arm).mkdir(parents=True)
        (tmp_path / "ce" / arm / "best.json").write_text(json.dumps({"bb": {"tag": "bb"}}))
    return {**PARAMS, "start_from": {"out": str(tmp_path / "ce"), "arms": {"mlp": "ce_mlp", "transformer": "ce_transformer"}, "tag": tag,
                                     "stem": "{out}/{arm}/sweep/{tag}", "suffix": {"last": "last", "best": "best_val_loss"}}}


def test_the_grid_has_288_fine_tunes_and_6_controls_with_distinct_outputs(tmp_path):
    runs = grid_runs(_params(tmp_path), tmp_path / "out", "last")
    assert len(runs) == 294 and len({str(r["stem"]) for r in runs}) == 294
    ctrl = [r for r in runs if r["method"] == CONTROL]
    assert len(ctrl) == 6 and all(r["hp"]["mode"] == "ce" and "lam" not in r["hp"] for r in ctrl)
    ft = [r for r in runs if r["method"] != CONTROL]
    assert all(r["hp"]["mode"] == {"learned": "dpsm_half", "inbatch": "inbatch"}[r["method"]] for r in ft)
    assert all(r["hp"]["lam"] == r["weight"] and r["hp"]["alpha"] == r["alpha"] and r["hp"]["epochs"] == 150 for r in ft)
    assert all(r["hp"]["size_space"] == PARAMS["losses"][r["loss"]]["size_space"] and r["hp"]["tau"] == PARAMS["losses"][r["loss"]]["tau"] for r in ft)
    assert all(r["hp"]["arch"] == r["scorer"] for r in runs) and all(r["hp"]["layers"] == 1 for r in runs if r["scorer"] == "transformer")
    # every run trains on both training splits with no separate set-size split, and takes its scorer's optimiser settings
    assert all(r["hp"]["cls_splits"] == ["train_cls", "train_size"] and r["hp"]["size_splits"] == [] for r in runs)
    for k in ("lr", "schedule", "weight_decay", "input_dropout"):
        assert all(r["hp"][k] == PARAMS["scorers"][r["scorer"]][k] for r in runs)


def test_a_scorer_without_its_optimiser_settings_is_refused(tmp_path):
    p = _params(tmp_path)
    p = {**p, "scorers": {**p["scorers"], "mlp": {"arch": "mlp", "lr": 1e-3}}}
    with pytest.raises(ValueError, match="schedule"):
        grid_runs(p, tmp_path / "out", "last")


def test_the_start_checkpoint_is_the_last_epoch_or_the_lowest_validation_loss_epoch(tmp_path):
    p = _params(tmp_path)
    last = grid_runs(p, tmp_path / "out", "last")
    best = grid_runs(p, tmp_path / "out", "best")
    ce = tmp_path / "ce"
    assert {r["hp"]["init_from"] for r in last if r["scorer"] == "mlp"} == {str(ce / "ce_mlp" / "sweep" / "bb.last.pt")}
    assert all(r["hp"]["init_from"] == str(ce / f"ce_{r['scorer']}" / "sweep" / "bb.best_val_loss.pt") for r in best)
    assert all(r["hp"]["start"] == "best" for r in best)


def test_a_fixed_tag_overrides_best_json(tmp_path):
    runs = grid_runs(_params(tmp_path, tag="qwen3_5_9b"), tmp_path / "out", "last")
    assert all(r["hp"]["init_from"].endswith("/sweep/qwen3_5_9b.last.pt") for r in runs)


def test_controls_evaluate_every_loss_and_fine_tunes_their_own(tmp_path):
    for r in grid_runs(_params(tmp_path), tmp_path / "out", "last"):
        names = [f["name"] for f in r["hp"]["val_soft"]]
        assert names == (PARAMS["grid"]["losses"] if r["method"] == CONTROL else [r["loss"]])
        assert r["hp"]["best_alphas"] == [r["alpha"]]


def _blk(v, t, cov=0.9):
    return {"val": {"size_rel": v}, "test": {"size_rel": t, "coverage": cov}, "probe": {}}


def _entry(w, val, test_sel, test_last, val_last, method="learned", loss="prob_tau1"):
    return {"method": method, "loss": loss, "weight": w, "epoch": {"soft": 3, "last": 150},
            "ck": {"soft": _blk(val, test_sel), "last": _blk(val_last, test_last)}}


CTRL = {"method": CONTROL, "loss": None, "weight": None, "epoch": {"val_loss": 4, "soft_prob_tau1": 6, "last": 150},
        "ck": {"val_loss": _blk(0.4, 0.62), "soft_prob_tau1": _blk(0.38, 0.60), "last": _blk(0.5, 0.70)}}


def test_the_headline_chooses_the_weight_on_real_validation_set_size_and_compares_like_for_like():
    entries = [_entry(0.5, 0.40, 0.60, 0.70, 0.30), _entry(1.0, 0.35, 0.65, 0.66, 0.50), _entry(2.0, 0.35, 0.10, 0.10, 0.60)]
    assert select_by_val(entries, "soft")["weight"] == 1.0     # tie on validation: the smaller weight; test is never used
    assert select_by_val(entries, "last")["weight"] == 0.5     # the last checkpoint is chosen on its own validation set size
    rows = headline_rows(entries, CTRL, None, ["learned"], ["prob_tau1"], "soft", "val_loss")
    ft = next(r for r in rows if r["kind"] == "fine_tune")
    assert ft["weight"] == 1.0 and ft["weight_last"] == 0.5
    assert ft["vs_like"] == pytest.approx(0.05) and ft["vs_control"] == pytest.approx(0.03) and ft["vs_control_last"] == pytest.approx(0.0)
    assert ft["vs_like_ci"] is None and ft["coverage_ci"] is None   # no bootstrap given
    labels = {"losses": {"prob_tau1": "probability, τ 1"}, "methods": {"learned": "learned threshold"}}
    md = headline_markdown(rows, labels, "soft", "val_loss")
    assert "| probability, τ 1, learned threshold | 1 | 3 | 0.350 | 0.650 | +0.050 | +0.030 |  | 0.900 | 0.5 | 0.700 | +0.000 |  | 0.900 |" in md
    assert "control at the epoch of lowest validation soft size, probability, τ 1 | | 6 |" in md


def test_the_headline_intervals_pair_each_fine_tune_with_its_control():
    entries = [_entry(0.5, 0.40, 0.60, 0.70, 0.30)]
    e = entries[0]
    rng = np.random.default_rng(0)
    noise = rng.normal(size=500)
    # every checkpoint's resampled set size moves with the same noise (paired): differences have a degenerate interval
    shift = {(id(e), "soft"): 0.60, (id(e), "last"): 0.70, (id(CTRL), "val_loss"): 0.62, (id(CTRL), "soft_prob_tau1"): 0.60, (id(CTRL), "last"): 0.70}

    def boot(obj, ck):
        return {"size_rel": shift[(id(obj), ck)] + 0.1 * noise, "coverage": 0.9 + 0.01 * noise}

    rows = headline_rows(entries, CTRL, None, ["learned"], ["prob_tau1"], "soft", "val_loss", boot=boot)
    ft = next(r for r in rows if r["kind"] == "fine_tune")
    assert ft["vs_like_ci"] == pytest.approx((0.0, 0.0), abs=1e-12)
    assert ft["vs_control_ci"] == pytest.approx((-0.02, -0.02), abs=1e-12)
    lo, hi = ft["coverage_ci"]
    assert lo < 0.9 < hi
