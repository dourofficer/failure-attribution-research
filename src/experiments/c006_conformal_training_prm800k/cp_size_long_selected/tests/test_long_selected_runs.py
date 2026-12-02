"""The run list of cp_size_long_selected (exactly the 24 listed fine-tunes and 6 controls, 300 epochs, decay after 150
and 225, every other hyperparameter as cp_size_weight_grid builds it for the same configuration from the best start)
and the report's comparison with the 150-epoch counterparts (no GPU)."""

import copy
import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.experiments.c006_conformal_training_prm800k.cp_size_long_selected.report import headline_rows, table_markdown
from src.experiments.c006_conformal_training_prm800k.cp_size_long_selected.runs import CONTROL, selected_runs

REPO = Path(__file__).resolve().parents[5]
CFG = REPO / "scripts/experiments/c006_conformal_training_prm800k/cp_size_long_selected/config.yaml"
GRID_CFG = REPO / "scripts/experiments/c006_conformal_training_prm800k/cp_size_weight_grid/config.yaml"
CHANGED = {"epochs": (300, 150), "lr_milestones": ([150, 225], [75, 112])}   # this experiment, the 150-epoch one

EXPECTED = [   # (scorer, method, loss, alpha, weight), as asked
    ("mlp", "inbatch", "prob_tau0.1", 0.05, 2.0), ("mlp", "inbatch", "prob_tau0.1", 0.1, 0.5), ("mlp", "inbatch", "prob_tau0.1", 0.2, 0.5),
    ("mlp", "inbatch", "logprob_tau0.5", 0.05, 1.25), ("mlp", "inbatch", "logprob_tau0.5", 0.1, 0.5), ("mlp", "inbatch", "logprob_tau0.5", 0.2, 1.5),
    ("transformer", "inbatch", "prob_tau0.1", 0.05, 0.1), ("transformer", "inbatch", "prob_tau0.1", 0.1, 0.1), ("transformer", "inbatch", "prob_tau1", 0.2, 0.5),
    ("transformer", "inbatch", "logprob_tau0.5", 0.05, 2.0), ("transformer", "inbatch", "logprob_tau0.5", 0.1, 0.25), ("transformer", "inbatch", "logprob_tau0.5", 0.2, 0.1),
    ("mlp", "learned", "prob_tau0.1", 0.05, 0.1), ("mlp", "learned", "prob_tau0.1", 0.1, 0.75), ("mlp", "learned", "prob_tau0.1", 0.2, 2.0),
    ("mlp", "learned", "logprob_tau0.5", 0.05, 0.5), ("mlp", "learned", "logprob_tau0.5", 0.1, 2.0), ("mlp", "learned", "logprob_tau0.5", 0.2, 1.0),
    ("transformer", "learned", "prob_tau1", 0.05, 0.1), ("transformer", "learned", "prob_tau1", 0.1, 0.1), ("transformer", "learned", "prob_tau0.1", 0.2, 2.0),
    ("transformer", "learned", "logprob_tau0.5", 0.05, 1.0), ("transformer", "learned", "logprob_tau0.5", 0.1, 1.5), ("transformer", "learned", "logprob_tau0.5", 0.2, 1.5),
]


def _fake_start(tmp_path) -> dict:
    for arm in ("ce_mlp", "ce_transformer"):
        (tmp_path / "ce" / arm).mkdir(parents=True, exist_ok=True)
        (tmp_path / "ce" / arm / "best.json").write_text(json.dumps({"qwen3_5_9b": {"tag": "qwen3_5_9b"}}))
    return {"out": str(tmp_path / "ce"), "arms": {"mlp": "ce_mlp", "transformer": "ce_transformer"}, "tag": None,
            "stem": "{out}/{arm}/sweep/{tag}", "suffix": {"last": "last", "best": "best_val_loss"}}


def _params(path: Path, tmp_path, smoke: bool = False) -> dict:
    p = yaml.safe_load(path.read_text())["params"]
    if smoke:
        from src.utils.cp_runs import deep_merge
        p = deep_merge(p, p["smoke"])
    return {**p, "start_from": _fake_start(tmp_path)}


def test_the_run_list_is_the_24_listed_fine_tunes_and_6_controls_at_300_epochs(tmp_path):
    runs = selected_runs(_params(CFG, tmp_path), tmp_path / "out")
    assert len(runs) == 30 and len({str(r["stem"]) for r in runs}) == 30
    ft = [r for r in runs if r["method"] != CONTROL]
    assert sorted((r["scorer"], r["method"], r["loss"], r["alpha"], r["weight"]) for r in ft) == sorted(EXPECTED)
    ctrl = [r for r in runs if r["method"] == CONTROL]
    assert sorted((r["scorer"], r["alpha"]) for r in ctrl) == sorted((s, a) for s in ("mlp", "transformer") for a in (0.05, 0.1, 0.2))
    assert all(r["hp"]["mode"] == "ce" and "lam" not in r["hp"] for r in ctrl)
    assert all(r["hp"]["epochs"] == 300 and r["hp"]["lr_milestones"] == [150, 225] for r in runs)
    assert all(r["hp"]["start"] == "best" and r["hp"]["init_from"].endswith(".best_val_loss.pt") for r in runs)
    # the per-run layout of cp_size_weight_grid/from_best
    assert {str(r["stem"].relative_to(tmp_path / "out")) for r in ctrl} == {f"{s}/control/qwen3_5_9b_a{a}" for s in ("mlp", "transformer") for a in (0.05, 0.1, 0.2)}
    assert "mlp/inbatch_prob_tau0.1/qwen3_5_9b_a0.05_w2.0" in {str(r["stem"].relative_to(tmp_path / "out")) for r in ft}


def test_every_other_hyperparameter_equals_that_of_the_150_epoch_run(tmp_path):
    grid_runs = importlib.import_module("src.experiments.c006_conformal_training_prm800k.cp_size_weight_grid.runs").grid_runs   # test only
    mine = selected_runs(_params(CFG, tmp_path), tmp_path / "out")
    theirs = {str(r["stem"].relative_to(tmp_path / "out")): r for r in grid_runs(_params(GRID_CFG, tmp_path), tmp_path / "out", "best")}
    for r in mine:
        other = theirs[str(r["stem"].relative_to(tmp_path / "out"))]
        assert (r["scorer"], r["method"], r["loss"], r["alpha"], r["weight"]) == (other["scorer"], other["method"], other["loss"], other["alpha"], other["weight"])
        for k, (now, before) in CHANGED.items():
            assert r["hp"][k] == now and other["hp"][k] == before
        same = lambda hp: {k: v for k, v in hp.items() if k not in CHANGED}   # noqa: E731
        assert same(r["hp"]) == same(other["hp"])
        assert list(r["hp"]) == list(other["hp"])   # same keys in the same order


def test_every_other_hyperparameter_equals_the_saved_hp_of_the_150_epoch_run():
    """Against the hp each 150-epoch run of cp_size_weight_grid/from_best saved (skipped when those files are absent)."""
    p = yaml.safe_load(CFG.read_text())["params"]
    best = Path(p["start_from"]["out"])
    cp = REPO / p["counterpart"]["out"]
    if not (REPO / best / "ce_mlp" / "best.json").exists() or not cp.exists():
        pytest.skip("no cp_ce_converged or cp_size_weight_grid/from_best outputs here")
    p["start_from"] = {**p["start_from"], "out": str(REPO / best)}
    for r in selected_runs(p, Path("out")):
        f = cp / r["stem"].relative_to("out")
        saved = json.loads(f.with_name(f.name + ".json").read_text())["hp"]
        hp = {k: v for k, v in r["hp"].items() if k not in CHANGED}
        hp["init_from"] = str(Path(hp["init_from"]).relative_to(REPO))
        assert hp == {k: v for k, v in saved.items() if k not in CHANGED}
        assert saved["epochs"] == 150 and saved["lr_milestones"] == [75, 112]


def test_smoke_runs_the_same_list_on_the_smoke_cache(tmp_path):
    full = selected_runs(_params(CFG, tmp_path), tmp_path / "out")
    smoke = selected_runs(_params(CFG, tmp_path, smoke=True), tmp_path / "out")
    assert [str(r["stem"]) for r in smoke] == [str(r["stem"]) for r in full]
    assert all(r["hp"]["batch_size"] == 8 for r in smoke)


@pytest.mark.parametrize("bad", [{"scorer": "mlp", "method": "inbatch", "loss": "prob_tau0.1", "alpha": 0.05, "weight": 2.0},   # listed twice
                                 {"scorer": "mlp", "method": "inbatch", "loss": "prob_tau3", "alpha": 0.05, "weight": 2.0},     # unknown loss
                                 {"scorer": "mlp", "method": "inbatch", "loss": "prob_tau0.1", "alpha": 0.3, "weight": 2.0}])   # alpha without a control
def test_a_wrong_or_repeated_run_is_refused(tmp_path, bad):
    p = copy.deepcopy(_params(CFG, tmp_path))
    p["selected"]["runs"].append(bad)
    with pytest.raises(ValueError):
        selected_runs(p, tmp_path / "out")


# ---------------------------------------------------------------- report


def _blk(v, t, cov=0.9):
    return {"val": {"size_rel": v}, "test": {"size_rel": t, "coverage": cov}, "probe": {}}


def _ft(sel_epoch, last_epoch, val, test, test_last):
    return {"method": "learned", "loss": "prob_tau1", "weight": 0.5, "epoch": {"soft": sel_epoch, "last": last_epoch},
            "ck": {"soft": _blk(val, test), "last": _blk(val, test_last)}}


def _ctrl(last_epoch, t):
    return {"method": CONTROL, "loss": None, "weight": None, "epoch": {"val_loss": 4, "soft_prob_tau1": 6, "last": last_epoch},
            "ck": {"val_loss": _blk(0.4, t), "soft_prob_tau1": _blk(0.38, t - 0.02), "last": _blk(0.5, t + 0.1)}}


BASE = {"best": {"epoch": 14, **_blk(0.4, 0.63)}, "last": {"epoch": 500, **_blk(0.45, 0.66)}}


def test_each_row_puts_the_300_epoch_numbers_beside_its_150_epoch_counterpart():
    long_ft, short_ft = _ft(220, 300, 0.30, 0.50, 0.52), _ft(90, 150, 0.35, 0.58, 0.60)
    long_c, short_c = _ctrl(300, 0.62), _ctrl(150, 0.64)
    rows = headline_rows([long_ft], long_c, BASE, {id(long_ft): short_ft, id(long_c): short_c}, "soft", "val_loss", ["prob_tau1"])
    assert [r["kind"] for r in rows] == ["baseline", "control", "control_soft", "fine_tune"]
    ft = rows[-1]
    assert (ft["epoch"], ft["epoch_last"], ft["short"]["epoch"], ft["short"]["epoch_last"]) == (220, 300, 90, 150)
    assert ft["vs_short"] == pytest.approx(-0.08) and ft["vs_short_last"] == pytest.approx(-0.08)
    assert ft["vs_control"] == pytest.approx(-0.12) and ft["vs_like"] == pytest.approx(-0.10) and ft["vs_base"] == pytest.approx(-0.13)
    for k in ("kind", "method", "loss", "weight", "epoch", "val_size", "test_size", "coverage", "coverage_ci", "test_size_last", "coverage_last"):
        assert k in ft   # the keys the downstream script reads
    ctrl = rows[1]
    assert ctrl["epoch"] == 4 and ctrl["vs_short"] == pytest.approx(-0.02) and ctrl["short"]["epoch_last"] == 150
    md = table_markdown(rows, {"losses": {"prob_tau1": "probability, τ 1"}, "methods": {"learned": "learned threshold"}}, "val_loss")
    assert "| learned threshold, probability, τ 1 | 0.5 | 90 / 220 | 0.350 / 0.300 | 0.580 | 0.500 | -0.080 |" in md


def test_a_missing_counterpart_leaves_its_cells_empty():
    long_ft, long_c = _ft(220, 300, 0.30, 0.50, 0.52), _ctrl(300, 0.62)
    rows = headline_rows([long_ft], long_c, None, {}, "soft", "val_loss", ["prob_tau1"])
    assert all(r["short"] is None and r["vs_short"] is None for r in rows)
    assert rows[0]["kind"] == "control" and rows[-1]["vs_base"] is None


def test_the_intervals_against_the_150_epoch_run_are_paired():
    long_ft, short_ft = _ft(220, 300, 0.30, 0.50, 0.52), _ft(90, 150, 0.35, 0.58, 0.60)
    long_c, short_c = _ctrl(300, 0.62), _ctrl(150, 0.64)
    noise = np.random.default_rng(0).normal(size=500)
    shift = {id(long_ft): 0.50, id(short_ft): 0.58, id(long_c): 0.62, id(short_c): 0.64}

    def boot(obj, ck):
        if isinstance(obj, str):
            return None
        return {"size_rel": shift[id(obj)] + 0.1 * noise, "coverage": 0.9 + 0.01 * noise}

    rows = headline_rows([long_ft], long_c, None, {id(long_ft): short_ft, id(long_c): short_c}, "soft", "val_loss", ["prob_tau1"], boot=boot)
    ft = rows[-1]
    assert ft["vs_short_ci"] == pytest.approx((-0.08, -0.08), abs=1e-12)
    lo, hi = ft["short"]["coverage_ci"]
    assert lo < 0.9 < hi
