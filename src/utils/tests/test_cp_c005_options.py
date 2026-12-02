"""Properties of the opt-in options added for the later experiments of campaign C005 (no GPU): nested training
subsets, the best checkpoint at several alphas, loss-only step logging, the absolute convergence change, the shared
run loop (resume), and the checkpoint-report helpers."""

import json

import numpy as np
import torch

from src.utils import cp_convergence as cv
from src.utils import cp_eval, cp_runs
from src.utils.cp_alpha_report import soft_size_log
from src.utils.cp_ckpt_report import conv_cells, eval_at, rolling, soft_sizes
from src.utils.cp_data import Split, merge
from src.utils.cp_sweep import load_logits, save_run
from src.utils.cp_train import input_stats, nested_subset, train


def _toy(n, rng, name=""):
    s = Split()
    for i in range(n):
        T = int(rng.integers(6, 12))
        t = int(rng.integers(0, T))
        e = (3.0 + 5.0 * rng.normal(size=(T, 8))).astype(np.float16)
        e[t, 0] += 20.0
        s.emb.append(torch.as_tensor(e)); s.y.append(t); s.ids.append(f"{name}{i}")
    return s


def _splits(seed=0):
    rng = np.random.default_rng(seed)
    return {"a": _toy(160, rng, "a"), "b": _toy(160, rng, "b"), "val": _toy(100, rng, "v")}


BASE = {"mode": "ce", "cls_splits": ["a", "b"], "size_splits": [], "lr": 3e-3, "weight_decay": 0.1, "batch_size": 32,
        "epochs": 4, "alpha": 0.1, "width": 16, "dropout": 0.1, "arch": "mlp"}


def test_nested_subsets_are_nested_ordered_and_set_the_standardisation():
    d = merge(_splits(), ["a", "b"])
    small, large = nested_subset(d, 40, seed=3), nested_subset(d, 120, seed=3)
    assert len(small) == 40 and len(large) == 120 and set(small.ids) < set(large.ids)
    pos = {tid: i for i, tid in enumerate(d.ids)}
    assert [pos[t] for t in large.ids] == sorted(pos[t] for t in large.ids)          # original order kept
    assert set(nested_subset(d, 40, seed=4).ids) != set(small.ids)                   # the seed matters
    out = train(_splits(), {**BASE, "standardize": True, "save_last": True, "epochs": 1, "train_subset": 40, "subset_seed": 3}, 0, ["val"])
    mean, std = input_stats(small)
    assert torch.allclose(out["state_last"]["mean"], mean) and torch.allclose(out["state_last"]["std"], std)


def test_best_at_each_alpha_is_the_argmin_of_its_validation_curve_and_matches_the_default_selection(tmp_path):
    splits = _splits()
    hp = {**BASE, "epochs": 6, "best_alphas": [0.1, 0.2, 0.3], "save_last": True}
    out = train(splits, hp, 0, ["val", "a"])
    h = out["history"]
    for a, b in out["best_by_alpha"].items():
        curve = [r[f"val_size_rel_a{float(a)}"] for r in h]
        assert b["epoch"] == int(np.argmin(curve)) and b["val"]["size_rel"] == min(curve)
    assert out["best_by_alpha"]["0.1"]["epoch"] == out["best_epoch"]
    for x, y in zip(out["best_by_alpha"]["0.1"]["logits"]["val"], out["logits"]["val"]):
        np.testing.assert_array_equal(x, y)
    # the training itself does not depend on best_alphas
    plain = train(splits, {**hp, "best_alphas": []}, 0, ["val"])
    assert [r["cls"] for r in plain["history"]] == [r["cls"] for r in h] and "best_by_alpha" not in plain
    save_run(tmp_path / "run", {"_tag": "x", **hp}, 0, out, splits)
    meta = json.loads((tmp_path / "run.json").read_text())
    assert set(meta["best_by_alpha"]) == {"0.1", "0.2", "0.3"}
    for a in ("0.1", "0.2", "0.3"):
        assert (tmp_path / f"run.best_a{a}.pt").exists()
        z = load_logits(tmp_path / f"run.best_a{a}.npz")
        for x, y in zip(z["val"]["logits"], out["best_by_alpha"][a]["logits"]["val"]):
            np.testing.assert_array_equal(x, y)
    # the saved weights reproduce the saved logits
    state = torch.load(tmp_path / "run.best_a0.2.pt")
    again = train(splits, {**hp, "best_alphas": [], "lr": 0.0, "epochs": 1, "init_from": str(tmp_path / "run.best_a0.2.pt")}, 1, ["val"])
    assert set(state) == set(out["state_last"])
    for x, y in zip(again["logits_last"]["val"], out["best_by_alpha"]["0.2"]["logits"]["val"]):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


def test_loss_only_logging_records_the_same_losses_without_gradient_norms():
    splits = _splits()
    hp = {**BASE, "mode": "inbatch", "lam": 0.5, "tau": 0.5, "size_space": "log", "log_every": 1, "epochs": 2}
    full, cheap = [], []
    a = train(splits, hp, 0, ["val"], on_step=full.append)
    b = train(splits, {**hp, "log_grads": False}, 0, ["val"], on_step=cheap.append)
    assert len(full) == len(cheap) == 2 * (320 // 32)
    assert all(set(r) == {"step", "epoch", "cls", "size", "q"} for r in cheap)
    assert [r["cls"] for r in full] == [r["cls"] for r in cheap] and [r["size"] for r in full] == [r["size"] for r in cheap]
    assert a["history"] == b["history"]


def test_absolute_change_is_signed_and_opt_in():
    lin = [{"cls": 100.0 - e} for e in range(100)]
    assert cv.absolute_change([h["cls"] for h in lin]) == -10.0
    assert cv.absolute_change([1.0] * 5) == 0.0 and cv.absolute_change([1.0]) is None
    assert "abs_change" not in cv.summary(lin, "cls") and cv.summary(lin, "cls", absolute=True)["abs_change"] == -10.0
    assert "+0.0000" in conv_cells(cv.summary([{"cls": 1.0}] * 20, "cls", absolute=True)) and conv_cells(None).startswith("not trained")


def test_run_jobs_trains_each_job_once_and_resumes(tmp_path, monkeypatch, capsys):
    splits = _splits()
    monkeypatch.setattr(cp_runs, "load_input", lambda params, hp, device: splits)
    params = {"eval_splits": ["val"]}
    hp = {**BASE, "epochs": 1, "backbone": "bb", "depth": 0, "input": 8}
    jobs = [(dict(hp), 0, tmp_path / "x" / "r1"), (dict(hp, lr=1e-3), 0, tmp_path / "y" / "r2")]
    cp_runs.run_jobs(params, jobs, 0, 1, "toy")
    assert (tmp_path / "x" / "r1.json").exists() and (tmp_path / "y" / "r2.json").exists()
    before = (tmp_path / "x" / "r1.json").stat().st_mtime_ns
    cp_runs.run_jobs(params, jobs, 0, 1, "toy")
    assert "nothing to do" in capsys.readouterr().out and (tmp_path / "x" / "r1.json").stat().st_mtime_ns == before
    # shards partition the jobs
    many = [(dict(hp), 0, tmp_path / f"s{i}") for i in range(7)]
    parts = [cp_runs.shard_of(many, s, 3) for s in range(3)]
    assert sorted(str(j[2]) for p in parts for j in p) == sorted(str(j[2]) for j in many)


def test_checkpoint_report_helpers():
    rng = np.random.default_rng(0)
    pi = [cp_eval.softmax(rng.normal(size=int(rng.integers(4, 9)))) for _ in range(30)]
    s = soft_sizes(pi, 0.8)
    assert abs(s["soft_log_tau0.5"] - np.mean([soft_size_log(p, 0.8, 0.5) for p in pi])) < 1e-12
    manual = np.mean([np.mean(1 / (1 + np.exp(-(0.8 - 1 + p) / 0.1))) for p in pi])
    assert abs(s["soft_prob_tau0.1"] - manual) < 1e-12 and 0 < s["soft_prob_tau1"] < 1
    assert np.allclose(rolling([2.0] * 11, 3), 2.0) and np.allclose(rolling(np.arange(9.0), 3)[1:-1], np.arange(1.0, 8.0))
    logits = {sp: {"logits": [rng.normal(size=int(rng.integers(4, 9))) for _ in range(80)], "y": None} for sp in ("val", "cal", "test")}
    for d in logits.values():
        d["y"] = np.array([int(rng.integers(0, len(l))) for l in d["logits"]])
    e = eval_at(logits, 0.2)
    sc = {sp: [cp_eval.hps(cp_eval.softmax(l)) for l in d["logits"]] for sp, d in logits.items()}
    assert e["val"] == cp_eval.two_fold(sc["val"], logits["val"]["y"], 0.2, seed=0)
    assert e["test"]["size_rel"] == cp_eval.cal_then_eval(sc["cal"], logits["cal"]["y"], sc["test"], logits["test"]["y"], 0.2)["size_rel"]
    assert e["probe"]["top1"] <= e["probe"]["top3"] <= e["probe"]["top8"]


def test_best_top1_keeps_the_earliest_epoch_of_maximal_validation_top1_and_its_logits_reproduce_it(tmp_path):
    from src.utils.cp_train import val_loss

    splits = _splits(1)
    hp = {**BASE, "epochs": 8, "best_top1": True, "log_val_loss": True, "best_alphas": [0.2], "save_last": True}
    out = train(splits, hp, 0, ["val", "a"])
    top1 = [r["val_top1"] for r in out["history"]]
    b = out["best_top1"]
    assert b["epoch"] == top1.index(max(top1)) and b["val"]["top1"] == max(top1)
    # the saved logits give that top-1 (the validation protocol's top-1 is the mean over its two halves)
    sc = [cp_eval.hps(cp_eval.softmax(l)) for l in b["logits"]["val"]]
    assert cp_eval.two_fold(sc, np.array(splits["val"].y), 0.1, seed=0)["top1"] == max(top1)
    # the validation loss of that epoch is recomputed from its logits
    assert abs(out["history"][b["epoch"]]["val_loss"] - val_loss(b["logits"]["val"], np.array(splits["val"].y))) < 1e-9
    # both selections are kept side by side, and training does not depend on either option
    assert "best_by_alpha" in out
    plain = train(splits, {**BASE, "epochs": 8}, 0, ["val"])
    assert [r["cls"] for r in plain["history"]] == [r["cls"] for r in out["history"]]
    assert "val_loss" not in plain["history"][0] and "best_top1" not in plain
    save_run(tmp_path / "run", {"_tag": "x", **hp}, 0, out, splits)
    meta = json.loads((tmp_path / "run.json").read_text())
    assert meta["best_top1"]["epoch"] == b["epoch"] and (tmp_path / "run.best_top1.pt").exists()
    for x, y in zip(load_logits(tmp_path / "run.best_top1.npz")["val"]["logits"], b["logits"]["val"]):
        np.testing.assert_array_equal(x, y)
    again = train(splits, {**BASE, "lr": 0.0, "epochs": 1, "save_last": True, "init_from": str(tmp_path / "run.best_top1.pt")}, 1, ["val"])
    for x, y in zip(again["logits_last"]["val"], b["logits"]["val"]):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


class _Record(torch.nn.Module):
    """A stand-in scorer that keeps the input it is given."""

    def forward(self, x, mask):
        self.x = x
        return x.sum(-1)


def _wrapped(**kw):
    from src.utils.cp_scorer import Standardized

    m = Standardized(_Record(), 64, **kw)
    m.mean.fill_(1.0)
    m.std.fill_(2.0)
    return m


def test_input_dropout_and_noise_act_in_training_only_and_never_on_padding():
    torch.manual_seed(0)
    h, mask = torch.randn(8, 30, 64), torch.ones(8, 30, dtype=torch.bool)
    mask[:, 20:] = False
    plain = _wrapped()
    plain(h, mask)
    z = plain.scorer.x
    for kw in ({"input_dropout": 0.3}, {"input_noise": 0.3}, {"input_dropout": 0.5, "input_noise": 0.2}):
        m = _wrapped(**kw)
        m.eval()
        m(h, mask)
        assert torch.equal(m.scorer.x, z)                              # identity in eval mode
        m.train()
        m(h, mask)
        assert (m.scorer.x[:, 20:] == 0).all() and not torch.equal(m.scorer.x, z)   # padding stays zero
        assert set(m.state_dict()) == {"mean", "std"}                   # no new parameters or buffers
    m = _wrapped(input_dropout=0.3).train()
    m(h, mask)
    x = m.scorer.x[:, :20]
    share = (x == 0).float().mean().item()
    assert abs(share - 0.3) < 0.02                                       # expected share of zeros
    kept = x != 0
    assert torch.allclose(x[kept], z[:, :20][kept] / 0.7, atol=1e-5)     # rescaled by 1 / (1 - p)
    m = _wrapped(input_noise=0.3).train()
    m(h, mask)
    assert abs((m.scorer.x[:, :20] - z[:, :20]).std().item() - 0.3) < 0.02
    import pytest

    from src.utils.cp_scorer import build_scorer
    with pytest.raises(ValueError):
        build_scorer(8, {"arch": "mlp", "input_dropout": 0.3})


def test_input_perturbation_changes_training_but_not_evaluation_of_a_given_model():
    splits = _splits()
    a = train(splits, {**BASE, "standardize": True, "epochs": 2, "save_last": True}, 0, ["val"])
    b = train(splits, {**BASE, "standardize": True, "epochs": 2, "save_last": True, "input_dropout": 0.3}, 0, ["val"])
    assert [r["cls"] for r in a["history"]] != [r["cls"] for r in b["history"]]
    c = train(splits, {**BASE, "standardize": True, "epochs": 2, "save_last": True, "input_dropout": 0.0, "input_noise": 0.0}, 0, ["val"])
    assert a["history"] == c["history"]


def test_cosine_schedule_with_warm_up_rises_linearly_then_decays_to_zero():
    from src.utils.cp_train import make_scheduler

    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1.0)
    sched = make_scheduler(opt, {"schedule": "cosine", "warmup_epochs": 2, "epochs": 10}, steps_per_epoch=5)
    lrs = []
    for _ in range(50):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step(); sched.step()
    assert np.allclose(lrs[:10], [(s + 1) / 10 for s in range(10)])
    assert abs(lrs[10] - 1.0) < 1e-12 and all(x >= y for x, y in zip(lrs[10:], lrs[11:])) and lrs[-1] < 0.01
    assert abs(lrs[30] - 0.5) < 1e-12                                     # half way through the decay
    opt2 = torch.optim.SGD([p], lr=1.0)
    assert isinstance(make_scheduler(opt2, {"schedule": "cosine", "epochs": 10}, 5), torch.optim.lr_scheduler.CosineAnnealingLR)


def test_numpy_soft_size_matches_the_training_set_size_loss():
    from src.utils.cp_data import pad_batch
    from src.utils.cp_train import size_loss, soft_size_np

    rng = np.random.default_rng(3)
    logits = [rng.normal(size=int(rng.integers(4, 12))).astype(np.float32) * 3 for _ in range(40)]
    T = max(len(l) for l in logits)
    padded = torch.full((40, T), float("-inf"))
    mask = torch.zeros(40, T, dtype=torch.bool)
    for i, l in enumerate(logits):
        padded[i, : len(l)] = torch.as_tensor(l)
        mask[i, : len(l)] = True
    for space, tau in (("log", 0.5), ("prob", 0.1), ("prob", 1.0)):
        for q in (0.3, 0.9, 0.999):
            ref = size_loss(padded.double(), mask, q, tau, space).item()
            assert abs(soft_size_np(logits, q, tau, space) - ref) < 1e-6


def test_two_fold_soft_size_tends_to_the_real_two_fold_set_size_and_kept_checkpoints_minimise_their_criterion(tmp_path):
    from src.utils.cp_train import two_fold_soft, val_loss

    rng = np.random.default_rng(5)
    logits = [rng.normal(size=int(rng.integers(4, 12))) * 2 for _ in range(120)]
    y = np.array([int(rng.integers(0, len(l))) for l in logits])
    real = cp_eval.two_fold([cp_eval.hps(cp_eval.softmax(l)) for l in logits], y, 0.2, seed=0)["size_rel"]
    assert abs(two_fold_soft(logits, y, 0.2, 1e-9, "prob") - real) < 1e-9          # same halves, same thresholds
    assert two_fold_soft(logits, y, 0.2, 0.1, "prob") != real

    splits = _splits(2)
    forms = [{"name": "log", "size_space": "log", "tau": 0.5}, {"name": "p1", "size_space": "prob", "tau": 1.0}]
    hp = {**BASE, "mode": "inbatch", "lam": 0.7, "tau": 0.5, "size_space": "log", "epochs": 7, "save_last": True,
          "best_val_loss": True, "val_soft": forms[:1], "best_alphas": [0.1]}
    out = train(splits, hp, 0, ["val"])
    h = out["history"]
    vy = np.array(splits["val"].y)
    for name, key in (("best_val_loss", "val_loss"), ("best_val_soft_size_log", "val_soft_size_log")):
        series = [r[key] for r in h]
        assert out[name]["epoch"] == series.index(min(series)) and out[name]["value"] == min(series)
    b = out["best_val_soft_size_log"]
    assert abs(two_fold_soft(b["logits"]["val"], vy, 0.1, 0.5, "log") - b["value"]) < 1e-9    # the saved logits reproduce it
    assert abs(val_loss(out["best_val_loss"]["logits"]["val"], vy) - min(r["val_loss"] for r in h)) < 1e-9
    save_run(tmp_path / "run", {"_tag": "x", **hp}, 0, out, splits)
    meta = json.loads((tmp_path / "run.json").read_text())
    for name in ("best_val_loss", "best_val_soft_size_log"):
        assert meta[name]["epoch"] == out[name]["epoch"] and (tmp_path / f"run.{name}.pt").exists() and (tmp_path / f"run.{name}.npz").exists()
    # under cross-entropy alone (a control) the forms are only evaluated: one checkpoint each, training unchanged
    ce = train(splits, {**BASE, "epochs": 3, "val_soft": forms}, 0, ["val"])
    assert {"best_val_soft_size_log", "best_val_soft_size_p1"} <= set(ce) and "val_soft_size_p1" in ce["history"][0]
    plain = train(splits, {**BASE, "epochs": 3}, 0, ["val"])
    assert [r["cls"] for r in plain["history"]] == [r["cls"] for r in ce["history"]]


def test_save_every_returns_periodic_states_and_leaves_training_unchanged(tmp_path):
    from src.utils.cp_sweep import save_run
    from src.utils.tests.test_cp_c003 import _toy
    rng = np.random.default_rng(3)
    splits = {"a": _toy(60, rng), "val": _toy(40, rng)}
    hp = {"mode": "ce", "arch": "mlp", "cls_splits": ["a"], "size_splits": [], "lr": 3e-3, "weight_decay": 0.1, "batch_size": 16,
          "epochs": 5, "alpha": 0.1, "width": 16, "dropout": 0.0, "save_last": True}
    plain = train(splits, hp, 0, ["val"])
    out = train(splits, {**hp, "save_every": 2}, 0, ["val"])
    assert sorted(out["periodic"]) == [2, 4] and "periodic" not in plain
    assert [r["cls"] for r in plain["history"]] == [r["cls"] for r in out["history"]]
    a, b = out["periodic"][2], out["periodic"][4]
    assert any(not torch.equal(a[k], b[k]) for k in a)
    save_run(tmp_path / "run", {**hp, "save_every": 2}, 0, out, splits)
    assert sorted(p.name for p in tmp_path.glob("run.ep*.pt")) == ["run.ep0002.pt", "run.ep0004.pt"]


def test_step_schedule_multiplies_the_rate_after_each_milestone():
    from src.utils.cp_train import make_scheduler

    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = make_scheduler(opt, {"schedule": "step", "warmup_epochs": 1, "lr_milestones": [4, 6], "epochs": 8}, steps_per_epoch=5)
    lrs = []
    for _ in range(40):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step(); sched.step()
    assert all(abs(x - 0.2 * (i + 1)) < 1e-12 for i, x in enumerate(lrs[:5]))               # warm-up over the first epoch
    assert all(abs(x - 1.0) < 1e-12 for x in lrs[5:20])                 # epochs 2 to 4
    assert all(abs(x - 0.1) < 1e-12 for x in lrs[20:30]) and all(abs(x - 0.01) < 1e-12 for x in lrs[30:])
