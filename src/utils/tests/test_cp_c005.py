"""Properties of the code added for campaign C005: the linear probe, the layer count, standardised input, the
constant schedule, starting from a checkpoint, the half-batch learned threshold, last-epoch outputs, the
convergence helper and the checkpoint hand-over between arms (no GPU)."""

import json

import numpy as np
import torch

from src.utils import cp_convergence as cv
from src.utils.cp_data import Split, merge
from src.utils.cp_runs import arm_runs
from src.utils.cp_scorer import Standardized, StepLinear, build_scorer
from src.utils.cp_sweep import load_logits, save_run
from src.utils.cp_train import input_stats, label_quantile, make_scheduler, train


def _toy(n, rng, shift=0.0, scale=1.0):
    s = Split()
    for i in range(n):
        T = int(rng.integers(6, 12))
        t = int(rng.integers(0, T))
        e = (shift + scale * rng.normal(size=(T, 8))).astype(np.float16)
        e[t, 0] += 4.0 * scale
        s.emb.append(torch.as_tensor(e)); s.y.append(t); s.ids.append(str(i))
    return s


def _splits(seed=0):
    rng = np.random.default_rng(seed)
    return {"a": _toy(160, rng, shift=3.0, scale=5.0), "b": _toy(160, rng, shift=3.0, scale=5.0), "val": _toy(100, rng, shift=3.0, scale=5.0)}


BASE = {"mode": "ce", "cls_splits": ["a", "b"], "size_splits": [], "lr": 3e-3, "weight_decay": 0.1, "batch_size": 32,
        "epochs": 3, "alpha": 0.1, "width": 16, "dropout": 0.1}


def _count(m):
    return sum(p.numel() for p in m.parameters())


def test_linear_probe_scores_each_step_from_that_step_only():
    torch.manual_seed(0)
    model = build_scorer(8, {"arch": "linear"})
    assert isinstance(model, StepLinear) and _count(model) == 9
    h, mask = torch.randn(2, 7, 8), torch.ones(2, 7, dtype=torch.bool)
    mask[1, 5:] = False
    a = model(h, mask)
    h2 = h.clone()
    h2[0, 3] += 5.0
    assert ((a != model(h2, mask)).sum() == 1) and torch.isinf(a[1, 5:]).all()


def test_layer_count_and_the_campaign_parameter_counts():
    tf = build_scorer(4096, {"arch": "transformer", "layers": 1, "width": 64, "dropout": 0.3})
    assert len(tf.layers) == 1 and _count(tf) == 312_512
    assert len(build_scorer(4096, {"width": 64}).layers) == 2
    assert _count(build_scorer(4096, {"arch": "mlp", "width": 64, "dropout": 0.3})) == 270_720
    wrapped = build_scorer(4096, {"arch": "mlp", "width": 64, "standardize": True})
    assert isinstance(wrapped, Standardized) and _count(wrapped) == 270_720   # statistics are buffers, not parameters
    assert {"mean", "std"} <= set(wrapped.state_dict())


def test_standardisation_uses_training_steps_and_is_restored_by_init_from(tmp_path):
    splits = _splits()
    out = train(splits, {**BASE, "standardize": True, "save_last": True, "epochs": 1}, 0, ["val"])
    mean, std = input_stats(merge(splits, ["a", "b"]))
    assert torch.allclose(out["state_last"]["mean"], mean) and torch.allclose(out["state_last"]["std"], std)
    steps = torch.cat([e.float() for e in merge(splits, ["a", "b"]).emb])
    z = (steps - mean) / std
    assert z.mean(0).abs().max() < 1e-4 and (z.std(0, unbiased=False) - 1).abs().max() < 1e-4
    path = tmp_path / "ckpt.pt"
    torch.save(out["state_last"], path)
    # a run on other training traces, started from the checkpoint, keeps the checkpoint's statistics
    other = train(splits, {**BASE, "cls_splits": ["val"], "standardize": True, "save_last": True, "epochs": 1, "init_from": str(path)}, 0, ["val"])
    assert torch.equal(other["state_last"]["mean"], mean) and torch.equal(other["state_last"]["std"], std)


def test_constant_schedule_warms_up_then_holds_and_cosine_is_the_default():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=0.5)
    sched = make_scheduler(opt, {"schedule": "constant", "warmup_epochs": 2, "epochs": 10}, steps_per_epoch=5)
    lrs = []
    for _ in range(50):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step(); sched.step()
    assert np.allclose(lrs[:10], [0.5 * (s + 1) / 10 for s in range(10)]) and np.allclose(lrs[9:], 0.5)
    opt2 = torch.optim.SGD([p], lr=0.5)
    assert isinstance(make_scheduler(opt2, {"epochs": 10}, 5), torch.optim.lr_scheduler.CosineAnnealingLR)
    opt3 = torch.optim.SGD([p], lr=0.5)
    flat = make_scheduler(opt3, {"schedule": "constant", "epochs": 10}, 5)
    for _ in range(3):
        opt3.step(); flat.step()
    assert opt3.param_groups[0]["lr"] == 0.5


def test_init_from_reproduces_the_saved_model(tmp_path):
    splits = _splits()
    hp = {**BASE, "arch": "mlp", "standardize": True, "save_last": True, "schedule": "constant", "warmup_epochs": 1}
    a = train(splits, hp, 0, ["val"])
    path = tmp_path / "a.pt"
    torch.save(a["state_last"], path)
    b = train(splits, {**hp, "lr": 0.0, "epochs": 1, "init_from": str(path)}, 1, ["val"])
    for la, lb in zip(a["logits_last"]["val"], b["logits_last"]["val"]):
        np.testing.assert_array_equal(la, lb)


def test_half_batch_learned_threshold_starts_at_the_exact_quantile_and_learns_the_toy_task():
    rng = np.random.default_rng(0)
    splits = {"a": _toy(200, rng), "b": _toy(200, rng), "val": _toy(200, rng)}
    hp = {**BASE, "mode": "dpsm_half", "epochs": 6, "lam": 0.5, "tau": 0.5, "size_space": "log", "gamma": 0.05,
          "q0": "exact", "width": 32, "log_every": 1}
    steps = []
    out = train(splits, hp, 0, ["val"], on_step=steps.append)
    torch.manual_seed(0)
    q_ref = label_quantile(build_scorer(8, hp), merge(splits, ["a", "b"]), 0.1)
    assert abs(steps[0]["q"] - q_ref) < 1e-9
    assert len(steps) == 6 * (400 // 32)                 # the last incomplete batch is dropped
    assert out["best_val"]["top1"] > 0.8 and out["best_val"]["size_rel"] < 0.5
    assert all(h["size"] > 0 and 0 <= h["q"] <= 1 and "q_exact_d1" in h for h in out["history"])


def test_last_epoch_outputs_equal_the_best_when_the_best_is_the_last(tmp_path):
    splits = _splits()
    out = train(splits, {**BASE, "epochs": 1, "save_last": True}, 0, ["val", "a"])
    assert out["best_epoch"] == out["last_epoch"] == 0 and out["last_val"] == out["best_val"]
    for name in ("val", "a"):
        for x, y in zip(out["logits"][name], out["logits_last"][name]):
            np.testing.assert_array_equal(x, y)
    save_run(tmp_path / "run", {"_tag": "x", **BASE}, 0, out, splits)
    meta = json.loads((tmp_path / "run.json").read_text())
    assert meta["last_epoch"] == 0 and (tmp_path / "run.last.pt").exists()
    assert set(load_logits(tmp_path / "run.npz")) == set(load_logits(tmp_path / "run.last.npz")) == {"val", "a"}
    # without save_last nothing new is returned or written
    plain = train(splits, {**BASE, "epochs": 1}, 0, ["val"])
    assert set(plain) == {"logits", "history", "best_epoch", "best_val"}
    save_run(tmp_path / "plain", BASE, 0, plain, splits)
    assert sorted(p.name for p in tmp_path.glob("plain*")) == ["plain.json", "plain.npz"]


def test_new_options_at_their_defaults_change_nothing():
    splits = _splits()
    for arch in ("transformer", "mlp"):
        old = train(splits, {**BASE, "arch": arch}, 0, ["val"])
        new = train(splits, {**BASE, "arch": arch, "schedule": "cosine", "standardize": False, "layers": 2, "save_last": False}, 0, ["val"])
        assert old["history"] == new["history"]
        for x, y in zip(old["logits"]["val"], new["logits"]["val"]):
            np.testing.assert_array_equal(x, y)


def test_convergence_helper_on_known_series():
    flat = [{"cls": 1.0}] * 30
    assert cv.relative_change([1.0] * 30) == 0.0 and cv.first_converged(flat, "cls") == 10 and cv.stays_converged(flat, "cls") == 10
    # a linear decrease of 1 per epoch from 1000: over N epochs the two windows of k differ by k / (mean of the earlier one)
    lin = [{"cls": 1000.0 - e} for e in range(300)]
    r = cv.relative_change([h["cls"] for h in lin])
    assert abs(r - 30 / np.mean([1000.0 - e for e in range(240, 270)])) < 1e-12
    # the first N is exactly the first prefix that passes the criterion, and the stable N is never earlier
    rng = np.random.default_rng(0)
    noisy = [{"cls": 2 * np.exp(-e / 20) + 0.5 + 0.004 * rng.normal()} for e in range(200)]
    n1, n2 = cv.first_converged(noisy, "cls"), cv.stays_converged(noisy, "cls")
    assert n1 is not None and cv.converged(noisy[:n1], "cls") and not any(cv.converged(noisy[:n], "cls") for n in range(10, n1))
    assert n2 >= n1 and all(cv.converged(noisy[:n], "cls") for n in range(n2, 201))
    # an untrained loss (all zeros) has no relative change
    zero = [{"size": 0.0}] * 50
    assert cv.summary(zero, "size") == {"rel_change": None, "converged": False, "first_converged": None, "stays_converged": None}


def test_an_arm_starts_from_the_selected_last_checkpoint_of_another_arm(tmp_path):
    (tmp_path / "ce").mkdir()
    (tmp_path / "ce" / "best.json").write_text(json.dumps({"bb": {"tag": "bb", "hp": {}}}))
    params = {"inputs": {"bb": {}}, "arms": {"ft": {"fixed": {"mode": "ce"}, "init_from": {"arm": "ce"}}, "plain": {"fixed": {"mode": "ce"}}}}
    (run,) = arm_runs(params, "ft", tmp_path)
    assert run["init_from"] == str(tmp_path / "ce" / "sweep" / "bb.last.pt") and run["_tag"] == "bb"
    assert "init_from" not in arm_runs(params, "plain", tmp_path)[0]
