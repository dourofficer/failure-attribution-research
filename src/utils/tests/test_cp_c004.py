"""Properties of the losses added for campaign C004: the soft set size on log-probabilities, the per-trace budget
penalty, the measured probes and the multi-arm runner (no GPU)."""

import numpy as np
import torch

from src.utils.cp_data import Split
from src.utils.cp_runs import arm_runs
from src.utils.cp_train import probe_loss, size_loss, soft_membership, train


def _batch(seed=0, B=40, T=20):
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(6, T + 1, (B,), generator=g)
    mask = torch.arange(T)[None, :] < lengths[:, None]
    logits = (3 * torch.randn(B, T, generator=g)).masked_fill(~mask, -1e9)
    return logits, mask


def _toy(n, rng):
    s = Split()
    for i in range(n):
        T = int(rng.integers(6, 12))
        t = int(rng.integers(0, T))
        e = rng.normal(size=(T, 8)).astype(np.float16)
        e[t, 0] += 4.0
        s.emb.append(torch.as_tensor(e)); s.y.append(t); s.ids.append(str(i))
    return s


def test_both_soft_memberships_tend_to_the_same_hard_set():
    logits, mask = _batch()
    for q in (0.7, 0.9, 0.98):
        hard = ((torch.softmax(logits, dim=1) >= 1 - q) & mask).float()
        for space, tau in (("log", 1e-4), ("prob", 1e-7)):
            soft = soft_membership(logits, mask, q, tau, space)
            assert torch.allclose(soft, hard, atol=1e-3), (space, q)
        rel = (hard.sum(1) / mask.sum(1)).mean()
        assert torch.isclose(size_loss(logits, mask, q, 1e-4, space="log"), rel, atol=1e-3)


def test_log_space_tracks_the_real_size_where_the_c003_loss_does_not():
    logits, mask = _batch(1, B=200)
    q = 0.98
    real = (((torch.softmax(logits, dim=1) >= 1 - q) & mask).sum(1) / mask.sum(1)).mean().item()
    assert abs(size_loss(logits, mask, q, 0.5, space="log").item() - real) < 0.05
    assert abs(size_loss(logits, mask, q, 0.1, space="prob").item() - real) > 0.1


def test_membership_is_zero_on_padding_and_survives_a_threshold_of_one():
    logits, mask = _batch(2)
    for space in ("log", "prob"):
        soft = soft_membership(logits, mask, 1.0, 0.5, space)
        assert torch.isfinite(soft).all() and (soft[~mask] == 0).all()


def test_budget_is_the_soft_count_above_a_rounded_up_target():
    logits, mask = _batch(3)
    q, tau = 0.9, 0.5
    count = soft_membership(logits, mask, q, tau, "log").sum(1)
    length = mask.sum(1)
    for rho in (0.6, 0.7, 0.8):
        budget = torch.tensor([float(-(-round((1 - rho) * 10 * int(t)) // 10)) for t in length])   # exact integer ceil
        want = (torch.relu(count - budget) / length).mean()
        assert torch.isclose(size_loss(logits, mask, q, tau, space="log", form="budget", rho=rho), want, atol=1e-6)
    ten = torch.zeros(1, 10)
    full = torch.ones(1, 10, dtype=torch.bool)
    # 30% of 10 steps is 3, not 4: with q -> 1 every step counts as 1, so the excess is (10 - 3) / 10
    assert torch.isclose(size_loss(ten, full, 1.0, 0.5, space="log", form="budget", rho=0.7), torch.tensor(0.7), atol=1e-4)


def test_budget_is_zero_and_gradient_free_under_budget():
    logits, mask = _batch(4)
    logits = logits.clone().requires_grad_(True)
    loss = size_loss(logits, mask, 0.5, 0.25, space="log", form="budget", rho=0.0)
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad.abs().sum() == 0


def test_through_q_probe_differentiates_the_quantile():
    logits, mask = _batch(5)
    logits = logits.clone().requires_grad_(True)
    y = torch.zeros(len(logits), dtype=torch.long)
    probe = {"name": "p", "alpha": 0.1, "tau": 0.5, "size_space": "log", "through_q": True}
    loss, q = probe_loss(logits, mask, y, probe)
    loss.backward()
    half = len(y) // 2
    assert 0 <= q <= 1 and logits.grad[:half].abs().sum() > 0 and logits.grad[half:].abs().sum() > 0
    logits.grad = None
    loss, _ = probe_loss(logits, mask, y, {**probe, "through_q": False})
    loss.backward()
    assert logits.grad.abs().sum() > 0


def test_new_losses_train_in_every_mode_and_probes_are_logged():
    rng = np.random.default_rng(0)
    splits = {"a": _toy(200, rng), "b": _toy(200, rng), "val": _toy(200, rng)}
    base = {"lr": 3e-3, "weight_decay": 0.1, "batch_size": 32, "epochs": 6, "alpha": 0.2, "lam": 0.3, "tau": 0.5,
            "size_space": "log", "width": 32, "dropout": 0.1, "log_every": 5}
    for extra in (
        {"mode": "inbatch", "cls_splits": ["a", "b"], "size_splits": []},
        {"mode": "dpsm", "cls_splits": ["a"], "size_splits": ["b"], "gamma": 0.05},
        {"mode": "size_fixed", "cls_splits": ["a"], "size_splits": ["b"], "q_fix": 0.8},
        {"mode": "inbatch", "cls_splits": ["a", "b"], "size_splits": [], "size_form": "budget", "budget_rho": 0.7},
        {"mode": "dpsm", "cls_splits": ["a"], "size_splits": ["b"], "gamma": 0.05, "size_form": "budget", "budget_rho": 0.7},
    ):
        steps = []
        out = train(splits, {**base, **extra}, seed=0, eval_splits=["val"], on_step=steps.append)
        assert out["best_val"]["top1"] > 0.8 and out["best_val"]["size_rel"] < 0.5, extra
        assert all(np.isfinite(r["size"]) and np.isfinite(r["grad_size"]) for r in steps)
    probes = [{"name": "log", "alpha": 0.1, "tau": 0.5, "size_space": "log"},
              {"name": "budget_q", "alpha": 0.2, "tau": 0.5, "size_space": "log", "size_form": "budget", "budget_rho": 0.6, "through_q": True}]
    steps = []
    train(splits, {**base, "mode": "ce", "cls_splits": ["a", "b"], "size_splits": [], "probes": probes}, 0, ["val"], on_step=steps.append)
    assert all({"size_log", "grad_size_log", "q_log", "size_budget_q", "grad_size_budget_q"} <= set(r) for r in steps)
    assert steps[0]["grad_size_log"] > 0


def test_probes_do_not_change_training():
    rng = np.random.default_rng(1)
    splits = {"a": _toy(120, rng), "val": _toy(80, rng)}
    hp = {"mode": "ce", "cls_splits": ["a"], "size_splits": [], "lr": 3e-3, "weight_decay": 0.1, "batch_size": 32, "epochs": 2,
          "alpha": 0.1, "width": 32, "dropout": 0.3}
    probes = [{"name": "p", "alpha": 0.1, "tau": 0.5, "size_space": "log", "through_q": True}]
    quiet = train(splits, hp, 0, ["val"])
    logged = train(splits, {**hp, "log_every": 1, "probes": probes}, 0, ["val"], on_step=lambda r: None)
    assert all(np.array_equal(a, b) for a, b in zip(quiet["logits"]["val"], logged["logits"]["val"]))


def test_an_arm_without_a_grid_is_one_run_per_backbone(tmp_path):
    params = {"inputs": {"m": {}}, "arms": {"a": {"fixed": {"lam": 1}}}}
    runs = arm_runs(params, "a", tmp_path)
    assert len(runs) == 1 and runs[0]["_tag"] == "m" and runs[0]["lam"] == 1
