"""The report entry of cp_ce_converged: every alpha at its own best epoch and at the last epoch (no GPU)."""

import json

import numpy as np
import torch

from src.experiments.c005_conformal_training_to_convergence.cp_ce_converged.report import run_entry, to_markdown
from src.utils.cp_ckpt_report import eval_at
from src.utils.cp_data import Split
from src.utils.cp_sweep import load_logits, save_run
from src.utils.cp_train import train


def _toy(n, rng, name):
    s = Split()
    for i in range(n):
        T = int(rng.integers(5, 12))
        t = int(rng.integers(0, T))
        e = rng.normal(size=(T, 8)).astype(np.float16)
        e[t, 0] += 1.5
        s.emb.append(torch.as_tensor(e)); s.y.append(t); s.ids.append(f"{name}{i}")
    return s


def test_entry_evaluates_each_alpha_at_its_own_best_epoch_and_at_the_last(tmp_path):
    rng = np.random.default_rng(0)
    splits = {n: _toy(120, rng, n) for n in ("train", "val", "cal", "test")}
    alphas = [0.1, 0.2]
    hp = {"mode": "ce", "cls_splits": ["train"], "size_splits": [], "lr": 3e-3, "weight_decay": 0.1, "batch_size": 32, "epochs": 5,
          "alpha": 0.1, "width": 16, "dropout": 0.1, "arch": "mlp", "best_alphas": alphas, "best_top1": True, "best_val_loss": True, "save_last": True}
    out = train(splits, hp, 0, ["val", "cal", "test"])
    stem = tmp_path / "bb"
    save_run(stem, hp, 0, out, splits)
    meta = json.loads((tmp_path / "bb.json").read_text())
    e = run_entry("MLP", stem, meta, alphas)
    loss = [h["val_loss"] for h in out["history"]]
    top1 = [h["val_top1"] for h in out["history"]]
    assert e["best_epoch"] == loss.index(min(loss)) + 1 and e["top1_epoch"] == top1.index(max(top1)) + 1
    for a in alphas:
        # "best" is one checkpoint (lowest validation loss) calibrated at each alpha
        assert e["best"][str(a)] == {"epoch": e["best_epoch"], **eval_at(load_logits(tmp_path / "bb.best_val_loss.npz"), a)}
        assert e["best_top1"][str(a)]["epoch"] == e["top1_epoch"]
        assert e["best_size"][str(a)]["epoch"] == out["best_by_alpha"][str(a)]["epoch"] + 1
        assert e["best_size"][str(a)]["test"] == eval_at(load_logits(tmp_path / f"bb.best_a{a}.npz"), a)["test"] and e["last"][str(a)]["epoch"] == 5
        # each selection is the best of the four checkpoints on its own validation criterion
        for ck in ("best", "best_top1", "last"):
            assert e["best_size"][str(a)]["val"]["size_rel"] <= e[ck][str(a)]["val"]["size_rel"] + 1e-12
        assert e["best_top1"][str(a)]["val"]["top1"] >= max(e[ck][str(a)]["val"]["top1"] for ck in ("best", "last"))
    assert e["checkpoints"]["best_val_loss"].endswith("bb.best_val_loss.pt") and e["checkpoints"]["best_size_a0.2"].endswith("bb.best_a0.2.pt")
    md = to_markdown({"bb": {"ce_mlp": e}}, alphas)
    for row in ("| MLP | best (lowest validation loss) |", "| MLP | highest validation top-1 |", "| MLP | best by validation set size at α |", "| MLP | last | 5 |"):
        assert row in md
    assert "lowest validation cross-entropy" in md
