"""The report entry of cp_ce_converged (C006): every alpha at each checkpoint, with the problem-bootstrap interval of
test coverage (no GPU)."""

import json

import numpy as np
import torch

from src.experiments.c006_conformal_training_prm800k.cp_ce_converged.report import run_entry, to_markdown
from src.utils.cp_ckpt_report import eval_at
from src.utils.cp_data import Split
from src.utils.cp_problems import bootstrap_coverage, conformal_hits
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


def test_entry_has_each_checkpoint_at_each_alpha_with_a_problem_interval(tmp_path):
    rng = np.random.default_rng(0)
    splits = {n: _toy(120, rng, n) for n in ("train", "val", "cal", "test")}
    problems = [f"p{i // 4}" for i in range(120)]           # 4 test traces per problem
    alphas = [0.1, 0.2]
    boot = {"n": 300, "seed": 0}
    hp = {"mode": "ce", "cls_splits": ["train"], "size_splits": [], "lr": 3e-3, "weight_decay": 0.1, "batch_size": 32, "epochs": 5, "schedule": "constant",
          "input_dropout": 0.0, "alpha": 0.1, "width": 16, "dropout": 0.1, "arch": "mlp", "best_alphas": alphas, "best_top1": True, "best_val_loss": True, "save_last": True}
    out = train(splits, hp, 0, ["val", "cal", "test"])
    stem = tmp_path / "bb"
    save_run(stem, hp, 0, out, splits)
    meta = json.loads((tmp_path / "bb.json").read_text())
    e = run_entry("MLP", stem, meta, alphas, problems, boot)
    loss = [h["val_loss"] for h in out["history"]]
    top1 = [h["val_top1"] for h in out["history"]]
    assert e["best_epoch"] == loss.index(min(loss)) + 1 and e["top1_epoch"] == top1.index(max(top1)) + 1
    assert e["recipe"] == {"lr": 3e-3, "schedule": "constant", "lr_milestones": None, "weight_decay": 0.1, "input_dropout": 0.0, "epochs": 5}
    for a in alphas:
        ref = eval_at(load_logits(tmp_path / "bb.best_val_loss.npz"), a)
        got = e["best"][str(a)]
        assert got["epoch"] == e["best_epoch"] and got["val"] == ref["val"] and got["probe"] == ref["probe"]
        assert {k: v for k, v in got["test"].items() if k != "coverage_ci"} == ref["test"]
        for ck, f in (("best", "best_val_loss"), ("last", "last"), ("best_top1", "best_top1"), ("best_size", f"best_a{a}")):
            logits = load_logits(tmp_path / f"bb.{f}.npz")
            lo, hi = e[ck][str(a)]["test"]["coverage_ci"]
            assert [lo, hi] == list(bootstrap_coverage(conformal_hits(logits, a), problems, 300, 0))
            assert lo <= e[ck][str(a)]["test"]["coverage"] <= hi
        assert e["best_size"][str(a)]["epoch"] == out["best_by_alpha"][str(a)]["epoch"] + 1 and e["last"][str(a)]["epoch"] == 5
        for k in (1, 3, 5, 8):
            assert 0 <= e["last"][str(a)]["probe"][f"top{k}"] <= 1
    assert e["checkpoints"]["best_val_loss"].endswith("bb.best_val_loss.pt") and e["checkpoints"]["last"].endswith("bb.last.pt")
    md = to_markdown({"bb": {"ce_mlp": e}}, alphas, boot, (120, 30))
    for row in ("| MLP | best (lowest validation loss) |", "| MLP | highest validation top-1 |", "| MLP | best by validation set size at α |", "| MLP | last | 5 |"):
        assert row in md
    assert "Test coverage 95% interval (problems)" in md and "all 120 training traces of 30 problems" in md and "| MLP | 0.003 | constant | 0.1 | 0 | 5 |" in md
