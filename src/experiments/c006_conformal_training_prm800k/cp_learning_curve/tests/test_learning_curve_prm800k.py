"""cp_learning_curve (C006): the problem subsets handed to the trainer, and the report entry (no GPU)."""

import json

import numpy as np
import torch

from src.experiments.c006_conformal_training_prm800k.cp_learning_curve.report import alpha_markdown, run_entry
from src.experiments.c006_conformal_training_prm800k.cp_learning_curve.run import SUBSET, problem_subset
from src.utils.cp_data import Split
from src.utils.cp_sweep import save_run
from src.utils.cp_train import train


def _toy(n, rng, name, problems_per=3):
    s = Split()
    for i in range(n):
        T = int(rng.integers(5, 12))
        t = int(rng.integers(0, T))
        e = rng.normal(size=(T, 8)).astype(np.float16)
        e[t, 0] += 1.5
        s.emb.append(torch.as_tensor(e)); s.y.append(t); s.ids.append(f"{name}{i}")
    return s


def _splits(rng):
    splits = {n: _toy(60, rng, n) for n in ("train_cls", "train_size", "val", "cal", "test")}
    # problems shared across the two training splits, 1 to 5 traces each
    pmap = {}
    for n in ("train_cls", "train_size", "val", "cal", "test"):
        for k, i in enumerate(splits[n].ids):
            pmap[i] = f"{n if n not in ('train_cls', 'train_size') else 'tr'}_p{(k * 7) % 23}"
    return splits, pmap


def test_problem_subsets_are_nested_whole_problems_of_the_pool():
    rng = np.random.default_rng(0)
    splits, pmap = _splits(rng)
    hp = {"cls_splits": ["train_cls", "train_size"], "subset_seed": 0}
    pool_ids = splits["train_cls"].ids + splits["train_size"].ids
    pool_problems = {pmap[i] for i in pool_ids}
    prev = set()
    for f in (0.1, 0.2, 0.4, 0.8, 1.0):
        run_splits, run_hp, info = problem_subset(splits, {**hp, "train_problems": f}, pmap)
        sub = run_splits[SUBSET]
        assert run_hp["cls_splits"] == [SUBSET] and hp["cls_splits"] == ["train_cls", "train_size"]   # the configured hp is untouched
        kept = {pmap[i] for i in sub.ids}
        assert kept == set(info["problems"]) and info["n_problems"] == len(kept) == max(1, int(np.floor(f * len(pool_problems) + 0.5)))
        # whole problems: every pool trace of a kept problem is in the subset, in pool order, with its own label
        assert sub.ids == [i for i in pool_ids if pmap[i] in kept] and info["n_traces"] == len(sub)
        pos = {i: k for k, i in enumerate(splits["train_cls"].ids)}
        for i, y in zip(sub.ids, sub.y):
            src = splits["train_cls"] if i in pos else splits["train_size"]
            assert src.y[src.ids.index(i)] == y
        assert prev <= set(sub.ids)                                    # nested
        prev = set(sub.ids)
        for n in ("val", "cal", "test"):
            assert run_splits[n] is splits[n]                          # evaluation splits unchanged
    assert prev == set(pool_ids)


def test_report_entry_counts_and_intervals(tmp_path):
    rng = np.random.default_rng(1)
    splits, pmap = _splits(rng)
    alphas = [0.1, 0.2]
    hp = {"mode": "ce", "cls_splits": ["train_cls", "train_size"], "size_splits": [], "lr": 3e-3, "weight_decay": 0.1, "batch_size": 16, "epochs": 4,
          "alpha": 0.1, "width": 16, "dropout": 0.1, "arch": "mlp", "best_alphas": alphas, "best_top1": True, "best_val_loss": True, "save_last": True,
          "train_problems": 0.4, "subset_seed": 0}
    run_splits, run_hp, info = problem_subset(splits, hp, pmap)
    out = train(run_splits, run_hp, 0, ["val", "cal", "test"])
    stem = tmp_path / "bb_train_problems0.4"
    save_run(stem, hp, 0, out, splits)
    meta = json.loads(stem.with_name(stem.name + ".json").read_text())
    assert meta["hp"]["cls_splits"] == ["train_cls", "train_size"] and meta["hp"]["train_problems"] == 0.4
    test_probs = [pmap[i] for i in splits["test"].ids]
    e = run_entry(stem, meta, info, alphas, test_probs, {"n": 200, "seed": 0})
    assert e["n_problems"] == info["n_problems"] and e["n_traces"] == info["n_traces"] and e["steps_per_epoch"] == -(-info["n_traces"] // 16)
    for a in alphas:
        for ck in ("best", "best_top1", "best_size", "last"):
            t = e[ck][str(a)]["test"]
            assert t["coverage_ci"][0] <= t["coverage"] <= t["coverage_ci"][1]
    md = alpha_markdown({"lc_mlp": {"label": "MLP", "runs": {"0.4": e}, "full_data": None}}, "0.1")
    assert f"| MLP | {info['n_problems']} (40%) | {info['n_traces']} |" in md
