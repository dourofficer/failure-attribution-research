"""Properties of the code added for campaign C003: the MLP floor, the in-batch quantile, step logging, the
reduced-input loader and the per-backbone sweep runner (no GPU)."""

import json

import numpy as np
import torch

from src.utils.cp_data import Split, load_cache, load_pca, split_map
from src.utils.cp_runs import arm_runs, deep_merge, select, shard_of
from src.utils.cp_scorer import StepMLP, StepScorer, build_scorer
from src.utils.cp_train import inbatch_quantile, train


def _toy(n, rng):
    s = Split()
    for i in range(n):
        T = int(rng.integers(6, 12))
        t = int(rng.integers(0, T))
        e = rng.normal(size=(T, 8)).astype(np.float16)
        e[t, 0] += 4.0
        s.emb.append(torch.as_tensor(e)); s.y.append(t); s.ids.append(str(i))
    return s


def test_mlp_floor_scores_each_step_from_that_step_only():
    torch.manual_seed(0)
    model = StepMLP(8, 16, dropout=0.0).eval()
    h, mask = torch.randn(2, 7, 8), torch.ones(2, 7, dtype=torch.bool)
    mask[1, 5:] = False
    a = model(h, mask)
    h2 = h.clone()
    h2[0, 3] += 5.0
    b = model(h2, mask)
    changed = (a != b)
    assert changed[0, 3] and changed.sum() == 1           # only the edited step moved
    assert torch.isinf(a[1, 5:]).all()


def test_build_scorer_defaults_to_the_c002_scorer_and_scales_the_feed_forward():
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(build_scorer(4096, {})) == count(StepScorer(4096)) == 2_629_632
    small = build_scorer(64, {"width": 64, "dropout": 0.3})
    assert small.layers[0].ff[0].out_features == 256 and small.layers[0].p == 0.3
    assert isinstance(build_scorer(64, {"arch": "mlp", "width": 64}), StepMLP)


def test_inbatch_quantile_matches_numpy_and_passes_gradient_to_the_selected_scores():
    g = torch.Generator().manual_seed(0)
    for n in (8, 128):
        s = torch.rand(n, generator=g, requires_grad=True)
        q = inbatch_quantile(s, 0.1)
        level = min(1.0, 0.9 * (1 + 1 / n))
        assert abs(q.item() - np.quantile(s.detach().numpy(), level)) < 1e-6
        (grad,) = torch.autograd.grad(q, s)
        assert (grad != 0).sum() <= 2 and abs(grad.sum().item() - 1) < 1e-6
    # at least the plain (1 - alpha) share of the calibration half scores at or below the threshold
    s = torch.rand(128, generator=g)
    assert (s <= inbatch_quantile(s, 0.1)).float().mean() >= 0.9


def test_new_modes_learn_a_toy_task_and_log_steps():
    rng = np.random.default_rng(0)
    splits = {"a": _toy(200, rng), "b": _toy(200, rng), "val": _toy(200, rng)}
    base = {"lr": 3e-3, "weight_decay": 0.1, "batch_size": 32, "epochs": 6, "alpha": 0.1, "lam": 0.5, "tau": 0.1,
            "width": 32, "dropout": 0.1, "log_every": 5, "epoch_exact_q": True}
    for extra, keys in (
        ({"mode": "inbatch", "cls_splits": ["a", "b"], "size_splits": []}, {"cls", "size", "q", "grad_cls", "grad_size"}),
        ({"mode": "ce", "arch": "mlp", "cls_splits": ["a", "b"], "size_splits": [], "probe_taus": [0.05, 0.1]},
         {"cls", "grad_cls", "size_tau0.05", "grad_size_tau0.05", "size_tau0.1", "grad_size_tau0.1", "q_probe"}),
        ({"mode": "dpsm", "cls_splits": ["a"], "size_splits": ["b"], "gamma": 0.02}, {"cls", "size", "q", "grad_cls", "grad_size"}),
    ):
        steps = []
        out = train(splits, {**base, **extra}, seed=0, eval_splits=["val"], on_step=steps.append)
        assert out["best_val"]["top1"] > 0.8 and out["best_val"]["size_rel"] < 0.5
        per_epoch = len(merge_len(splits, extra["cls_splits"])) // 32 if extra["mode"] == "inbatch" else -(-len(merge_len(splits, extra["cls_splits"])) // 32)
        assert [r["step"] for r in steps] == list(range(0, per_epoch * 6, 5))
        assert all(keys <= set(r) and r["grad_cls"] > 0 for r in steps)
        assert all(0 <= h["q_exact_d1"] <= 1 for h in out["history"])


def merge_len(splits, names):
    return [y for n in names for y in splits[n].y]


def test_step_logging_does_not_change_training():
    rng = np.random.default_rng(1)
    splits = {"a": _toy(120, rng), "b": _toy(120, rng), "val": _toy(80, rng)}
    hp = {"mode": "inbatch", "cls_splits": ["a", "b"], "size_splits": [], "lr": 3e-3, "weight_decay": 0.1, "batch_size": 32,
          "epochs": 2, "alpha": 0.1, "lam": 0.5, "tau": 0.1, "width": 32, "dropout": 0.3}
    quiet = train(splits, hp, 0, ["val"])
    logged = train(splits, {**hp, "log_every": 1}, 0, ["val"], on_step=lambda r: None)
    assert all(np.array_equal(a, b) for a, b in zip(quiet["logits"]["val"], logged["logits"]["val"]))


def _write_inputs(tmp_path):
    rng = np.random.default_rng(0)
    lengths = np.array([3, 5, 4, 6])
    ids, split = np.array(["t0", "t1", "t2", "t3"]), np.array(["val", "train_cls", "train_cls", "train_size"])
    y = np.array([0, 4, 2, 5])
    pca = tmp_path / "bb_L9.npz"
    np.savez(pca, ids=ids, dataset=np.array(["d"] * 4), split=split, lengths=lengths, y=y, emb=rng.normal(size=(18, 6)).astype(np.float16))
    cache = tmp_path / "emb"
    cache.mkdir()
    # the raw cache carries other split labels, one more trace, and a different chunking
    np.savez(cache / "chunk00000.npz", ids=np.array(["t0", "t1", "zz"]), split=np.array(["val", "old", "old"]), lengths=np.array([3, 5, 2]),
             y=np.array([0, 4, 1]), layers=np.array([9]), emb_L9=rng.normal(size=(10, 12)).astype(np.float16))
    np.savez(cache / "chunk00001.npz", ids=ids[2:], split=np.array(["old", "old"]), lengths=lengths[2:], y=y[2:], layers=np.array([9]),
             emb_L9=rng.normal(size=(10, 12)).astype(np.float16))
    return pca, cache


def test_reduced_inputs_are_column_prefixes_and_raw_embeddings_take_their_splits(tmp_path):
    pca, cache = _write_inputs(tmp_path)
    full, small = load_pca(pca, 6), load_pca(pca, 2)
    assert {k: len(v) for k, v in full.items()} == {"val": 1, "train_cls": 2, "train_size": 1}
    for name in full:
        for a, b in zip(full[name].emb, small[name].emb):
            assert np.array_equal(a[:, :2], b) and b.shape[1] == 2
    raw = load_cache(cache, 9, split_of=split_map(pca))
    assert {k: v.ids for k, v in raw.items()} == {k: v.ids for k, v in full.items()}       # same traces, same splits, "zz" left out
    assert {k: v.y for k, v in raw.items()} == {k: v.y for k, v in full.items()}
    assert [len(e) for e in raw["train_cls"].emb] == [5, 4]


def _params(tmp_path):
    return {
        "inputs": {"bbA": {}, "bbB": {}},
        "arms": {
            "main": {"fixed": {"mode": "ce"}, "grid": {"depth": [0, 1], "input": [64, 4096], "lr": [0.001, 0.0003]}},
            "floor": {"fixed": {"mode": "ce", "arch": "mlp"}, "grid": {"lr": [0.001]}, "inherit": {"arm": "main", "keys": ["depth", "input"]}},
        },
    }


def test_runs_cover_the_grid_per_backbone_and_shards_partition_them(tmp_path):
    params = _params(tmp_path)
    runs = arm_runs(params, "main", tmp_path)
    assert len(runs) == 16 and len({r["_tag"] for r in runs}) == 16
    assert runs[0]["_tag"] == "bbA_depth0_input64_lr0.001"
    jobs = [(r, 0, tmp_path / r["_tag"]) for r in runs]
    shards = [shard_of(jobs, i, 3) for i in range(3)]
    assert sorted(j[2].name for s in shards for j in s) == sorted(r["_tag"] for r in runs)
    assert len(arm_runs({**params, "limit": 2}, "main", tmp_path)) == 4                    # smoke: two runs per backbone


def test_selection_is_per_backbone_and_an_arm_can_inherit_it(tmp_path):
    params = _params(tmp_path)
    metas = []
    for i, r in enumerate(arm_runs(params, "main", tmp_path)):
        size = 0.5 - 0.01 * i if r["backbone"] == "bbA" else 0.3 + 0.01 * i
        metas.append({"tag": r["_tag"], "hp": {k: v for k, v in r.items() if k != "_tag"}, "best_epoch": 1,
                      "best_val": {"size_rel": size, "coverage": 0.9, "top1": 0.5}})
    best = select(metas)
    assert best["bbA"]["tag"] == "bbA_depth1_input4096_lr0.0003" and best["bbB"]["tag"] == "bbB_depth0_input64_lr0.001"
    assert best["bbA"]["n_runs"] == 8 and [t["size_rel"] for t in best["bbA"]["table"]] == sorted(t["size_rel"] for t in best["bbA"]["table"])
    (tmp_path / "main").mkdir()
    (tmp_path / "main" / "best.json").write_text(json.dumps(best))
    floor = arm_runs(params, "floor", tmp_path)
    assert [(r["backbone"], r["depth"], r["input"], r["arch"]) for r in floor] == [("bbA", 1, 4096, "mlp"), ("bbB", 0, 64, "mlp")]


def test_smoke_overrides_merge_deeply():
    base = {"inputs": {"a": {"pca": "x", "layers": [1]}}, "seeds": [0, 1]}
    assert deep_merge(base, {"inputs": {"a": {"pca": "y"}}, "epochs": 2}) == {"inputs": {"a": {"pca": "y", "layers": [1]}}, "seeds": [0, 1], "epochs": 2}


def test_a_grid_entry_can_differ_per_backbone(tmp_path):
    params = {"inputs": {"a": {}, "b": {}}, "arms": {"x": {"fixed": {"mode": "dpsm"}, "grid": {"lam": {"a": [1, 2], "b": [3]}, "tau": [0.1]}}}}
    runs = arm_runs(params, "x", tmp_path)
    assert [(r["backbone"], r["lam"]) for r in runs] == [("a", 1), ("a", 2), ("b", 3)]
    assert len({r["_tag"] for r in runs}) == 3


def test_report_sensitivity_and_threshold_check():
    from src.utils.cp_runs_report import sensitivity, threshold_check

    table = [
        {"hp": {"lam": 1, "tau": 0.1}, "size_rel": 0.5},
        {"hp": {"lam": 1, "tau": 0.05}, "size_rel": 0.4},
        {"hp": {"lam": 2, "tau": 0.1}, "size_rel": 0.6},
    ]
    assert sensitivity(table, ["lam", "tau"]) == {"lam": {"1": 0.4, "2": 0.6}, "tau": {"0.1": 0.5, "0.05": 0.4}}
    meta = {"seed": 0, "best_epoch": 1, "history": [{"q": 0.5, "q_exact_d1": 0.9}, {"q": 0.75, "q_exact_d1": 0.5}]}
    assert threshold_check(meta)["gap"] == 0.25
    assert threshold_check({"seed": 0, "best_epoch": 0, "history": [{"q": None}]})["gap"] is None
