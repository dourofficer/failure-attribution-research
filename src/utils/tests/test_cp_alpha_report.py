"""Properties of the per-alpha report (cp_alpha_report) and the two-column step figure (no GPU)."""

import json

import numpy as np
import yaml

from src.utils import cp_eval
from src.utils.cp_alpha_report import hit_rates, report, soft_size_log, soft_size_old
from src.utils.cp_step_plots import capped, run_figure


def _pi(rng, n):
    return [cp_eval.softmax(rng.normal(size=int(rng.integers(5, 30))) * 2) for _ in range(n)]


def test_hit_rates_match_brute_force():
    rng = np.random.default_rng(0)
    pi = _pi(rng, 300)
    y = np.array([int(rng.integers(0, len(p))) for p in pi])
    got = hit_rates(pi, y)
    for k in (1, 3, 5, 8):
        brute = np.mean([t in np.argsort(-p)[:k] for p, t in zip(pi, y)])
        assert abs(got[f"top{k}"] - brute) < 1e-12
    assert got["top1"] <= got["top3"] <= got["top5"] <= got["top8"]


def test_soft_sizes_lie_in_unit_interval_and_log_soft_size_tends_to_the_real_size():
    rng = np.random.default_rng(1)
    pi = _pi(rng, 200)
    y = np.array([int(rng.integers(0, len(p))) for p in pi])
    q = cp_eval.calibrate(cp_eval.label_scores([1 - p for p in pi], y), 0.1)
    real = np.mean([((1 - p) <= q).mean() for p in pi])
    gaps = []
    for tau in (0.5, 0.05, 0.005, 1e-6):
        old = np.mean([soft_size_old(p, q, tau) for p in pi])
        log = np.mean([soft_size_log(p, q, tau) for p in pi])
        assert 0 <= old <= 1 and 0 <= log <= 1
        gaps.append(abs(log - real))
    assert gaps[-1] < 1e-3 and gaps[-1] <= gaps[0]
    assert soft_size_log(pi[0], float("inf")) == 1.0


def test_step_figure_caps_curves_and_tolerates_missing_and_extra_keys(tmp_path):
    keys = ["grad_cls", "grad_size"] + [f"grad_size_p{i}" for i in range(7)]
    kept, dropped = capped(keys)
    assert kept[:2] == ["grad_cls", "grad_size"] and len(kept) == 7 and dropped == 2
    stem = tmp_path / "run"
    rows = [{"step": s, "epoch": s // 10, "cls": 1.0, "grad_cls": 0.5, **({"size_budget": 0.3, "grad_size_budget": 0.1, "q_budget": 0.9} if s % 2 else {}),
             **{f"grad_size_p{i}": 0.01 for i in range(7)}} for s in range(30)]
    stem.with_name("run.steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    run_figure(stem, tmp_path / "a.png")                       # no meta: wording without a number
    hist = [{"epoch": e, "val_size_rel": 0.5, "val_top1": 0.3, "val_coverage": 0.8} for e in range(3)]
    stem.with_name("run.json").write_text(json.dumps({"hp": {"alpha": 0.2}, "best_epoch": 1, "history": hist}))
    run_figure(stem, tmp_path / "b.png")
    assert (tmp_path / "a.png").stat().st_size > 0 and (tmp_path / "b.png").stat().st_size > 0


def _write_run(stem, rng, alpha, hp, splits=("cal", "test", "external", "val")):
    """A saved run in the cp_sweep.save_run format, with random logits."""
    arrays = {}
    for s in splits:
        lengths = rng.integers(8, 25, size=60)
        arrays[f"{s}_logits"] = rng.normal(size=int(lengths.sum())).astype(np.float32)
        arrays[f"{s}_lengths"] = lengths.astype(np.int32)
        arrays[f"{s}_y"] = np.array([rng.integers(0, n) for n in lengths], dtype=np.int32)
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez(stem.with_name(stem.name + ".npz"), **arrays)
    hist = [{"epoch": e, "cls": 2.0, "size": 0.4, "q": 0.9, "val_coverage": 1 - alpha, "val_size": 9.0, "val_size_rel": 0.5 - 0.01 * e,
             "val_empty_rate": 0.0, "val_top1": 0.3, "q_exact_d1": 0.91} for e in range(3)]
    meta = {"hp": hp, "seed": 0, "best_epoch": 2, "best_val": {"coverage": 1 - alpha, "size": 9.0, "size_rel": 0.48, "empty_rate": 0.0, "top1": 0.3}, "history": hist}
    stem.with_name(stem.name + ".json").write_text(json.dumps(meta))
    steps = [{"step": s, "epoch": s // 5, "cls": 2.0, "grad_cls": 1.0, "size": 0.4, "q": 0.9, "grad_size": 0.1} for s in range(15)]
    stem.with_name(stem.name + ".steps.jsonl").write_text("\n".join(json.dumps(r) for r in steps))


def test_end_to_end_each_arm_sits_under_its_own_alpha(tmp_path):
    rng = np.random.default_rng(2)
    bb = "bb"
    arms = {"dpsm_a005": {"fixed": {"alpha": 0.05, "mode": "dpsm"}, "grid": {"lam": [0.1, 1.0], "lr": [0.001, 0.003]}},
            "ce_a02": {"fixed": {"alpha": 0.2, "mode": "ce"}}}
    for arm, cfg in arms.items():
        alpha = cfg["fixed"]["alpha"]
        grid = cfg.get("grid") or {}
        table = []
        combos = [{"lam": l, "lr": r} for l in grid.get("lam", [None]) for r in grid.get("lr", [None])] if grid else [{}]
        for j, c in enumerate(combos):
            tag = f"{bb}_" + "_".join(f"{k}{v}" for k, v in c.items()) if c else f"{bb}"
            hp = {**cfg["fixed"], **c, "backbone": bb}
            _write_run(tmp_path / arm / "sweep" / tag, rng, alpha, hp)
            table.append({"tag": tag, "hp": hp, "best_epoch": 2, "coverage": 1 - alpha, "size": 9.0, "size_rel": 0.5 - 0.01 * j, "empty_rate": 0.0, "top1": 0.3})
        table.sort(key=lambda t: t["size_rel"])
        (tmp_path / arm / "best.json").write_text(json.dumps({bb: {"hp": table[0]["hp"], "tag": table[0]["tag"], "n_runs": len(table), "table": table}}))
        _write_run(tmp_path / arm / "final" / f"{bb}_seed0", rng, alpha, table[0]["hp"])

    ref_name = "cross-entropy, all training data"
    ref_eval = lambda size: {"test": {"coverage": {"mean": 0.9, "sd": 0.01}, "size_rel": {"mean": size, "sd": 0.01}, "size": {"mean": 8.0, "sd": 0.1},
                                      "top1": {"mean": 0.3, "sd": 0.01}},
                             "external_recal": {"coverage": {"mean": 0.9, "sd": 0.0}, "size_rel": {"mean": 0.5, "sd": 0.0}}}
    ref_file = tmp_path / "ref_results.json"
    ref_file.write_text(json.dumps({bb: {"arms": {ref_name: {"0.05": ref_eval(0.70), "0.1": ref_eval(0.55), "0.2": ref_eval(0.30)}}}}))
    ref_stem = tmp_path / "ref" / f"{bb}_seed0"
    _write_run(ref_stem, rng, 0.1, {"alpha": 0.1})
    config = tmp_path / "config.resolved.yaml"
    config.write_text(yaml.safe_dump({
        "setup": {"metric": {"content": {"alphas": [0.05, 0.1, 0.2]}}},
        "params": {"inputs": {bb: {}}, "arms": arms, "seeds": [0],
                   "labels": {"dpsm_a005": "learned threshold, trained at 0.05", "ce_a02": "cross-entropy, trained at 0.2"},
                   "reference": {"results": str(ref_file), "arms": [ref_name], "logits": str(tmp_path / "ref" / "{backbone}_seed{seed}.npz")}},
    }))

    res = report(config, tmp_path, list(arms))
    on_disk = json.loads((tmp_path / "results.json").read_text())
    by_alpha = on_disk[bb]["by_alpha"]
    assert list(by_alpha) == ["0.05", "0.2"]
    assert list(by_alpha["0.05"]["arms"]) == ["dpsm_a005"] and list(by_alpha["0.2"]["arms"]) == ["ce_a02"]
    for alpha, ref_size in (("0.05", 0.70), ("0.2", 0.30)):
        a = next(iter(by_alpha[alpha]["arms"].values()))
        assert abs(a["diff_size_rel"] - (a["eval"]["test"]["size_rel"]["mean"] - ref_size)) < 1e-12
        assert by_alpha[alpha]["reference"][ref_name]["probe"]["top5"]["mean"] >= 0
        q = a["eval"]["test"]["q"]["mean"]
        assert set(a["probe"]) == {"top1", "top3", "top5", "top8", "soft_old", "soft_log"} and q > 0
    assert by_alpha["0.05"]["arms"]["dpsm_a005"]["selected"] == {"lam": 1.0, "lr": 0.003}
    assert by_alpha["0.2"]["arms"]["ce_a02"]["selected"] == {} and by_alpha["0.2"]["arms"]["ce_a02"]["sensitivity"] == {}
    assert res == on_disk
    md = (tmp_path / "results.md").read_text()
    assert md.index("## α = 0.05") < md.index("## α = 0.2") and "1 seed" in md.splitlines()[0]
    assert "learned threshold, trained at 0.05" in md
    for name in ("summary.png", "sweep.png", "run_dpsm_a005.png", "run_ce_a02.png"):
        assert (tmp_path / "plots" / name).stat().st_size > 0
