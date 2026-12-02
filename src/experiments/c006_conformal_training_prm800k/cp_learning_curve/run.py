"""Cross-entropy runs of cp_learning_curve (campaign C006) on nested subsets of the training PROBLEMS.

cp_train's own `train_subset` draws traces; here several traces share one problem, so a run instead trains on every
trace of the first k problems of one seeded permutation of the training problems (cp_problems.nested_problem_subset,
k = max(1, round(train_problems x number of training problems))). The rest is cp_runs `run`: the same arms, tags,
sharding, resume rule and outputs; validation, calibration and test splits are untouched, and the standardisation
statistics come from the subset (cp_train computes them on the traces it trains on).

Inputs
    config.resolved.yaml with params as cp_runs (inputs, arms, eval_splits, smoke) plus
        problems     the split file of cp_step_embeddings_prm800k (trace id -> task_id)
        every run's hp: cls_splits (the pool the subsets are drawn from), train_problems (fraction in (0, 1]),
                     subset_seed (default 0)

Outputs under <out>/<arm>/sweep/
    <tag>.json, .npz, .last.npz, .last.pt, .best_*.{npz,pt}, .steps.jsonl   as cp_runs / cp_sweep.save_run; the saved
                     hp is the configured one (cls_splits as configured, train_problems)
    <tag>.subset.json   {fraction, seed, n_problems, n_traces, pool_problems, pool_traces, problems: [sorted problem ids]}

CLI
    uv run python -m src.experiments.c006_conformal_training_prm800k.cp_learning_curve.run --config C --out O --arm A[,B] --shard i --num-shards n [--smoke]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from src.utils.cp_data import Split, merge
from src.utils.cp_problems import nested_problem_subset, problem_map
from src.utils.cp_runs import DATA_KEYS, arm_runs, load_input, load_params, shard_of
from src.utils.cp_sweep import save_run
from src.utils.cp_train import train

SUBSET = "train_problem_subset"   # the name of the subset split handed to cp_train


def problem_subset(splits: dict[str, Split], hp: dict, pmap: dict[str, str]) -> tuple[dict, dict, dict]:
    """(splits with the subset added, hp training on it, summary of the subset)."""
    pool = merge(splits, hp["cls_splits"])
    probs = [pmap[i] for i in pool.ids]
    idx = nested_problem_subset(probs, hp["train_problems"], hp.get("subset_seed", 0))
    sub = Split([pool.emb[i] for i in idx], [pool.y[i] for i in idx], [pool.ids[i] for i in idx])
    kept = sorted({probs[i] for i in idx})
    info = {"fraction": hp["train_problems"], "seed": hp.get("subset_seed", 0), "n_problems": len(kept), "n_traces": len(sub),
            "pool_problems": len(set(probs)), "pool_traces": len(pool), "problems": kept}
    return {**splits, SUBSET: sub}, {**hp, "cls_splits": [SUBSET]}, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    params = load_params(args.config, args.smoke)
    pmap = problem_map(Path(params["problems"]))
    jobs = []
    for arm in args.arm.split(","):
        jobs += [(r, 0, args.out / arm / "sweep" / r["_tag"]) for r in arm_runs(params, arm, args.out)]
        (args.out / arm / "sweep").mkdir(parents=True, exist_ok=True)
    jobs = [j for j in shard_of(jobs, args.shard, args.num_shards) if not j[2].with_name(j[2].name + ".json").exists()]
    if not jobs:
        print(f"{args.arm} shard {args.shard}: nothing to do")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    key, splits = None, None
    for hp, seed, stem in tqdm(jobs, desc=f"{args.arm} shard {args.shard}", unit="run"):
        if tuple(hp[k] for k in DATA_KEYS) != key:
            splits = None   # free the previous input before loading the next
            key, splits = tuple(hp[k] for k in DATA_KEYS), load_input(params, hp, device)
        if params.get("epochs"):
            hp = {**hp, "epochs": params["epochs"]}
        run_splits, run_hp, info = problem_subset(splits, hp, pmap)
        tmp = stem.with_name(f".{stem.name}.subset.json.tmp")
        tmp.write_text(json.dumps(info, indent=1))
        tmp.rename(stem.with_name(stem.name + ".subset.json"))
        with stem.with_name(stem.name + ".steps.jsonl").open("w") as log:
            def on_step(rec, log=log):
                log.write(json.dumps(rec) + "\n")
                log.flush()
            with tqdm(total=hp["epochs"], desc=f"{stem.name} ({info['n_problems']} problems, {info['n_traces']} traces)", unit="epoch", leave=False) as bar:
                def progress(row, bar=bar):
                    bar.update(1)
                    bar.set_postfix(cls=f"{row['cls']:.4f}", val=f"{row['val_size_rel']:.3f}")
                result = train(run_splits, {k: v for k, v in run_hp.items() if not k.startswith("_")}, seed, params["eval_splits"], progress=progress, on_step=on_step)
        save_run(stem, hp, seed, result, splits)


if __name__ == "__main__":
    main()
