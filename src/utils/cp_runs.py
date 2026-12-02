"""Sweeps, per-backbone selection and seeded final runs for the step scorers of campaign C003.

One experiment holds one or more arms (for example the Transformer scorer and the per-step MLP floor). Every arm
is swept for every backbone, selected per backbone on validation, and rerun with several seeds at its selection.

Inputs
    config.resolved.yaml with params:
        inputs       {backbone: {pca: "<dir>/<backbone>_L{layer}.npz", full: <embedding cache dir>, layers: [..]}}
                     `layers` lists the hidden-state index of each depth, shallowest first. `pca` is optional for
                     raw activations: without it, each trace takes the split recorded in the cache itself
                     (as in the PRM800K cache of campaign C006); with it, the split of the reduced-input file
        arms         {arm: {fixed: {...}, grid: {name: [values]}, inherit: {arm | path, keys}, init_from: {arm}}}
                       fixed    hyperparameters of every run of the arm (see cp_train)
                       grid     one run per combination and backbone, seed 0. Data keys: `depth` (index into
                                `layers`) and `input` (number of PCA columns, or the full width for raw embeddings).
                                A grid entry may be {backbone: [values]} when the values differ per backbone
                       inherit  per backbone, copy `keys` from the selection of another arm of this experiment
                                (`arm`) or from the best.json of another experiment (`path`)
                       init_from  per backbone, start every run from the last-epoch checkpoint of the selected sweep
                                run of another arm of this experiment (<out>/<arm>/sweep/<tag>.last.pt; that arm
                                must be trained with save_last and selected first)
        seeds        seeds of the final runs
        eval_splits  splits whose logits are saved
        full_width   the `input` value that means raw embeddings (default 4096)
        smoke        overrides merged over params when --smoke is given (paths of smoke inputs, limit, epochs)

Outputs under <out>/<arm>/
    sweep/<tag>.json, .npz   as written by cp_sweep.save_run (hp, best validation metrics, history; logits)
    sweep/<tag>.steps.jsonl  one line per logging step (see cp_train), written while the run trains
    best.json                {backbone: {hp, tag, n_runs, table}}: per backbone, the run with the lowest calibrated
                             relative set size on validation, and the table of all its runs
    final/<backbone>_seed<s>.json, .npz, .steps.jsonl

CLI
    uv run python -m src.utils.cp_runs run    --config C --out O --arm A --stage sweep|final --shard i --num-shards n [--smoke]
    uv run python -m src.utils.cp_runs select --config C --out O --arm A [--smoke]
    --arm takes one arm or a comma-separated list; with a list, `run` deals the runs of all arms over the shards.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from src.utils.cp_data import load_cache, load_pca, split_map
from src.utils.cp_sweep import save_run
from src.utils.cp_train import train

DATA_KEYS = ("backbone", "depth", "input")


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_params(config: Path, smoke: bool) -> dict:
    params = yaml.safe_load(config.read_text())["params"]
    return deep_merge(params, params.get("smoke") or {}) if smoke else params


def inherited(arm_cfg: dict, backbone: str, out: Path) -> dict:
    """The hyperparameters an arm copies from another selection, for one backbone."""
    inh = arm_cfg.get("inherit")
    if not inh:
        return {}
    path = out / inh["arm"] / "best.json" if "arm" in inh else Path(inh["path"])
    best = json.loads(path.read_text())[backbone]["hp"]
    return {k: best[k] for k in inh["keys"]}


def checkpoint_of(arm_cfg: dict, backbone: str, out: Path) -> dict:
    """{"init_from": path} of the last-epoch checkpoint an arm starts from, for one backbone; {} without init_from."""
    src = arm_cfg.get("init_from")
    if not src:
        return {}
    tag = json.loads((out / src["arm"] / "best.json").read_text())[backbone]["tag"]
    return {"init_from": str(out / src["arm"] / "sweep" / f"{tag}.last.pt")}


def arm_runs(params: dict, arm: str, out: Path) -> list[dict]:
    """Every sweep run of an arm: backbones x grid, merged over fixed and inherited hyperparameters."""
    cfg = params["arms"][arm]
    grid = cfg.get("grid") or {}
    names = sorted(grid)
    runs = []
    for backbone in params["inputs"]:
        base = {**cfg["fixed"], **inherited(cfg, backbone, out), **checkpoint_of(cfg, backbone, out), "backbone": backbone}
        values = [grid[n][backbone] if isinstance(grid[n], dict) else grid[n] for n in names]
        for combo in itertools.product(*values):
            hp = {**base, **dict(zip(names, combo))}
            hp["_tag"] = "_".join([backbone] + [f"{n}{hp[n]}" for n in names])
            runs.append(hp)
    limit = params.get("limit", 0)   # smoke: the first runs of every backbone
    if limit:
        runs = [r for b in params["inputs"] for r in [x for x in runs if x["backbone"] == b][:limit]]
    return runs


def shard_of(jobs: list, shard: int, num_shards: int) -> list:
    """Jobs sorted by the data they read, dealt out one by one, so every shard loads each input once."""
    ordered = sorted(jobs, key=lambda j: (tuple(str(j[0][k]) for k in DATA_KEYS), str(j[2])))
    return [j for i, j in enumerate(ordered) if i % num_shards == shard]


def load_input(params: dict, hp: dict, device: str) -> dict:
    """The splits of one (backbone, depth, input) on the training device."""
    src = params["inputs"][hp["backbone"]]
    layer = src["layers"][hp["depth"]]
    pca_file = Path(src["pca"].format(layer=layer)) if src.get("pca") else None
    if hp["input"] == params.get("full_width", 4096):   # raw activations; splits from the PCA file, else from the cache
        splits = load_cache(Path(src["full"]), layer, split_of=split_map(pca_file) if pca_file else None)
    elif pca_file is None:
        raise ValueError(f"input {hp['input']} needs a reduced-input file, and inputs.{hp['backbone']} has no `pca`")
    else:
        splits = load_pca(pca_file, hp["input"])
    return {k: v.to_device(device) for k, v in splits.items()}


def cmd_run(args, params: dict) -> None:
    jobs = []
    for arm in args.arm.split(","):      # several arms share the shards of one launch
        arm_dir = args.out / arm
        if args.stage == "sweep":
            jobs += [(r, 0, arm_dir / "sweep" / r["_tag"]) for r in arm_runs(params, arm, args.out)]
        else:
            best = json.loads((arm_dir / "best.json").read_text())
            jobs += [(dict(best[b]["hp"]), s, arm_dir / "final" / f"{b}_seed{s}") for b in params["inputs"] for s in params["seeds"]]
        (arm_dir / args.stage).mkdir(parents=True, exist_ok=True)
    run_jobs(params, jobs, args.shard, args.num_shards, f"{args.arm} {args.stage}")


def run_jobs(params: dict, jobs: list, shard: int, num_shards: int, desc: str) -> None:
    """Train this shard's jobs (hp, seed, output stem), skipping those whose <stem>.json exists. Every hp holds the
    DATA_KEYS; params gives inputs, eval_splits and an optional `epochs` override (smoke)."""
    jobs = [j for j in shard_of(jobs, shard, num_shards) if not j[2].with_name(j[2].name + ".json").exists()]
    if not jobs:
        print(f"{desc} shard {shard}: nothing to do")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    key, splits = None, None
    for hp, seed, stem in tqdm(jobs, desc=f"{desc} shard {shard}", unit="run"):
        stem.parent.mkdir(parents=True, exist_ok=True)
        if tuple(hp[k] for k in DATA_KEYS) != key:
            splits = None   # free the previous input before loading the next
            key, splits = tuple(hp[k] for k in DATA_KEYS), load_input(params, hp, device)
        if params.get("epochs"):
            hp = {**hp, "epochs": params["epochs"]}
        with stem.with_name(stem.name + ".steps.jsonl").open("w") as log:
            def on_step(rec, log=log):
                log.write(json.dumps(rec) + "\n")
                log.flush()
            with tqdm(total=hp["epochs"], desc=stem.name, unit="epoch", leave=False) as bar:   # epoch progress inside a run
                def progress(row, bar=bar):
                    bar.update(1)
                    bar.set_postfix(cls=f"{row['cls']:.4f}", val=f"{row['val_size_rel']:.3f}")
                result = train(splits, {k: v for k, v in hp.items() if not k.startswith("_")}, seed, params["eval_splits"], progress=progress, on_step=on_step)
        save_run(stem, hp, seed, result, splits)


def select(metas: list[dict]) -> dict:
    """Per backbone, the run with the lowest validation relative set size (ties: by tag)."""
    out = {}
    for backbone in sorted({m["hp"]["backbone"] for m in metas}):
        table = [{"tag": m["tag"], "hp": m["hp"], "best_epoch": m["best_epoch"], **m["best_val"]} for m in metas if m["hp"]["backbone"] == backbone]
        table.sort(key=lambda t: (t["size_rel"], t["tag"]))
        out[backbone] = {"hp": table[0]["hp"], "tag": table[0]["tag"], "n_runs": len(table), "table": table}
    return out


def cmd_select(args, params: dict) -> None:
    for arm in args.arm.split(","):
        select_arm(args, params, arm)


def select_arm(args, params: dict, arm: str) -> None:
    arm_dir = args.out / arm
    metas = []
    for r in arm_runs(params, arm, args.out):
        path = arm_dir / "sweep" / f"{r['_tag']}.json"
        if not path.exists():
            raise SystemExit(f"missing sweep run {path}")
        metas.append({"tag": r["_tag"], **json.loads(path.read_text())})
    best = select(metas)
    (arm_dir / "best.json").write_text(json.dumps(best, indent=1))
    for backbone, b in best.items():
        t = b["table"][0]
        print(f"{arm} / {backbone}: selected {b['tag']} of {b['n_runs']} runs, epoch {t['best_epoch']}: val size_rel={t['size_rel']:.4f} coverage={t['coverage']:.3f} top1={t['top1']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "select"])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--stage", choices=["sweep", "final"], default="sweep")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    params = load_params(args.config, args.smoke)
    (cmd_run if args.cmd == "run" else cmd_select)(args, params)


if __name__ == "__main__":
    main()
