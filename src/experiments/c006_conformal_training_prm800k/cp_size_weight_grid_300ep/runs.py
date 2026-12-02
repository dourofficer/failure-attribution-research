"""The runs of cp_size_weight_grid_300ep (campaign C006, PRM800K), and the training of one shard of them.

Every run fine-tunes a checkpoint of cp_ce_converged (read by path) for 300 epochs, at one alpha:
    control      cross-entropy alone, one per scorer and alpha
    fine-tunes   cross-entropy + weight x mean soft relative set size, one per scorer, loss, threshold method, alpha
                 and weight
The start is `last` (the last-epoch weights of the scorer's cross-entropy run) or `best` (the weights of that run's
epoch with the lowest validation cross-entropy, the same for every alpha).

Inputs
    config.resolved.yaml   params (cp_runs.load_params): inputs, base, scorers (each with its own lr, schedule,
                           weight_decay, input_dropout), losses, methods, grid {scorers, losses, methods, alphas,
                           weights}, start_from {out, arms: {scorer: arm}, tag, stem, suffix: {last, best}},
                           eval_splits, smoke overrides (grid lists, epochs, paths)
    the start checkpoint   start_from.stem formatted with out, arm and tag, plus "." + suffix[start] + ".pt"; the
                           tag is start_from.tag, or, when that is null, <out>/<arm>/best.json[backbone].tag (the
                           layout of cp_ce_converged in C005: <out>/<arm>/sweep/<tag>.last.pt | .best_val_loss.pt)

Outputs (under --out, which script.sh sets to <experiment>/from_<start>)
    <scorer>/control/<backbone>_a<alpha>.{json,npz,last.npz,last.pt,steps.jsonl}
    <scorer>/<method>_<loss>/<backbone>_a<alpha>_w<weight>.{...}   as written by cp_sweep.save_run:
                           .last, .best_val_loss, .best_a<alpha> and .best_val_soft_size_<loss> (each .npz logits and
                           .pt weights; a control has one .best_val_soft_size_<loss> per loss); the saved hp
                           records scorer, method, loss, start and init_from

CLI
    uv run python -m src.experiments.c006_conformal_training_prm800k.cp_size_weight_grid_300ep.runs run   --config C --out O --start last|best --shard i --num-shards n [--smoke]
    uv run python -m src.experiments.c006_conformal_training_prm800k.cp_size_weight_grid_300ep.runs count --config C --out O --start last|best [--smoke]
    `count` prints the number of runs after checking that every start checkpoint exists.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.utils.cp_runs import load_params, run_jobs

STARTS = ("last", "best")
CONTROL = "control"
SCORER_OPT_KEYS = ("lr", "schedule", "weight_decay", "input_dropout")   # every scorer sets its own (the chosen recipe)


def start_stem(params: dict, scorer: str, backbone: str) -> Path:
    """The stem of the cross-entropy run a scorer starts from (without the checkpoint suffix)."""
    sf = params["start_from"]
    arm = sf["arms"][scorer]
    tag = sf.get("tag")
    if not tag:
        best = Path(sf["out"]) / arm / "best.json"
        if not best.exists():
            raise SystemExit(f"no {best}: run cp_ce_converged first, or set start_from.tag in the config")
        tag = json.loads(best.read_text())[backbone]["tag"]
    return Path(sf["stem"].format(out=sf["out"], arm=arm, tag=tag, backbone=backbone))


def start_checkpoint(params: dict, scorer: str, backbone: str, start: str) -> Path:
    """The weights a run starts from: the last epoch, or the epoch with the lowest validation cross-entropy."""
    if start not in STARTS:
        raise ValueError(f"start must be one of {STARTS}, not {start!r}")
    stem = start_stem(params, scorer, backbone)
    return stem.with_name(f"{stem.name}.{params['start_from']['suffix'][start]}.pt")


def grid_runs(params: dict, out: Path, start: str) -> list[dict]:
    """Every run: {scorer, method, loss, alpha, weight, hp, stem}; the control has method "control", loss and weight
    None. Order: backbone, scorer, alpha, control first, then method, loss, weight as listed in the config."""
    g = params["grid"]
    for scorer in g["scorers"]:
        missing = [k for k in SCORER_OPT_KEYS if k not in params["scorers"][scorer]]
        if missing:
            raise ValueError(f"scorers.{scorer} must set {missing} (the optimiser settings of the chosen recipe)")
    runs = []
    for backbone in params["inputs"]:
        for scorer in g["scorers"]:
            init_from = str(start_checkpoint(params, scorer, backbone, start))
            for alpha in g["alphas"]:
                common = {**params["base"], **params["scorers"][scorer], "alpha": alpha, "best_alphas": [alpha], "backbone": backbone, "start": start,
                          "scorer": scorer, "init_from": init_from}
                forms = [{"name": lo, **params["losses"][lo]} for lo in g["losses"]]   # controls: every loss, evaluated only
                runs.append({"scorer": scorer, "method": CONTROL, "loss": None, "alpha": alpha, "weight": None,
                             "hp": {**common, "method": CONTROL, "val_soft": forms}, "stem": out / scorer / CONTROL / f"{backbone}_a{alpha}"})
                for method in g["methods"]:
                    for loss in g["losses"]:
                        for w in g["weights"]:
                            hp = {**common, **params["methods"][method], **params["losses"][loss], "lam": w, "method": method, "loss": loss,
                                  "val_soft": [{"name": loss, **params["losses"][loss]}]}
                            runs.append({"scorer": scorer, "method": method, "loss": loss, "alpha": alpha, "weight": w, "hp": hp,
                                         "stem": out / scorer / f"{method}_{loss}" / f"{backbone}_a{alpha}_w{w}"})
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "count"])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", choices=STARTS, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    params = load_params(args.config, args.smoke)
    runs = grid_runs(params, args.out, args.start)
    missing = sorted({r["hp"]["init_from"] for r in runs if not Path(r["hp"]["init_from"]).exists()})
    if missing:
        raise SystemExit("missing start checkpoints (run cp_ce_converged first, or correct start_from in the config):\n  " + "\n  ".join(missing))
    if args.cmd == "count":
        print(len(runs))
        return
    run_jobs(params, [(r["hp"], 0, r["stem"]) for r in runs], args.shard, args.num_shards, f"grid from {args.start}")


if __name__ == "__main__":
    main()
