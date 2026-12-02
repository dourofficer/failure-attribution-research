"""The runs of cp_size_long_selected (campaign C006, PRM800K), and the training of one shard of them.

The set-size stage of cp_size_weight_grid (start = the best cross-entropy epoch) rerun for 300 epochs instead of 150,
for an explicit list of already-selected fine-tunes and one control per scorer and alpha:
    control      cross-entropy alone, one per scorer and alpha in `selected`
    fine-tunes   cross-entropy + weight x mean soft relative set size, one per entry of `selected.runs`
                 ({scorer, method, loss, alpha, weight})
Every hyperparameter is built exactly as cp_size_weight_grid's runs.py builds it (base, then the scorer's optimiser
settings, then alpha, best_alphas, backbone, start, scorer, init_from; a fine-tune adds its method, loss, lam and
val_soft); only `base` differs (epochs and lr_milestones), in the config.

Inputs
    config.resolved.yaml   params (cp_runs.load_params): start (last | best), inputs, base, scorers (each with lr,
                           schedule, weight_decay, input_dropout), losses, methods, selected {scorers, alphas,
                           control_losses, methods, runs}, start_from {out, arms, tag, stem, suffix}, eval_splits,
                           smoke overrides
    the start checkpoint   start_from.stem formatted with out, arm and tag, plus "." + suffix[start] + ".pt"; the tag
                           is start_from.tag, or, when that is null, <out>/<arm>/best.json[backbone].tag

Outputs (under --out)
    <scorer>/control/<backbone>_a<alpha>.{json,npz,last.npz,last.pt,steps.jsonl,best_*}
    <scorer>/<method>_<loss>/<backbone>_a<alpha>_w<weight>.{...}   as written by cp_sweep.save_run (the layout of
                           cp_size_weight_grid/from_<start>/)

CLI
    uv run python -m src.experiments.c006_conformal_training_prm800k.cp_size_long_selected.runs run   --config C --out O --shard i --num-shards n [--smoke]
    uv run python -m src.experiments.c006_conformal_training_prm800k.cp_size_long_selected.runs count --config C --out O [--smoke]
    `count` prints the number of runs after checking that every start checkpoint exists.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.utils.cp_runs import load_params, run_jobs

STARTS = ("last", "best")
CONTROL = "control"
SCORER_OPT_KEYS = ("lr", "schedule", "weight_decay", "input_dropout")
RUN_KEYS = ("scorer", "method", "loss", "alpha", "weight")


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


def check_selected(params: dict) -> None:
    """Every listed fine-tune names a known scorer, method, loss and alpha; no fine-tune is listed twice."""
    sel = params["selected"]
    known = {"scorer": sel["scorers"], "method": list(params["methods"]), "loss": list(params["losses"]), "alpha": sel["alphas"]}
    seen = set()
    for r in sel["runs"]:
        if set(r) != set(RUN_KEYS):
            raise ValueError(f"a selected run must have exactly the keys {RUN_KEYS}: {r}")
        for k, values in known.items():
            if r[k] not in values:
                raise ValueError(f"selected run {r}: {k} {r[k]!r} is not one of {values}")
        key = tuple(r[k] for k in RUN_KEYS)
        if key in seen:
            raise ValueError(f"selected run listed twice: {r}")
        seen.add(key)
    for scorer in sel["scorers"]:
        missing = [k for k in SCORER_OPT_KEYS if k not in params["scorers"][scorer]]
        if missing:
            raise ValueError(f"scorers.{scorer} must set {missing} (the optimiser settings of the chosen recipe)")


def selected_runs(params: dict, out: Path) -> list[dict]:
    """Every run: {scorer, method, loss, alpha, weight, hp, stem}; the control has method "control", loss and weight
    None. Order: backbone, scorer, alpha, control first, then the listed fine-tunes of that scorer and alpha."""
    check_selected(params)
    sel, start = params["selected"], params["start"]
    runs = []
    for backbone in params["inputs"]:
        for scorer in sel["scorers"]:
            init_from = str(start_checkpoint(params, scorer, backbone, start))
            for alpha in sel["alphas"]:
                common = {**params["base"], **params["scorers"][scorer], "alpha": alpha, "best_alphas": [alpha], "backbone": backbone, "start": start,
                          "scorer": scorer, "init_from": init_from}
                forms = [{"name": lo, **params["losses"][lo]} for lo in sel["control_losses"]]   # controls: every loss, evaluated only
                runs.append({"scorer": scorer, "method": CONTROL, "loss": None, "alpha": alpha, "weight": None,
                             "hp": {**common, "method": CONTROL, "val_soft": forms}, "stem": out / scorer / CONTROL / f"{backbone}_a{alpha}"})
                for r in sel["runs"]:
                    if r["scorer"] != scorer or r["alpha"] != alpha:
                        continue
                    method, loss, w = r["method"], r["loss"], r["weight"]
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
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    params = load_params(args.config, args.smoke)
    runs = selected_runs(params, args.out)
    missing = sorted({r["hp"]["init_from"] for r in runs if not Path(r["hp"]["init_from"]).exists()})
    if missing:
        raise SystemExit("missing start checkpoints (run cp_ce_converged first, or correct start_from in the config):\n  " + "\n  ".join(missing))
    if args.cmd == "count":
        print(len(runs))
        return
    run_jobs(params, [(r["hp"], 0, r["stem"]) for r in runs], args.shard, args.num_shards, f"selected from {params['start']}")


if __name__ == "__main__":
    main()
