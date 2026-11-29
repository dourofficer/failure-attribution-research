"""Final evaluation of the cross-entropy scorer per backbone: the baseline, its no-retraining arms and the floors.

Inputs
    config.resolved.yaml (metric setup: alphas; params.posthoc, params.seeds, params.inputs)
    <out>/transformer/best.json, <out>/transformer/final/<backbone>_seed<s>.npz   the selected Transformer scorer
    <out>/mlp/best.json, <out>/mlp/final/<backbone>_seed<s>.npz                   the per-step MLP floor
    <out>/full_width/best.json, <out>/full_width/final/<backbone>_seed<s>.npz     the raw-embedding reference
    the reduced-input file of the selected depth (labels and lengths of the training splits, for the position prior)

Outputs
    <out>/results.json   {backbone: {selected, selected_mlp, chosen_per_seed, arms: mean and sd over seeds per alpha,
                          selection: best validation relative set size per (depth, input) over width and lr}}
    <out>/results.md     per backbone: the selection table and the headline table

Usage
    uv run python -m src.experiments.c003_conformal_training_reduced_scorer.cp_ce_select.evaluate --config C --out O [--smoke]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.experiments.c003_conformal_training_reduced_scorer.cp_ce_select.posthoc import arms
from src.utils import cp_eval
from src.utils.cp_report import aggregate, evaluate_arm, to_markdown
from src.utils.cp_runs import load_params
from src.utils.cp_sweep import load_logits

MLP_ARM = "floor: per-step MLP, no cross-step context"
FULL_ARM = "reference: cross-entropy on raw 4,096-wide embeddings (not selectable)"
EXTRA = {"mlp": MLP_ARM, "full_width": FULL_ARM}


def selection_grid(table: list[dict]) -> dict:
    """Best validation relative set size per (depth, input), over every other swept setting."""
    grid: dict = {}
    for t in table:
        key = f"{t['hp']['depth']}/{t['hp']['input']}"
        grid[key] = min(grid.get(key, 1.0), t["size_rel"])
    return grid


def selection_markdown(grid: dict, layers: list[int]) -> str:
    inputs = sorted({int(k.split("/")[1]) for k in grid})
    depths = sorted({int(k.split("/")[0]) for k in grid})
    head = "| Depth (layer) | " + " | ".join(f"input {i}" for i in inputs) + " |\n| --- |" + " --- |" * len(inputs) + "\n"
    rows = [f"| {d} ({layers[d]}) | " + " | ".join(f"{grid[f'{d}/{i}']:.3f}" if f"{d}/{i}" in grid else "" for i in inputs) + " |" for d in depths]
    return head + "\n".join(rows) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    metric = yaml.safe_load(args.config.read_text())["setup"]["metric"]["content"]
    params = load_params(args.config, args.smoke)
    alphas, sel_alpha = metric["alphas"], metric["selection"]["alpha"]
    best = {arm: json.loads((args.out / arm / "best.json").read_text()) for arm in ("transformer", "full_width", "mlp")}
    results, text = {}, []
    for backbone, src in params["inputs"].items():
        hp = best["transformer"][backbone]["hp"]
        z = np.load(src["pca"].format(layer=src["layers"][hp["depth"]]))
        train = np.isin(z["split"], hp["cls_splits"])
        train_rel_pos = z["y"][train] / z["lengths"][train]

        per_arm: dict[str, list] = {}
        chosen = []
        for seed in params["seeds"]:
            logits = load_logits(args.out / "transformer" / "final" / f"{backbone}_seed{seed}.npz")
            y = {s: d["y"] for s, d in logits.items()}
            seed_arms, picked = arms(logits, train_rel_pos, params["posthoc"], sel_alpha, seed)
            chosen.append(picked)
            for arm, name in EXTRA.items():
                extra = load_logits(args.out / arm / "final" / f"{backbone}_seed{seed}.npz")
                seed_arms[name] = {s: [cp_eval.hps(cp_eval.softmax(l)) for l in d["logits"]] for s, d in extra.items()}
            for name, scores in seed_arms.items():
                per_arm.setdefault(name, []).append(evaluate_arm(scores, y, alphas))
        grid = selection_grid(best["transformer"][backbone]["table"] + best["full_width"][backbone]["table"])
        results[backbone] = {
            "selected": hp,
            "selected_mlp": best["mlp"][backbone]["hp"],
            "selected_full_width": best["full_width"][backbone]["hp"],
            "chosen_per_seed": chosen,
            "selection": grid,
            "arms": {name: aggregate(runs) for name, runs in per_arm.items()},
        }
        text.append(
            f"## {backbone}\n\nSelected: layer {src['layers'][hp['depth']]}, input {hp['input']}, encoder width {hp['width']}, learning rate {hp['lr']} "
            f"(MLP floor: width {best['mlp'][backbone]['hp']['width']}, learning rate {best['mlp'][backbone]['hp']['lr']}).\n\n"
            f"Best validation relative set size at α = {sel_alpha} per depth and input, over encoder width and learning rate (the 4096 column is the raw-embedding reference and cannot be selected):\n\n"
            + selection_markdown(grid, src["layers"]) + "\n" + to_markdown(results[backbone]["arms"], alphas)
        )
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    (args.out / "results.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
