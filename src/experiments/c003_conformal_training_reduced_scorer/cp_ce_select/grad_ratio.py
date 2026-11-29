"""Gradient-norm ratio of the classification loss to the set-size loss on the cross-entropy runs.

Inputs
    <out>/transformer/final/<backbone>_seed<s>.steps.jsonl   step logs with grad_cls and grad_size_tau<tau>
    <out>/transformer/final/<backbone>_seed<s>.json          the selected epoch of each run

Outputs
    ratios()        {tau: {"init", "epoch1", "selected"}}: mean over seeds of r = |grad cls| / |grad size|, at the
                    first step, over the logging steps of the second epoch (after one epoch of training), and
                    over the logging steps of the selected epoch
    <out>/grad_ratio.json   {backbone: {tau: {..., "spread": largest / smallest of the three}}}

Usage
    uv run python -m src.experiments.c003_conformal_training_reduced_scorer.cp_ce_select.grad_ratio --config C --out O [--smoke]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.utils.cp_runs import load_params
from src.utils.cp_step_plots import read_steps


def ratios(steps: list[dict], best_epoch: int, taus: list[float]) -> dict:
    """The three ratios of one run. An epoch without a logging step falls back to the nearest earlier one."""
    out = {}
    epochs = sorted({r["epoch"] for r in steps})
    at = lambda e: max([x for x in epochs if x <= e], default=epochs[0])
    for tau in taus:
        r = lambda rows: float(np.mean([x["grad_cls"] / x[f"grad_size_tau{tau}"] for x in rows]))
        out[str(tau)] = {
            "init": r(steps[:1]),
            "epoch1": r([x for x in steps if x["epoch"] == at(1)]),
            "selected": r([x for x in steps if x["epoch"] == at(best_epoch)]),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    params = load_params(args.config, args.smoke)
    taus = params["arms"]["transformer"]["fixed"]["probe_taus"]
    result = {}
    for backbone in params["inputs"]:
        per_seed = []
        for seed in params["seeds"]:
            stem = args.out / "transformer" / "final" / f"{backbone}_seed{seed}"
            meta = json.loads(stem.with_name(stem.name + ".json").read_text())
            per_seed.append(ratios(read_steps(stem), meta["best_epoch"], taus))
        result[backbone] = {}
        for tau in map(str, taus):
            mean = {k: float(np.mean([p[tau][k] for p in per_seed])) for k in ("init", "epoch1", "selected")}
            result[backbone][tau] = {**mean, "spread": max(mean.values()) / min(mean.values())}
            print(f"{backbone} tau={tau}: r at init {mean['init']:.2f}, after one epoch {mean['epoch1']:.2f}, at the selected epoch {mean['selected']:.2f}")
    (args.out / "grad_ratio.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
