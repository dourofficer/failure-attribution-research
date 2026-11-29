"""Final evaluation of one trained arm of a cp_runs experiment, per backbone, with its guardrails and figures.

Inputs
    config.resolved.yaml (metric setup: alphas; params.inputs, params.seeds, params.arms, optional params.reference)
        params.reference   {results: <results.json of another experiment>, arms: [names]}: rows copied into the
                           table beside this arm, per backbone (for example the cross-entropy baseline)
    <out>/<arm>/best.json, <out>/<arm>/final/<backbone>_seed<s>.{json,npz}, <out>/<arm>/sweep/<tag>.steps.jsonl

Outputs
    <out>/results.json   {backbone: {selected, arms: mean and sd over seeds per alpha, threshold: per seed the
                          training threshold and the exact quantile at the selected epoch, sensitivity: best
                          validation relative set size per swept value of every grid key}}
    <out>/results.md     per backbone: the selection, the headline table, the threshold check, the sensitivity
    <out>/plots/run_<backbone>.png   the selected sweep run: losses, gradient norms, threshold, validation metrics

Usage
    uv run python -m src.utils.cp_runs_report --config C --out O --arm A --label "<description of the arm>" [--smoke]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.utils import cp_eval
from src.utils.cp_report import aggregate, evaluate_arm, to_markdown
from src.utils.cp_runs import load_params
from src.utils.cp_sweep import load_logits


def sensitivity(table: list[dict], keys: list[str]) -> dict:
    """Per grid key and value, the best validation relative set size over every other swept setting."""
    out: dict = {}
    for k in keys:
        for t in table:
            v = str(t["hp"][k])
            out.setdefault(k, {})[v] = min(out.get(k, {}).get(v, float("inf")), t["size_rel"])
    return out


def threshold_check(meta: dict) -> dict:
    """The threshold used in training against the exact quantile of the label scores, at the selected epoch."""
    row = meta["history"][meta["best_epoch"]]
    q, exact = row.get("q"), row.get("q_exact_d1")
    gap = None if q is None or exact is None else q - exact
    return {"seed": meta["seed"], "best_epoch": meta["best_epoch"], "q_train": q, "q_exact": exact, "gap": gap}


def threshold_markdown(rows: list[dict]) -> str:
    fmt = lambda v: "" if v is None else f"{v:.3f}"
    head = "| Seed | Selected epoch | Training threshold | Exact 0.9 quantile, labelled training split | Gap |\n| --- | --- | --- | --- | --- |\n"
    return head + "\n".join(f"| {r['seed']} | {r['best_epoch']} | {fmt(r['q_train'])} | {fmt(r['q_exact'])} | {fmt(r['gap'])} |" for r in rows) + "\n"


def sensitivity_markdown(sens: dict) -> str:
    lines = [f"- **{k}:** " + ", ".join(f"{v} → {s:.3f}" for v, s in vals.items()) for k, vals in sens.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    metric = yaml.safe_load(args.config.read_text())["setup"]["metric"]["content"]
    params = load_params(args.config, args.smoke)
    alphas, sel_alpha = metric["alphas"], metric["selection"]["alpha"]
    arm_dir = args.out / args.arm
    best = json.loads((arm_dir / "best.json").read_text())
    ref = params.get("reference")
    ref_results = json.loads(Path(ref["results"]).read_text()) if ref else {}
    grid_keys = sorted(params["arms"][args.arm].get("grid") or {})

    results, text = {}, []
    for backbone, src in params["inputs"].items():
        hp = best[backbone]["hp"]
        runs, checks = [], []
        for seed in params["seeds"]:
            stem = arm_dir / "final" / f"{backbone}_seed{seed}"
            logits = load_logits(stem.with_name(stem.name + ".npz"))
            scores = {s: [cp_eval.hps(cp_eval.softmax(l)) for l in d["logits"]] for s, d in logits.items()}
            runs.append(evaluate_arm(scores, {s: d["y"] for s, d in logits.items()}, alphas))
            checks.append(threshold_check(json.loads(stem.with_name(stem.name + ".json").read_text())))
        arms = {name: ref_results[backbone]["arms"][name] for name in (ref["arms"] if ref else [])}
        arms[args.label] = aggregate(runs)
        sens = sensitivity(best[backbone]["table"], grid_keys)
        results[backbone] = {"selected": hp, "arms": arms, "threshold": checks, "sensitivity": sens}
        chosen = ", ".join(f"{k} {hp[k]}" for k in grid_keys)
        text.append(
            f"## {backbone}\n\nSelected of {best[backbone]['n_runs']} runs: {chosen} "
            f"(layer {src['layers'][hp['depth']]}, input {hp['input']}, encoder width {hp['width']}).\n\n"
            + to_markdown(arms, alphas)
            + "\nThreshold at the selected epoch (evaluation discards it and recalibrates):\n\n" + threshold_markdown(checks)
            + f"\nBest validation relative set size at α = {sel_alpha} per swept value, over the other settings:\n\n" + sensitivity_markdown(sens)
        )
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    (args.out / "results.md").write_text("\n".join(text))
    print("\n".join(text))

    from src.utils.cp_step_plots import run_figure   # matplotlib only when figures are drawn
    for backbone, b in best.items():
        run_figure(arm_dir / "sweep" / b["tag"], args.out / "plots" / f"run_{backbone}.png", f"{args.label}, {backbone}, {b['tag']}")
    print(f"wrote {len(best)} figures to {args.out / 'plots'}")


if __name__ == "__main__":
    main()
