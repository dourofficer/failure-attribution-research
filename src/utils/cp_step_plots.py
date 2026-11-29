"""One figure per training run from its step log and per-epoch history.

Inputs
    <stem>.steps.jsonl   one line per logging step (cp_train): losses, threshold, gradient norm of each loss
    <stem>.json          optional (absent while the run trains): per-epoch history and the selected epoch

Outputs
    run_figure()   a 2 x 3 figure: classification loss, set-size loss, threshold against the exact quantile,
                   gradient norms, validation relative set size, validation top-1 accuracy and coverage

CLI
    uv run python -m src.utils.cp_step_plots --run <stem> --out <png> [--title T]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.cp_plots import COLORS, MUTED, TEXT, style


def read_steps(stem: Path) -> list[dict]:
    path = stem.with_name(stem.name + ".steps.jsonl")
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:      # a line still being written
            break
    return rows


def run_figure(stem: Path, out: Path, title: str = "") -> None:
    steps = read_steps(stem)
    meta_path = stem.with_name(stem.name + ".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    hist = meta["history"] if meta else []
    x = [r["step"] for r in steps]
    per_epoch = (max(x) + 1) / (max(r["epoch"] for r in steps) + 1) if steps else 1
    ends = [(h["epoch"] + 1) * per_epoch for h in hist]            # epoch-end values sit at the last step of the epoch
    size_keys = [k for k in (steps[0] if steps else {}) if k == "size" or k.startswith("size_tau")]
    grad_keys = [k for k in (steps[0] if steps else {}) if k.startswith("grad_")]
    names = {"size": "set-size loss (trained on)", "grad_cls": "classification loss", "grad_size": "set-size loss"}
    label = lambda k: names.get(k, k.replace("grad_size_tau", "set-size loss, not trained on, τ = ").replace("size_tau", "not trained on, τ = "))

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    ax = axes[0, 0]
    ax.plot(x, [r["cls"] for r in steps], color=COLORS[0], lw=1.5)
    style(ax, "Classification loss (training batch)")
    ax = axes[0, 1]
    for i, k in enumerate(size_keys):
        ax.plot(x, [r.get(k) for r in steps], color=COLORS[i % 4], lw=1.5, label=label(k))
    style(ax, "Set-size loss (training batch)")
    ax = axes[0, 2]
    qk = "q" if steps and "q" in steps[0] else "q_probe"
    if steps and qk in steps[0]:
        ax.plot(x, [r.get(qk) for r in steps], color=COLORS[0], lw=1.5, label="threshold used by the set-size loss" if qk == "q" else "0.9 quantile of the batch (not trained on)")
    if hist and "q_exact_d1" in hist[0]:
        ax.plot(ends, [h["q_exact_d1"] for h in hist], "o--", color=COLORS[1], lw=1.5, ms=4, label="exact 0.9 quantile, labelled training split")
    style(ax, "Threshold")
    ax = axes[1, 0]
    for i, k in enumerate(grad_keys):
        ax.plot(x, [r.get(k) for r in steps], color=COLORS[i % 4], lw=1.5, label=label(k))
    ax.set_yscale("log")
    style(ax, "Gradient norm of each loss")
    ax = axes[1, 1]
    ax.plot(ends, [h["val_size_rel"] for h in hist], "o-", color=COLORS[0], lw=1.5, ms=4)
    style(ax, "Validation relative set size at 90% coverage")
    ax = axes[1, 2]
    ax.plot(ends, [h["val_top1"] for h in hist], "o-", color=COLORS[0], lw=1.5, ms=4, label="top-1 accuracy")
    ax.plot(ends, [h["val_coverage"] for h in hist], "o-", color=COLORS[1], lw=1.5, ms=4, label="coverage (target 0.9)")
    style(ax, "Validation top-1 accuracy and coverage")
    for ax in axes.flat:
        if meta:
            ax.axvline((meta["best_epoch"] + 1) * per_epoch, color=MUTED, lw=1, ls=":")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel("optimiser step", color=MUTED, fontsize=9)
    state = f"selected epoch {meta['best_epoch']} (dotted line)" if meta else "run in progress: validation panels fill in when it ends"
    fig.suptitle(f"{title or stem.name}: {state}", fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="path of a run without its suffix")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", type=str, default="")
    args = ap.parse_args()
    run_figure(args.run, args.out, args.title)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
