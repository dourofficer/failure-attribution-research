"""Figures of the cross-entropy selection: the selected run of each backbone and the selection grid.

Inputs
    <out>/transformer/best.json and the sweep run it names per backbone (step log and history)

Outputs under <out>/plots/
    run_<backbone>.png   the selected run (seed 0): losses, gradient norms, threshold, validation metrics
    selection.png        per backbone, best validation relative set size per depth and input

Usage
    uv run python -m src.experiments.c003_conformal_training_reduced_scorer.cp_ce_select.plots --out O
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.experiments.c003_conformal_training_reduced_scorer.cp_ce_select.evaluate import selection_grid
from src.utils.cp_plots import MUTED, TEXT
from src.utils.cp_step_plots import run_figure


def selection_figure(best: dict, out: Path, full: dict | None = None) -> None:
    fig, axes = plt.subplots(1, len(best), figsize=(5.6 * len(best), 4.2), squeeze=False, gridspec_kw={"wspace": 0.4})
    grids = {b: selection_grid(v["table"] + (full[b]["table"] if full else [])) for b, v in best.items()}
    lo = min(min(g.values()) for g in grids.values())
    hi = max(max(g.values()) for g in grids.values())
    for ax, (backbone, grid) in zip(axes[0], grids.items()):
        depths = sorted({int(k.split("/")[0]) for k in grid})
        inputs = sorted({int(k.split("/")[1]) for k in grid})
        m = np.array([[grid.get(f"{d}/{i}", np.nan) for i in inputs] for d in depths])
        im = ax.imshow(m, cmap="Blues_r", vmin=lo, vmax=hi + 1e-9, aspect="auto")
        for r in range(len(depths)):
            for c in range(len(inputs)):
                if not np.isnan(m[r, c]):
                    dark = (m[r, c] - lo) < 0.5 * (hi - lo + 1e-9)
                    ax.text(c, r, f"{m[r, c]:.3f}", ha="center", va="center", fontsize=9, color="white" if dark else TEXT,
                            fontweight="bold" if grid[f"{depths[r]}/{inputs[c]}"] == min(v for k, v in grid.items() if not k.endswith("/4096")) and inputs[c] != 4096 else "normal")
        ax.set_xticks(range(len(inputs)), [f"PCA {i}" if i < 4096 else "full width (reference)" for i in inputs])
        ax.set_yticks(range(len(depths)), [f"{25 * (d + 1)}% depth" for d in depths])
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.set_title(backbone, fontsize=10, color=TEXT, loc="left")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="validation relative set size (lower is better)")
    fig.suptitle("Cross-entropy scorer: best validation relative set size at 90% coverage, over encoder width and learning rate (bold = selected)", fontsize=10, x=0.01, ha="left", color=TEXT)
    fig.savefig(out / "selection.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    best = json.loads((args.out / "transformer" / "best.json").read_text())
    plots = args.out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    for backbone, b in best.items():
        run_figure(args.out / "transformer" / "sweep" / b["tag"], plots / f"run_{backbone}.png", f"Cross-entropy, {backbone}, {b['tag']}")
    full_path = args.out / "full_width" / "best.json"
    selection_figure(best, plots, json.loads(full_path.read_text()) if full_path.exists() else None)
    print(f"wrote {len(best) + 1} figures to {plots}")


if __name__ == "__main__":
    main()
