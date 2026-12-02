"""One figure per training run from its step log and per-epoch history.

Inputs
    <stem>.steps.jsonl   one line per logging step (cp_train): losses, threshold, gradient norm of each loss. Rows may
                         carry probe keys `size_<name>`, `grad_size_<name>` and `q_<name>`, and a key may be missing
                         from some rows
    <stem>.json          optional (absent while the run trains): hp (its `alpha` sets the coverage wording),
                         per-epoch history and the selected epoch

Outputs
    run_figure()   a 3 x 2 figure: classification loss, set-size losses (`size` and every `size_*`), threshold
                   against the exact quantile, gradient norms (every `grad_*`), validation relative set size,
                   validation top-1 accuracy and coverage. A panel with more than 6 curves keeps `grad_cls`,
                   `grad_size` and `size` plus the first 5 others, and says so in its title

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

from src.utils.cp_plots import COLORS, MUTED, STYLES, TEXT, style

MAX_CURVES = 6
KEEP = ("grad_cls", "grad_size", "size")


def read_steps(stem: Path) -> list[dict]:
    path = stem.with_name(stem.name + ".steps.jsonl")
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:      # a line still being written
            break
    return rows


def all_keys(rows: list[dict]) -> list[str]:
    """Every key of any row, in the order first seen."""
    seen: dict[str, None] = {}
    for r in rows:
        seen.update(dict.fromkeys(r))
    return list(seen)


def capped(keys: list[str]) -> tuple[list[str], int]:
    """At most MAX_CURVES keys: those in KEEP plus the first 5 others; also the number dropped."""
    if len(keys) <= MAX_CURVES:
        return keys, 0
    kept = [k for k in keys if k in KEEP] + [k for k in keys if k not in KEEP][:5]
    return [k for k in keys if k in kept], len(keys) - len(kept)


def curve_label(k: str) -> str:
    names = {"size": "set-size loss (trained on)", "grad_cls": "classification loss", "grad_size": "set-size loss"}
    if k in names:
        return names[k]
    if k.startswith("grad_size_tau"):
        return "set-size loss, not trained on, τ = " + k[len("grad_size_tau"):]
    if k.startswith("grad_size_"):
        return f"set-size probe {k[len('grad_size_'):]}, not trained on"
    if k.startswith("size_tau"):
        return "not trained on, τ = " + k[len("size_tau"):]
    if k.startswith("size_"):
        return f"probe {k[len('size_'):]}, not trained on"
    return k


def plot_keys(ax, x: list, steps: list[dict], keys: list[str], title: str, dropped: int) -> None:
    for i, k in enumerate(keys):
        ax.plot(x, [r.get(k) for r in steps], color=COLORS[i % 4], ls=STYLES[(i // 4) % 4], lw=1.5, label=curve_label(k))
    style(ax, title + (f" (first {len(keys)} of {len(keys) + dropped} curves)" if dropped else ""))


def run_figure(stem: Path, out: Path, title: str = "") -> None:
    steps = read_steps(stem)
    meta_path = stem.with_name(stem.name + ".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    hist = meta["history"] if meta else []
    alpha = meta["hp"].get("alpha") if meta else None
    level = "" if alpha is None else f"{round(1 - alpha, 6):g}"          # e.g. "0.9"
    pct = "" if alpha is None else f" at {round(100 * (1 - alpha), 4):g}% coverage"
    x = [r["step"] for r in steps]
    per_epoch = (max(x) + 1) / (max(r["epoch"] for r in steps) + 1) if steps else 1
    ends = [(h["epoch"] + 1) * per_epoch for h in hist]            # epoch-end values sit at the last step of the epoch
    keys = all_keys(steps)
    size_keys, size_dropped = capped([k for k in keys if k == "size" or k.startswith("size_")])
    grad_keys, grad_dropped = capped([k for k in keys if k.startswith("grad_")])

    fig, axes = plt.subplots(3, 2, figsize=(11, 11))
    ax = axes[0, 0]
    ax.plot(x, [r.get("cls") for r in steps], color=COLORS[0], lw=1.5)
    style(ax, "Classification loss (training batch)")
    plot_keys(axes[0, 1], x, steps, size_keys, "Set-size loss (training batch)", size_dropped)
    ax = axes[1, 0]
    qk = "q" if "q" in keys else "q_probe"
    if qk in keys:
        probe_label = f"{level} quantile of the batch (not trained on)" if level else "quantile of the batch (not trained on)"
        ax.plot(x, [r.get(qk) for r in steps], color=COLORS[0], lw=1.5, label="threshold used by the set-size loss" if qk == "q" else probe_label)
    if hist and "q_exact_d1" in hist[0]:
        ax.plot(ends, [h.get("q_exact_d1") for h in hist], "o--", color=COLORS[1], lw=1.5, ms=4, label=f"exact {level + ' ' if level else ''}quantile, labelled training split")
    style(ax, "Threshold")
    plot_keys(axes[1, 1], x, steps, grad_keys, "Gradient norm of each loss", grad_dropped)
    if grad_keys:
        axes[1, 1].set_yscale("log")
    ax = axes[2, 0]
    ax.plot(ends, [h.get("val_size_rel") for h in hist], "o-", color=COLORS[0], lw=1.5, ms=4)
    style(ax, f"Validation relative set size{pct}")
    ax = axes[2, 1]
    ax.plot(ends, [h.get("val_top1") for h in hist], "o-", color=COLORS[0], lw=1.5, ms=4, label="top-1 accuracy")
    ax.plot(ends, [h.get("val_coverage") for h in hist], "o-", color=COLORS[1], lw=1.5, ms=4, label=f"coverage (target {level})" if level else "coverage")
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
