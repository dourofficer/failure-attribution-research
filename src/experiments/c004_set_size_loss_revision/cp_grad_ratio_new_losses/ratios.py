"""Gradient-norm ratio of the classification loss over each measured set-size loss, along one cross-entropy run.

Inputs
    <out>/ce/sweep/<backbone>.steps.jsonl   step log with grad_cls and, per probe, size_<name>, grad_size_<name>, q_<name>
    <out>/ce/sweep/<backbone>.json          the run's history and selected epoch
    config.resolved.yaml                    params.arms.ce.fixed.probes (see src/utils/cp_train.py)

Outputs
    ratios()               per probe: r = mean |grad cls| / mean |grad size| at the first step ("init"), over the
                           second epoch ("epoch1", after one epoch of training) and over the selected epoch
                           ("selected"), with the mean measured loss over the same steps. A probe whose gradient is
                           zero over a window (a budget nobody exceeds) gets r = None there.
    weights()              the three set-size weights r * {0.1, 0.3, 1} from the epoch-one ratio, to two significant figures
    <out>/grad_ratio.json  {backbone: {probe name: {probe fields, init, epoch1, selected, loss_*, weights}}}
    <out>/results.md       one table per loss and threshold treatment
    <out>/plots/ratio_<backbone>.png   the ratio over training, two columns (threshold held constant | in-batch
                           quantile differentiated), one row per alpha

Usage
    uv run python -m src.experiments.c004_set_size_loss_revision.cp_grad_ratio_new_losses.ratios --config C --out O [--smoke]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.utils.cp_runs import load_params
from src.utils.cp_step_plots import read_steps

FACTORS = (0.1, 0.3, 1.0)


def window_ratio(rows: list[dict], name: str) -> float | None:
    g = float(np.mean([r[f"grad_size_{name}"] for r in rows]))
    return float(np.mean([r["grad_cls"] for r in rows])) / g if g > 0 else None


def ratios(steps: list[dict], best_epoch: int, names: list[str]) -> dict:
    """An epoch without a logging step falls back to the nearest earlier one."""
    epochs = sorted({r["epoch"] for r in steps})
    at = lambda e: max([x for x in epochs if x <= e], default=epochs[0])
    windows = {"init": steps[:1], "epoch1": [r for r in steps if r["epoch"] == at(1)], "selected": [r for r in steps if r["epoch"] == at(best_epoch)]}
    out = {}
    for name in names:
        out[name] = {k: window_ratio(rows, name) for k, rows in windows.items()}
        out[name].update({f"loss_{k}": float(np.mean([r[f"size_{name}"] for r in rows])) for k, rows in windows.items()})
    return out


def weights(r: float | None) -> list[float] | None:
    return None if r is None else [float(f"{r * f:.2g}") for f in FACTORS]


def table(result: dict, form: str, through_q: bool) -> str:
    fmt = lambda v: "n/a" if v is None else f"{v:.3g}"
    head = "| α | τ | Target reduction | r at init | r after one epoch | r at the selected epoch | Loss after one epoch | Weights r·{0.1, 0.3, 1} |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n"
    rows = [v for v in result.values() if v.get("size_form", "mean") == form and bool(v.get("through_q")) == through_q]
    rows.sort(key=lambda v: (v["alpha"], v.get("budget_rho") or 0, v["tau"]))
    return head + "\n".join(
        f"| {v['alpha']} | {v['tau']} | {'' if v.get('budget_rho') is None else format(v['budget_rho'], '.0%')} | {fmt(v['init'])} | {fmt(v['epoch1'])} | {fmt(v['selected'])} | {fmt(v['loss_epoch1'])} | {'n/a' if v['weights'] is None else ', '.join(map(str, v['weights']))} |"
        for v in rows) + "\n"


def figure(steps: list[dict], probes: list[dict], best_epoch: int, out: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.utils.cp_plots import COLORS, MUTED, TEXT, style

    alphas = sorted({p["alpha"] for p in probes})
    x = [r["step"] for r in steps]
    per_epoch = (max(x) + 1) / (max(r["epoch"] for r in steps) + 1)
    fig, axes = plt.subplots(len(alphas), 2, figsize=(11, 3.6 * len(alphas)), squeeze=False)
    for i, alpha in enumerate(alphas):
        for j, tq in enumerate((False, True)):
            ax = axes[i, j]
            sel = [p for p in probes if p["alpha"] == alpha and bool(p.get("through_q")) == tq and p["tau"] == 0.5]
            for k, p in enumerate(sel):
                y = [r["grad_cls"] / r[f"grad_size_{p['name']}"] if r[f"grad_size_{p['name']}"] > 0 else np.nan for r in steps]
                lab = "mean soft set size" if p.get("size_form", "mean") == "mean" else f"budget, target reduction {p['budget_rho']:.0%}"
                ax.plot(x, y, color=COLORS[k % 4], lw=1.4, label=lab)
            ax.axvline((best_epoch + 1) * per_epoch, color=MUTED, lw=1, ls=":")
            ax.set_yscale("log")
            style(ax, f"α = {alpha}, " + ("in-batch quantile, differentiated" if tq else "threshold held constant"))
            ax.set_xlabel("optimiser step", color=MUTED, fontsize=9)
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"{title}: gradient norm of the classification loss over that of each set-size loss on log-probabilities, τ = 0.5 (dotted: selected epoch)", fontsize=10, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    params = load_params(args.config, args.smoke)
    probes = params["arms"]["ce"]["fixed"]["probes"]
    result, text = {}, []
    for backbone in params["inputs"]:
        stem = args.out / "ce" / "sweep" / backbone
        meta = json.loads(stem.with_name(stem.name + ".json").read_text())
        steps = read_steps(stem)
        r = ratios(steps, meta["best_epoch"], [p["name"] for p in probes])
        result[backbone] = {p["name"]: {**p, **r[p["name"]], "weights": weights(r[p["name"]]["epoch1"])} for p in probes}
        text.append(f"## {backbone}\n\nGradient-norm ratio r of the classification loss over each set-size loss on log-probabilities, along one cross-entropy run ({len(steps)} logging steps, selected epoch {meta['best_epoch']}). The weights are r after one epoch times 0.1, 0.3 and 1.\n")
        for form, form_name in (("mean", "Mean soft set size"), ("budget", "Per-trace budget penalty")):
            for tq, q_name in ((False, "threshold held constant (learned or fixed threshold)"), (True, "in-batch quantile, differentiated")):
                text.append(f"**{form_name}, {q_name}**\n\n" + table(result[backbone], form, tq))
        figure(steps, probes, meta["best_epoch"], args.out / "plots" / f"ratio_{backbone}.png", backbone)
    (args.out / "grad_ratio.json").write_text(json.dumps(result, indent=1))
    (args.out / "results.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
