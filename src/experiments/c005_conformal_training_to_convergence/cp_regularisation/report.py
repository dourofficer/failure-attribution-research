"""Report of cp_regularisation (campaign C005): how stable cross-entropy training is under each regularisation
strategy, for the per-step MLP and the 1-layer Transformer.

Inputs
    config.resolved.yaml   metric setup (alphas); params (cp_runs.load_params): stages, arms (grid over arch), labels,
                           scorer_labels, styles {arm: [colour, dashed]}, window (the last epochs measured), inputs
    <out>/<arm>/sweep/<backbone>_arch<scorer>.{json,best_top1.npz,last.npz}   (cp_runs, best_top1, log_val_loss)

Outputs
    <out>/results.json   {backbone: {arm: {label, runs: {scorer: entry}}}}; entry: {epochs, window, top1: {peak,
                          peak_epoch, last, tail_mean, tail_std, drop}, size: {alpha: {min, min_epoch, last, tail_mean,
                          tail_std, rise}}, loss: {best_epoch, train_at_best, val_at_best, gap_at_best, train_tail_mean,
                          train_tail_std, val_tail_mean, val_tail_std, gap_tail_mean}, test: {best | last: {alpha:
                          {size_rel, coverage, top1}}}}
                           epochs count from 1; "tail" = the last `window` epochs; drop = peak - tail_mean; rise =
                           tail_mean - min; gap = validation loss - training loss. Validation numbers are the
                           per-epoch history (two fixed halves of the validation split); test: the best-top-1 and the
                           last checkpoint, calibrated on `cal` at each alpha, evaluated on `test`
    <out>/results.md     per scorer: the ranking table, then validation top-1, validation set size per alpha, losses,
                         test numbers
    <out>/plots/curves_<scorer>.png   training loss, validation loss (same log axis), validation top-1, validation
                         relative set size at alpha 0.1 per epoch, one line per strategy
    <out>/plots/set_size_other_alphas.png   validation relative set size at the other alphas, rows scorer

Usage
    uv run python -m src.experiments.c005_conformal_training_to_convergence.cp_regularisation.report --config C --out O [--smoke]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.utils.cp_ckpt_report import epoch_line, eval_at, fmt
from src.utils.cp_runs import arm_runs, load_params
from src.utils.cp_sweep import load_logits

RANK_ALPHA = 0.1

# ---------------------------------------------------------------- numbers


def _tail(v: np.ndarray, w: int) -> tuple[float, float]:
    t = v[-w:]
    return float(t.mean()), float(t.std())


def stability(history: list[dict], best_epoch: int, alphas: list[float], window: int) -> dict:
    """Stability of one run from its per-epoch history; best_epoch counts from 1 (the best-top-1 epoch)."""
    w = min(window, len(history))
    top1 = np.array([h["val_top1"] for h in history])
    m, s = _tail(top1, w)
    out = {"epochs": len(history), "window": w,
           "top1": {"peak": float(top1.max()), "peak_epoch": int(top1.argmax()) + 1, "last": float(top1[-1]), "tail_mean": m, "tail_std": s, "drop": float(top1.max()) - m}}
    out["size"] = {}
    for a in alphas:
        v = np.array([h[f"val_size_rel_a{a}"] for h in history])
        m, s = _tail(v, w)
        out["size"][str(a)] = {"min": float(v.min()), "min_epoch": int(v.argmin()) + 1, "last": float(v[-1]), "tail_mean": m, "tail_std": s, "rise": m - float(v.min())}
    tr = np.array([h["cls"] for h in history])
    va = np.array([h["val_loss"] for h in history])
    b = best_epoch - 1
    tm, ts = _tail(tr, w)
    vm, vs = _tail(va, w)
    out["loss"] = {"best_epoch": best_epoch, "train_at_best": float(tr[b]), "val_at_best": float(va[b]), "gap_at_best": float(va[b] - tr[b]),
                   "train_tail_mean": tm, "train_tail_std": ts, "val_tail_mean": vm, "val_tail_std": vs, "gap_tail_mean": float((va[-w:] - tr[-w:]).mean())}
    return out


def held_out_numbers(logits: dict, alphas: list[float]) -> dict:
    out = {}
    for a in alphas:
        e = eval_at(logits, a)
        out[str(a)] = {"size_rel": e["test"]["size_rel"], "coverage": e["test"]["coverage"], "top1": e["probe"]["top1"]}
    return out


def ranking(arms: dict, scorer: str, alpha: float = RANK_ALPHA) -> list[str]:
    """Arms ordered by the rise of validation set size at alpha from its minimum to the tail mean (ties: tail std)."""
    have = [a for a in arms if scorer in arms[a]["runs"]]
    return sorted(have, key=lambda a: (arms[a]["runs"][scorer]["size"][str(alpha)]["rise"], arms[a]["runs"][scorer]["size"][str(alpha)]["tail_std"]))


# ---------------------------------------------------------------- markdown


def ranking_markdown(arms: dict, scorer: str) -> str:
    a = str(RANK_ALPHA)
    head = (f"| Rank | Strategy | Val set size α = {a}: rise, minimum → last-window mean | Last-window std | Minimum (epoch) | Last-window mean | Last epoch "
            f"| Val top-1: peak (epoch) | Val top-1: drop, peak → last-window mean | Test rel. size α = {a}, best top-1 ckpt | Test rel. size α = {a}, last |\n" + "| --- " * 11 + "|\n")
    rows = []
    for i, arm in enumerate(ranking(arms, scorer), 1):
        e = arms[arm]["runs"][scorer]
        sz, t1 = e["size"][a], e["top1"]
        rows.append(f"| {i} | {arms[arm]['label']} | {sz['rise']:+.3f} | {fmt(sz['tail_std'])} | {fmt(sz['min'])} ({sz['min_epoch']}) | {fmt(sz['tail_mean'])} | {fmt(sz['last'])} "
                    f"| {fmt(t1['peak'])} ({t1['peak_epoch']}) | {t1['drop']:+.3f} | {fmt(e['test']['best'][a]['size_rel'])} | {fmt(e['test']['last'][a]['size_rel'])} |")
    return head + "\n".join(rows) + "\n"


def top1_markdown(arms: dict, scorer: str) -> str:
    head = "| Strategy | Peak | Peak epoch | Last epoch | Last-window mean | Last-window std | Drop, peak → last-window mean |\n" + "| --- " * 7 + "|\n"
    rows = [f"| {arm['label']} | {fmt(t['peak'])} | {t['peak_epoch']} | {fmt(t['last'])} | {fmt(t['tail_mean'])} | {fmt(t['tail_std'])} | {t['drop']:+.3f} |"
            for arm in arms.values() if scorer in arm["runs"] for t in [arm["runs"][scorer]["top1"]]]
    return head + "\n".join(rows) + "\n"


def size_markdown(arms: dict, scorer: str, alpha: str) -> str:
    head = "| Strategy | Minimum | Minimum epoch | Last epoch | Last-window mean | Last-window std | Rise, minimum → last-window mean |\n" + "| --- " * 7 + "|\n"
    rows = [f"| {arm['label']} | {fmt(s['min'])} | {s['min_epoch']} | {fmt(s['last'])} | {fmt(s['tail_mean'])} | {fmt(s['tail_std'])} | {s['rise']:+.3f} |"
            for arm in arms.values() if scorer in arm["runs"] for s in [arm["runs"][scorer]["size"][alpha]]]
    return head + "\n".join(rows) + "\n"


def loss_markdown(arms: dict, scorer: str) -> str:
    head = ("| Strategy | Best top-1 epoch | Train loss there | Val loss there | Gap there | Train loss, last-window mean (std) | Val loss, last-window mean (std) "
            "| Gap, last-window mean |\n" + "| --- " * 8 + "|\n")
    rows = []
    for arm in arms.values():
        if scorer not in arm["runs"]:
            continue
        l = arm["runs"][scorer]["loss"]
        rows.append(f"| {arm['label']} | {l['best_epoch']} | {fmt(l['train_at_best'], 4)} | {fmt(l['val_at_best'], 4)} | {fmt(l['gap_at_best'], 4)} "
                    f"| {fmt(l['train_tail_mean'], 4)} ({fmt(l['train_tail_std'], 4)}) | {fmt(l['val_tail_mean'], 4)} ({fmt(l['val_tail_std'], 4)}) | {fmt(l['gap_tail_mean'], 4)} |")
    return head + "\n".join(rows) + "\n"


def test_markdown(arms: dict, scorer: str, alphas: list[float]) -> str:
    cols = [f"{k}, α = {a}, {ck}" for a in alphas for ck in ("best", "last") for k in ("rel. size", "coverage")]
    head = "| Strategy | " + " | ".join(cols) + " | Top-1, best | Top-1, last |\n" + "| --- " * (len(cols) + 3) + "|\n"
    rows = []
    for arm in arms.values():
        if scorer not in arm["runs"]:
            continue
        t = arm["runs"][scorer]["test"]
        cells = [fmt(t[ck][str(a)][k]) for a in alphas for ck in ("best", "last") for k in ("size_rel", "coverage")]
        a0 = str(alphas[0])
        rows.append(f"| {arm['label']} | " + " | ".join(cells) + f" | {fmt(t['best'][a0]['top1'])} | {fmt(t['last'][a0]['top1'])} |")
    return head + "\n".join(rows) + "\n"


def to_markdown(results: dict, alphas: list[float], scorer_labels: dict) -> str:
    any_run = next(iter(next(iter(next(iter(results.values())).values()))["runs"].values()))
    n, w = any_run["epochs"], any_run["window"]
    text = ["# cp_regularisation\n",
            f"Cross-entropy from scratch for {n} epochs, seed 0, all 10,000 training traces, one run per strategy and scorer. Epochs count from 1. "
            f"The *last window* is the last {w} epochs. Validation numbers are the per-epoch values of training (two fixed halves of the validation split for set size and top-1; "
            "the validation loss is the mean classification loss with the model in evaluation mode). *Drop* = peak validation top-1 − its last-window mean; *rise* = last-window "
            "mean of the validation relative set size − its minimum; *gap* = validation loss − training loss. Test: the checkpoint of highest validation top-1 (*best*, ties: the "
            "earliest epoch) and the last epoch, calibrated on the calibration split at each α, evaluated on the test split.\n",
            f"**Ranking rule.** Within each scorer, strategies are ordered by the rise of the validation relative set size at α = {RANK_ALPHA} from its minimum to its last-window mean, "
            "smallest first (ties: the smaller last-window standard deviation). The last-window standard deviation is given beside it.\n"]
    for backbone, arms in results.items():
        scorers = list(dict.fromkeys(s for arm in arms.values() for s in arm["runs"]))
        for scorer in scorers:
            name = f"{scorer_labels.get(scorer, scorer)}, {backbone}"
            text.append(f"## {name}: ranking\n\n" + ranking_markdown(arms, scorer))
            text.append(f"### {name}: validation top-1\n\n" + top1_markdown(arms, scorer))
            for a in alphas:
                text.append(f"### {name}: validation relative set size at α = {a}\n\n" + size_markdown(arms, scorer, str(a)))
            text.append(f"### {name}: training and validation classification loss\n\n" + loss_markdown(arms, scorer))
            text.append(f"### {name}: test, best top-1 checkpoint and last epoch\n\n" + test_markdown(arms, scorer, alphas))
    text.append("## Figures\n\n" + "\n".join(f"- `plots/curves_{s}.png`" for s in scorers) + "\n- `plots/set_size_other_alphas.png`\n")
    return "\n".join(text)


# ---------------------------------------------------------------- figures


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _draw(ax, hist: list[dict], key: str, colour: str, dashed: bool, label: str) -> None:
    x = np.arange(1, len(hist) + 1)
    epoch_line(ax, x, [h[key] for h in hist], colour, label=label, ls=(0, (5, 2.5)) if dashed else "-", lw=1.5)


def curves_figure(arms: dict, histories: dict, styles: dict, scorer: str, alpha: float, out: Path, title: str) -> None:
    plt = _plt()
    from src.utils.cp_plots import MUTED, TEXT, style

    panels = [("cls", "Training classification loss (log scale)"), ("val_loss", "Validation classification loss (same log scale)"),
              ("val_top1", "Validation top-1"), (f"val_size_rel_a{alpha}", f"Validation relative set size at α = {alpha}")]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    axes[0, 1].sharey(axes[0, 0])
    for arm_name, arm in arms.items():
        if scorer not in arm["runs"]:
            continue
        hist = histories[(arm_name, scorer)]
        colour, dashed = styles.get(arm_name, ["#191919", False])
        for ax, (key, _) in zip(axes.flat, panels):
            _draw(ax, hist, key, colour, dashed, arm["label"])
        b = arm["runs"][scorer]["top1"]["peak_epoch"]
        axes[1, 0].plot(b, hist[b - 1]["val_top1"], "*", color=colour, ms=11, mec="white", mew=0.8, zorder=5)
    for ax, (key, ptitle) in zip(axes.flat, panels):
        style(ax, ptitle)
        ax.set_xlabel("epoch", color=MUTED, fontsize=9)
        if key in ("cls", "val_loss"):
            ax.set_yscale("log")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9.5, title="strategy (dashed: cosine decay)", title_fontsize=9.5)
    fig.suptitle(f"{title}: one point per epoch (thin; long runs carry a rolling mean over 2% of the epochs, thick). Stars: best validation top-1 epoch.",
                 fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0.13, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def other_alphas_figure(arms: dict, histories: dict, styles: dict, scorers: list[str], alphas: list[float], scorer_labels: dict, out: Path, title: str) -> None:
    plt = _plt()
    from src.utils.cp_plots import MUTED, TEXT, style

    fig, axes = plt.subplots(len(scorers), len(alphas), figsize=(7.5 * len(alphas), 4.2 * len(scorers) + 1.4), squeeze=False)
    for i, scorer in enumerate(scorers):
        for j, a in enumerate(alphas):
            ax = axes[i, j]
            for arm_name, arm in arms.items():
                if scorer not in arm["runs"]:
                    continue
                colour, dashed = styles.get(arm_name, ["#191919", False])
                _draw(ax, histories[(arm_name, scorer)], f"val_size_rel_a{a}", colour, dashed, arm["label"])
            style(ax, f"{scorer_labels.get(scorer, scorer)}: validation relative set size at α = {a}")
            ax.set_xlabel("epoch", color=MUTED, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9.5, title="strategy (dashed: cosine decay)", title_fontsize=9.5)
    fig.suptitle(f"{title}: validation relative set size per epoch at the other α", fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 1.4 / (4.2 * len(scorers) + 1.4), 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- I/O


def report(config: Path, out: Path, smoke: bool = False) -> dict:
    metric = yaml.safe_load(config.read_text())["setup"]["metric"]["content"]
    alphas = [float(a) for a in metric["alphas"]]
    params = load_params(config, smoke)
    labels, styles, scorer_labels = params.get("labels") or {}, params.get("styles") or {}, params.get("scorer_labels") or {}
    window = params.get("window", 50)
    arms_list = [a for stage in params["stages"].values() for a in stage]
    results, histories = {}, {}
    for backbone in params["inputs"]:
        arms = {}
        for arm in arms_list:
            runs = {}
            for r in arm_runs(params, arm, out):
                if r["backbone"] != backbone:
                    continue
                stem = out / arm / "sweep" / r["_tag"]
                meta = json.loads(stem.with_name(stem.name + ".json").read_text())
                scorer = meta["hp"].get("arch", "transformer")
                e = stability(meta["history"], meta["best_top1"]["epoch"] + 1, alphas, window)
                e["test"] = {"best": held_out_numbers(load_logits(stem.with_name(stem.name + ".best_top1.npz")), alphas),
                             "last": held_out_numbers(load_logits(stem.with_name(stem.name + ".last.npz")), alphas)}
                runs[scorer] = e
                histories[(backbone, arm, scorer)] = meta["history"]
            arms[arm] = {"label": labels.get(arm, arm), "runs": runs}
        results[backbone] = arms

    (out / "results.json").write_text(json.dumps(results, indent=1))
    text = to_markdown(results, alphas, scorer_labels)
    (out / "results.md").write_text(text)
    print(text[:3000])
    rank_alpha = RANK_ALPHA if RANK_ALPHA in alphas else alphas[0]
    for backbone, arms in results.items():
        sfx = "" if len(results) == 1 else f"_{backbone}"
        scorers = list(dict.fromkeys(s for arm in arms.values() for s in arm["runs"]))
        hist = {(arm, s): histories[(backbone, arm, s)] for arm in arms for s in arms[arm]["runs"]}
        for s in scorers:
            curves_figure(arms, hist, styles, s, rank_alpha, out / "plots" / f"curves_{s}{sfx}.png", f"{scorer_labels.get(s, s)}, {backbone}")
        others = [a for a in alphas if a != rank_alpha]
        other_alphas_figure(arms, hist, styles, scorers, others, scorer_labels, out / "plots" / f"set_size_other_alphas{sfx}.png", backbone)
    print(f"wrote figures to {out / 'plots'}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    report(args.config, args.out, args.smoke)


if __name__ == "__main__":
    main()
