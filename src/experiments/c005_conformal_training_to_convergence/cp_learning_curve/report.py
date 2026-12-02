"""Report of cp_learning_curve (campaign C005): the cross-entropy baseline's calibrated set size against the number
of training traces, at the best validation epoch and at the last epoch.

"Best" is the epoch with the lowest validation cross-entropy (one checkpoint per run, the same for every alpha). Two
secondary, labelled columns: the epoch of highest validation top-1, and at every alpha the epoch with the lowest
calibrated validation relative set size at that alpha ("best by validation set size at alpha").

Inputs
    config.resolved.yaml   metric setup (alphas); params (cp_runs.load_params): stages, arms (grid train_subset),
                           labels, inputs, full_data {results, arms, n}
    <out>/<arm>/sweep/<backbone>_train_subset<n>.{json,last.npz,best_val_loss.npz,best_top1.npz,best_a<alpha>.npz}
                           (cp_runs, best_val_loss, best_top1, best_alphas, save_last)
    full_data.results      results.json of cp_ce_converged (read by path, optional): the 10,000-trace point

Outputs
    <out>/results.json   {backbone: {arm: {label, scorer, runs: {n: entry}, full_data: entry | None}}}
                           entry: {n, epochs, steps_per_epoch, best_epoch (lowest val. loss), top1_epoch, convergence: {cls},
                           best_top1: {alpha: ...}, best: {alpha: {epoch,
                           val, test, probe}}, best_size: {alpha: {...}}, last: {alpha: {...}}}; epochs count from 1;
                           best[alpha]: the best-top-1 epoch calibrated and evaluated at alpha; best_size[alpha]: the
                           best epoch by validation set size at alpha; last[alpha]: the last epoch at each alpha
                           (cp_ckpt_report.eval_at: val two fixed halves; test calibrated on `cal`, evaluated on `test`)
    <out>/results.md     one table per alpha (scorer x number of traces, three checkpoints), the convergence table
    <out>/plots/learning_curve.png    test relative set size against the number of training traces (log-2 axis) at
                           each alpha, and test top-1; one colour per scorer; best solid, best by set size dotted and
                           light, last dashed
    <out>/plots/training_curves.png   per scorer: training and validation classification loss (shared log axis),
                           validation relative set size at alpha 0.1 and validation top-1 per epoch, one line per
                           number of traces; stars: lowest validation loss, lighter triangles: highest validation
                           top-1, open circles: best epoch by set size

Usage
    uv run python -m src.experiments.c005_conformal_training_to_convergence.cp_learning_curve.report --config C --out O [--smoke]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

from src.utils.cp_ckpt_report import CONV_HEAD, conv_cells, convergence, epoch_line, eval_at, fmt, sequential
from src.utils.cp_runs import arm_runs, load_params
from src.utils.cp_sweep import load_logits

CHECKPOINTS = {   # key: (label, line style, marker, alpha of the line)
    "best": ("best (lowest validation loss)", "-", "o", 1.0),
    "best_size": ("best by validation set size at α", ":", "^", 0.5),
    "last": ("last epoch", "--", "s", 1.0),
}

# ---------------------------------------------------------------- numbers


def run_entry(stem: Path, meta: dict, alphas: list[float]) -> dict:
    hp = meta["hp"]
    last_logits = load_logits(stem.with_name(stem.name + ".last.npz"))
    top1_logits = load_logits(stem.with_name(stem.name + ".best_top1.npz"))
    loss_logits = load_logits(stem.with_name(stem.name + ".best_val_loss.npz"))
    b0, b1 = meta["best_val_loss"]["epoch"] + 1, meta["best_top1"]["epoch"] + 1
    best, best_top1, best_size, last = {}, {}, {}, {}
    for a in alphas:
        bs = meta["best_by_alpha"][str(a)]
        best[str(a)] = {"epoch": b0, **eval_at(loss_logits, a)}
        best_top1[str(a)] = {"epoch": b1, **eval_at(top1_logits, a)}
        best_size[str(a)] = {"epoch": bs["epoch"] + 1, **eval_at(load_logits(stem.with_name(f"{stem.name}.best_a{a}.npz")), a)}
        last[str(a)] = {"epoch": meta["last_epoch"] + 1, **eval_at(last_logits, a)}
    n = hp["train_subset"]
    return {
        "n": n,
        "epochs": len(meta["history"]),
        "steps_per_epoch": math.ceil(n / hp["batch_size"]),
        "best_epoch": b0,
        "top1_epoch": b1,
        "convergence": convergence(meta["history"], hp["mode"]),
        "best": best,
        "best_top1": best_top1,
        "best_size": best_size,
        "last": last,
    }


def full_data_entry(ref: dict | None, backbone: str, ce_arm: str, n: int) -> dict | None:
    """The 10,000-trace point from cp_ce_converged's results.json, in the shape of run_entry."""
    if ref is None or ce_arm not in ref.get(backbone, {}):
        return None
    r = ref[backbone][ce_arm]
    return {"n": n, "epochs": r["epochs"], "best_epoch": r.get("best_epoch"), "top1_epoch": r.get("top1_epoch"), "convergence": r["convergence"], "best": r["best"],
            "best_top1": r.get("best_top1"), "best_size": r.get("best_size"), "last": r["last"], "source": "cp_ce_converged"}


def curve(arm: dict, ck: str, alpha: str, key: str, group: str = "test") -> tuple[list[int], list[float]]:
    """Points (n, value) of one scorer, the full-data point last when present."""
    pts = [(e["n"], e[ck][alpha][group][key]) for e in arm["runs"].values()]
    fd = arm.get("full_data")
    if fd and fd.get(ck):
        pts.append((fd["n"], fd[ck][alpha][group][key]))
    pts.sort()
    return [p[0] for p in pts], [p[1] for p in pts]


# ---------------------------------------------------------------- markdown


def alpha_markdown(arms: dict, alpha: str) -> str:
    head = ("| Scorer | Training traces | Best epoch (lowest val. loss) | Test rel. size, best | Test rel. size, last | Test rel. size, highest val. top-1 (epoch) "
            "| Test rel. size, best by val. set size (epoch) | Test coverage, best | Test coverage, last | Top-1, best | Top-1, last | Top-5, best | Top-5, last |\n" + "| --- " * 13 + "|\n")
    rows = []
    for arm in arms.values():
        entries = sorted(arm["runs"].values(), key=lambda e: e["n"]) + ([arm["full_data"]] if arm.get("full_data") else [])
        for e in entries:
            b, l = e["best"][alpha], e["last"][alpha]
            s = (e.get("best_size") or {}).get(alpha)
            s_cell = "" if s is None else f"{fmt(s['test']['size_rel'])} ({s['epoch']})"
            t1 = (e.get("best_top1") or {}).get(alpha)
            t_cell = "" if t1 is None else f"{fmt(t1['test']['size_rel'])} ({t1['epoch']})"
            n = f"{e['n']:,}" + (" (cp_ce_converged)" if e.get("source") else "")
            rows.append(f"| {arm['label']} | {n} | {b['epoch']} | {fmt(b['test']['size_rel'])} | {fmt(l['test']['size_rel'])} | {t_cell} | {s_cell} "
                        f"| {fmt(b['test']['coverage'])} | {fmt(l['test']['coverage'])} | {fmt(b['probe']['top1'])} | {fmt(l['probe']['top1'])} "
                        f"| {fmt(b['probe']['top5'])} | {fmt(l['probe']['top5'])} |")
    return head + "\n".join(rows) + "\n"


def convergence_markdown(arms: dict, alphas: list[float]) -> str:
    head = (f"| Scorer | Training traces | Epochs | Steps per epoch | {CONV_HEAD} | Best epoch (lowest val. loss) | Highest val. top-1 epoch | "
            + " | ".join(f"Best epoch by val. set size, α = {a}" for a in alphas) + " |\n")
    head += "| --- " * (11 + len(alphas)) + "|\n"
    rows = []
    for arm in arms.values():
        for e in sorted(arm["runs"].values(), key=lambda e: e["n"]):
            rows.append(f"| {arm['label']} | {e['n']:,} | {e['epochs']} | {e['steps_per_epoch']} | {conv_cells(e['convergence']['cls'])} | {e['best_epoch']} | {e['top1_epoch']} | "
                        + " | ".join(str(e["best_size"][str(a)]["epoch"]) for a in alphas) + " |")
    return head + "\n".join(rows) + "\n"


def to_markdown(results: dict, alphas: list[float], ref_path: str, has_ref: bool) -> str:
    n_ep = next(iter(next(iter(next(iter(results.values())).values()))["runs"].values()))["epochs"]
    text = ["# cp_learning_curve\n",
            f"Cross-entropy from scratch for {n_ep} epochs on nested subsets of the 10,000 training traces (each subset is the first n traces of one fixed permutation, seed 0; "
            "its own standardisation statistics), seed 0, validation, calibration and test splits unchanged. Epochs count from 1.\n",
            "**Selection.** *Best* is the epoch with the lowest validation cross-entropy (ties: the earliest), one checkpoint per run, the same at every α; its sets are still calibrated at each α. "
            "Secondary columns: *highest val. top-1* (ties: the earliest) and *best by val. set size*, the epoch with the lowest calibrated relative set size on validation at the table's α "
            "(two fixed halves of the validation split). *Last* is the final epoch. Test: calibrated on the calibration split at the table's α, evaluated on the test split. "
            "Top-1 and top-5: share of test traces whose true step is among the 1 or 5 highest-scored steps, at that checkpoint.\n",
            f"A smaller subset gets fewer optimiser steps per epoch (batch 256), so the same {n_ep} epochs are fewer updates; the convergence table gives the steps per epoch.\n",
            (f"The 10,000-trace rows are read from `{ref_path}` (cp_ce_converged, the same settings on all training traces).\n" if has_ref
             else f"The 10,000-trace point is missing: `{ref_path}` does not exist yet (cp_ce_converged).\n")]
    for backbone, arms in results.items():
        for a in alphas:
            text.append(f"## α = {a}, target coverage {round(1 - a, 6):g}, {backbone}\n\n" + alpha_markdown(arms, str(a)))
        text.append(f"## Convergence of the training classification loss and selected epochs, {backbone}\n\n"
                    "Relative change: |mean of the last 10% of epochs − mean of the 10% before| / earlier mean; absolute change: the signed difference; the 1% rule is on the relative change.\n\n"
                    + convergence_markdown(arms, alphas))
    text.append("## Figures\n\n- `plots/learning_curve.png`\n- `plots/training_curves.png`\n")
    return "\n".join(text)


# ---------------------------------------------------------------- figures


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _log2_axis(ax, ns: list[int]) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [f"{n:,}" for n in ns])
    ax.minorticks_off()


def learning_figure(arms: dict, alphas: list[float], out: Path, title: str) -> None:
    plt = _plt()
    from src.utils.cp_plots import COLORS, MUTED, TEXT, style

    a_mid = "0.1" if 0.1 in alphas else str(alphas[len(alphas) // 2])
    panels = [(str(a), "size_rel", f"Test relative set size at α = {a}") for a in alphas] + [(a_mid, "top1", f"Test top-1 (the set-size checkpoint: selected at α = {a_mid})")]
    nrow = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(12.5, 4.2 * nrow + 0.6), squeeze=False)
    ns = set()
    for i, arm in enumerate(arms.values()):
        c = COLORS[i % 4]
        for ax, (a, key, _) in zip(axes.flat, panels):
            group = "probe" if key == "top1" else "test"
            for ck, (name, ls, mk, al) in CHECKPOINTS.items():
                x, y = curve(arm, ck, a, key, group)
                ns |= set(x)
                ax.plot(x, y, color=c, ls=ls, marker=mk, ms=6, lw=1.6, alpha=al, label=f"{arm['label']}, {name}")
            if arm.get("full_data"):
                fd = arm["full_data"]
                ax.plot([fd["n"]], [fd["best"][a][group][key]], "o", ms=11, mfc="none", mec=c, mew=1.2)
    for ax, (_, _, ptitle) in zip(axes.flat, panels):
        style(ax, ptitle)
        _log2_axis(ax, sorted(ns))
        ax.set_xlabel("training traces (log-2 scale)", color=MUTED, fontsize=9)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    n_ep = next(iter(next(iter(arms.values()))["runs"].values()))["epochs"]
    has_full = any(arm.get("full_data") for arm in arms.values())
    fig.suptitle(f"{title}: cross-entropy, {n_ep} epochs, nested subsets of the training traces"
                 + ("\nThe rightmost point (ringed: the best checkpoint) is cp_ce_converged on all training traces." if has_full else ""), fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def training_figure(arms: dict, histories: dict, alpha: float, out: Path, title: str) -> None:
    """histories: {(arm, n): history}. Two rows per scorer: training | validation loss; validation set size | top-1."""
    plt = _plt()
    from matplotlib.lines import Line2D

    from src.utils.cp_plots import MUTED, TEXT, style

    fig, axes = plt.subplots(2 * len(arms), 2, figsize=(13, 3.4 * 2 * len(arms) + 0.6), squeeze=False)
    skey = f"val_size_rel_a{alpha}"
    panels = [("cls", "training classification loss (log scale)"), ("val_loss", "validation classification loss (same log scale)"),
              (skey, f"validation relative set size at α = {alpha}"), ("val_top1", "validation top-1")]
    for i, (arm_name, arm) in enumerate(arms.items()):
        sub = list(axes[2 * i : 2 * i + 2].flat)
        sub[1].sharey(sub[0])
        ns = sorted(arm["runs"], key=int)
        for n, c in zip(ns, sequential(len(ns))):
            hist = histories[(arm_name, n)]
            x = np.arange(1, len(hist) + 1)
            e = arm["runs"][n]
            b0, b1, bs = e["best_epoch"], e["top1_epoch"], e["best_size"][str(alpha)]["epoch"]
            for ax, (key, _) in zip(sub, panels):
                if key not in hist[0]:
                    continue
                y = [h[key] for h in hist]
                epoch_line(ax, x, y, c, label=f"{int(n):,} traces")
                ax.plot(b0, y[b0 - 1], "*", color=c, ms=12, mec="white", mew=1, zorder=5)
                if key in ("val_top1", "val_loss"):
                    ax.plot(b1, y[b1 - 1], "^", ms=7, mfc="none", mec=c, mew=1.2, alpha=0.6, zorder=4)
                if key == skey:
                    ax.plot(bs, y[bs - 1], "o", ms=8, mfc="none", mec=c, mew=1.3, alpha=0.6, zorder=4)
        for ax, (key, ptitle) in zip(sub, panels):
            style(ax, f"{arm['label']}: {ptitle}")
            ax.set_xlabel("epoch", color=MUTED, fontsize=9)
            if key in ("cls", "val_loss"):
                ax.set_yscale("log")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [Line2D([], [], ls="", marker="*", ms=12, color=MUTED), Line2D([], [], ls="", marker="^", ms=7, mfc="none", mec=MUTED),
                Line2D([], [], ls="", marker="o", ms=8, mfc="none", mec=MUTED)]
    labels += ["lowest validation loss (the reported best)", "highest validation top-1", f"best epoch by validation set size at α = {alpha}"]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(f"{title}: one point per epoch (thin; long runs carry a rolling mean over 2% of the epochs, thick); colour: number of training traces",
                 fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0.7 / (6.8 * len(arms) + 0.6) + 0.01, 1, 0.98))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- I/O


def report(config: Path, out: Path, smoke: bool = False) -> dict:
    metric = yaml.safe_load(config.read_text())["setup"]["metric"]["content"]
    alphas = [float(a) for a in metric["alphas"]]
    params = load_params(config, smoke)
    labels = params.get("labels") or {}
    fd = params.get("full_data") or {}
    ref_path = Path(fd["results"]) if fd.get("results") else None
    ref = json.loads(ref_path.read_text()) if ref_path and ref_path.exists() else None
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
                e = run_entry(stem, meta, alphas)
                runs[str(e["n"])] = e
                histories[(backbone, arm, str(e["n"]))] = meta["history"]
            arms[arm] = {"label": labels.get(arm, arm), "scorer": params["arms"][arm]["fixed"].get("arch", "transformer"), "runs": runs,
                         "full_data": full_data_entry(ref, backbone, (fd.get("arms") or {}).get(arm, ""), fd.get("n", 10000))}
        results[backbone] = arms

    (out / "results.json").write_text(json.dumps(results, indent=1))
    text = to_markdown(results, alphas, str(ref_path), ref is not None)
    (out / "results.md").write_text(text)
    print(text)
    a_mid = 0.1 if 0.1 in alphas else alphas[len(alphas) // 2]
    for backbone, arms in results.items():
        sfx = "" if len(results) == 1 else f"_{backbone}"
        learning_figure(arms, alphas, out / "plots" / f"learning_curve{sfx}.png", backbone)
        hist = {(arm, n): histories[(backbone, arm, n)] for arm, a in arms.items() for n in a["runs"]}
        training_figure(arms, hist, a_mid, out / "plots" / f"training_curves{sfx}.png", backbone)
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
