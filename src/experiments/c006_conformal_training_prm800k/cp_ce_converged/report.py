"""Report of cp_ce_converged (campaign C006, PRM800K): the cross-entropy baseline with the recipe of
cp_ce_recipe_grid, at its best validation epoch and at its last epoch, for the per-step MLP, the 1-layer Transformer
and the linear probe.

"Best" is the epoch with the lowest validation cross-entropy (one checkpoint per run, the same for every alpha). Two
secondary, labelled rows: the epoch of highest validation top-1, and at every alpha the epoch with the lowest
calibrated validation relative set size at that alpha ("best by validation set size at alpha"). Test coverage carries
a 95% interval from a bootstrap over test problems (src/utils/cp_problems.py), since several test traces share one
problem.

Inputs
    config.resolved.yaml   metric setup (alphas); params (cp_runs.load_params): stages, arms, labels, inputs,
                           problems (the split file: trace id -> task_id), bootstrap {n, seed, level}
    <out>/<arm>/best.json, <out>/<arm>/sweep/<tag>.{json,last.npz,best_val_loss.npz,best_top1.npz,best_a<alpha>.npz,
                           steps.jsonl} (cp_runs, run with best_val_loss, best_top1, best_alphas, save_last)
    inputs.<backbone>.full the embedding cache: the order and the ids of the test traces (cp_problems.split_ids)

Outputs
    <out>/results.json   {backbone: {arm: {label, scorer, recipe, epochs, best_epoch, top1_epoch, convergence: {cls},
                          checkpoints: {last, best_val_loss, best_top1, best_size_a<alpha>: path of the weights},
                          best, best_top1, best_size, last: {alpha: {epoch, val, test, probe}}}}}
                           as in C005, plus `recipe` (lr, schedule, lr_milestones, weight_decay, input_dropout,
                           epochs) and test.coverage_ci [low, high]. epochs count from 1. val: two fixed halves of the
                           validation split; test: calibrated on `cal`, evaluated on `test`; probe: test top-1/3/5/8
                           and the soft relative set sizes of the three set-size losses (cp_ckpt_report.eval_at)
    <out>/results.md     recipe, convergence table, one table per alpha (four checkpoints per scorer), checkpoint paths
    <out>/plots/training_curves_{logx,linx}.png   per epoch, two columns: training and validation classification loss
                           (shared log axis), validation top-1, validation relative set size at each alpha; one colour
                           per scorer. Stars: lowest validation loss (the reported best); lighter markers: highest
                           validation top-1 (triangles) and best epoch by validation set size at that alpha (circles).
                           Epoch axis on a log scale (logx) or linear (linx)
    <out>/plots/step_losses.png       training classification loss of every optimiser step, first 20 epochs and the
                           whole run, one row per scorer
    <out>/plots/best_vs_last.png      test relative set size, coverage (with the problem-bootstrap interval of the
                           best and the last checkpoint) and size in steps against alpha, top-k against k

Usage
    uv run python -m src.experiments.c006_conformal_training_prm800k.cp_ce_converged.report --config C --out O [--smoke]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.utils.cp_ckpt_report import CONV_HEAD, conv_cells, convergence, epoch_line, eval_at, fmt, rolling
from src.utils.cp_problems import bootstrap_coverage, conformal_hits, split_counts, split_problems
from src.utils.cp_runs import load_params
from src.utils.cp_sweep import load_logits

KS = (1, 3, 5, 8)
RECIPE_KEYS = ("lr", "schedule", "lr_milestones", "weight_decay", "input_dropout", "epochs")
CHECKPOINTS = {   # key: (label in tables, line style, marker)
    "best": ("best (lowest validation loss)", "-", "o"),
    "best_top1": ("highest validation top-1", "-.", "D"),
    "best_size": ("best by validation set size at α", ":", "^"),
    "last": ("last", "--", "s"),
}
SELECTION_TEXT = ("*Best* is the epoch with the lowest validation cross-entropy (mean over validation traces of −log π of the true step, model in evaluation mode; ties: the earliest), "
                  "one checkpoint per run, the same at every α; its sets are still calibrated at each α. Two secondary rows: *highest validation top-1* (ties: the earliest), and "
                  "*best by validation set size at α*, the epoch with the lowest calibrated relative set size on validation at that α (two fixed halves of the validation split, "
                  "calibrate on one, score the other, both ways). *Last* is the final epoch.")
CI_TEXT = ("*Coverage 95% interval*: percentile interval of test coverage over {n:,} bootstrap resamples of the test problems (seed {seed}; each resample draws as many problems as the "
           "test split has, with replacement, and keeps all their traces); the threshold calibrated on the calibration split is held fixed, so the interval is the spread due to the "
           "test problems only.")

# ---------------------------------------------------------------- numbers


def coverage_ci(logits: dict, alpha: float, problems: list[str], boot: dict) -> list[float]:
    lo, hi = bootstrap_coverage(conformal_hits(logits, alpha), problems, boot.get("n", 1000), boot.get("seed", 0), boot.get("level", 0.95))
    return [lo, hi]


def evaluated(logits: dict, alpha: float, problems: list[str], boot: dict) -> dict:
    """eval_at plus the problem-bootstrap interval of test coverage."""
    out = eval_at(logits, alpha)
    out["test"]["coverage_ci"] = coverage_ci(logits, alpha, problems, boot)
    return out


def run_entry(label: str, stem: Path, meta: dict, alphas: list[float], problems: list[str], boot: dict) -> dict:
    """One scorer's run: the lowest-validation-loss epoch, the highest-validation-top-1 epoch, the best epoch by set
    size at each alpha, and the last epoch. problems: the problem of each test trace, in the order of the logits."""
    hp = meta["hp"]
    last_logits = load_logits(stem.with_name(stem.name + ".last.npz"))
    loss_logits = load_logits(stem.with_name(stem.name + ".best_val_loss.npz"))
    top1_logits = load_logits(stem.with_name(stem.name + ".best_top1.npz"))
    if len(problems) != len(last_logits["test"]["y"]):
        raise SystemExit(f"{stem}: {len(last_logits['test']['y'])} test traces in the logits, {len(problems)} in the cache")
    b0, b1 = meta["best_val_loss"]["epoch"] + 1, meta["best_top1"]["epoch"] + 1
    best, best_top1, best_size, last = {}, {}, {}, {}
    for a in alphas:
        bs = meta["best_by_alpha"][str(a)]
        best[str(a)] = {"epoch": b0, **evaluated(loss_logits, a, problems, boot)}
        best_top1[str(a)] = {"epoch": b1, **evaluated(top1_logits, a, problems, boot)}
        best_size[str(a)] = {"epoch": bs["epoch"] + 1, **evaluated(load_logits(stem.with_name(f"{stem.name}.best_a{a}.npz")), a, problems, boot)}
        last[str(a)] = {"epoch": meta["last_epoch"] + 1, **evaluated(last_logits, a, problems, boot)}
    return {
        "label": label,
        "scorer": hp.get("arch", "transformer"),
        "recipe": {k: hp.get(k) for k in RECIPE_KEYS},
        "epochs": len(meta["history"]),
        "best_epoch": b0,
        "top1_epoch": b1,
        "convergence": convergence(meta["history"], hp["mode"]),
        "checkpoints": {"last": str(stem) + ".last.pt", "best_val_loss": str(stem) + ".best_val_loss.pt", "best_top1": str(stem) + ".best_top1.pt",
                        **{f"best_size_a{a}": f"{stem}.best_a{a}.pt" for a in alphas}},
        "best": best,
        "best_top1": best_top1,
        "best_size": best_size,
        "last": last,
    }


# ---------------------------------------------------------------- markdown


def ci_cell(t: dict) -> str:
    ci = t.get("coverage_ci")
    return "" if ci is None else f"{fmt(ci[0])}–{fmt(ci[1])}"


def recipe_markdown(runs: dict) -> str:
    head = "| Scorer | Peak learning rate | Schedule | Weight decay | Input dropout | Epochs |\n" + "| --- " * 6 + "|\n"
    rows = []
    for r in runs.values():
        c = r["recipe"]
        sched = c["schedule"] + (f" (×0.1 after epochs {', '.join(str(m) for m in c['lr_milestones'])})" if c["schedule"] == "step" and c.get("lr_milestones") else "")
        rows.append(f"| {r['label']} | {c['lr']:g} | {sched} | {c['weight_decay']:g} | {c['input_dropout']:g} | {c['epochs']} |")
    return head + "\n".join(rows) + "\n"


def convergence_markdown(runs: dict, alphas: list[float]) -> str:
    head = (f"| Scorer | Epochs | {CONV_HEAD} | Best epoch (lowest validation loss) | Highest validation top-1 epoch | "
            + " | ".join(f"Best epoch by validation set size, α = {a}" for a in alphas) + " |\n")
    head += "| --- " * (9 + len(alphas)) + "|\n"
    rows = [f"| {r['label']} | {r['epochs']} | {conv_cells(r['convergence']['cls'])} | {r['best_epoch']} | {r['top1_epoch']} | " + " | ".join(str(r["best_size"][str(a)]["epoch"]) for a in alphas) + " |"
            for r in runs.values()]
    return head + "\n".join(rows) + "\n"


def alpha_markdown(runs: dict, alpha: str) -> str:
    head = ("| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test coverage 95% interval (problems) | Test size (steps) "
            "| Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |\n" + "| --- " * 17 + "|\n")
    rows = []
    for r in runs.values():
        for ck, (name, _, _) in CHECKPOINTS.items():
            e = r[ck][alpha]
            v, t, p = e["val"], e["test"], e["probe"]
            rows.append(f"| {r['label']} | {name} | {e['epoch']} | {fmt(v['top1'])} | {fmt(v['size_rel'])} | {fmt(v['coverage'])} | {fmt(t['size_rel'])} | {fmt(t['coverage'])} "
                        f"| {ci_cell(t)} | {fmt(t['size'], 2)} | {fmt(p['top1'])} | {fmt(p['top3'])} | {fmt(p['top5'])} | {fmt(p['top8'])} "
                        f"| {fmt(p['soft_log_tau0.5'])} | {fmt(p['soft_prob_tau0.1'])} | {fmt(p['soft_prob_tau1'])} |")
    return head + "\n".join(rows) + "\n"


def to_markdown(results: dict, alphas: list[float], boot: dict, counts: tuple[int, int] | None = None, figures: list[str] | None = None) -> str:
    n_ep = "/".join(str(r["epochs"]) for r in next(iter(results.values())).values())
    data = "all training traces" if counts is None else f"all {counts[0]:,} training traces of {counts[1]:,} problems"
    text = ["# cp_ce_converged\n",
            f"Cross-entropy from scratch for {n_ep} epochs (in the order of the tables), one run per scorer (seed 0, {data}). Epochs count from 1.\n",
            f"**Selection.** {SELECTION_TEXT}\n",
            "Test: calibrated on the calibration split at the table's α, evaluated on the test split. Top-k: share of test traces whose true step is among the k highest-scored steps. "
            "The soft sizes are the three set-size losses of the campaign at the calibrated test threshold, to compare with the real test relative size.\n",
            CI_TEXT.format(n=boot.get("n", 1000), seed=boot.get("seed", 0)) + "\n",
            "Convergence of the mean training classification loss per epoch (src/utils/cp_convergence.py): *rel. change* is |mean of the last 10% of epochs − mean of the 10% before| "
            "divided by the earlier mean, *abs. change* the signed difference of the two means; the 1% rule is on the relative change. *First N* is the smallest N (at least 10) at which "
            "training for N epochs would have met the rule, *stays from N* the smallest N from which every longer run would also have met it.\n"]
    for backbone, runs in results.items():
        text.append(f"## Recipe, {backbone}\n\n" + recipe_markdown(runs))
        text.append(f"## Convergence and selected epochs, {backbone}\n\n" + convergence_markdown(runs, alphas))
        for a in alphas:
            text.append(f"## α = {a}, target coverage {round(1 - a, 6):g}, {backbone}\n\n" + alpha_markdown(runs, str(a)))
        lines = [f"- {r['label']}: last `{r['checkpoints']['last']}`; best (lowest validation loss) `{r['checkpoints']['best_val_loss']}`; highest validation top-1 `{r['checkpoints']['best_top1']}`; "
                 + "; ".join(f"best by validation set size at α = {a} `{r['checkpoints'][f'best_size_a{a}']}`" for a in alphas) for r in runs.values()]
        text.append(f"## Checkpoints, {backbone}\n\n" + "\n".join(lines) + "\n")
    figures = figures or ["training_curves_logx.png", "training_curves_linx.png", "step_losses.png", "best_vs_last.png"]
    text.append("## Figures\n\n" + "\n".join(f"- `plots/{n}`" for n in figures) + "\n")
    return "\n".join(text)


# ---------------------------------------------------------------- figures


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _scales(ax, logx: bool, logy: bool) -> None:
    """Log axes with plain tick labels (1, 2, 5, 10, ...; 0.01, 0.02, 0.05, ...)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    for on, axis, setter in ((logx, ax.xaxis, ax.set_xscale), (logy, ax.yaxis, ax.set_yscale)):
        if not on:
            continue
        setter("log")
        axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())


def _mark(ax, x, y, color, kind):
    """Star: lowest validation loss (the reported best); lighter: highest validation top-1 (triangle), best epoch by
    validation set size (open circle)."""
    if kind == "loss":
        ax.plot(x, y, "*", color=color, ms=13, mec="white", mew=1, zorder=5)
    elif kind == "top1":
        ax.plot(x, y, "^", ms=8, mfc="none", mec=color, mew=1.3, alpha=0.6, zorder=4)
    else:
        ax.plot(x, y, "o", ms=9, mfc="none", mec=color, mew=1.3, alpha=0.6, zorder=4)


def training_figure(runs: dict, histories: dict, alphas: list[float], out: Path, title: str, logx: bool = False) -> None:
    plt = _plt()
    from matplotlib.lines import Line2D

    from src.utils.cp_plots import COLORS, MUTED, TEXT, style

    panels = [("cls", "Training classification loss (log scale)"), ("val_loss", "Validation classification loss (same log scale)"), ("val_top1", "Validation top-1")]
    panels += [(f"val_size_rel_a{a}", f"Validation relative set size at α = {a}") for a in alphas]
    nrow = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(13, 3.9 * nrow), squeeze=False)
    axes[0, 1].sharey(axes[0, 0])
    for i, (arm, r) in enumerate(runs.items()):
        hist = histories[arm]
        x = np.arange(1, len(hist) + 1)
        c = COLORS[i % 4]
        b0, b1 = r["best_epoch"], r["top1_epoch"]
        for ax, (key, _) in zip(axes.flat, panels):
            if key not in hist[0]:
                continue
            y = [h[key] for h in hist]
            epoch_line(ax, x, y, c, label=r["label"])
            _mark(ax, b0, y[b0 - 1], c, "loss")
            if key in ("val_top1", "val_loss"):
                _mark(ax, b1, y[b1 - 1], c, "top1")
            if key.startswith("val_size_rel_a"):
                bs = r["best_size"][key[len("val_size_rel_a"):]]["epoch"]
                _mark(ax, bs, y[bs - 1], c, "size")
            if key == "val_loss":
                ax.annotate(f"{b0}", (b0, y[b0 - 1]), textcoords="offset points", xytext=(6, -12), fontsize=8, color=c)
    for ax, (key, ptitle) in zip(axes.flat, panels):
        style(ax, ptitle)
        ax.set_xlabel("epoch" + (" (log scale)" if logx else ""), color=MUTED, fontsize=9)
        _scales(ax, logx, key in ("cls", "val_loss"))
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [Line2D([], [], ls="", marker="*", ms=12, color=MUTED), Line2D([], [], ls="", marker="^", ms=8, mfc="none", mec=MUTED),
                Line2D([], [], ls="", marker="o", ms=8, mfc="none", mec=MUTED)]
    labels += ["lowest validation loss (the reported best)", "highest validation top-1", "best epoch by validation set size at that α"]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(f"{title}: one point per epoch (thin line; for long runs a rolling mean over 2% of the epochs is drawn thick on top).",
                 fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def step_figure(runs: dict, steps: dict, alphas: list[float], out: Path, title: str, batch: int, zoom: int = 20) -> None:
    """steps: {arm: [records with step, epoch, cls]} of every optimiser step."""
    plt = _plt()
    from matplotlib.lines import Line2D

    from src.utils.cp_plots import COLORS, MUTED, STYLES, TEXT, style

    fig, axes = plt.subplots(len(runs), 2, figsize=(13, 3.4 * len(runs) + 0.8), squeeze=False)
    per_epoch = 1
    for i, (arm, r) in enumerate(runs.items()):
        recs = steps[arm]
        if not recs:
            for ax in axes[i]:
                ax.axis("off")
            continue
        per_epoch = max(rec["step"] for rec in recs if rec["epoch"] == 0) + 1
        x = np.array([rec["step"] for rec in recs]) / per_epoch          # epochs, fractional
        y = np.array([rec["cls"] for rec in recs])
        c = COLORS[i % 4]
        b0, b1 = r["best_epoch"], r["top1_epoch"]
        sizes = {a: r["best_size"][str(a)]["epoch"] for a in alphas}
        for j, ax in enumerate(axes[i]):
            sel = x < zoom if j == 0 else np.ones_like(x, dtype=bool)
            ax.plot(x[sel], y[sel], color=c, lw=0.5 if j else 0.9, alpha=0.45 if j else 0.8)
            ax.plot(x[sel], rolling(y[sel], per_epoch), color=c, lw=1.8)
            if j == 1 or b0 <= zoom:
                ax.axvline(b0, color=TEXT, lw=1.3)
            if j == 1 or b1 <= zoom:
                ax.axvline(b1, color=MUTED, lw=1.2, ls=(0, (6, 2, 1, 2)), alpha=0.7)
            for k, a in enumerate(alphas):
                if j == 1 or sizes[a] <= zoom:
                    ax.axvline(sizes[a], color=MUTED, lw=1, ls=STYLES[(k + 1) % 4], alpha=0.6)
            sel_text = f"lowest val. loss {b0}; highest val. top-1 {b1}; best by set size at α " + ", ".join(f"{a}: {sizes[a]}" for a in alphas)
            style(ax, f"{r['label']}, {'first ' + str(zoom) + ' epochs' if j == 0 else 'whole run (log scale)'}\n{sel_text}")
            ax.set_xlabel("epoch (optimiser step / steps per epoch)", color=MUTED, fontsize=9)
            ax.set_ylabel("training classification loss", color=MUTED, fontsize=9)
            if j == 1:
                ax.set_yscale("log")
    handles = [Line2D([], [], color=MUTED, lw=0.6), Line2D([], [], color=MUTED, lw=1.8), Line2D([], [], color=TEXT, lw=1.3)]
    labels = ["every optimiser step", f"rolling mean over one epoch ({per_epoch} steps)", "lowest validation loss epoch (the reported best)"]
    handles.append(Line2D([], [], color=MUTED, lw=1.2, ls=(0, (6, 2, 1, 2)), alpha=0.7))
    labels.append("highest validation top-1 epoch")
    handles += [Line2D([], [], color=MUTED, lw=1, ls=STYLES[(k + 1) % 4], alpha=0.6) for k in range(len(alphas))]
    labels += [f"best epoch by validation set size at α = {a}" for a in alphas]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(f"{title}: training loss of every optimiser step (batches of {batch} traces); one colour per scorer", fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0.9 / (3.4 * len(runs) + 0.8) + 0.02, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def best_last_figure(runs: dict, alphas: list[float], out: Path, title: str) -> None:
    plt = _plt()
    from src.utils.cp_plots import COLORS, MUTED, TEXT, style

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    panels = [("size_rel", "Test relative set size"), ("coverage", "Test coverage (bars: 95% interval over test problems, best and last)"), ("size", "Test set size (steps)")]
    a_mid = 0.1 if 0.1 in alphas else alphas[len(alphas) // 2]
    span = max(alphas) - min(alphas)
    for i, r in enumerate(runs.values()):
        c = COLORS[i % 4]
        for k, (ck, (name, ls, mk)) in enumerate(CHECKPOINTS.items()):
            light = {"alpha": 0.55} if ck in ("best_size", "best_top1") else {}
            for ax, (key, _) in zip(axes.flat, panels):
                ax.plot(alphas, [r[ck][str(a)]["test"][key] for a in alphas], color=c, ls=ls, marker=mk, ms=6, lw=1.6, label=f"{r['label']}, {name}", **light)
                if key == "coverage" and ck in ("best", "last"):
                    shift = span * 0.012 * (2 * i + (k == 3) - len(runs))    # side by side, so the bars do not hide each other
                    cov = np.array([r[ck][str(a)]["test"]["coverage"] for a in alphas])
                    ci = np.array([r[ck][str(a)]["test"]["coverage_ci"] for a in alphas])
                    ax.errorbar(np.array(alphas) + shift, cov, yerr=[cov - ci[:, 0], ci[:, 1] - cov], fmt="none", ecolor=c, elinewidth=1.2, capsize=3, alpha=0.8)
            axes[1, 1].plot(KS, [r[ck][str(a_mid)]["probe"][f"top{k_}"] for k_ in KS], color=c, ls=ls, marker=mk, ms=6, lw=1.6, **light)
    for ax, (key, ptitle) in zip(axes.flat, panels):
        style(ax, ptitle)
        ax.set_xticks(alphas)
        ax.set_xlabel("α (miscoverage level)", color=MUTED, fontsize=9)
    (target,) = axes[0, 1].plot(alphas, [1 - a for a in alphas], color=MUTED, lw=1.2, ls=(0, (1, 3)), label="target 1 − α")
    axes[0, 1].legend(handles=[target], frameon=False, fontsize=8, loc="lower left")
    style(axes[1, 1], f"Test top-k hit rate against k (best by set size: the one selected at α = {a_mid})")
    axes[1, 1].set_xticks(KS)
    axes[1, 1].set_xlabel("k", color=MUTED, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    last = next(iter(runs.values()))["last"][str(alphas[0])]["epoch"]
    fig.suptitle(f"{title}: lowest validation loss (solid), highest validation top-1 (dash-dot, light),\nbest by validation set size at each α (dotted, light), last epoch {last} (dashed)",
                 fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0.14, 1, 0.94))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- I/O


def read_steps(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def report(config: Path, out: Path, smoke: bool = False) -> dict:
    metric = yaml.safe_load(config.read_text())["setup"]["metric"]["content"]
    alphas = [float(a) for a in metric["alphas"]]
    params = load_params(config, smoke)
    labels = params.get("labels") or {}
    boot = params.get("bootstrap") or {}
    arms = [a for stage in params["stages"].values() for a in stage]
    results, histories, steps, counts, batch = {}, {}, {}, None, 256
    for backbone, src in params["inputs"].items():
        problems, test_y = split_problems(Path(src["full"]), Path(params["problems"]), "test")
        runs = {}
        for arm in arms:
            tag = json.loads((out / arm / "best.json").read_text())[backbone]["tag"]
            stem = out / arm / "sweep" / tag
            meta = json.loads(stem.with_name(stem.name + ".json").read_text())
            missing = {str(a) for a in alphas} - set(meta.get("best_by_alpha", {}))
            if missing or "best_top1" not in meta or "best_val_loss" not in meta:
                raise SystemExit(f"{stem}: needs best_val_loss, best_top1 and best_alphas covering {sorted(str(a) for a in alphas)}")
            if not np.array_equal(load_logits(stem.with_name(stem.name + ".last.npz"))["test"]["y"], test_y):
                raise SystemExit(f"{stem}: the test labels of the logits differ from the cache order")
            runs[arm] = run_entry(labels.get(arm, arm), stem, meta, alphas, problems, boot)
            histories[(backbone, arm)] = meta["history"]
            steps[(backbone, arm)] = read_steps(stem.with_name(stem.name + ".steps.jsonl"))
            batch = meta["hp"]["batch_size"]
            counts = counts or split_counts(Path(src["full"]), Path(params["problems"]), meta["hp"]["cls_splits"])
        results[backbone] = runs

    (out / "results.json").write_text(json.dumps(results, indent=1))
    names = []
    for backbone, runs in results.items():
        sfx = "" if len(results) == 1 else f"_{backbone}"
        for logx, x in ((True, "logx"), (False, "linx")):
            training_figure(runs, {a: histories[(backbone, a)] for a in runs}, alphas, out / "plots" / f"training_curves{sfx}_{x}.png", f"Cross-entropy, {backbone}", logx)
        step_figure(runs, {a: steps[(backbone, a)] for a in runs}, alphas, out / "plots" / f"step_losses{sfx}.png", f"Cross-entropy, {backbone}", batch)
        best_last_figure(runs, alphas, out / "plots" / f"best_vs_last{sfx}.png", f"Cross-entropy, {backbone}")
        names += [f"training_curves{sfx}_logx.png", f"training_curves{sfx}_linx.png", f"step_losses{sfx}.png", f"best_vs_last{sfx}.png"]
    text = to_markdown(results, alphas, boot, counts, names)
    (out / "results.md").write_text(text)
    print(text)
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
