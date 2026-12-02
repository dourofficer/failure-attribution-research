"""Report of cp_learning_curve (campaign C006, PRM800K): the cross-entropy baseline's calibrated set size against
the amount of training data (nested subsets of the training problems, all traces of each drawn problem), at the best
validation epoch and at the last epoch.

"Best" is the epoch with the lowest validation cross-entropy (one checkpoint per run, the same for every alpha). Two
secondary, labelled columns: the epoch of highest validation top-1, and at every alpha the epoch with the lowest
calibrated validation relative set size at that alpha ("best by validation set size at alpha"). Test coverage carries
a 95% interval from a bootstrap over test problems (src/utils/cp_problems.py).

Inputs
    config.resolved.yaml   metric setup (alphas); params (cp_runs.load_params): stages, arms (grid train_problems),
                           labels, inputs, problems, bootstrap {n, seed, level}, full_data {results, arms}
    <out>/<arm>/sweep/<backbone>_train_problems<f>.{json,subset.json,last.npz,best_val_loss.npz,best_top1.npz,
                           best_a<alpha>.npz}   (run.py, with best_val_loss, best_top1, best_alphas, save_last)
    full_data.results      results.json of cp_ce_converged (read by path, optional): the 100% point

Outputs
    <out>/results.json   {backbone: {arm: {label, scorer, recipe, runs: {fraction: entry}, full_data: entry | None,
                           full_data_recipe_matches: bool | None}}}
                           entry: {fraction, n_problems, n (traces), n_traces, epochs, steps_per_epoch, best_epoch,
                           top1_epoch, convergence: {cls}, best, best_top1, best_size, last: {alpha: {epoch, val, test,
                           probe}}}; epochs count from 1; test holds coverage_ci [low, high] (problem bootstrap);
                           probe holds test top-1/3/5/8 (cp_ckpt_report.eval_at)
    <out>/results.md     one table per alpha (scorer x subset, best and last, secondary columns), the convergence table
    <out>/plots/learning_curve.png   test relative set size at each alpha, test top-1 and top-5 (best by validation
                           loss), test coverage at alpha 0.1 with its interval, against the number of training
                           problems (log-2 axis; ticks give problems and traces); best solid, best by validation set
                           size dotted and light, last dashed; the 100% point ringed
    <out>/plots/training_curves_{logx,linx}.png   per scorer, two columns: training | validation classification loss
                           (shared log axis), validation relative set size at alpha 0.1 | validation top-1, one point
                           per epoch, one line per subset; epoch axis on a log (logx) or linear (linx) scale

Usage
    uv run python -m src.experiments.c006_conformal_training_prm800k.cp_learning_curve.report --config C --out O [--smoke]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

from src.utils.cp_ckpt_report import CONV_HEAD, conv_cells, convergence, epoch_line, eval_at, fmt, sequential
from src.utils.cp_problems import bootstrap_coverage, conformal_hits, split_counts, split_problems
from src.utils.cp_runs import arm_runs, load_params
from src.utils.cp_sweep import load_logits

RECIPE_KEYS = ("lr", "schedule", "lr_milestones", "weight_decay", "input_dropout", "epochs")
KS = (1, 3, 5, 8)
CHECKPOINTS = {   # key: (label, line style, marker, alpha of the line)
    "best": ("best (lowest validation loss)", "-", "o", 1.0),
    "best_size": ("best by validation set size at α", ":", "^", 0.5),
    "last": ("last epoch", "--", "s", 1.0),
}

# ---------------------------------------------------------------- numbers


def evaluated(logits: dict, alpha: float, problems: list[str], boot: dict) -> dict:
    """eval_at plus the problem-bootstrap interval of test coverage."""
    out = eval_at(logits, alpha)
    lo, hi = bootstrap_coverage(conformal_hits(logits, alpha), problems, boot.get("n", 1000), boot.get("seed", 0), boot.get("level", 0.95))
    out["test"]["coverage_ci"] = [lo, hi]
    return out


def run_entry(stem: Path, meta: dict, subset: dict, alphas: list[float], problems: list[str], boot: dict) -> dict:
    hp = meta["hp"]
    last_logits = load_logits(stem.with_name(stem.name + ".last.npz"))
    top1_logits = load_logits(stem.with_name(stem.name + ".best_top1.npz"))
    loss_logits = load_logits(stem.with_name(stem.name + ".best_val_loss.npz"))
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
        "fraction": hp["train_problems"],
        "n_problems": subset["n_problems"],
        "n": subset["n_traces"],
        "n_traces": subset["n_traces"],
        "epochs": len(meta["history"]),
        "steps_per_epoch": math.ceil(subset["n_traces"] / hp["batch_size"]),
        "best_epoch": b0,
        "top1_epoch": b1,
        "convergence": convergence(meta["history"], hp["mode"]),
        "best": best,
        "best_top1": best_top1,
        "best_size": best_size,
        "last": last,
    }


def full_data_entry(ref: dict | None, backbone: str, ce_arm: str, counts: tuple[int, int]) -> dict | None:
    """The 100% point from cp_ce_converged's results.json, in the shape of run_entry."""
    if ref is None or ce_arm not in ref.get(backbone, {}):
        return None
    r = ref[backbone][ce_arm]
    return {"fraction": 1.0, "n_problems": counts[1], "n": counts[0], "n_traces": counts[0], "epochs": r["epochs"], "best_epoch": r.get("best_epoch"),
            "top1_epoch": r.get("top1_epoch"), "convergence": r["convergence"], "best": r["best"], "best_top1": r.get("best_top1"), "best_size": r.get("best_size"),
            "last": r["last"], "recipe": r.get("recipe"), "source": "cp_ce_converged"}


def recipe_of(hp: dict) -> dict:
    return {k: hp.get(k) for k in RECIPE_KEYS}


def curve(arm: dict, ck: str, alpha: str, key: str, group: str = "test") -> tuple[list[int], list[float]]:
    """Points (training problems, value) of one scorer, the full-data point last when present."""
    pts = [(e["n_problems"], e[ck][alpha][group][key]) for e in arm["runs"].values()]
    fd = arm.get("full_data")
    if fd and fd.get(ck):
        pts.append((fd["n_problems"], fd[ck][alpha][group][key]))
    pts.sort()
    return [p[0] for p in pts], [p[1] for p in pts]


def entries_of(arm: dict) -> list[dict]:
    return sorted(arm["runs"].values(), key=lambda e: e["fraction"]) + ([arm["full_data"]] if arm.get("full_data") else [])


# ---------------------------------------------------------------- markdown


def _ci(t: dict) -> str:
    ci = t.get("coverage_ci")
    return fmt(t["coverage"]) + ("" if ci is None else f" ({fmt(ci[0])}–{fmt(ci[1])})")


def _topk(p: dict) -> str:
    return " / ".join(fmt(p[f"top{k}"]) for k in KS)


def alpha_markdown(arms: dict, alpha: str) -> str:
    head = ("| Scorer | Training problems | Training traces | Best epoch (lowest val. loss) | Test rel. size, best | Test rel. size, last | Test rel. size, highest val. top-1 (epoch) "
            "| Test rel. size, best by val. set size (epoch) | Test coverage, best (95% interval) | Test coverage, last (95% interval) "
            "| Top-1 / 3 / 5 / 8, best | Top-1 / 3 / 5 / 8, last |\n" + "| --- " * 12 + "|\n")
    rows = []
    for arm in arms.values():
        for e in entries_of(arm):
            b, l = e["best"][alpha], e["last"][alpha]
            s = (e.get("best_size") or {}).get(alpha)
            s_cell = "" if s is None else f"{fmt(s['test']['size_rel'])} ({s['epoch']})"
            t1 = (e.get("best_top1") or {}).get(alpha)
            t_cell = "" if t1 is None else f"{fmt(t1['test']['size_rel'])} ({t1['epoch']})"
            n_p = f"{e['n_problems']:,} ({100 * e['fraction']:g}%)" + (" (cp_ce_converged)" if e.get("source") else "")
            rows.append(f"| {arm['label']} | {n_p} | {e['n_traces']:,} | {b['epoch']} | {fmt(b['test']['size_rel'])} | {fmt(l['test']['size_rel'])} | {t_cell} | {s_cell} "
                        f"| {_ci(b['test'])} | {_ci(l['test'])} | {_topk(b['probe'])} | {_topk(l['probe'])} |")
    return head + "\n".join(rows) + "\n"


def convergence_markdown(arms: dict, alphas: list[float]) -> str:
    head = (f"| Scorer | Training problems | Training traces | Epochs | Steps per epoch | {CONV_HEAD} | Best epoch (lowest val. loss) | Highest val. top-1 epoch | "
            + " | ".join(f"Best epoch by val. set size, α = {a}" for a in alphas) + " |\n")
    head += "| --- " * (12 + len(alphas)) + "|\n"
    rows = []
    for arm in arms.values():
        for e in sorted(arm["runs"].values(), key=lambda e: e["fraction"]):
            rows.append(f"| {arm['label']} | {e['n_problems']:,} | {e['n_traces']:,} | {e['epochs']} | {e['steps_per_epoch']} | {conv_cells(e['convergence']['cls'])} | {e['best_epoch']} | "
                        f"{e['top1_epoch']} | " + " | ".join(str(e["best_size"][str(a)]["epoch"]) for a in alphas) + " |")
    return head + "\n".join(rows) + "\n"


def recipe_markdown(arms: dict) -> str:
    head = "| Scorer | Peak learning rate | Schedule | Weight decay | Input dropout | Epochs | Same recipe as the 100% point |\n" + "| --- " * 7 + "|\n"
    rows = []
    for arm in arms.values():
        c = arm["recipe"]
        sched = c["schedule"] + (f" (×0.1 after epochs {', '.join(str(m) for m in c['lr_milestones'])})" if c["schedule"] == "step" and c.get("lr_milestones") else "")
        same = {True: "yes", False: "**no**", None: "no 100% point"}[arm.get("full_data_recipe_matches")]
        rows.append(f"| {arm['label']} | {c['lr']:g} | {sched} | {c['weight_decay']:g} | {c['input_dropout']:g} | {c['epochs']} | {same} |")
    return head + "\n".join(rows) + "\n"


def to_markdown(results: dict, alphas: list[float], boot: dict, ref_path: str, has_ref: bool, pool: tuple[int, int], figures: list[str]) -> str:
    first = next(iter(next(iter(results.values())).values()))
    n_ep = next(iter(first["runs"].values()))["epochs"]
    fracs = ", ".join(f"{100 * e['fraction']:g}%" for e in sorted(first["runs"].values(), key=lambda e: e["fraction"]))
    text = ["# cp_learning_curve\n",
            f"Cross-entropy from scratch for {n_ep} epochs on nested subsets of the {pool[1]:,} training problems ({pool[0]:,} traces): {fracs} of the problems, each the first k problems "
            "of one fixed permutation (seed 0) with all their traces, so a smaller subset lies inside every larger one and no problem is split. Each subset has its own standardisation "
            "statistics. Seed 0; validation, calibration and test splits unchanged. Epochs count from 1.\n",
            "**Selection.** *Best* is the epoch with the lowest validation cross-entropy (ties: the earliest), one checkpoint per run, the same at every α; its sets are still calibrated at each α. "
            "Secondary columns: *highest val. top-1* (ties: the earliest) and *best by val. set size*, the epoch with the lowest calibrated relative set size on validation at the table's α "
            "(two fixed halves of the validation split). *Last* is the final epoch. Test: calibrated on the calibration split at the table's α, evaluated on the test split. "
            "Top-k: share of test traces whose true step is among the k highest-scored steps, at that checkpoint.\n",
            f"*95% interval* of test coverage: percentile interval over {boot.get('n', 1000):,} bootstrap resamples of the test problems (seed {boot.get('seed', 0)}; all traces of a drawn "
            "problem are kept); the calibrated threshold is held fixed, so the interval is the spread due to the test problems only.\n",
            f"A smaller subset gets fewer optimiser steps per epoch (batch {first['batch_size']}), so the same {n_ep} epochs are fewer updates; the convergence table gives the steps per epoch.\n",
            (f"The 100% rows are read from `{ref_path}` (cp_ce_converged, all training traces).\n" if has_ref
             else f"The 100% point is missing: `{ref_path}` does not exist yet (cp_ce_converged).\n")]
    for backbone, arms in results.items():
        text.append(f"## Recipe, {backbone}\n\n" + recipe_markdown(arms))
        for a in alphas:
            text.append(f"## α = {a}, target coverage {round(1 - a, 6):g}, {backbone}\n\n" + alpha_markdown(arms, str(a)))
        text.append(f"## Convergence of the training classification loss and selected epochs, {backbone}\n\n"
                    "Relative change: |mean of the last 10% of epochs − mean of the 10% before| / earlier mean; absolute change: the signed difference; the 1% rule is on the relative change.\n\n"
                    + convergence_markdown(arms, alphas))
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


def _size_axis(ax, ticks: dict[int, int]) -> None:
    """Log-2 axis of training problems; each tick reads 'problems / traces'."""
    ns = sorted(ticks)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [f"{n:,}\n{ticks[n]:,}" for n in ns])
    ax.minorticks_off()


def learning_figure(arms: dict, alphas: list[float], out: Path, title: str) -> None:
    plt = _plt()
    from src.utils.cp_plots import COLORS, MUTED, TEXT, style

    a_mid = "0.1" if 0.1 in alphas else str(alphas[len(alphas) // 2])
    panels = [(str(a), "test", "size_rel", f"Test relative set size at α = {a}") for a in alphas]
    panels += [(a_mid, "test", "coverage", f"Test coverage at α = {a_mid} (bars: 95% interval over test problems)"),
               (a_mid, "probe", "top1", "Test top-1"), (a_mid, "probe", "top5", "Test top-5")]
    nrow = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(12.5, 4.2 * nrow + 0.8), squeeze=False)
    ticks: dict[int, int] = {}
    for i, arm in enumerate(arms.values()):
        c = COLORS[i % 4]
        for e in entries_of(arm):
            ticks[e["n_problems"]] = e["n_traces"]
        for ax, (a, group, key, _) in zip(axes.flat, panels):
            cks = CHECKPOINTS if group == "test" else {k: v for k, v in CHECKPOINTS.items() if k != "best_size"}
            for ck, (name, ls, mk, al) in cks.items():
                x, y = curve(arm, ck, a, key, group)
                ax.plot(x, y, color=c, ls=ls, marker=mk, ms=6, lw=1.6, alpha=al, label=f"{arm['label']}, {name}")
                if key == "coverage" and ck in ("best", "last"):
                    ci = [(e["n_problems"], e[ck][a]["test"]["coverage_ci"]) for e in entries_of(arm) if e.get(ck) and "coverage_ci" in e[ck][a]["test"]]
                    if ci:
                        xs = np.array([p[0] for p in ci], dtype=float) * (1.03 ** (2 * i + (ck == "last") - len(arms)))   # side by side
                        lo, hi = np.array([p[1][0] for p in ci]), np.array([p[1][1] for p in ci])
                        ys = np.array([next(e[ck][a]["test"]["coverage"] for e in entries_of(arm) if e["n_problems"] == p[0]) for p in ci])
                        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="none", ecolor=c, elinewidth=1.1, capsize=3, alpha=0.8)
            if arm.get("full_data"):
                fd = arm["full_data"]
                ax.plot([fd["n_problems"]], [fd["best"][a][group][key]], "o", ms=11, mfc="none", mec=c, mew=1.2)
    for ax, (a, group, key, ptitle) in zip(axes.flat, panels):
        style(ax, ptitle)
        _size_axis(ax, ticks)
        ax.set_xlabel("training problems / training traces (log-2 scale)", color=MUTED, fontsize=9)
        if key == "coverage":
            ax.axhline(1 - float(a), color=MUTED, lw=1.2, ls=(0, (1, 3)))
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    n_ep = next(iter(next(iter(arms.values()))["runs"].values()))["epochs"]
    has_full = any(arm.get("full_data") for arm in arms.values())
    fig.suptitle(f"{title}: cross-entropy, {n_ep} epochs, nested subsets of the training problems (all traces of each); dotted line: target 1 − α"
                 + ("\nThe rightmost point (ringed: the best checkpoint) is cp_ce_converged on all training problems." if has_full else ""), fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def training_figure(arms: dict, histories: dict, alpha: float, out: Path, title: str, logx: bool = False) -> None:
    """histories: {(arm, fraction key): history}. Two rows per scorer: training | validation loss; validation set size | top-1."""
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
        fr = sorted(arm["runs"], key=float)
        for f, c in zip(fr, sequential(len(fr))):
            hist = histories[(arm_name, f)]
            x = np.arange(1, len(hist) + 1)
            e = arm["runs"][f]
            b0, b1, bs = e["best_epoch"], e["top1_epoch"], e["best_size"][str(alpha)]["epoch"]
            for ax, (key, _) in zip(sub, panels):
                if key not in hist[0]:
                    continue
                y = [h[key] for h in hist]
                epoch_line(ax, x, y, c, label=f"{e['n_problems']:,} problems, {e['n_traces']:,} traces")
                ax.plot(b0, y[b0 - 1], "*", color=c, ms=12, mec="white", mew=1, zorder=5)
                if key in ("val_top1", "val_loss"):
                    ax.plot(b1, y[b1 - 1], "^", ms=7, mfc="none", mec=c, mew=1.2, alpha=0.6, zorder=4)
                if key == skey:
                    ax.plot(bs, y[bs - 1], "o", ms=8, mfc="none", mec=c, mew=1.3, alpha=0.6, zorder=4)
        for ax, (key, ptitle) in zip(sub, panels):
            style(ax, f"{arm['label']}: {ptitle}")
            ax.set_xlabel("epoch" + (" (log scale)" if logx else ""), color=MUTED, fontsize=9)
            _scales(ax, logx, key in ("cls", "val_loss"))
        sub[0].legend(frameon=False, fontsize=8, loc="lower left")
    handles = [Line2D([], [], ls="", marker="*", ms=12, color=MUTED), Line2D([], [], ls="", marker="^", ms=7, mfc="none", mec=MUTED),
               Line2D([], [], ls="", marker="o", ms=8, mfc="none", mec=MUTED)]
    labels = ["lowest validation loss (the reported best)", "highest validation top-1", f"best epoch by validation set size at α = {alpha}"]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(f"{title}: one point per epoch (thin; long runs carry a rolling mean over 2% of the epochs, thick); colour: size of the training subset",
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
    boot = params.get("bootstrap") or {}
    fd = params.get("full_data") or {}
    ref_path = Path(fd["results"]) if fd.get("results") else None
    ref = json.loads(ref_path.read_text()) if ref_path and ref_path.exists() else None
    arms_list = [a for stage in params["stages"].values() for a in stage]
    results, histories, pool = {}, {}, (0, 0)
    for backbone, src in params["inputs"].items():
        problems, test_y = split_problems(Path(src["full"]), Path(params["problems"]), "test")
        arms = {}
        for arm in arms_list:
            runs = {}
            for r in arm_runs(params, arm, out):
                if r["backbone"] != backbone:
                    continue
                stem = out / arm / "sweep" / r["_tag"]
                meta = json.loads(stem.with_name(stem.name + ".json").read_text())
                subset = json.loads(stem.with_name(stem.name + ".subset.json").read_text())
                if not np.array_equal(load_logits(stem.with_name(stem.name + ".last.npz"))["test"]["y"], test_y):
                    raise SystemExit(f"{stem}: the test labels of the logits differ from the cache order")
                e = run_entry(stem, meta, subset, alphas, problems, boot)
                runs[str(e["fraction"])] = e
                histories[(backbone, arm, str(e["fraction"]))] = meta["history"]
            fixed = params["arms"][arm]["fixed"]
            pool = split_counts(Path(src["full"]), Path(params["problems"]), fixed["cls_splits"])
            full = full_data_entry(ref, backbone, (fd.get("arms") or {}).get(arm, ""), pool)
            recipe = recipe_of({**fixed, **({"epochs": params["epochs"]} if params.get("epochs") else {})})
            arms[arm] = {"label": labels.get(arm, arm), "scorer": fixed.get("arch", "transformer"), "recipe": recipe, "batch_size": fixed["batch_size"], "runs": runs, "full_data": full,
                         "full_data_recipe_matches": None if full is None or full.get("recipe") is None else full["recipe"] == recipe}
        results[backbone] = arms

    (out / "results.json").write_text(json.dumps(results, indent=1))
    a_mid = 0.1 if 0.1 in alphas else alphas[len(alphas) // 2]
    names = []
    for backbone, arms in results.items():
        sfx = "" if len(results) == 1 else f"_{backbone}"
        learning_figure(arms, alphas, out / "plots" / f"learning_curve{sfx}.png", backbone)
        hist = {(arm, f): histories[(backbone, arm, f)] for arm, a in arms.items() for f in a["runs"]}
        for logx, x in ((True, "logx"), (False, "linx")):
            training_figure(arms, hist, a_mid, out / "plots" / f"training_curves{sfx}_{x}.png", backbone, logx)
        names += [f"learning_curve{sfx}.png", f"training_curves{sfx}_logx.png", f"training_curves{sfx}_linx.png"]
    text = to_markdown(results, alphas, boot, str(ref_path), ref is not None, pool, names)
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
