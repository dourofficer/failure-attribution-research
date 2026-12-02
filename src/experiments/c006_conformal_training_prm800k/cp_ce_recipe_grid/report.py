"""Report of cp_ce_recipe_grid (campaign C006): which cross-entropy recipe gives a training loss that falls and then
flattens, and a validation loss that falls steadily before its minimum.

Per run, from the per-epoch history written by cp_train:
    training loss     relative and absolute change of the mean training classification loss between the last 10% of
                      epochs and the 10% before (cp_convergence); for step decay also the same measure over the epochs
                      before the first drop of the rate (the last 10% of those epochs against the 10% before them)
    validation loss   epoch and value of its minimum (the lowest-validation-loss checkpoint), value at the last epoch,
                      gap (last - minimum), and the epochs of descent: the epoch, counted from 1, at which the 3-epoch
                      centred running mean of the validation loss is lowest (the two end epochs average the epochs
                      available; ties: the earliest)
    validation top-1  at its peak, at the lowest-validation-loss epoch, at the last epoch
    validation size   relative set size at each alpha (two fixed halves of validation, as cp_train logs it) at the
                      lowest-validation-loss epoch and at the last epoch
    test              relative set size, coverage and set size in steps at each alpha for both checkpoints, calibrated
                      on `cal` and evaluated on `test`; the 95% interval of that test coverage from a bootstrap over test
                      problems (several test traces share one problem; threshold held fixed; src/utils/cp_problems.py,
                      as in cp_ce_converged: 1,000 resamples, seed 0); the test top-1/3/5/8 hit rates of both checkpoints
    pass              the relative training-loss change over the last 10% of epochs is below pass_rule.train_tol (1%)
                      AND the epochs of descent are at least pass_rule.min_descent (10)
Passing recipes are ranked per scorer by the validation loss at its minimum, then by the gap (last - minimum).

Inputs
    config.resolved.yaml   metric setup (alphas); params (cp_runs.load_params): arms.ce (grid), scorer_labels,
                           pass_rule, top_k, report_jobs
    <out>/ce/sweep/<tag>.{json,last.npz,best_val_loss.npz}   cp_runs with save_last, best_val_loss, log_val_loss,
                           best_top1 and best_alphas
    problems               the split file, trace id -> problem (task_id): params.problems when set, else
                           <inputs.<backbone>.full>/../splits/<dataset id>.jsonl (the cp_step_embeddings_prm800k layout);
                           bootstrap {n, seed, level} from params.bootstrap, default {1000, 0, 0.95}

Outputs
    <out>/results.json   {"definitions": {...}, "runs": [one entry per run, see run_entry], "ranked": {arch: [tags]}};
                         per run test.<checkpoint>.<alpha>.coverage_ci [low, high] and test_hits.<checkpoint>
                         {top1, top3, top5, top8}
    <out>/results.md     ranked table of passing recipes per scorer; tables of all runs (losses and pass rule,
                         validation top-1 and set size, test set size and coverage; test hit rates and coverage
                         intervals of both checkpoints)
    <out>/plots/loss_<arch>_{logx,linx}.png        per scorer, one row per (peak rate x schedule), training loss (left)
                         and validation loss (right) against epoch, one line per regularisation setting
    <out>/plots/top1_size_<arch>_{logx,linx}.png   the same layout for validation top-1 and validation relative set
                         size at alpha 0.1
    <out>/plots/top_recipes_{logx,linx}.png        the top-ranked recipes of each scorer (columns): training loss,
                         validation loss, validation top-1, validation set size at alpha 0.1

Usage
    uv run python -m src.experiments.c006_conformal_training_prm800k.cp_ce_recipe_grid.report --config C --out O [--smoke]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.utils import cp_convergence as cv
from src.utils import cp_eval
from src.utils.cp_alpha_report import hit_rates
from src.utils.cp_ckpt_report import fmt, rolling
from src.utils.cp_problems import bootstrap_coverage, conformal_hits, split_problems
from src.utils.cp_runs import arm_runs, load_params
from src.utils.cp_sweep import load_logits

ARM = "ce"
KS = (1, 3, 5, 8)
BOOT = {"n": 1000, "seed": 0, "level": 0.95}   # as cp_ce_converged
CHECKPOINT_TEXT = {"min_loss": "lowest val. loss", "last": "last"}
SCHEDULES = ("constant", "step", "cosine")
PLOT_ALPHA = 0.1
REG_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # categorical slots 1-5 of the dataviz palette, fixed order
DEFINITIONS = {
    "train_change": "Training loss: the mean training classification loss of each epoch. Change over the last 10% of epochs: mean of the last 10% of epochs against the mean of the "
                    "10% before (src/utils/cp_convergence.py); relative = |difference| / earlier mean, absolute = signed difference. For step decay, the same measure is also given over "
                    "the epochs before the first drop of the rate only (its last 10% against the 10% before).",
    "descent": "Epochs of descent: the epoch, counted from 1, at which the 3-epoch centred running mean of the validation loss is lowest (the first and the last epoch average the "
               "two epochs available; ties: the earliest). It is the number of epochs of training before the smoothed validation loss reaches its minimum.",
    "val_loss": "Validation loss: mean over validation traces of −log π of the true step, model in evaluation mode, after every epoch. Its minimum (raw, not smoothed) is the "
                "lowest-validation-loss checkpoint; gap = value at the last epoch − minimum.",
    "pass": "Pass: the relative change of the training loss over the last 10% of epochs is below {tol:g}%, and the validation loss has at least {min_descent} epochs of descent. "
            "Passing recipes are ranked per scorer by the validation loss at its minimum, then by the gap.",
    "val_size": "Validation relative set size: calibrated at α on one fixed half of the validation split and measured on the other, both ways, averaged (as logged by the trainer).",
    "test": "Test: calibrated on the calibration split at α, evaluated on the test split.",
    "hits": "Top-k: share of test traces whose true step is among the k highest-scored steps (ties count in its favour).",
    "coverage_ci": "*Coverage 95% interval*: percentile interval of test coverage over {n:,} bootstrap resamples of the test problems (seed {seed}; each resample draws as many "
                   "problems as the test split has, with replacement, and keeps all their traces); the threshold calibrated on the calibration split is held fixed, so the "
                   "interval is the spread due to the test problems only.",
}

# ---------------------------------------------------------------- the measures


def descent_epochs(val_loss) -> int:
    """The epoch (from 1) of the minimum of the 3-epoch centred running mean of the validation loss; ties: earliest."""
    return int(np.argmin(rolling(val_loss, 3))) + 1


def train_change(history: list[dict], hp: dict) -> dict:
    """Change of the training loss over the last 10% of epochs; for step decay also over the epochs before the first drop."""
    cls = [h["cls"] for h in history]
    out = {"rel_change": cv.relative_change(cls), "abs_change": cv.absolute_change(cls), "pre_drop": None}
    if hp.get("schedule") == "step" and hp.get("lr_milestones"):
        pre = cls[: hp["lr_milestones"][0]]   # epochs 1..m run at the peak rate (the drop applies from epoch m + 1)
        out["pre_drop"] = {"epochs": len(pre), "rel_change": cv.relative_change(pre), "abs_change": cv.absolute_change(pre)}
    return out


def verdict(entry: dict, train_tol: float = 0.01, min_descent: int = 10) -> dict:
    rel = entry["train"]["rel_change"]
    flat = rel is not None and rel < train_tol
    descends = entry["val_loss"]["descent_epochs"] >= min_descent
    return {"pass": flat and descends, "train_flat": flat, "val_descends": descends}


def rank_key(e: dict) -> tuple:
    return (e["val_loss"]["min"], e["val_loss"]["gap"], e["tag"])


def rank(entries: list[dict]) -> list[dict]:
    """Passing runs, ordered by validation loss at its minimum, then by the gap (last - minimum), then by tag."""
    return sorted((e for e in entries if e["pass"]), key=rank_key)


def shown_recipes(entries: list[dict], k: int) -> tuple[list[dict], bool]:
    """The top k passing runs; when none passes, the k best of all runs by the same order (second value True)."""
    ranked = rank(entries)
    if ranked:
        return ranked[:k], False
    return sorted(entries, key=rank_key)[:k], True


def eval_test(logits: dict, alphas: list[float]) -> dict:
    """{str(alpha): {size_rel, coverage, size}}: calibrated on `cal`, evaluated on `test`."""
    sc = {s: [cp_eval.hps(cp_eval.softmax(l)) for l in logits[s]["logits"]] for s in ("cal", "test")}
    out = {}
    for a in alphas:
        r = cp_eval.cal_then_eval(sc["cal"], np.asarray(logits["cal"]["y"]), sc["test"], np.asarray(logits["test"]["y"]), a)
        out[str(a)] = {k: float(r[k]) for k in ("size_rel", "coverage", "size")}
    return out


def test_hits(logits: dict) -> dict:
    """{top1, top3, top5, top8}: test hit rates of one checkpoint (independent of alpha)."""
    return hit_rates([cp_eval.softmax(l) for l in logits["test"]["logits"]], np.asarray(logits["test"]["y"]), KS)


def coverage_cis(logits: dict, alphas: list[float], problems: list[str], boot: dict) -> dict:
    """{str(alpha): [low, high]}: problem-bootstrap interval of test coverage, threshold calibrated once on `cal`."""
    b = {**BOOT, **(boot or {})}
    return {str(a): list(bootstrap_coverage(conformal_hits(logits, a), problems, b["n"], b["seed"], b["level"])) for a in alphas}


def check_order(stem: Path, logits: dict, problems: list[str], test_y) -> None:
    y = np.asarray(logits["test"]["y"])
    if len(y) != len(problems) or (test_y is not None and not np.array_equal(y, np.asarray(test_y))):
        raise SystemExit(f"{stem}: the test traces of the logits ({len(y)}) differ from the cache order ({len(problems)})")


def run_entry(tag: str, stem: Path, meta: dict, alphas: list[float], rule: dict, problems: list[str], boot: dict | None = None,
              test_y=None) -> dict:
    """problems: the problem of each test trace, in the order of the logits; test_y (optional) their labels, checked."""
    hp, hist = meta["hp"], meta["history"]
    vl = [h["val_loss"] for h in hist]
    b, last = meta["best_val_loss"]["epoch"], len(hist) - 1          # 0-based
    top1 = [h["val_top1"] for h in hist]
    entry = {
        "tag": tag, "arch": hp["arch"], "lr": hp["lr"], "schedule": hp["schedule"], "weight_decay": hp["weight_decay"],
        "input_dropout": hp.get("input_dropout", 0), "lr_milestones": hp.get("lr_milestones") if hp["schedule"] == "step" else None,
        "epochs": len(hist),
        "train": train_change(hist, hp),
        "val_loss": {"min_epoch": b + 1, "min": vl[b], "last": vl[last], "gap": vl[last] - vl[b], "descent_epochs": descent_epochs(vl)},
        "val_top1": {"peak": max(top1), "peak_epoch": int(np.argmax(top1)) + 1, "at_min_loss": top1[b], "last": top1[last]},
        "val_size": {ck: {str(a): hist[i][f"val_size_rel_a{a}"] for a in alphas} for ck, i in (("min_loss", b), ("last", last))},
        "test": {},
        "test_hits": {},
        "checkpoints": {"min_loss": f"{stem}.best_val_loss.pt", "last": f"{stem}.last.pt"},
    }
    for ck, f in (("min_loss", "best_val_loss"), ("last", "last")):
        logits = load_logits(Path(f"{stem}.{f}.npz"))
        check_order(stem, logits, problems, test_y)
        entry["test"][ck] = eval_test(logits, alphas)
        for a, ci in coverage_cis(logits, alphas, problems, boot).items():
            entry["test"][ck][a]["coverage_ci"] = ci
        entry["test_hits"][ck] = test_hits(logits)
    entry.update(verdict(entry, rule.get("train_tol", 0.01), rule.get("min_descent", 10)))
    return entry


def curves(meta: dict) -> dict:
    hist = meta["history"]
    return {k: np.array([h[k] for h in hist], dtype=float) for k in ("cls", "val_loss", "val_top1", f"val_size_rel_a{PLOT_ALPHA}")}


def _one(tag: str, stem: str, alphas: list[float], rule: dict, problems: list[str], boot: dict, test_y) -> tuple[dict, dict]:
    meta = json.loads(Path(f"{stem}.json").read_text())
    if "best_val_loss" not in meta or "val_loss" not in meta["history"][0] or "last_epoch" not in meta:
        raise SystemExit(f"{stem}: needs best_val_loss, log_val_loss and save_last")
    return run_entry(tag, Path(stem), meta, alphas, rule, problems, boot, test_y), curves(meta)


# ---------------------------------------------------------------- words


def lr_text(lr: float) -> str:
    m, e = f"{lr:.0e}".split("e")
    return f"{m}e{int(e)}"


def schedule_text(e: dict) -> str:
    if e["schedule"] == "step":
        m = e["lr_milestones"]
        return "step decay (×0.1 after epochs " + " and ".join(str(x) for x in m) + ")"
    return {"constant": "constant rate", "cosine": "cosine decay to zero"}[e["schedule"]]


def reg_text(wd, drop) -> str:
    return f"weight decay {wd:g}, " + ("no input dropout" if not drop else f"input dropout {drop:g}")


def recipe_text(e: dict) -> str:
    return f"peak rate {lr_text(e['lr'])}, {schedule_text(e)}, {reg_text(e['weight_decay'], e['input_dropout'])}"


def pct(v) -> str:
    return "" if v is None else f"{100 * v:.2f}%"


def signed(v) -> str:
    return "" if v is None else f"{v:+.4f}"


def verdict_text(e: dict, min_descent: int) -> str:
    if e["pass"]:
        return "**pass**"
    why = []
    if not e["train_flat"]:
        why.append("training loss still moving")
    if not e["val_descends"]:
        why.append(f"validation loss descends {e['val_loss']['descent_epochs']} < {min_descent} epochs")
    return "fail: " + "; ".join(why)


def knob_cells(e: dict) -> str:
    return f"{lr_text(e['lr'])} | {schedule_text(e)} | {e['weight_decay']:g} | {e['input_dropout']:g}"


KNOB_HEAD = "Peak learning rate | Schedule | Weight decay | Input dropout"


def pre_drop_cell(e: dict) -> str:
    p = e["train"]["pre_drop"]
    if p is None:
        return "no drop"
    return f"{pct(p['rel_change'])} / {signed(p['abs_change'])} (epochs 1–{p['epochs']})"


def order(entries: list[dict]) -> list[dict]:
    return sorted(entries, key=lambda e: (-e["lr"], SCHEDULES.index(e["schedule"]), e["weight_decay"], e["input_dropout"]))


def ranked_markdown(entries: list[dict], scorer: str) -> str:
    ranked = rank(entries)
    if not ranked:
        return f"No {scorer} recipe passes.\n"
    head = (f"| Rank | {KNOB_HEAD} | Val. loss min | at epoch | Gap last − min | Epochs of descent | Train-loss change, last 10% (rel. / abs.) "
            f"| Val. top-1 at min | Val. rel. size α = {PLOT_ALPHA} at min | Test rel. size α = {PLOT_ALPHA} at min (coverage) |\n" + "| --- " * 14 + "|\n")
    rows = []
    for i, e in enumerate(ranked, 1):
        v, t = e["val_loss"], e["test"]["min_loss"].get(str(PLOT_ALPHA))
        tcell = "" if t is None else f"{fmt(t['size_rel'])} ({fmt(t['coverage'])})"
        rows.append(f"| {i} | {knob_cells(e)} | {fmt(v['min'], 4)} | {v['min_epoch']} | {signed(v['gap'])} | {v['descent_epochs']} | {pct(e['train']['rel_change'])} / {signed(e['train']['abs_change'])} "
                    f"| {fmt(e['val_top1']['at_min_loss'])} | {fmt(e['val_size']['min_loss'].get(str(PLOT_ALPHA)))} | {tcell} |")
    return head + "\n".join(rows) + "\n"


def loss_markdown(entries: list[dict], min_descent: int) -> str:
    head = (f"| {KNOB_HEAD} | Train-loss change, last 10% (rel. / abs.) | Same, before the first drop | Val. loss min | at epoch | Val. loss last | Gap last − min "
            "| Epochs of descent | Verdict |\n" + "| --- " * 12 + "|\n")
    rows = [f"| {knob_cells(e)} | {pct(e['train']['rel_change'])} / {signed(e['train']['abs_change'])} | {pre_drop_cell(e)} | {fmt(e['val_loss']['min'], 4)} | {e['val_loss']['min_epoch']} "
            f"| {fmt(e['val_loss']['last'], 4)} | {signed(e['val_loss']['gap'])} | {e['val_loss']['descent_epochs']} | {verdict_text(e, min_descent)} |" for e in order(entries)]
    return head + "\n".join(rows) + "\n"


def val_markdown(entries: list[dict], alphas: list[float]) -> str:
    head = (f"| {KNOB_HEAD} | Top-1 peak | at epoch | Top-1 at min loss | Top-1 last | "
            + " | ".join(f"Rel. size α = {a}, min loss / last" for a in alphas) + " |\n" + "| --- " * (8 + len(alphas)) + "|\n")
    rows = [f"| {knob_cells(e)} | {fmt(e['val_top1']['peak'])} | {e['val_top1']['peak_epoch']} | {fmt(e['val_top1']['at_min_loss'])} | {fmt(e['val_top1']['last'])} | "
            + " | ".join(f"{fmt(e['val_size']['min_loss'][str(a)])} / {fmt(e['val_size']['last'][str(a)])}" for a in alphas) + " |" for e in order(entries)]
    return head + "\n".join(rows) + "\n"


def test_markdown(entries: list[dict], alphas: list[float]) -> str:
    head = (f"| {KNOB_HEAD} | " + " | ".join(f"α = {a}: rel. size, min loss / last | α = {a}: coverage, min loss / last" for a in alphas) + " |\n"
            + "| --- " * (4 + 2 * len(alphas)) + "|\n")
    rows = []
    for e in order(entries):
        cells = []
        for a in alphas:
            m, l = e["test"]["min_loss"][str(a)], e["test"]["last"][str(a)]
            cells += [f"{fmt(m['size_rel'])} / {fmt(l['size_rel'])}", f"{fmt(m['coverage'])} / {fmt(l['coverage'])}"]
        rows.append(f"| {knob_cells(e)} | " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"


def ci_cell(t: dict) -> str:
    ci = t.get("coverage_ci")
    return "" if ci is None else f"{fmt(ci[0])}–{fmt(ci[1])}"


def hits_ci_markdown(entries: list[dict], alphas: list[float]) -> str:
    """One row per run and checkpoint: test top-1/3/5/8 and, at each alpha, test coverage with its problem interval."""
    head = (f"| {KNOB_HEAD} | Checkpoint | " + " | ".join(f"Top-{k}" for k in KS) + " | "
            + " | ".join(f"α = {a}: coverage (95% interval, problems)" for a in alphas) + " |\n" + "| --- " * (5 + len(KS) + len(alphas)) + "|\n")
    rows = []
    for e in order(entries):
        for ck, name in CHECKPOINT_TEXT.items():
            h, t = e["test_hits"][ck], e["test"][ck]
            rows.append(f"| {knob_cells(e)} | {name} | " + " | ".join(fmt(h[f"top{k}"]) for k in KS) + " | "
                        + " | ".join(f"{fmt(t[str(a)]['coverage'])} ({ci_cell(t[str(a)])})" for a in alphas) + " |")
    return head + "\n".join(rows) + "\n"


def definitions(rule: dict, boot: dict | None = None) -> dict:
    b = {**BOOT, **(boot or {})}
    fill = {"pass": dict(tol=100 * rule["train_tol"], min_descent=rule["min_descent"]), "coverage_ci": dict(n=b["n"], seed=b["seed"])}
    return {k: v.format(**fill[k]) if k in fill else v for k, v in DEFINITIONS.items()}


def to_markdown(entries: list[dict], alphas: list[float], labels: dict, rule: dict, figures: list[str], fixed: dict | None = None, boot: dict | None = None) -> str:
    min_descent = rule["min_descent"]
    fixed = fixed or {}
    n_ep = sorted({e["epochs"] for e in entries})
    text = ["# cp_ce_recipe_grid\n",
            f"Cross-entropy from scratch, {len(entries)} runs of {'/'.join(map(str, n_ep))} epochs on the PRM800K first-error traces (seed 0, all training traces, "
            f"standardised raw layer-24 activations of Qwen3.5-9B, width {fixed.get('width', 64)}, internal dropout {fixed.get('dropout', 0.3)}, batch {fixed.get('batch_size', 256)}, "
            f"{fixed.get('warmup_epochs', 2)} warm-up epochs, AdamW). Epochs count from 1.\n",
            "## Definitions\n\n" + "\n".join(f"- {v}" for v in definitions(rule, boot).values()) + "\n"]
    archs = [a for a in labels if any(e["arch"] == a for e in entries)]
    for arch in archs:
        sub = [e for e in entries if e["arch"] == arch]
        n_pass = sum(e["pass"] for e in sub)
        text.append(f"## {labels[arch]}: passing recipes, ranked ({n_pass} of {len(sub)} pass)\n\n" + ranked_markdown(sub, labels[arch]))
    for arch in archs:
        sub = [e for e in entries if e["arch"] == arch]
        text.append(f"## {labels[arch]}: all runs, training and validation loss\n\n" + loss_markdown(sub, min_descent))
        text.append(f"## {labels[arch]}: all runs, validation top-1 and relative set size\n\n" + val_markdown(sub, alphas))
        text.append(f"## {labels[arch]}: all runs, test relative set size and coverage\n\n" + test_markdown(sub, alphas))
    for arch in archs:
        sub = [e for e in entries if e["arch"] == arch]
        text.append(f"## {labels[arch]}: all runs, test top-k hit rates and coverage with its 95% interval over test problems\n\n" + hits_ci_markdown(sub, alphas))
    text.append("## Figures\n\n" + "\n".join(f"- `plots/{f}`" for f in figures) + "\n")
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

    for on, axis in ((logx, ax.xaxis), (logy, ax.yaxis)):
        if not on:
            continue
        (ax.set_xscale if axis is ax.xaxis else ax.set_yscale)("log")
        axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())


def _reg_settings(entries: list[dict]) -> list[tuple]:
    return sorted({(e["weight_decay"], e["input_dropout"]) for e in entries})


def grid_figure(entries: list[dict], series: dict, keys: list[tuple], logx: bool, out: Path, title: str) -> None:
    """One row per (peak rate x schedule), one column per (history key, panel title); one line per regularisation."""
    plt = _plt()
    from matplotlib.lines import Line2D

    from src.utils.cp_plots import MUTED, TEXT, style

    lrs = sorted({e["lr"] for e in entries}, reverse=True)
    scheds = [s for s in SCHEDULES if any(e["schedule"] == s for e in entries)]
    regs = _reg_settings(entries)
    color = {r: REG_COLORS[i % len(REG_COLORS)] for i, r in enumerate(regs)}
    rows = [(lr, s) for lr in lrs for s in scheds]
    fig, axes = plt.subplots(len(rows), 2, figsize=(13, 2.5 * len(rows) + 1.2), sharex=True, sharey="col", squeeze=False)
    for i, (lr, s) in enumerate(rows):
        for j, (key, ptitle, logy) in enumerate(keys):
            ax = axes[i, j]
            for e in entries:
                if e["lr"] != lr or e["schedule"] != s:
                    continue
                y = series[e["tag"]][key]
                x = np.arange(1, len(y) + 1)
                c = color[(e["weight_decay"], e["input_dropout"])]
                ax.plot(x, y, color=c, lw=1.1)
                if key == "val_loss":
                    b = e["val_loss"]["min_epoch"]
                    ax.plot(b, y[b - 1], "o", color=c, ms=6, mec="white", mew=1.2, zorder=5)
                if s == "step" and e["lr_milestones"]:
                    for m in e["lr_milestones"]:
                        ax.axvline(m + 0.5, color=MUTED, lw=0.8, ls=":", alpha=0.7)
            sched = next(schedule_text(e) for e in entries if e["schedule"] == s)
            style(ax, f"{ptitle} · peak rate {lr_text(lr)}, {sched}")
            ax.title.set_fontsize(9)
            _scales(ax, logx, logy)
            if i == len(rows) - 1:
                ax.set_xlabel("epoch" + (" (log scale)" if logx else ""), color=MUTED, fontsize=9)
    handles = [Line2D([], [], color=color[r], lw=2) for r in regs]
    labels = [reg_text(*r) for r in regs]
    if any(k[0] == "val_loss" for k in keys):
        handles.append(Line2D([], [], ls="", marker="o", color=MUTED, ms=6, mec="white"))
        labels.append("lowest validation loss")
    if any(e["schedule"] == "step" for e in entries):
        handles.append(Line2D([], [], color=MUTED, lw=0.8, ls=":"))
        labels.append("rate ×0.1 (step decay)")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.3 / fig.get_figheight()), ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(f"{title}: one point per epoch, shared axes per column", fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / fig.get_figheight()))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def top_figure(entries: list[dict], series: dict, labels: dict, k: int, logx: bool, out: Path) -> None:
    """Columns: scorers; rows: training loss, validation loss, validation top-1, validation set size at alpha 0.1."""
    plt = _plt()

    from src.utils.cp_plots import MUTED, TEXT, style

    keys = [("cls", "Training loss", True), ("val_loss", "Validation loss", True), ("val_top1", "Validation top-1", False),
            (f"val_size_rel_a{PLOT_ALPHA}", f"Validation relative set size, α = {PLOT_ALPHA}", False)]
    archs = [a for a in labels if any(e["arch"] == a for e in entries)]
    fig, axes = plt.subplots(len(keys), 2, figsize=(13, 2.9 * len(keys) + 1.6), sharex=True, sharey="row", squeeze=False)
    for j in range(2):
        if j >= len(archs):
            for ax in axes[:, j]:
                ax.axis("off")
            continue
        sub = [e for e in entries if e["arch"] == archs[j]]
        shown, fallback = shown_recipes(sub, k)
        for i, (key, ptitle, logy) in enumerate(keys):
            ax = axes[i, j]
            for r, e in enumerate(shown):
                y = series[e["tag"]][key]
                x = np.arange(1, len(y) + 1)
                ax.plot(x, y, color=REG_COLORS[r % len(REG_COLORS)], lw=1.2, label=f"{r + 1}. {recipe_text(e)}")
                if key == "val_loss":
                    b = e["val_loss"]["min_epoch"]
                    ax.plot(b, y[b - 1], "o", color=REG_COLORS[r % len(REG_COLORS)], ms=6, mec="white", mew=1.2, zorder=5)
            head = labels[archs[j]] + (" (none passes: best by validation loss)" if fallback else f", top {len(shown)} passing")
            style(ax, f"{head}\n{ptitle}" if i == 0 else ptitle)
            _scales(ax, logx, logy)
        axes[-1, j].set_xlabel("epoch" + (" (log scale)" if logx else ""), color=MUTED, fontsize=9)
        axes[-1, j].legend(loc="upper left", bbox_to_anchor=(0.0, -0.28), frameon=False, fontsize=8.5)
    fig.suptitle("Top-ranked cross-entropy recipes, one point per epoch (dots: lowest validation loss)", fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 1.3 / fig.get_figheight(), 1, 1 - 0.3 / fig.get_figheight()))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def figures(entries: list[dict], series: dict, labels: dict, k: int, out: Path) -> list[str]:
    names = []
    for arch in [a for a in labels if any(e["arch"] == a for e in entries)]:
        sub = [e for e in entries if e["arch"] == arch]
        for logx, sfx in ((True, "logx"), (False, "linx")):
            grid_figure(sub, series, [("cls", "Training loss", True), ("val_loss", "Validation loss", True)], logx,
                        out / f"loss_{arch}_{sfx}.png", f"{labels[arch]}, training (left) and validation (right) classification loss")
            grid_figure(sub, series, [("val_top1", "Validation top-1", False), (f"val_size_rel_a{PLOT_ALPHA}", f"Validation rel. set size α = {PLOT_ALPHA}", False)], logx,
                        out / f"top1_size_{arch}_{sfx}.png", f"{labels[arch]}, validation top-1 (left) and relative set size at α = {PLOT_ALPHA} (right)")
            names += [f"loss_{arch}_{sfx}.png", f"top1_size_{arch}_{sfx}.png"]
    for logx, sfx in ((True, "logx"), (False, "linx")):
        top_figure(entries, series, labels, k, logx, out / f"top_recipes_{sfx}.png")
        names.append(f"top_recipes_{sfx}.png")
    return names


# ---------------------------------------------------------------- I/O


def problems_file(config: Path, params: dict, backbone: str) -> Path:
    """params.problems when set; else the split file beside the embedding cache (cp_step_embeddings_prm800k layout)."""
    if params.get("problems"):
        return Path(params["problems"])
    dataset = yaml.safe_load(config.read_text())["setup"]["dataset"]["id"]
    return Path(params["inputs"][backbone]["full"]).parent / "splits" / f"{dataset}.jsonl"


def report(config: Path, out: Path, smoke: bool = False) -> dict:
    from joblib import Parallel, delayed
    from tqdm import tqdm

    metric = yaml.safe_load(config.read_text())["setup"]["metric"]["content"]
    alphas = [float(a) for a in metric["alphas"]]
    params = load_params(config, smoke)
    rule = {"train_tol": 0.01, "min_descent": 10, **(params.get("pass_rule") or {})}
    labels = params.get("scorer_labels") or {}
    boot = {**BOOT, **(params.get("bootstrap") or {})}
    runs = arm_runs(params, ARM, out)
    stems = [(r["_tag"], str(out / ARM / "sweep" / r["_tag"]), r["backbone"]) for r in runs]
    for _, s, _ in stems:
        if not Path(f"{s}.json").exists():
            raise SystemExit(f"missing run {s}.json")
    # backbone -> (problem of each test trace, test labels), in the order of the cache and of the saved logits
    tests = {b: split_problems(Path(params["inputs"][b]["full"]), problems_file(config, params, b), "test") for b in {r["backbone"] for r in runs}}
    done = Parallel(n_jobs=params.get("report_jobs", 8))(delayed(_one)(t, s, alphas, rule, tests[b][0], boot, tests[b][1])
                                                         for t, s, b in tqdm(stems, desc="report", unit="run"))
    entries = [d[0] for d in done]
    series = {e["tag"]: d[1] for e, d in zip(entries, done)}
    labels = {a: labels.get(a, a) for a in sorted({e["arch"] for e in entries}, key=lambda a: list(labels).index(a) if a in labels else 99)}
    names = figures(entries, series, labels, params.get("top_k", 5), out / "plots")
    results = {"definitions": definitions(rule, boot), "pass_rule": rule,
               "runs": entries, "ranked": {a: [e["tag"] for e in rank([e for e in entries if e["arch"] == a])] for a in labels}}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    text = to_markdown(entries, alphas, labels, rule, names, params["arms"][ARM]["fixed"], boot)
    (out / "results.md").write_text(text)
    print(text)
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
