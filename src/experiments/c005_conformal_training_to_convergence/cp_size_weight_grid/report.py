"""Report of cp_size_weight_grid (campaign C005) for one start checkpoint: every fine-tune with a set-size loss
against cross-entropy continued (the control) and against the cross-entropy baseline of cp_ce_converged, at the
selected and at the last epoch, at each alpha.

Checkpoints of every run (cp_train): "soft" the epoch with the lowest validation soft set size of the run's own loss
at the two-fold calibrated validation threshold (a control has one per loss, "soft_<loss>"); "val_loss" the lowest
validation cross-entropy; "size" the lowest calibrated validation relative set size at the run's alpha; "last" the
final epoch. The headline checkpoint is params.report.rule for fine-tunes (default soft) and control_rule for controls
(default val_loss). Each fine-tune is also compared with its like-for-like control: the control at the epoch that
minimises the same loss's validation soft size. The weight per loss and threshold method in the headline is chosen,
separately for each checkpoint kind, by the calibrated real validation relative set size of that checkpoint.

Inputs
    config.resolved.yaml   metric setup (alphas); params (cp_runs.load_params): runs (runs.grid_runs), labels, report,
                           baseline (results.json of cp_ce_converged, read by path)
    <out>/<scorer>/<method>_<loss>/<backbone>_a<alpha>_w<weight>.{json,last.npz,best_val_loss.npz,best_a<alpha>.npz,
    best_val_soft_size_<loss>.npz}, and <out>/<scorer>/control/<backbone>_a<alpha>.*
    --start                last | best (recorded in the results)

Outputs
    <out>/results.json   {start, rule, control_rule, n_runs, runs: [entry], baseline: {backbone: {scorer: {alpha:
                          {best, best_size, last}}}}}; entry: {backbone, scorer, method, loss, alpha, weight, epochs (count),
                          epoch: {checkpoint: epoch}, ck: {checkpoint: {val, test, probe}}, val_soft: {loss: value at
                          the soft checkpoint}, convergence: {cls, size}}. Epochs count from 1 from the start of the
                          fine-tune. val: two fixed halves of the validation split; test: calibrated on `cal`,
                          evaluated on `test`; probe: test top-1/3/5/8 and the soft sizes at the test threshold
    <out>/results.md     headline per alpha and scorer, every run per alpha and scorer, the convergence table
    <out>/plots/weights_<metric>_<rule|last>.png   rows alpha, columns scorer: the metric against the weight, one line
                         per loss and threshold method; horizontal lines for the control (headline rule, and the
                         like-for-like control per loss in the loss's colour) and the baseline
    <out>/plots/curves/<scorer>_<method>_<loss>.png   per alpha: training and validation cross-entropy, training
                         set-size loss and validation soft set size, validation relative set size and top-1; one line
                         per weight, the control dashed grey; stars: the selected epoch, open circles: lowest
                         validation set size

Usage
    uv run python -m src.experiments.c005_conformal_training_to_convergence.cp_size_weight_grid.report --config C --out O --start last|best [--smoke]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.experiments.c005_conformal_training_to_convergence.cp_size_weight_grid.runs import CONTROL, grid_runs
from src.utils.cp_ckpt_report import CONV_HEAD, conv_cells, convergence, eval_at, fmt, sequential, soft_key
from src.utils.cp_runs import load_params
from src.utils.cp_sweep import load_logits

METRICS = {   # name: (group, key, label)
    "test_size": ("test", "size_rel", "test relative set size"),
    "val_size": ("val", "size_rel", "validation relative set size"),
    "test_coverage": ("test", "coverage", "test coverage"),
    "test_top1": ("probe", "top1", "test top-1"),
}
RULE_LABEL = {"soft": "lowest validation soft set size", "val_loss": "lowest validation cross-entropy", "size": "lowest validation set size", "last": "last epoch"}

# ---------------------------------------------------------------- numbers


def checkpoint_files(run: dict) -> dict:
    """{checkpoint: suffix of its logits file} for one run."""
    a = run["alpha"]
    files = {"val_loss": ".best_val_loss.npz", "size": f".best_a{a}.npz", "last": ".last.npz"}
    soft = [f["name"] for f in run["hp"].get("val_soft", [])]
    if run["method"] == CONTROL:
        files.update({f"soft_{lo}": f".best_val_soft_size_{lo}.npz" for lo in soft})
    else:
        files["soft"] = f".best_val_soft_size_{run['loss']}.npz"
    return files


def run_entry(run: dict, meta: dict, logits: dict) -> dict:
    """logits: {checkpoint: saved logits}."""
    a = run["alpha"]
    epoch = {"val_loss": meta["best_val_loss"]["epoch"] + 1, "size": meta["best_by_alpha"][str(a)]["epoch"] + 1, "last": meta["last_epoch"] + 1}
    val_soft = {}
    for f in run["hp"].get("val_soft", []):
        b = meta[f"best_val_soft_size_{f['name']}"]
        epoch["soft" if run["method"] != CONTROL else f"soft_{f['name']}"] = b["epoch"] + 1
        val_soft[f["name"]] = b["value"]
    return {
        "backbone": run["hp"]["backbone"], "scorer": run["scorer"], "method": run["method"], "loss": run["loss"], "alpha": a, "weight": run["weight"],
        "epochs": len(meta["history"]),
        "epoch": epoch,
        "ck": {ck: eval_at(l, a) for ck, l in logits.items()},
        "val_soft": val_soft,
        "convergence": convergence(meta["history"], meta["hp"]["mode"]),
    }


def ck_of(e: dict, rule: str, loss: str | None = None) -> str:
    """The checkpoint a rule names for an entry; for a control, "soft" needs the loss it is compared with."""
    if rule == "soft" and e["method"] == CONTROL:
        return f"soft_{loss}"
    return rule


def tsize(e: dict | None, ck: str) -> float | None:
    return None if e is None or ck not in e["ck"] else e["ck"][ck]["test"]["size_rel"]


def select_by_val(entries: list[dict], ck: str) -> dict:
    """The entry whose checkpoint `ck` has the lowest calibrated real validation relative set size (ties: smaller weight)."""
    return min(entries, key=lambda e: (e["ck"][ck]["val"]["size_rel"], e["weight"]))


def baseline_block(ref: dict | None, backbone: str, arm: str, alpha: float) -> dict | None:
    if ref is None or arm not in ref.get(backbone, {}):
        return None
    r = ref[backbone][arm]
    return {ck: r[ck][str(alpha)] for ck in ("best", "best_size", "last") if r.get(ck)}


# ---------------------------------------------------------------- markdown


def _d(x, y) -> str:
    return "" if x is None or y is None else f"{x - y:+.3f}"


def _b(base: dict | None, ck: str):
    return None if not base or ck not in base else base[ck]["test"]["size_rel"]


def headline_markdown(entries: list[dict], ctrl: dict, base: dict | None, labels: dict, methods: list[str], losses: list[str], rule: str, control_rule: str) -> str:
    head = ("| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control | vs control (headline) | vs baseline, best "
            "| Weight, last | Test rel. size, last | vs control, last | vs baseline, last | Test coverage, selected |\n" + "| --- " * 13 + "|\n")
    ch = ck_of(ctrl, control_rule)
    rows = []
    if base:
        rows.append(f"| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | {base['best']['epoch']} | {fmt(base['best']['val']['size_rel'])} "
                    f"| {fmt(_b(base, 'best'))} | | | | | {fmt(_b(base, 'last'))} | | | {fmt(base['best']['test']['coverage'])} |")
    rows.append(f"| cross-entropy continued (control), {RULE_LABEL[control_rule]} / last | | {ctrl['epoch'][ch]} "
                f"| {fmt(ctrl['ck'][ch]['val']['size_rel'])} | {fmt(tsize(ctrl, ch))} | | | {_d(tsize(ctrl, ch), _b(base, 'best'))} | | {fmt(tsize(ctrl, 'last'))} | "
                f"| {_d(tsize(ctrl, 'last'), _b(base, 'last'))} | {fmt(ctrl['ck'][ch]['test']['coverage'])} |")
    for lo in losses:
        cl = ck_of(ctrl, rule, lo)
        if cl in ctrl["ck"]:
            rows.append(f"| control at the epoch of lowest validation soft size, {labels['losses'][lo]} | | {ctrl['epoch'][cl]} | {fmt(ctrl['ck'][cl]['val']['size_rel'])} "
                        f"| {fmt(tsize(ctrl, cl))} | | | {_d(tsize(ctrl, cl), _b(base, 'best'))} | | | | | {fmt(ctrl['ck'][cl]['test']['coverage'])} |")
    for m in methods:
        for lo in losses:
            mine = [e for e in entries if e["method"] == m and e["loss"] == lo]
            if not mine:
                continue
            e = select_by_val(mine, rule)
            el = select_by_val(mine, "last")
            t, tl = tsize(e, rule), tsize(el, "last")
            rows.append(f"| {labels['losses'][lo]}, {labels['methods'][m]} | {e['weight']:g} | {e['epoch'][rule]} | {fmt(e['ck'][rule]['val']['size_rel'])} | {fmt(t)} "
                        f"| {_d(t, tsize(ctrl, ck_of(ctrl, rule, lo)))} | {_d(t, tsize(ctrl, ch))} | {_d(t, _b(base, 'best'))} | {el['weight']:g} | {fmt(tl)} "
                        f"| {_d(tl, tsize(ctrl, 'last'))} | {_d(tl, _b(base, 'last'))} | {fmt(e['ck'][rule]['test']['coverage'])} |")
    return head + "\n".join(rows) + "\n"


def full_markdown(entries: list[dict], ctrl: dict, labels: dict, losses: list[str], rule: str) -> str:
    head = ("| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected "
            "| lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last "
            "| Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |\n"
            + "| --- " * 20 + "|\n")
    rows = []
    for lo in losses:
        cl = ck_of(ctrl, rule, lo)
        if cl not in ctrl["ck"]:
            continue
        c = ctrl["ck"][cl]
        rows.append(f"| control, selected by the validation soft size of {labels['losses'][lo]} | | {ctrl['epoch'][cl]} / {ctrl['epoch']['val_loss']} / {ctrl['epoch']['size']} / {ctrl['epoch']['last']} "
                    f"| {fmt(ctrl['val_soft'].get(lo))} | {fmt(c['val']['size_rel'])} | {fmt(tsize(ctrl, cl))} | {fmt(tsize(ctrl, 'val_loss'))} | {fmt(tsize(ctrl, 'size'))} "
                    f"| {fmt(tsize(ctrl, 'last'))} | | | {fmt(c['test']['coverage'])} | {fmt(ctrl['ck']['last']['test']['coverage'])} | {fmt(c['probe']['top1'])} "
                    f"| {fmt(ctrl['ck']['last']['probe']['top1'])} | {fmt(c['probe']['top3'])} | {fmt(c['probe']['top5'])} | {fmt(c['probe']['top8'])} | | {fmt(tsize(ctrl, 'last'))} |")
    for e in entries:
        lo = e["loss"]
        space, tau = ("log", 0.5) if lo.startswith("logprob") else ("prob", float(lo.split("tau")[1]))
        c, l = e["ck"][rule], e["ck"]["last"]
        rows.append(f"| {labels['losses'][lo]}, {labels['methods'][e['method']]} | {e['weight']:g} | {e['epoch'][rule]} / {e['epoch']['val_loss']} / {e['epoch']['size']} / {e['epoch']['last']} "
                    f"| {fmt(e['val_soft'].get(lo))} | {fmt(c['val']['size_rel'])} | {fmt(tsize(e, rule))} | {fmt(tsize(e, 'val_loss'))} | {fmt(tsize(e, 'size'))} | {fmt(tsize(e, 'last'))} "
                    f"| {_d(tsize(e, rule), tsize(ctrl, ck_of(ctrl, rule, lo)))} | {_d(tsize(e, 'last'), tsize(ctrl, 'last'))} | {fmt(c['test']['coverage'])} | {fmt(l['test']['coverage'])} "
                    f"| {fmt(c['probe']['top1'])} | {fmt(l['probe']['top1'])} | {fmt(c['probe']['top3'])} | {fmt(c['probe']['top5'])} | {fmt(c['probe']['top8'])} "
                    f"| {fmt(l['probe'][soft_key(space, tau)])} | {fmt(tsize(e, 'last'))} |")
    return head + "\n".join(rows) + "\n"


def convergence_markdown(entries: list[dict], labels: dict) -> str:
    head = (f"| Scorer | α | Arm | Weight | Epochs | Cls: {CONV_HEAD.replace(' | ', ' | Cls: ')} | Size: {CONV_HEAD.replace(' | ', ' | Size: ')} |\n" + "| --- " * 15 + "|\n")
    rows = []
    for e in entries:
        arm = "cross-entropy continued (control)" if e["method"] == CONTROL else f"{labels['losses'][e['loss']]}, {labels['methods'][e['method']]}"
        w = "" if e["weight"] is None else f"{e['weight']:g}"
        rows.append(f"| {labels['scorers'][e['scorer']]} | {e['alpha']} | {arm} | {w} | {e['epochs']} | {conv_cells(e['convergence']['cls'])} | {conv_cells(e['convergence']['size'])} |")
    return head + "\n".join(rows) + "\n"


def to_markdown(res: dict, params: dict, alphas: list[float], ref_path: str) -> str:
    labels, g = params["labels"], params["grid"]
    rule, control_rule = res["rule"], res["control_rule"]
    start = res["start"]
    base_last = next((b["last"]["epoch"] for bb in res["baseline"].values() for sc in bb.values() for b in sc.values()), None)
    start_text = (f"the last epoch ({base_last or 'final'}) of the cross-entropy run of the same scorer" if start == "last"
                  else "the epoch of lowest validation cross-entropy of the cross-entropy run of the same scorer (the same checkpoint for every α)")
    text = [f"# cp_size_weight_grid, start from the {start} checkpoint\n",
            f"Every run starts from {start_text} (cp_ce_converged) and trains for {res['runs'][0]['epochs']} more epochs, seed 0, all 10,000 training traces, with the regularisation "
            "of its scorer (per-step MLP: input dropout 0.3, weight decay 0.1; 1-layer Transformer: weight decay 0.5, input dropout 0.3). Fine-tunes: cross-entropy + weight × mean soft "
            "relative set size; the control continues with cross-entropy alone. Every run is trained and evaluated at its own α. Epochs count from 1 from the start of the fine-tune. "
            f"Test: calibrated on the calibration split, evaluated on the test split. The baseline is read from `{ref_path}`.\n",
            f"**Selection.** The selected epoch of a fine-tune is the one with the {RULE_LABEL[rule]}"
            + (" of its own set-size loss (same space and temperature as in training), at the threshold calibrated on validation at the run's α with the two-fold protocol of the "
               "validation set size: the validation split is cut into the same two fixed halves, the threshold is calibrated on one half (split conformal), the soft size is taken on the "
               "other, both ways, and the two are averaged. The training threshold is not used: on a model that fits its training traces it is far too small for held-out traces."
               if rule == "soft" else ".")
            + f" The control's headline epoch is the one with the {RULE_LABEL[control_rule]}; beside it, for each loss, the control at the epoch with the lowest validation soft size of "
            "that loss (same protocol), so every fine-tune has a like-for-like control (*vs like-for-like control*). Secondary checkpoints of every run: lowest validation cross-entropy, "
            "lowest calibrated validation relative set size at α, last epoch. In the headline, the weight per loss and threshold method is chosen by the calibrated real validation relative "
            "set size of the selected checkpoint (the soft losses are not comparable across losses), and for the last-epoch columns by that of the last epoch; every weight is in the "
            "full tables and the figures. Differences are test relative set size minus that of the comparison (negative = smaller sets). *Soft size of its loss at the test threshold* "
            "is the run's own set-size loss at the calibrated test threshold, beside the real test relative set size.\n"]
    for backbone in dict.fromkeys(e["backbone"] for e in res["runs"]):
        for a in alphas:
            for scorer in g["scorers"]:
                mine = [e for e in res["runs"] if e["backbone"] == backbone and e["alpha"] == a and e["scorer"] == scorer]
                if not mine:
                    continue
                ctrl = next(e for e in mine if e["method"] == CONTROL)
                ft = [e for e in mine if e["method"] != CONTROL]
                base = (res["baseline"].get(backbone) or {}).get(scorer, {}).get(str(a))
                title = f"α = {a} (target coverage {round(1 - a, 6):g}), {labels['scorers'][scorer]}, {backbone}"
                text.append(f"## {title}: headline\n\n" + headline_markdown(ft, ctrl, base, labels, g["methods"], g["losses"], rule, control_rule))
                text.append(f"### {title}: every run\n\n" + full_markdown(ft, ctrl, labels, g["losses"], rule))
    flagged = [e for e in res["runs"] if not e["convergence"]["cls"]["converged"] or (e["convergence"]["size"] and not e["convergence"]["size"]["converged"])]
    text.append(f"## Convergence\n\n{len(flagged)} of {len(res['runs'])} runs have a training loss that does not meet the 1% rule (relative change of the mean of the last 10% "
                "of epochs against the 10% before); the absolute change is given beside it, since a loss near zero can fail the relative rule on noise alone.\n\n"
                + convergence_markdown(res["runs"], labels))
    figs = [f"- `plots/weights_{m}_{ck}.png`" for m in METRICS for ck in (rule, "last")]
    figs += [f"- `plots/curves/{s}_{m}_{lo}.png`" for s in g["scorers"] for m in g["methods"] for lo in g["losses"]]
    text.append("## Figures\n\n" + "\n".join(figs) + "\n")
    return "\n".join(text)


# ---------------------------------------------------------------- figures


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


METHOD_STYLE = {"learned": ("-", "o"), "inbatch": ("--", "s")}


def weight_figure(res: dict, params: dict, alphas: list[float], metric: str, ck: str, out: Path, backbone: str) -> None:
    plt = _plt()
    from src.utils.cp_plots import COLORS, MUTED, TEXT, style

    labels, g = params["labels"], params["grid"]
    scorers = g["scorers"]
    fig, axes = plt.subplots(len(alphas), len(scorers), figsize=(6.6 * len(scorers), 3.9 * len(alphas) + 1.1), squeeze=False)
    group, key, mlabel = METRICS[metric]
    for i, a in enumerate(alphas):
        for j, scorer in enumerate(scorers):
            ax = axes[i, j]
            mine = [e for e in res["runs"] if e["backbone"] == backbone and e["alpha"] == a and e["scorer"] == scorer]
            if not mine:
                ax.axis("off")
                continue
            ctrl = next(e for e in mine if e["method"] == CONTROL)
            for k, lo in enumerate(g["losses"]):
                for m in g["methods"]:
                    pts = sorted((e["weight"], e["ck"][ck][group][key]) for e in mine if e["method"] == m and e["loss"] == lo)
                    ls, mk = METHOD_STYLE.get(m, ("-", "o"))
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[k % 4], ls=ls, marker=mk, ms=5.5, lw=1.6,
                            label=f"{labels['losses'][lo]}, {labels['methods'][m]}")
                cl = ck_of(ctrl, ck, lo)
                if ck == "soft" and cl in ctrl["ck"]:
                    ax.axhline(ctrl["ck"][cl][group][key], color=COLORS[k % 4], lw=1, ls=(0, (1, 2)), label=f"control at the lowest validation soft size, {labels['losses'][lo]}")
            ch = ck_of(ctrl, res["control_rule"]) if ck != "last" else "last"
            ax.axhline(ctrl["ck"][ch][group][key], color=MUTED, lw=1.5, ls=(0, (5, 3)), label=f"control, {RULE_LABEL.get(ch, ch)}")
            base = (res["baseline"].get(backbone) or {}).get(scorer, {}).get(str(a))
            if base:
                ax.axhline(base["best"][group][key], color=TEXT, lw=1.2, ls=":", label="baseline, lowest validation loss")
                ax.axhline(base["last"][group][key], color=TEXT, lw=1.2, ls="-.", label="baseline, last epoch")
            if metric == "test_coverage":
                ax.axhline(1 - a, color="#c0392b", lw=1, ls=":", label="target coverage 1 − α")
            weights = sorted({e["weight"] for e in mine if e["weight"] is not None})
            ax.set_xscale("log")
            ax.set_xticks(weights, [f"{w:g}" for w in weights])
            ax.minorticks_off()
            style(ax, f"{labels['scorers'][scorer]}, α = {a}")
            ax.set_xlabel("set-size weight (log scale)", color=MUTED, fontsize=9)
            ax.set_ylabel(mlabel, color=MUTED, fontsize=9)
    handles = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=3, frameon=False, fontsize=9)
    n_leg_rows = (len(handles) + 2) // 3
    fig.suptitle(f"{backbone}, start from the {res['start']} checkpoint: {mlabel} at the {RULE_LABEL[ck]} epoch of each run, against the set-size weight",
                 fontsize=11.5, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, (0.27 * n_leg_rows + 0.1) / (3.9 * len(alphas) + 1.1), 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def curves_figure(res: dict, histories: dict, params: dict, alphas: list[float], scorer: str, method: str, loss: str, out: Path, backbone: str) -> None:
    """Three rows per alpha: training | validation cross-entropy (shared log axis); training set-size loss |
    validation soft set size (own loss, two-fold calibrated); validation relative set size | validation top-1."""
    plt = _plt()
    from matplotlib.lines import Line2D

    from src.utils.cp_plots import MUTED, TEXT, style

    labels, rule = params["labels"], res["rule"]
    weights = sorted({e["weight"] for e in res["runs"] if e["method"] == method and e["loss"] == loss and e["scorer"] == scorer})
    colors = dict(zip(weights, sequential(len(weights))))
    skey = f"val_soft_size_{loss}"
    panels = [("cls", "training cross-entropy (log scale)"), ("val_loss", "validation cross-entropy (same log scale)"),
              ("size", "training set-size loss"), (skey, "validation soft set size (own loss, two-fold calibrated threshold)"),
              ("val_size_rel", "validation relative set size"), ("val_top1", "validation top-1")]
    fig, axes = plt.subplots(3 * len(alphas), 2, figsize=(13, 3.0 * 3 * len(alphas) + 0.8), squeeze=False)
    for i, a in enumerate(alphas):
        sub = list(axes[3 * i : 3 * i + 3].flat)
        sub[1].sharey(sub[0])
        mine = [e for e in res["runs"] if e["backbone"] == backbone and e["alpha"] == a and e["scorer"] == scorer]
        ctrl = next((e for e in mine if e["method"] == CONTROL), None)
        lines = ([(ctrl, "#8a8a8a", 1.5, "cross-entropy continued (control), dashed", 3)] if ctrl is not None else [])
        lines += [(e, colors[e["weight"]], 1.1, f"weight {e['weight']:g}", 2)
                  for e in sorted((e for e in mine if e["method"] == method and e["loss"] == loss), key=lambda e: e["weight"])]
        for ax, (key, plabel) in zip(sub, panels):
            for e, c, lw, lab, z in lines:
                h = histories[id(e)]
                if key not in h[0] or (key == "size" and e["method"] == CONTROL):
                    continue
                y = [r[key] for r in h]
                ax.plot(np.arange(1, len(h) + 1), y, color=c, lw=lw, label=lab, zorder=z, ls=(0, (4, 3)) if e["method"] == CONTROL else "-")
                sel = ck_of(e, rule, loss)
                if key in (skey, "val_size_rel") and sel in e["epoch"]:
                    b = e["epoch"][sel]
                    ax.plot(b, y[b - 1], "*", color=c, ms=10, mec="white", mew=0.8, zorder=5)
                if key == "val_size_rel":
                    bs = e["epoch"]["size"]
                    ax.plot(bs, y[bs - 1], "o", ms=7, mfc="none", mec=c, mew=1.2, alpha=0.6, zorder=4)
            style(ax, f"α = {a}: {plabel}")
            ax.set_xlabel("epoch of the fine-tune", color=MUTED, fontsize=9)
            if key in ("cls", "val_loss"):
                ax.set_yscale("log")
    handles = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    handles[f"selected epoch ({RULE_LABEL[rule]})"] = Line2D([], [], ls="", marker="*", ms=10, color=MUTED)
    handles["lowest validation set size"] = Line2D([], [], ls="", marker="o", ms=7, mfc="none", mec=MUTED)
    ncol = 4
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=ncol, frameon=False, fontsize=9)
    n_leg_rows = (len(handles) + ncol - 1) // ncol
    fig.suptitle(f"{labels['scorers'][scorer]}, {labels['losses'][loss]}, {labels['methods'][method]}; {backbone}, start from the {res['start']} checkpoint.\n"
                 "One point per epoch, one line per set-size weight (light to dark: small to large); grey dashed: cross-entropy continued.",
                 fontsize=11, x=0.01, ha="left", color=TEXT)
    total = 3.0 * 3 * len(alphas) + 0.8
    fig.tight_layout(rect=(0, (0.25 * n_leg_rows + 0.1) / total, 1, 1 - 0.75 / total))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- I/O


def report(config: Path, out: Path, start: str, smoke: bool = False) -> dict:
    metric = yaml.safe_load(config.read_text())["setup"]["metric"]["content"]
    params = load_params(config, smoke)
    alphas = [a for a in (float(x) for x in metric["alphas"]) if a in params["grid"]["alphas"]]
    rep_cfg = params.get("report") or {}
    rule, control_rule = rep_cfg.get("rule", "soft"), rep_cfg.get("control_rule", "val_loss")
    if rule not in RULE_LABEL or control_rule not in ("val_loss", "size", "last"):
        raise SystemExit(f"report.rule must be one of {sorted(RULE_LABEL)} and report.control_rule one of val_loss, size, last")
    ref_path = Path(params["baseline"])
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
    entries, histories = [], {}
    for run in grid_runs(params, out, start):
        stem = run["stem"]
        meta = json.loads(stem.with_name(stem.name + ".json").read_text())
        logits = {ck: load_logits(stem.with_name(stem.name + sfx)) for ck, sfx in checkpoint_files(run).items()}
        e = run_entry(run, meta, logits)
        entries.append(e)
        histories[id(e)] = meta["history"]
    baseline = {}
    for backbone in params["inputs"]:
        for scorer, arm in params["start_from"]["arms"].items():
            for a in alphas:
                b = baseline_block(ref, backbone, arm, a)
                if b:
                    baseline.setdefault(backbone, {}).setdefault(scorer, {})[str(a)] = b
    res = {"start": start, "rule": rule, "control_rule": control_rule, "n_runs": len(entries), "runs": entries, "baseline": baseline}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    text = to_markdown(res, params, alphas, str(ref_path))
    (out / "results.md").write_text(text)
    print(text[:4000])
    g = params["grid"]
    for backbone in params["inputs"]:
        sfx = "" if len(params["inputs"]) == 1 else f"_{backbone}"
        for m in METRICS:
            for ck in (rule, "last"):
                weight_figure(res, params, alphas, m, ck, out / "plots" / f"weights_{m}_{ck}{sfx}.png", backbone)
        for s in g["scorers"]:
            for m in g["methods"]:
                for lo in g["losses"]:
                    curves_figure(res, histories, params, alphas, s, m, lo, out / "plots" / "curves" / f"{s}_{m}_{lo}{sfx}.png", backbone)
    print(f"wrote figures to {out / 'plots'}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", choices=["last", "best"], required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    report(args.config, args.out, args.start, args.smoke)


if __name__ == "__main__":
    main()
