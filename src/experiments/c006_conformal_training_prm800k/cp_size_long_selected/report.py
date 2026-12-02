"""Report of cp_size_long_selected (campaign C006, PRM800K): every 300-epoch run beside its 150-epoch counterpart of
cp_size_weight_grid (same configuration, same start) and the cross-entropy baseline, at the selected and at the last
epoch, at each alpha, with intervals from a bootstrap over problems.

Checkpoints of every run (cp_train), as in cp_size_weight_grid: "soft" the epoch with the lowest validation soft set
size of the run's own loss at the two-fold calibrated validation threshold (a control has one per loss,
"soft_<loss>"); "val_loss" the lowest validation cross-entropy; "size" the lowest calibrated validation relative set
size at the run's alpha; "last" the final epoch. The selected checkpoint is params.report.rule for fine-tunes (soft)
and control_rule for controls (val_loss). Every fine-tune is one listed configuration, so there is no choice of
weight here. The 150-epoch counterpart of a run is the run of cp_size_weight_grid with the same scorer, method, loss,
alpha and weight (`counterpart.out`): its point numbers are read from its results.json (`runs`), its intervals are
recomputed from its saved logits on the same resamples, so 300 minus 150 differences are paired.

Inputs
    config.resolved.yaml   metric setup (alphas); params (cp_runs.load_params): the run list (runs.selected_runs),
                           labels, report, start_from (the baseline: the cross-entropy run the fine-tunes start
                           from, read by path), counterpart {out}, problems {emb, splits_file}, bootstrap {n, seed,
                           level, resample_cal}
    <out>/<scorer>/<method>_<loss>/<backbone>_a<alpha>_w<weight>.{json,last.npz,best_val_loss.npz,best_a<alpha>.npz,
    best_val_soft_size_<loss>.npz}, and <out>/<scorer>/control/<backbone>_a<alpha>.*
    <counterpart.out>/results.json and the same files under <counterpart.out> (a missing counterpart gives empty cells)

Outputs
    <out>/results.json   {start, rule, control_rule, n_runs, bootstrap: {settings, note}, counterpart: {out, found,
                          missing}, runs: [entry], baseline: {backbone: {scorer: {alpha: {best, last}}}}, headline:
                          {backbone: {alpha: {scorer: [row]}}}}; entry as in cp_size_weight_grid ({backbone, scorer,
                          method, loss, alpha, weight, epochs, epoch: {checkpoint: epoch}, ck: {checkpoint: {val, test,
                          probe}}, val_soft, convergence: {cls, size}}). A row: {kind (baseline | control | control_soft |
                          fine_tune), method, loss, weight, epoch, epoch_last, val_size, test_size, coverage, coverage_ci,
                          test_size_last, coverage_last, coverage_last_ci, the differences vs_* with vs_*_ci, and short:
                          the same numbers of the 150-epoch counterpart (or None)}
    <out>/results.md     per alpha and scorer: the baseline, then one line per run (300 beside 150); the convergence table
    <out>/plots/curves/<scorer>_a<alpha>.png   two columns: training | validation cross-entropy, training set-size loss
                         | validation soft set size of the run's own loss, validation relative set size | validation
                         top-1; one point per epoch, linear axes; one colour per run, the 150-epoch counterpart thin and
                         dotted in the same colour, the control grey dashed; stars: selected epochs
    <out>/plots/compare_<test_size|coverage>_<selected|last>.png   rows alpha, columns scorer: every run's test number
                         at 150 and at 300 epochs, with the 95% interval of each

Usage
    uv run python -m src.experiments.c006_conformal_training_prm800k.cp_size_long_selected.report --config C --out O [--smoke]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.experiments.c006_conformal_training_prm800k.cp_size_long_selected import bootstrap
from src.experiments.c006_conformal_training_prm800k.cp_size_long_selected.runs import CONTROL, selected_runs, start_stem
from src.utils.cp_ckpt_report import CONV_HEAD, conv_cells, convergence, eval_at, fmt
from src.utils.cp_runs import load_params
from src.utils.cp_sweep import load_logits

RULE_LABEL = {"soft": "lowest validation soft set size", "val_loss": "lowest validation cross-entropy", "size": "lowest validation set size", "last": "last epoch"}
RUN_ID = ("backbone", "scorer", "method", "loss", "alpha", "weight")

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


def run_key(e: dict) -> tuple:
    return tuple(e[k] for k in RUN_ID)


def counterpart_index(results: dict | None) -> dict:
    """{run key: entry} of the 150-epoch results.json (empty without one)."""
    return {} if not results else {run_key(e): e for e in results["runs"]}


def baseline_entry(params: dict, scorer: str, backbone: str, alphas: list[float]) -> tuple[dict | None, dict]:
    """The cross-entropy baseline (the run the fine-tunes start from) at each alpha: {str(alpha): {best, last}}, each
    {epoch, val, test, probe}, and the logits files {best, last}. (None, {}) when its files are missing."""
    stem = start_stem(params, scorer, backbone)
    sfx = params["start_from"]["suffix"]
    files = {"best": stem.with_name(f"{stem.name}.{sfx['best']}.npz"), "last": stem.with_name(f"{stem.name}.{sfx['last']}.npz")}
    meta_path = stem.with_name(stem.name + ".json")
    if not meta_path.exists() or not all(f.exists() for f in files.values()):
        print(f"baseline of {scorer}: missing {meta_path} or its logits; no baseline rows")
        return None, {}
    meta = json.loads(meta_path.read_text())
    epoch = {"best": meta[sfx["best"]]["epoch"] + 1 if sfx["best"] in meta else None, "last": meta["last_epoch"] + 1}
    logits = {ck: load_logits(f) for ck, f in files.items()}
    return {str(a): {ck: {"epoch": epoch[ck], **eval_at(logits[ck], a)} for ck in files} for a in alphas}, files


def _diff(x, y):
    return None if x is None or y is None else x - y


def at(e: dict | None, ck: str) -> dict:
    """{epoch, val_size, test_size, coverage} of one checkpoint of an entry (Nones when absent)."""
    if e is None or ck not in e["ck"]:
        return {"epoch": None, "val_size": None, "test_size": None, "coverage": None}
    c = e["ck"][ck]
    return {"epoch": e["epoch"].get(ck), "val_size": c["val"]["size_rel"], "test_size": c["test"]["size_rel"], "coverage": c["test"]["coverage"]}


def headline_rows(entries: list[dict], ctrl: dict, base: dict | None, short: dict, rule: str, control_rule: str, losses: list[str],
                  boot=None, level: float = 0.95) -> list[dict]:
    """The lines of the table of one alpha and scorer as numbers. short: {id(entry): its 150-epoch entry or None}.
    boot(obj, ck) returns the bootstrap samples {coverage, size_rel} of a checkpoint (obj: an entry of either length, or
    "base") or None; with it, coverages and differences get intervals (`*_ci`); the differences are paired."""
    def bs(obj, ck):
        return boot(obj, ck) if boot and obj is not None else None

    def cov_ci(obj, ck):
        x = bs(obj, ck)
        return None if x is None else bootstrap.interval(x["coverage"], level)

    def diff_ci(o1, c1, o2, c2):
        x, y = bs(o1, c1), bs(o2, c2)
        return None if x is None or y is None else bootstrap.interval(x["size_rel"] - y["size_rel"], level)

    def side(e, ck, ck_last="last"):
        """The numbers of one run (either length) at a selected checkpoint and at its last epoch."""
        if e is None:
            return None
        s, l = at(e, ck), at(e, ck_last)
        return {"epoch": s["epoch"], "epoch_last": l["epoch"], "val_size": s["val_size"], "val_size_last": l["val_size"],
                "test_size": s["test_size"], "coverage": s["coverage"], "coverage_ci": cov_ci(e, ck) if ck in e["ck"] else None,
                "test_size_last": l["test_size"], "coverage_last": l["coverage"], "coverage_last_ci": cov_ci(e, ck_last) if ck_last in e["ck"] else None}

    def versus_short(row, e, ck, ck_last="last"):
        sh = short.get(id(e))
        row["short"] = side(sh, ck, ck_last)
        ok = sh is not None
        row["vs_short"] = _diff(row["test_size"], row["short"]["test_size"]) if ok else None
        row["vs_short_ci"] = diff_ci(e, ck, sh, ck) if ok and ck in sh["ck"] else None
        row["vs_short_last"] = _diff(row["test_size_last"], row["short"]["test_size_last"]) if ok and ck_last else None
        row["vs_short_last_ci"] = diff_ci(e, ck_last, sh, ck_last) if ok and ck_last and ck_last in sh["ck"] else None
        return row

    bt = (lambda ck: None) if not base else (lambda ck: base[ck]["test"]["size_rel"])
    rows = []
    if base:
        rows.append({"kind": "baseline", "epoch": base["best"]["epoch"], "epoch_last": base["last"]["epoch"], "val_size": base["best"]["val"]["size_rel"],
                     "test_size": bt("best"), "test_size_last": bt("last"),
                     "coverage": base["best"]["test"]["coverage"], "coverage_ci": cov_ci("base", "best"),
                     "coverage_last": base["last"]["test"]["coverage"], "coverage_last_ci": cov_ci("base", "last")})
    ch = ck_of(ctrl, control_rule)
    row = {"kind": "control", "rule": control_rule, "method": CONTROL, "loss": None, "weight": None, **side(ctrl, ch),
           "vs_base": _diff(at(ctrl, ch)["test_size"], bt("best")), "vs_base_last": _diff(at(ctrl, "last")["test_size"], bt("last"))}
    rows.append(versus_short(row, ctrl, ch))
    for lo in losses:
        cl = ck_of(ctrl, rule, lo)
        if cl not in ctrl["ck"]:
            continue
        row = {"kind": "control_soft", "method": CONTROL, "loss": lo, "weight": None, **{k: v for k, v in side(ctrl, cl).items() if not k.endswith("_last")},
               "vs_base": _diff(at(ctrl, cl)["test_size"], bt("best"))}
        versus_short(row, ctrl, cl, None)
        if row["short"]:
            row["short"] = {k: v for k, v in row["short"].items() if not k.endswith("_last")}
        rows.append({k: v for k, v in row.items() if not k.startswith("vs_short_last")})
    for e in entries:
        cl = ck_of(ctrl, rule, e["loss"])
        t, tl = at(e, rule)["test_size"], at(e, "last")["test_size"]
        row = {"kind": "fine_tune", "method": e["method"], "loss": e["loss"], "weight": e["weight"], "weight_last": e["weight"], **side(e, rule),
               "vs_like": _diff(t, at(ctrl, cl)["test_size"]), "vs_like_ci": diff_ci(e, rule, ctrl, cl) if cl in ctrl["ck"] else None,
               "vs_control": _diff(t, at(ctrl, ch)["test_size"]), "vs_control_ci": diff_ci(e, rule, ctrl, ch),
               "vs_control_last": _diff(tl, at(ctrl, "last")["test_size"]), "vs_control_last_ci": diff_ci(e, "last", ctrl, "last"),
               "vs_base": _diff(t, bt("best")), "vs_base_last": _diff(tl, bt("last"))}
        rows.append(versus_short(row, e, rule))
    return rows


# ---------------------------------------------------------------- markdown


def _s(v) -> str:
    return "" if v is None else f"{v:+.3f}"


def _ci(ci, signed: bool = False) -> str:
    if ci is None:
        return ""
    f = "{:+.3f}" if signed else "{:.3f}"
    return f" [{f.format(ci[0])}, {f.format(ci[1])}]"


def _pair(a, b, f=fmt) -> str:
    return f"{'–' if a is None else f(a)} / {'–' if b is None else f(b)}"


TABLE_HEAD = ("| Run | Weight | Epoch, 150 / 300 | Val rel. size, 150 / 300 | Test rel. size, 150 | Test rel. size, 300 | 300 − 150 [95% CI] "
              "| 300 vs control [95% CI] | 300 vs like-for-like control [95% CI] | 300 vs baseline | Test coverage, 150 [95% CI] | Test coverage, 300 [95% CI] "
              "| Last epoch: test rel. size, 150 | Last epoch: test rel. size, 300 | Last epoch: 300 − 150 [95% CI] | Last epoch: test coverage, 150 [95% CI] "
              "| Last epoch: test coverage, 300 [95% CI] |\n" + "| --- " * 17 + "|\n")


def table_markdown(rows: list[dict], labels: dict, control_rule: str) -> str:
    out = []
    for r in rows:
        if r["kind"] == "baseline":
            continue
        sh = r.get("short") or {}
        g = sh.get
        if r["kind"] == "control":
            name, w = f"cross-entropy continued (control), {RULE_LABEL[control_rule]}", ""
        elif r["kind"] == "control_soft":
            name, w = f"control at the epoch of lowest validation soft size, {labels['losses'][r['loss']]}", ""
        else:
            name, w = f"{labels['methods'][r['method']]}, {labels['losses'][r['loss']]}", f"{r['weight']:g}"
        last = r["kind"] != "control_soft"
        cells = [name, w, _pair(g("epoch"), r["epoch"], str), _pair(g("val_size"), r["val_size"]), fmt(g("test_size")), fmt(r["test_size"]),
                 f"{_s(r.get('vs_short'))}{_ci(r.get('vs_short_ci'), True)}",
                 f"{_s(r.get('vs_control'))}{_ci(r.get('vs_control_ci'), True)}", f"{_s(r.get('vs_like'))}{_ci(r.get('vs_like_ci'), True)}", _s(r.get("vs_base")),
                 f"{fmt(g('coverage'))}{_ci(g('coverage_ci'))}", f"{fmt(r['coverage'])}{_ci(r.get('coverage_ci'))}",
                 fmt(g("test_size_last")) if last else "", fmt(r.get("test_size_last")) if last else "",
                 f"{_s(r.get('vs_short_last'))}{_ci(r.get('vs_short_last_ci'), True)}" if last else "",
                 f"{fmt(g('coverage_last'))}{_ci(g('coverage_last_ci'))}" if last else "",
                 f"{fmt(r.get('coverage_last'))}{_ci(r.get('coverage_last_ci'))}" if last else ""]
        out.append("| " + " | ".join(cells) + " |")
    return TABLE_HEAD + "\n".join(out) + "\n"


def baseline_line(rows: list[dict]) -> str:
    b = next((r for r in rows if r["kind"] == "baseline"), None)
    if b is None:
        return "Cross-entropy baseline: not available.\n"
    return (f"Cross-entropy baseline (the start of every run, cp_ce_converged): at its epoch of lowest validation cross-entropy ({b['epoch']}), validation relative set "
            f"size {fmt(b['val_size'])}, test relative set size {fmt(b['test_size'])}, test coverage {fmt(b['coverage'])}{_ci(b['coverage_ci'])}; at its last epoch "
            f"({b['epoch_last']}), test relative set size {fmt(b['test_size_last'])}, test coverage {fmt(b['coverage_last'])}{_ci(b['coverage_last_ci'])}.\n")


def convergence_markdown(entries: list[dict], short: dict, labels: dict) -> str:
    head = (f"| Scorer | α | Run | Weight | Epochs | Cls: {CONV_HEAD.replace(' | ', ' | Cls: ')} | Size: {CONV_HEAD.replace(' | ', ' | Size: ')} "
            "| 150-epoch run converged (cls / size) |\n" + "| --- " * 16 + "|\n")
    rows = []
    for e in entries:
        arm = "cross-entropy continued (control)" if e["method"] == CONTROL else f"{labels['methods'][e['method']]}, {labels['losses'][e['loss']]}"
        w = "" if e["weight"] is None else f"{e['weight']:g}"
        sh = short.get(id(e))
        if sh is None:
            prev = ""
        else:
            c = sh["convergence"]
            prev = " / ".join("yes" if x and x["converged"] else ("–" if x is None else "no") for x in (c["cls"], c["size"]))
        rows.append(f"| {labels['scorers'][e['scorer']]} | {e['alpha']} | {arm} | {w} | {e['epochs']} | {conv_cells(e['convergence']['cls'])} "
                    f"| {conv_cells(e['convergence']['size'])} | {prev} |")
    return head + "\n".join(rows) + "\n"


def to_markdown(res: dict, params: dict, alphas: list[float], short: dict) -> str:
    labels, sel = params["labels"], params["selected"]
    base = params["base"]
    n_ft = sum(e["method"] != CONTROL for e in res["runs"])
    cp = res["counterpart"]
    text = ["# cp_size_long_selected on PRM800K: 300-epoch set-size stage of selected configurations\n",
            f"Every run starts from the epoch of lowest validation cross-entropy of the cross-entropy run of the same scorer (cp_ce_converged, the start of "
            f"cp_size_weight_grid/from_best) and trains for {res['runs'][0]['epochs']} epochs (cp_size_weight_grid: 150) with a fresh AdamW state "
            f"({base['warmup_epochs']} warm-up epochs), step decay ×{base['lr_gamma']:g} after epochs {', '.join(str(m) for m in base['lr_milestones'])}, seed 0, batch "
            f"{base['batch_size']}, on all training traces. Everything else is that of the 150-epoch runs. {n_ft} fine-tunes, one per configuration already selected in "
            f"cp_size_weight_grid (scorer, threshold method, loss, α, weight), and one control (cross-entropy continued) per scorer and α. Epochs count from 1 from the start "
            "of the fine-tune. Test: threshold calibrated on the calibration split, evaluated on the test split.\n",
            f"**Selection** (as in cp_size_weight_grid). A fine-tune's selected epoch has the {RULE_LABEL[res['rule']]} of its own loss at the two-fold calibrated validation "
            f"threshold at its α; the control's has the {RULE_LABEL[res['control_rule']]}, and the control at each loss's lowest validation soft size is the like-for-like "
            "control. *150* is the run of cp_size_weight_grid/from_best with the same configuration, at its own selected and last epochs; *300* this run. Differences are "
            "test relative set size minus that of the comparison (negative: smaller sets).\n",
            f"**Intervals.** Bootstrap over problems: {res['bootstrap']['note']}. Coverage intervals are {100 * res['bootstrap']['level']:g}% percentile intervals; "
            "differences (300 − 150, and against the controls) are paired on the same resampled problems. Differences against the baseline have no interval. "
            f"150-epoch counterparts found: {len(cp['found'])} of {len(res['runs'])} (`{cp['out']}`).\n"]
    for backbone in dict.fromkeys(e["backbone"] for e in res["runs"]):
        for a in alphas:
            for scorer in sel["scorers"]:
                rows = res["headline"].get(backbone, {}).get(str(a), {}).get(scorer)
                if not rows:
                    continue
                title = f"α = {a} (target coverage {round(1 - a, 6):g}), {labels['scorers'][scorer]}, {backbone}"
                text.append(f"## {title}\n\n{baseline_line(rows)}\n" + table_markdown(rows, labels, res["control_rule"]))
    flagged = [e for e in res["runs"] if not e["convergence"]["cls"]["converged"] or (e["convergence"]["size"] and not e["convergence"]["size"]["converged"])]
    text.append(f"## Convergence\n\n{len(flagged)} of {len(res['runs'])} runs have a training loss that does not meet the 1% rule (relative change of the mean of the last 10% "
                "of epochs against the 10% before); the absolute change is given beside it, since a loss near zero can fail the relative rule on noise alone. The last column "
                "gives the same flag for the 150-epoch counterpart.\n\n" + convergence_markdown(res["runs"], short, labels))
    figs = [f"- `plots/compare_{m}_{ck}.png`" for m in COMPARE for ck in ("selected", "last")]
    figs += [f"- `plots/curves/{s}_a{a}.png`" for s in sel["scorers"] for a in alphas]
    text.append("## Figures\n\n" + "\n".join(figs) + "\n")
    return "\n".join(text)


# ---------------------------------------------------------------- figures


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


COMPARE = {"test_size": ("test_size", "test relative set size"), "coverage": ("coverage", "test coverage")}
LONG, SHORT_C = "#257de0", "#8a8a8a"


def row_label(r: dict, labels: dict) -> str:
    if r["kind"] == "control":
        return "control"
    return f"{labels['methods'][r['method']]}, {labels['losses'][r['loss']]}, w {r['weight']:g}"


def compare_figure(res: dict, params: dict, alphas: list[float], metric: str, which: str, out: Path, backbone: str) -> None:
    """Rows alpha, columns scorer: every run's test number at 150 (grey) and 300 epochs (blue), with 95% intervals."""
    plt = _plt()
    from src.utils.cp_plots import MUTED, TEXT, style

    labels, scorers = params["labels"], params["selected"]["scorers"]
    key, mlabel = COMPARE[metric]
    k = key if which == "selected" else f"{key}_last"
    fig, axes = plt.subplots(len(alphas), len(scorers), figsize=(6.8 * len(scorers), 2.6 * len(alphas) + 1.0), squeeze=False)
    for i, a in enumerate(alphas):
        for j, scorer in enumerate(scorers):
            ax = axes[i, j]
            rows = [r for r in res["headline"].get(backbone, {}).get(str(a), {}).get(scorer, []) if r["kind"] in ("control", "fine_tune")]
            if not rows:
                ax.axis("off")
                continue
            ys = np.arange(len(rows))[::-1]
            for y, r in zip(ys, rows):
                for side, color, dy, lab in ((r.get("short"), SHORT_C, 0.15, "150 epochs"), (r, LONG, -0.15, "300 epochs")):
                    if not side or side.get(k) is None:
                        continue
                    ci = side.get("coverage_ci" if which == "selected" else "coverage_last_ci") if metric == "coverage" else None
                    if ci:
                        ax.plot(ci, [y + dy] * 2, color=color, lw=1.6)
                    ax.plot(side[k], y + dy, "o", color=color, ms=6, mec="white", mew=0.8, label=lab)
            base = next((r for r in res["headline"][backbone][str(a)][scorer] if r["kind"] == "baseline"), None)
            if base is not None:
                ax.axvline(base[key if which == "selected" else f"{key}_last"], color=TEXT, lw=1, ls=":", label="cross-entropy baseline")
            if metric == "coverage":
                ax.axvline(1 - a, color="#c0392b", lw=1, ls="--", label="target coverage 1 − α")
            ax.set_yticks(ys, [row_label(r, labels) for r in rows], fontsize=8.5)
            style(ax, f"{labels['scorers'][scorer]}, α = {a}")
            ax.set_xlabel(mlabel, color=MUTED, fontsize=9)
    handles = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = ["150 epochs", "300 epochs", "cross-entropy baseline", "target coverage 1 − α"]
    handles = {k: handles[k] for k in order if k in handles}
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=4, frameon=False, fontsize=9)
    ck_text = "the selected epoch (control: lowest validation cross-entropy)" if which == "selected" else "the last epoch"
    fig.suptitle(f"{backbone}: {mlabel} at {ck_text},\n150-epoch run (cp_size_weight_grid) against 300-epoch run" + (", 95% intervals over problems" if metric == "coverage" else ""),
                 fontsize=11, x=0.01, ha="left", color=TEXT)
    total = 2.6 * len(alphas) + 1.0
    fig.tight_layout(rect=(0, 0.45 / total, 1, 1 - 0.6 / total))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def curves_figure(res: dict, histories: dict, short_hist: dict, params: dict, scorer: str, alpha: float, out: Path, backbone: str) -> None:
    """Two columns, three rows: training | validation cross-entropy; training set-size loss | validation soft set size
    of each run's own loss; validation relative set size | validation top-1. One point per epoch, linear axes."""
    plt = _plt()
    from matplotlib.lines import Line2D

    from src.utils.cp_plots import COLORS, MUTED, TEXT, style

    labels, rule = params["labels"], res["rule"]
    mine = [e for e in res["runs"] if e["backbone"] == backbone and e["alpha"] == alpha and e["scorer"] == scorer]
    ctrl = next((e for e in mine if e["method"] == CONTROL), None)
    ft = [e for e in mine if e["method"] != CONTROL]
    extra = ["#6c5ce7", "#d63031", "#00838f", "#8d6e63"]   # beyond the four fixed arm colours (never cycled)
    colors = {id(e): (COLORS + extra)[i] for i, e in enumerate(ft)}
    panels = [("cls", "training cross-entropy"), ("val_loss", "validation cross-entropy"), ("size", "training set-size loss"),
              ("soft", "validation soft set size, own loss (two-fold calibrated threshold)"), ("val_size_rel", "validation relative set size"), ("val_top1", "validation top-1")]
    fig, axes = plt.subplots(3, 2, figsize=(13, 10.5), squeeze=False)
    lines = []
    if ctrl is not None:
        lines.append((ctrl, "#8a8a8a", "cross-entropy continued (control)"))
    lines += [(e, colors[id(e)], f"{labels['methods'][e['method']]}, {labels['losses'][e['loss']]}, w {e['weight']:g}") for e in ft]
    for ax, (key, plabel) in zip(axes.flat, panels):
        for e, c, lab in lines:
            is_ctrl = e["method"] == CONTROL
            if key == "size" and is_ctrl:
                continue
            soft_losses = sorted({x["loss"] for x in ft}) if is_ctrl else [e["loss"]]
            keys = [f"val_soft_size_{lo}" for lo in soft_losses] if key == "soft" else [key]
            for kk in keys:
                for hist, long_run in ((histories.get(id(e)), True), (short_hist.get(id(e)), False)):
                    if not hist or kk not in hist[0]:
                        continue
                    y = [r[kk] for r in hist]
                    ls = (0, (4, 3)) if is_ctrl else "-"
                    ax.plot(np.arange(1, len(y) + 1), y, color=c, lw=1.2 if long_run else 0.9, ls=ls if long_run else ":", alpha=1.0 if long_run else 0.8,
                            label=lab if long_run and kk == keys[0] else None, zorder=3 if long_run else 2)
                    if long_run and kk.startswith("val_soft_size_"):
                        sel = "soft" if not is_ctrl else f"soft_{kk[len('val_soft_size_'):]}"
                        if sel in e["epoch"]:
                            b = e["epoch"][sel]
                            ax.plot(b, y[b - 1], "*", color=c, ms=10, mec="white", mew=0.8, zorder=5)
        style(ax, f"α = {alpha}: {plabel}")
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_xlabel("epoch of the fine-tune", color=MUTED, fontsize=9)
    handles = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    handles["150-epoch run of the same configuration (dotted)"] = Line2D([], [], color=MUTED, ls=":", lw=0.9)
    handles[f"selected epoch ({RULE_LABEL[rule]})"] = Line2D([], [], ls="", marker="*", ms=10, color=MUTED)
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=3, frameon=False, fontsize=9)
    n_leg_rows = (len(handles) + 2) // 3
    fig.suptitle(f"{labels['scorers'][scorer]}, α = {alpha}; {backbone}. One point per epoch: 300-epoch runs solid (control dashed), "
                 "their 150-epoch counterparts dotted in the same colour.", fontsize=11, x=0.01, ha="left", color=TEXT)
    total = 10.5
    fig.tight_layout(rect=(0, (0.25 * n_leg_rows + 0.1) / total, 1, 1 - 0.45 / total))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- I/O


def report(config: Path, out: Path, smoke: bool = False) -> dict:
    metric = yaml.safe_load(config.read_text())["setup"]["metric"]["content"]
    params = load_params(config, smoke)
    sel = params["selected"]
    alphas = [a for a in (float(x) for x in metric["alphas"]) if a in sel["alphas"]]
    rep_cfg = params.get("report") or {}
    rule, control_rule = rep_cfg.get("rule", "soft"), rep_cfg.get("control_rule", "val_loss")
    if rule not in RULE_LABEL or control_rule not in ("val_loss", "size", "last"):
        raise SystemExit(f"report.rule must be one of {sorted(RULE_LABEL)} and report.control_rule one of val_loss, size, last")
    cp_out = Path(params["counterpart"]["out"])
    cp_res_path = cp_out / "results.json"
    cp_res = json.loads(cp_res_path.read_text()) if cp_res_path.exists() else None
    if cp_res is None:
        print(f"no 150-epoch results at {cp_res_path}: the 150 columns stay empty")
    cp_index = counterpart_index(cp_res)

    entries, histories, files, short, short_hist = [], {}, {}, {}, {}
    found, missing = [], []
    for run in selected_runs(params, out):
        stem = run["stem"]
        meta = json.loads(stem.with_name(stem.name + ".json").read_text())
        sfx = checkpoint_files(run)
        paths = {ck: stem.with_name(stem.name + s) for ck, s in sfx.items()}
        e = run_entry(run, meta, {ck: load_logits(p) for ck, p in paths.items()})
        entries.append(e)
        histories[id(e)] = meta["history"]
        files[id(e)] = paths
        sh = cp_index.get(run_key(e))
        cstem = cp_out / stem.relative_to(out)
        if sh is not None:
            found.append(list(run_key(e)))
            short[id(e)] = sh
            files[id(sh)] = {ck: cstem.with_name(cstem.name + s) for ck, s in sfx.items()}
            cmeta = cstem.with_name(cstem.name + ".json")
            short_hist[id(e)] = json.loads(cmeta.read_text())["history"] if cmeta.exists() else None
        else:
            missing.append(list(run_key(e)))
    print(f"evaluated {len(entries)} runs; 150-epoch counterparts: {len(found)} found, {len(missing)} missing")

    bcfg = params["bootstrap"]
    problems = bootstrap.split_problems(Path(params["problems"]["emb"]), Path(params["problems"]["splits_file"]))
    rs = bootstrap.Resamples.build(problems, n=bcfg["n"], seed=bcfg["seed"], resample_cal=bcfg["resample_cal"])
    cache: dict = {}

    res = {"start": params["start"], "rule": rule, "control_rule": control_rule, "n_runs": len(entries),
           "bootstrap": {**bcfg, "note": bootstrap.n_resamples_note(rs, problems)},
           "counterpart": {"out": str(cp_out), "found": found, "missing": missing},
           "runs": entries, "baseline": {}, "headline": {}}
    for backbone in params["inputs"]:
        for scorer in sel["scorers"]:
            base_all, base_files = baseline_entry(params, scorer, backbone, alphas)
            if base_all:
                res["baseline"].setdefault(backbone, {})[scorer] = base_all
                cpb = ((cp_res or {}).get("baseline") or {}).get(backbone, {}).get(scorer)
                if cpb:   # the same checkpoint as the baseline of cp_size_weight_grid: the numbers must agree
                    bad = [a for a in base_all if a in cpb and abs(base_all[a]["best"]["test"]["size_rel"] - cpb[a]["best"]["test"]["size_rel"]) > 1e-9]
                    print(f"baseline of {scorer}: " + ("equals that of the 150-epoch results" if not bad else f"DIFFERS from the 150-epoch results at alpha {bad}"))
            for a in alphas:
                mine = [e for e in entries if e["backbone"] == backbone and e["alpha"] == a and e["scorer"] == scorer]
                if not mine:
                    continue

                def boot(obj, ck, a=a, base_files=base_files):
                    path = base_files.get(ck) if isinstance(obj, str) else files[id(obj)].get(ck)
                    if path is None or not Path(path).exists():
                        return None
                    key = (str(path), a)
                    if key not in cache:
                        cache[key] = bootstrap.samples(rs, load_logits(path), a)
                    return cache[key]

                ctrl = next(e for e in mine if e["method"] == CONTROL)
                ft = [e for e in mine if e["method"] != CONTROL]
                ft.sort(key=lambda e: (sel["methods"].index(e["method"]), e["loss"]))
                used = [lo for lo in sel["control_losses"] if any(e["loss"] == lo for e in ft)]
                base = (base_all or {}).get(str(a))
                rows = headline_rows(ft, ctrl, base, short, rule, control_rule, used, boot=boot, level=bcfg["level"])
                res["headline"].setdefault(backbone, {}).setdefault(str(a), {})[scorer] = rows
    print(f"bootstrapped {len(cache)} checkpoints")
    (out / "results.json").write_text(json.dumps(res, indent=1))
    text = to_markdown(res, params, alphas, short)
    (out / "results.md").write_text(text)
    print(text[:4000])
    for backbone in params["inputs"]:
        sfx = "" if len(params["inputs"]) == 1 else f"_{backbone}"
        for m in COMPARE:
            for which in ("selected", "last"):
                compare_figure(res, params, alphas, m, which, out / "plots" / f"compare_{m}_{which}{sfx}.png", backbone)
        for s in sel["scorers"]:
            for a in alphas:
                curves_figure(res, histories, short_hist, params, s, a, out / "plots" / "curves" / f"{s}_a{a}{sfx}.png", backbone)
    print(f"wrote figures to {out / 'plots'}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    report(args.config, args.out, args.smoke)


if __name__ == "__main__":
    main()
