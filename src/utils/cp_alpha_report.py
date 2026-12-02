"""Final evaluation of the arms of a cp_runs experiment where every arm is trained, selected and evaluated at its own alpha.

Inputs
    config.resolved.yaml (metric setup; params read with cp_runs.load_params):
        params.inputs      {backbone: {...}}
        params.arms        {arm: {fixed: {alpha: <float>, ...}, grid: {...} or absent}}
        params.labels      {arm: "<plain description of the arm>"}   (falls back to the arm name)
        params.seeds       seeds of the final runs
        params.reference   {results: <results.json of another experiment>, arms: [names], logits: <optional pattern>,
                           seeds: <optional list>}. The numbers of each reference arm sit at
                           results[backbone]["arms"][name][str(alpha)]; differences are taken against the first
                           name. `logits` is the path of the first reference arm's final logits with `{backbone}`
                           and `{seed}` placeholders (an .npz read by cp_sweep.load_logits), over `seeds` (default
                           params.seeds); without it the reference has no hit rates or soft sizes
    <out>/<arm>/best.json, <out>/<arm>/final/<backbone>_seed<s>.{json,npz}, <out>/<arm>/sweep/<tag>.steps.jsonl

Outputs
    <out>/results.json   {backbone: {"by_alpha": {str(alpha): {"reference": {name: {"eval", "probe"}},
                          "arms": {arm: {label, alpha, selected, sweep_epoch, n_runs, eval, probe, diff_size_rel,
                          threshold, sensitivity}}}}}}
                            eval           cp_report.evaluate_arm at this alpha, mean and sd over seeds
                            probe          test split, at the calibrated threshold q: hit rates top1/3/5/8 of the true
                                           step and the two soft set sizes (soft_old, soft_log), mean and sd over seeds
                            diff_size_rel  test relative set size minus that of the first reference arm, same alpha
    <out>/results.md     one section per alpha, ascending: headline table, threshold table, sensitivity
    <out>/plots/summary.png      relative set size, coverage, top-1 and top-5 per arm, grouped by alpha
    <out>/plots/sweep.png        best validation relative set size against the swept weight, one panel per arm
    <out>/plots/run_<arm>.png    the selected sweep run of each arm (cp_step_plots.run_figure)
    (with more than one backbone, figure names end in _<backbone>)

Usage
    uv run python -m src.utils.cp_alpha_report --config C --out O --arms a,b,c [--smoke]
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
import yaml
from scipy.special import expit

from src.utils import cp_eval
from src.utils.cp_report import aggregate, evaluate_arm
from src.utils.cp_runs import load_params
from src.utils.cp_runs_report import sensitivity, threshold_check
from src.utils.cp_sweep import load_logits

DIFF_BAR = 0.02                  # the campaign's bar on the difference in test relative set size
KS = (1, 3, 5, 8)
TAU_OLD, TAU_LOG = 0.05, 0.5

# ---------------------------------------------------------------- pure helpers


def hit_rates(pi: list[np.ndarray], y: np.ndarray, ks=KS) -> dict:
    """Share of traces whose true step is among the k highest-probability steps (ties count in its favour)."""
    rank = np.array([(p > p[t]).sum() for p, t in zip(pi, y)])
    return {f"top{k}": float((rank < k).mean()) for k in ks}


def soft_size_old(pi: np.ndarray, q: float, tau: float = TAU_OLD) -> float:
    """Soft relative set size of one trace as the old loss sees it: mean of sigmoid((q - (1 - pi)) / tau)."""
    return float(expit((q - 1 + pi) / tau).mean())


def soft_size_log(pi: np.ndarray, q: float, tau: float = TAU_LOG) -> float:
    """The same set {pi >= 1 - q} on log-probabilities: mean of sigmoid((log pi - log(1 - q)) / tau)."""
    if not q < 1:                              # q = 1 or +inf: every step is in the set
        return 1.0
    with np.errstate(divide="ignore"):
        return float(expit((np.log(pi) - np.log(1 - q)) / tau).mean())


def probe(pi: list[np.ndarray], y: np.ndarray, q: float) -> dict:
    """Hit rates and both soft set sizes (mean over steps, then traces) at the calibrated threshold q."""
    return {
        **hit_rates(pi, y),
        "soft_old": float(np.mean([soft_size_old(p, q) for p in pi])),
        "soft_log": float(np.mean([soft_size_log(p, q) for p in pi])),
    }


def evaluate_seed(logits: dict, alpha: float) -> tuple[dict, dict]:
    """One seed's final logits {split: {logits, y}}: evaluate_arm at alpha (only that alpha) and the test probe."""
    pi = {s: [cp_eval.softmax(l) for l in d["logits"]] for s, d in logits.items()}
    y = {s: d["y"] for s, d in logits.items()}
    ev = evaluate_arm({s: [cp_eval.hps(p) for p in ps] for s, ps in pi.items()}, y, [alpha])[str(alpha)]
    return ev, probe(pi["test"], y["test"], ev["test"]["q"])


def arm_row(label: str, alpha: float, best: dict, grid_keys: list[str], evals: list[dict], probes: list[dict],
            checks: list[dict], ref_eval: dict | None) -> dict:
    """The results.json entry of one arm on one backbone, from its per-seed evaluations at its own alpha."""
    ev = aggregate(evals)
    ref_size = ref_eval["test"]["size_rel"]["mean"] if ref_eval else None
    return {
        "label": label,
        "alpha": alpha,
        "selected": {k: best["hp"][k] for k in grid_keys},
        "sweep_epoch": best["table"][0]["best_epoch"],
        "n_runs": best["n_runs"],
        "eval": ev,
        "probe": aggregate(probes),
        "diff_size_rel": None if ref_size is None else ev["test"]["size_rel"]["mean"] - ref_size,
        "threshold": checks,
        "sensitivity": sensitivity(best["table"], grid_keys),
    }


# ---------------------------------------------------------------- markdown


def cell(d: dict | None, digits: int = 3) -> str:
    """mean, with ± sd when the sd is not zero (one seed has none)."""
    if d is None:
        return ""
    return f"{d['mean']:.{digits}f}" + (f" ± {d['sd']:.{digits}f}" if d["sd"] > 0 else "")


def table_markdown(block: dict) -> str:
    """Headline table of one alpha: the reference rows first, then one row per arm."""
    head = ("| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 "
            f"| Soft size, old loss (τ {TAU_OLD}) | Soft size, log-probability (τ {TAU_LOG}) | External (recal.) coverage | External rel. size |\n")
    head += "| --- " * 14 + "|\n"
    rows = []

    def row(name, selected, ev, pr, diff):
        t, e = ev["test"], ev["external_recal"]
        pr = pr or {}
        rows.append(f"| {name} | {selected} | {cell(t['coverage'])} | {cell(t['size_rel'])} | {diff} | {cell(t['size'], 2)} | {cell(t['top1'])} "
                    f"| {cell(pr.get('top3'))} | {cell(pr.get('top5'))} | {cell(pr.get('top8'))} | {cell(pr.get('soft_old'))} | {cell(pr.get('soft_log'))} "
                    f"| {cell(e['coverage'])} | {cell(e['size_rel'])} |")

    for i, (name, r) in enumerate(block["reference"].items()):
        row(f"reference: {name}", "", r["eval"], r["probe"], "0 (difference taken against this row)" if i == 0 else "")
    for a in block["arms"].values():
        sel = ", ".join(f"{k} {v}" for k, v in a["selected"].items())
        diff = "" if a["diff_size_rel"] is None else f"{a['diff_size_rel']:+.3f}"
        row(a["label"], sel, a["eval"], a["probe"], diff)
    return head + "\n".join(rows) + "\n"


def threshold_markdown(block: dict) -> str:
    fmt = lambda v: "" if v is None else f"{v:.3f}"
    head = "| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |\n| --- | --- | --- | --- | --- | --- |\n"
    rows = [f"| {a['label']} | {c['seed']} | {c['best_epoch']} | {fmt(c['q_train'])} | {fmt(c['q_exact'])} | {fmt(c['gap'])} |"
            for a in block["arms"].values() for c in a["threshold"]]
    return head + "\n".join(rows) + "\n"


def sensitivity_markdown(block: dict) -> str:
    lines = []
    for a in block["arms"].values():
        if a["sensitivity"]:
            parts = "; ".join(f"{k}: " + ", ".join(f"{v} → {s:.3f}" for v, s in vals.items()) for k, vals in a["sensitivity"].items())
            lines.append(f"- **{a['label']}** ({a['n_runs']} runs): {parts}")
        else:
            lines.append(f"- **{a['label']}**: no grid, one run")
    return "\n".join(lines) + "\n"


def to_markdown(results: dict, n_seeds: int) -> str:
    seeds = f"{n_seeds} seed" + ("" if n_seeds == 1 else "s")
    text = [f"The campaign's bar on the difference in test relative set size to the cross-entropy reference at the same α is {DIFF_BAR}; "
            f"every arm has {seeds} (± is the standard deviation over seeds, left out when it is zero).\n"]
    for backbone, b in results.items():
        for alpha in sorted(b["by_alpha"], key=float):
            block = b["by_alpha"][alpha]
            text.append(
                f"## α = {alpha}, target coverage {round(1 - float(alpha), 6):g}, {backbone}\n\n"
                "Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). "
                "Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.\n\n"
                + table_markdown(block)
                + "\nThreshold at the selected epoch of each final seed (evaluation discards it and recalibrates):\n\n" + threshold_markdown(block)
                + "\nBest validation relative set size at this α per swept value, over the other settings:\n\n" + sensitivity_markdown(block)
            )
    return "\n".join(text)


# ---------------------------------------------------------------- figures


def fig_path(plots: Path, stem: str, backbone: str, n_backbones: int) -> Path:
    return plots / (f"{stem}.png" if n_backbones == 1 else f"{stem}_{backbone}.png")


def summary_figure(block_by_alpha: dict, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.utils.cp_plots import COLORS, MUTED, TEXT, style

    panels = [("size_rel", "Test relative set size"), ("coverage", "Test coverage (dashes: target 1 − α)"),
              ("top1", "Top-1: true step scored highest"), ("top5", "Top-5: true step among the 5 highest")]
    xs, labels, groups = [], [], []                  # x position of every arm, its label, and (alpha, x range)
    x = 0
    for alpha in sorted(block_by_alpha, key=float):
        arms = list(block_by_alpha[alpha]["arms"].values())
        if not arms:
            continue
        start = x
        for pos, a in enumerate(arms):
            xs.append((alpha, a, x, pos))
            labels.append(textwrap.fill(a["label"], 22))
            x += 1
        groups.append((alpha, start - 0.45, x - 0.55))
        x += 0.8
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (key, ptitle) in zip(axes.flat, panels):
        for alpha, a, xi, pos in xs:
            d = a["probe"][key] if key == "top5" else a["eval"]["test"][key]
            ax.bar(xi, d["mean"], yerr=d["sd"] or None, width=0.7, color=COLORS[pos % 4], alpha=0.85)
        for alpha, lo, hi in groups:
            ref = next(iter(block_by_alpha[alpha]["reference"].values()), None)
            if key == "coverage":
                ax.hlines(1 - float(alpha), lo, hi, color=TEXT, lw=1.5, ls="--")
            elif ref is not None:
                d = ref["eval"]["test"][key] if key != "top5" else (ref["probe"] or {}).get("top5")
                if d is not None:
                    ax.hlines(d["mean"], lo, hi, color=TEXT, lw=1.5, label="cross-entropy reference" if (alpha, lo, hi) == groups[0] else None)
            ax.text((lo + hi) / 2, 1.0, f"α = {alpha}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9, color=MUTED)
        if key == "coverage":
            lows = [a["eval"]["test"]["coverage"]["mean"] for _, a, _, _ in xs] + [1 - float(g[0]) for g in groups]
            ax.set_ylim(max(0.0, min(lows) - 0.05), 1.0)
        ax.set_xticks([xi for _, _, xi, _ in xs], labels, rotation=45, ha="right", fontsize=7)
        style(ax, ptitle)
        ax.set_title(ptitle, fontsize=10, color=TEXT, loc="left", pad=20)   # room for the α labels above the groups
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(title, fontsize=12, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def sweep_figure(panels: list[tuple[str, list[dict], list[str], str]], out: Path, title: str) -> None:
    """panels: (label, best.json table, swept keys, selected tag) per arm with a grid."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.utils.cp_plots import COLORS, MUTED, STYLES, TEXT, style

    nrow = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(11, 3.8 * nrow), squeeze=False)
    for ax, (label, table, keys, tag) in zip(axes.flat, panels):
        xk = "lam" if "lam" in keys else keys[0]
        others = [k for k in keys if k != xk]
        combos = sorted({tuple(t["hp"][k] for k in others) for t in table}, key=str)
        for i, combo in enumerate(combos):
            pts = sorted((t["hp"][xk], t["size_rel"]) for t in table if tuple(t["hp"][k] for k in others) == combo)
            name = ", ".join(f"{k} {v}" for k, v in zip(others, combo)) or None
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=COLORS[i % 4], ls=STYLES[(i // 4) % 4], lw=1.5, ms=4, label=name)
        sel = next(t for t in table if t["tag"] == tag)
        ax.plot(sel["hp"][xk], sel["size_rel"], "*", color=TEXT, ms=12, label="selected")
        if xk == "lam":
            xs = [t["hp"][xk] for t in table]
            if min(xs) > 0:
                ax.set_xscale("log")
            else:
                ax.set_xscale("symlog", linthresh=min([v for v in xs if v > 0], default=1))
            ax.set_xticks(sorted(set(xs)), [str(v) for v in sorted(set(xs))])
            ax.minorticks_off()
        ax.set_xlabel(xk, color=MUTED, fontsize=9)
        ax.set_ylabel("best validation relative set size", color=MUTED, fontsize=9)
        style(ax, label)
        ax.legend(frameon=False, fontsize=6, loc="best")
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- I/O


def report(config: Path, out: Path, arms: list[str], smoke: bool = False) -> dict:
    metric = yaml.safe_load(config.read_text())["setup"]["metric"]["content"]
    params = load_params(config, smoke)
    labels = params.get("labels") or {}
    seeds = params["seeds"]
    ref = params.get("reference")
    ref_results = json.loads(Path(ref["results"]).read_text()) if ref else {}
    ref_names = list(ref["arms"]) if ref else []

    results: dict = {}
    for backbone in params["inputs"]:
        by_alpha: dict = {}
        for arm in arms:
            cfg = params["arms"][arm]
            alpha = float(cfg["fixed"]["alpha"])
            if "alphas" in metric and alpha not in metric["alphas"]:
                raise ValueError(f"arm {arm}: alpha {alpha} is not among the metric setup's alphas {metric['alphas']}")
            best = json.loads((out / arm / "best.json").read_text())[backbone]
            evals, probes, checks = [], [], []
            for seed in seeds:
                stem = out / arm / "final" / f"{backbone}_seed{seed}"
                ev, pr = evaluate_seed(load_logits(stem.with_name(stem.name + ".npz")), alpha)
                evals.append(ev)
                probes.append(pr)
                checks.append(threshold_check(json.loads(stem.with_name(stem.name + ".json").read_text())))
            if str(alpha) not in by_alpha:
                by_alpha[str(alpha)] = {"reference": reference_block(ref, ref_results, ref_names, backbone, alpha, seeds), "arms": {}}
            block = by_alpha[str(alpha)]
            first = next(iter(block["reference"].values()), None)
            grid_keys = sorted(cfg.get("grid") or {})
            block["arms"][arm] = arm_row(labels.get(arm, arm), alpha, best, grid_keys, evals, probes, checks, first["eval"] if first else None)
        results[backbone] = {"by_alpha": {a: by_alpha[a] for a in sorted(by_alpha, key=float)}}

    (out / "results.json").write_text(json.dumps(results, indent=1))
    text = to_markdown(results, len(seeds))
    (out / "results.md").write_text(text)
    print(text)

    from src.utils.cp_step_plots import run_figure   # matplotlib only when figures are drawn
    plots, nb = out / "plots", len(results)
    for backbone, b in results.items():
        summary_figure(b["by_alpha"], fig_path(plots, "summary", backbone, nb),
                       f"{backbone}: test split, every arm at its own α; bars are the arms, solid lines the cross-entropy reference")
        panels = []
        for arm in arms:
            keys = sorted(params["arms"][arm].get("grid") or {})
            best = json.loads((out / arm / "best.json").read_text())[backbone]
            if keys:
                panels.append((labels.get(arm, arm), best["table"], keys, best["tag"]))
            run_figure(out / arm / "sweep" / best["tag"], fig_path(plots, f"run_{arm}", backbone, nb), f"{labels.get(arm, arm)}, {backbone}, {best['tag']}")
        if panels:
            sweep_figure(panels, fig_path(plots, "sweep", backbone, nb), f"{backbone}: best validation relative set size of every sweep run (star: selected)")
    print(f"wrote figures to {plots}")
    return results


def reference_block(ref: dict | None, ref_results: dict, names: list[str], backbone: str, alpha: float, seeds: list[int]) -> dict:
    """{name: {eval, probe}} of the reference arms at alpha; probe only for the first, and only with saved logits."""
    out = {}
    for i, name in enumerate(names):
        ev = ref_results[backbone]["arms"][name].get(str(alpha))
        if ev is None:
            continue
        pr = None
        if i == 0 and ref.get("logits"):
            runs = [evaluate_seed(load_logits(Path(ref["logits"].format(backbone=backbone, seed=s))), alpha)[1] for s in ref.get("seeds", seeds)]
            pr = aggregate(runs)
        out[name] = {"eval": ev, "probe": pr}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", type=str, required=True, help="comma-separated arm names")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    report(args.config, args.out, [a for a in args.arms.split(",") if a], args.smoke)


if __name__ == "__main__":
    main()
