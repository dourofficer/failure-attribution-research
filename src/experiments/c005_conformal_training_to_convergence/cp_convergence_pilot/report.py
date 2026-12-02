"""Report of cp_convergence_pilot (campaign C005): convergence of the training losses, and best- and last-epoch
conformal evaluation of every run.

Inputs
    config.resolved.yaml   metric setup (alphas); params read with cp_runs.load_params: arms (an arm with
                           `init_from` is a fine-tune of that arm), labels, stages, inputs
    <out>/<arm>/best.json and <out>/<arm>/sweep/<tag>.{json,npz,last.npz}   one run per arm and backbone (cp_runs)

Outputs
    <out>/results.json   {backbone: {arm: {label, stage, scorer, parent, epochs, best_epoch, last_epoch,
                          convergence: {cls, size}, eval: {best, last}}}}
                           epochs, best_epoch and last_epoch count epochs from 1 (epoch N = after N epochs)
                           convergence.<key>   cp_convergence.summary of the mean training loss per epoch; None for a
                                               loss the run does not train (size under cross-entropy alone)
                           eval.<checkpoint>.<alpha>   val: cp_eval.two_fold on the validation split (the selection
                                               protocol); test: calibrated on `cal`, evaluated on `test`; probe: test
                                               hit rates top-1/3/5/8 and the soft relative set sizes at the test threshold
    <out>/results.md     the convergence table, then one table per alpha with every run at its best and last epoch
    <out>/plots/<scorer>.png   two columns: training classification and set-size loss, validation relative set size
                           at the run's alpha and validation top-1, per epoch; fine-tunes are drawn after their
                           cross-entropy run on one epoch axis

Usage
    uv run python -m src.experiments.c005_conformal_training_to_convergence.cp_convergence_pilot.report --config C --out O [--smoke]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.utils import cp_convergence, cp_eval
from src.utils.cp_alpha_report import probe
from src.utils.cp_runs import load_params
from src.utils.cp_sweep import load_logits

# ---------------------------------------------------------------- numbers


def eval_checkpoint(logits: dict, alphas: list[float]) -> dict:
    """{str(alpha): {val, test, probe}} from saved logits {split: {logits, y}} (splits val, cal, test)."""
    pi = {s: [cp_eval.softmax(l) for l in d["logits"]] for s, d in logits.items()}
    scores = {s: [cp_eval.hps(p) for p in ps] for s, ps in pi.items()}
    y = {s: np.asarray(d["y"]) for s, d in logits.items()}
    out = {}
    for alpha in alphas:
        test = cp_eval.cal_then_eval(scores["cal"], y["cal"], scores["test"], y["test"], alpha)
        test = {k: v for k, v in test.items() if not isinstance(v, list)}
        out[str(alpha)] = {
            "val": cp_eval.two_fold(scores["val"], y["val"], alpha, seed=0),
            "test": test,
            "probe": probe(pi["test"], y["test"], test["q"]),
        }
    return out


def convergence(history: list[dict], mode: str) -> dict:
    """Both training losses; the set-size loss only when the run trains on it."""
    return {"cls": cp_convergence.summary(history, "cls"), "size": None if mode == "ce" else cp_convergence.summary(history, "size")}


def run_entry(arm: str, cfg: dict, label: str, stage: str, meta: dict, best: dict, last: dict, alphas: list[float]) -> dict:
    hp = meta["hp"]
    return {
        "label": label,
        "stage": stage,
        "scorer": hp.get("arch", "transformer"),
        "mode": hp["mode"],
        "parent": (cfg.get("init_from") or {}).get("arm"),
        "epochs": len(meta["history"]),
        "best_epoch": meta["best_epoch"] + 1,
        "last_epoch": meta.get("last_epoch", len(meta["history"]) - 1) + 1,
        "convergence": convergence(meta["history"], hp["mode"]),
        "eval": {"best": eval_checkpoint(best, alphas), "last": eval_checkpoint(last, alphas)},
    }


# ---------------------------------------------------------------- markdown


def _f(v, digits=3) -> str:
    return "" if v is None else f"{v:.{digits}f}"


def _conv_cells(c: dict | None) -> str:
    if c is None:
        return "not trained | | | "
    flag = "yes" if c["converged"] else "**no**"
    pct = "" if c["rel_change"] is None else f"{100 * c['rel_change']:.2f}%"
    return f"{c['first_converged'] or 'never'} | {c['stays_converged'] or 'never'} | {pct} | {flag}"


def convergence_markdown(runs: dict) -> str:
    head = ("| Run | Epochs | Cls: first N | Cls: stays from N | Cls: change, last 10% | Cls converged | Size: first N | Size: stays from N "
            "| Size: change, last 10% | Size converged | Best epoch |\n" + "| --- " * 11 + "|\n")
    rows = [f"| {r['label']} | {r['epochs']} | {_conv_cells(r['convergence']['cls'])} | {_conv_cells(r['convergence']['size'])} | {r['best_epoch']} |" for r in runs.values()]
    return head + "\n".join(rows) + "\n"


def alpha_markdown(runs: dict, alpha: str) -> str:
    head = ("| Run | Checkpoint | Epoch | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 "
            "| Soft size, log-probability (τ 0.5) |\n" + "| --- " * 13 + "|\n")
    rows = []
    for r in runs.values():
        for ck in ("best", "last"):
            e = r["eval"][ck][alpha]
            v, t, p = e["val"], e["test"], e["probe"]
            rows.append(f"| {r['label']} | {ck} | {r[ck + '_epoch']} | {_f(v['size_rel'])} | {_f(v['coverage'])} | {_f(t['size_rel'])} | {_f(t['coverage'])} "
                        f"| {_f(t['size'], 2)} | {_f(p['top1'])} | {_f(p['top3'])} | {_f(p['top5'])} | {_f(p['top8'])} | {_f(p['soft_log'])} |")
    return head + "\n".join(rows) + "\n"


def to_markdown(results: dict, alphas: list[float]) -> str:
    text = ["# cp_convergence_pilot\n",
            "Epochs count from 1. A loss counts as converged after N epochs when the mean of its last 10% of epochs differs from the mean of the 10% before by less than 1% "
            "(src/utils/cp_convergence.py). *First N* is the smallest N (at least 10) at which training for N epochs would have counted as converged; *stays from N* is the "
            "smallest N from which every longer run up to the end would also have counted; *change, last 10%* and *converged* are for the full run. "
            "The losses are the mean training losses of each epoch (under the in-batch quantile the classification loss is taken on the second half of each batch). "
            "A fine-tune's epochs count from its start.\n",
            "The best epoch has the lowest calibrated relative set size on validation at α = 0.1 (two fixed halves of the validation split, calibrate on one, score the other, both ways; "
            "the validation columns use the same protocol at each α). Test: calibrated on the calibration split, evaluated on the test split. Top-k: share of test traces whose true step is "
            "among the k highest-scored steps. The soft size is the log-probability set-size loss at the calibrated test threshold, to compare with the real test relative size.\n"]
    for backbone, runs in results.items():
        text.append(f"## Convergence, {backbone}\n\n" + convergence_markdown(runs))
        for alpha in alphas:
            text.append(f"## α = {alpha}, target coverage {round(1 - alpha, 6):g}, {backbone}\n\n" + alpha_markdown(runs, str(alpha)))
    return "\n".join(text)


# ---------------------------------------------------------------- figures


def scorer_figure(runs: dict, histories: dict, out: Path, title: str) -> None:
    """runs: {arm: entry} of one scorer, the cross-entropy run first; fine-tunes start after their parent's last epoch."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.utils.cp_plots import COLORS, MUTED, STYLES, TEXT, style

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    panels = [("cls", "Training classification loss (mean per epoch)"), ("size", "Training set-size loss (mean per epoch)"),
              ("val_size_rel", "Validation relative set size at α = 0.1"), ("val_top1", "Validation top-1")]
    for i, (arm, r) in enumerate(runs.items()):
        hist = histories[arm]
        offset = runs[r["parent"]]["epochs"] if r["parent"] in runs else 0
        x = np.arange(1, len(hist) + 1) + offset
        color, ls = COLORS[i % 4], STYLES[(i // 4) % 4]
        for ax, (key, _) in zip(axes.flat, panels):
            if key == "size" and r["mode"] == "ce":
                continue
            ax.plot(x, [h[key] for h in hist], color=color, ls=ls, lw=1.5, label=r["label"])
            if key in ("cls", "size") and r["convergence"][key]:
                n = r["convergence"][key]["stays_converged"]
                if n:
                    ax.plot(offset + n, hist[n - 1][key], "o", color=color, ms=8, mec="white", mew=1.5)
            if key == "val_size_rel":
                b = r["best_epoch"]
                ax.plot(offset + b, hist[b - 1][key], "*", color=color, ms=12, mec="white", mew=1)
    for ax, (key, ptitle) in zip(axes.flat, panels):
        style(ax, ptitle)
        ax.set_xlabel("epoch (fine-tunes continue after the cross-entropy run)", color=MUTED, fontsize=9)
        if len(runs) > 1:
            ax.axvline(next(iter(runs.values()))["epochs"] + 0.5, color=MUTED, lw=1, ls=":")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=7)
    fig.suptitle(f"{title}. Circles: the loss stays converged from there; stars: best epoch", fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- I/O


def report(config: Path, out: Path, smoke: bool = False) -> dict:
    metric = yaml.safe_load(config.read_text())["setup"]["metric"]["content"]
    alphas = [float(a) for a in metric["alphas"]]
    params = load_params(config, smoke)
    labels = params.get("labels") or {}
    stage_of = {arm: stage for stage, arms in params["stages"].items() for arm in arms}
    results, histories = {}, {}
    for backbone in params["inputs"]:
        runs = {}
        for arm in stage_of:
            cfg = params["arms"][arm]
            tag = json.loads((out / arm / "best.json").read_text())[backbone]["tag"]
            stem = out / arm / "sweep" / tag
            meta = json.loads(stem.with_name(stem.name + ".json").read_text())
            best = load_logits(stem.with_name(stem.name + ".npz"))
            last = load_logits(stem.with_name(stem.name + ".last.npz"))
            runs[arm] = run_entry(arm, cfg, labels.get(arm, arm), stage_of[arm], meta, best, last, alphas)
            histories[(backbone, arm)] = meta["history"]
        results[backbone] = runs

    (out / "results.json").write_text(json.dumps(results, indent=1))
    text = to_markdown(results, alphas)
    (out / "results.md").write_text(text)
    print(text)
    for backbone, runs in results.items():
        for scorer in dict.fromkeys(r["scorer"] for r in runs.values()):
            mine = {a: r for a, r in runs.items() if r["scorer"] == scorer}
            mine = dict(sorted(mine.items(), key=lambda kv: kv[1]["parent"] is not None))   # the cross-entropy run first
            name = scorer if len(results) == 1 else f"{scorer}_{backbone}"
            scorer_figure(mine, {a: histories[(backbone, a)] for a in mine}, out / "plots" / f"{name}.png", f"{backbone}, {scorer}")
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
