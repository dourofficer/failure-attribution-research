"""Tables and figures of report.tex, from the results of campaign C006 (set-size fine-tunes started from the
cross-entropy checkpoint of lowest validation loss, 300 epochs: experiment cp_size_long_selected, which reran the
configurations selected in the 150-epoch grid of cp_size_weight_grid).

Inputs (read only)
    assets/experiments/c006_conformal_training_prm800k/cp_size_long_selected/results.json   headline rows
    .../cp_size_long_selected/<scorer>/<method>_<loss>/qwen3_5_9b_a<alpha>_w<weight>.json    per-epoch history
    .../cp_size_long_selected/<scorer>/control/qwen3_5_9b_a<alpha>.json                      cross-entropy continued
    assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_<scorer>/sweep/qwen3_5_9b.json    history of the cross-entropy stage

Outputs (beside this file)
    generated/table_<conftr|dpsm>.tex        selected weight, temperature, epoch; test relative set size, coverage, top-1/3/5
    generated/table_ce_recipes.tex           the cross-entropy recipes of cp_ce_recipe_grid that pass the rule, ranked
    generated/table_selected.tex             the selected weight and temperature of every set-size run
    generated/picks.json                     the run behind every table cell (loss, temperature, weight, epoch)
    figures/ce_<scorer>.pdf                  the cross-entropy stage (500 epochs), linear axes, one point per epoch
    figures/dyn_<conftr|dpsm>_<scorer>.pdf   the set-size stage at alpha = 0.1, one figure per scorer, same axes conventions

Selection: epoch = lowest validation soft set size of the run's own loss. The weight, and the temperature of the
probability loss (0.1 or 1), were selected in the 150-epoch grid by the lowest calibrated validation relative set size
and are kept; cp_size_long_selected holds one run per table cell.

Run from the repo root:  UV_NO_SYNC=1 uv run python notes/reports/2026-12-01-conformal-training-prm800k/make_assets.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
GRID = Path("assets/experiments/c006_conformal_training_prm800k/cp_size_long_selected")   # the 300-epoch set-size stage
EPOCHS = 300
ALPHAS = ["0.05", "0.1", "0.2"]
METHODS = {"conftr": "inbatch", "dpsm": "learned"}
CE = Path("assets/experiments/c006_conformal_training_prm800k/cp_ce_converged")
SCORERS = [("mlp", "MLP"), ("transformer", "Transformer")]
TAU = {"logprob_tau0.5": 0.5, "prob_tau0.1": 0.1, "prob_tau1": 1.0}


def pick(rows: list[dict], method: str, losses: list[str]) -> dict:
    """The headline row of `method` among `losses` with the lowest validation relative set size."""
    return min((r for r in rows if r["kind"] == "fine_tune" and r["method"] == method and r["loss"] in losses), key=lambda r: r["val_size"])


def topk(probe: dict) -> dict:
    return {k: probe[k] for k in ("top1", "top3", "top5")}


def num(v: float) -> str:
    return f"{v:g}"


def cells(res: dict, method: str) -> dict:
    """{scorer: {loss family: {alpha: (test size, coverage, detail)}}}; None where no run exists."""
    out = {}
    for sc, _ in SCORERS:
        out[sc] = {"ce": {}, "prob": {}, "log": {}}
        for a in ALPHAS:
            base = res["baseline"]["qwen3_5_9b"][sc][a]["best"]
            out[sc]["ce"][a] = (base["test"]["size_rel"], base["test"]["coverage"], {"epoch": base["epoch"], **topk(base["probe"])})
            rows = res["headline"]["qwen3_5_9b"][a][sc]
            for fam, losses in (("prob", ["prob_tau0.1", "prob_tau1"]), ("log", ["logprob_tau0.5"])):
                r = pick(rows, method, losses)
                run = next(x for x in res["runs"] if x["scorer"] == sc and x["method"] == method and x["loss"] == r["loss"] and str(x["alpha"]) == a and x["weight"] == r["weight"])
                ck = run["ck"]["soft"]   # the checkpoint of lowest validation soft set size: the one the headline row reports
                assert abs(ck["test"]["size_rel"] - r["test_size"]) < 1e-12 and run["epoch"]["soft"] == r["epoch"]
                out[sc][fam][a] = (r["test_size"], r["coverage"], {"loss": r["loss"], "tau": TAU[r["loss"]], "weight": r["weight"], "epoch": r["epoch"], **topk(ck["probe"])})
    return out


def table(c: dict) -> str:
    """LaTeX rows, one per scorer, alpha and loss: selected weight, temperature and epoch, test relative set size,
    coverage, top-1, top-3 and top-5. Bold = smallest set of the scorer at that alpha, underline = smallest of the
    table at that alpha (at 3 decimals)."""
    fams = [("ce", r"CE"), ("prob", r"CE + $\Lprob$"), ("log", r"CE + $\Llog$")]
    val = lambda sc, f, a: round(c[sc][f][a][0], 3)
    best_all = {a: min(val(sc, f, a) for sc, _ in SCORERS for f, _ in fams) for a in ALPHAS}
    lines = []
    for sc, name in SCORERS:
        for j, a in enumerate(ALPHAS):
            best_sc = min(val(sc, f, a) for f, _ in fams)
            for i, (f, label) in enumerate(fams):
                v, cov, d = val(sc, f, a), c[sc][f][a][1], c[sc][f][a][2]
                s = f"{v:.3f}"
                if v == best_sc:
                    s = rf"\textbf{{{s}}}"
                if v == best_all[a]:
                    s = rf"\underline{{{s}}}"
                hp = ["--", "--"] if f == "ce" else [num(d["weight"]), num(d["tau"])]
                row = [name if i == 0 and j == 0 else "", a if i == 0 else "", label, *hp, str(d["epoch"]), s, f"{cov:.3f}",
                       f"{d['top1']:.3f}", f"{d['top3']:.3f}", f"{d['top5']:.3f}"]
                lines.append(" & ".join(row) + r" \\")
            if j < len(ALPHAS) - 1:
                lines.append(r"\cmidrule(l){2-11}")
        lines.append(r"\midrule" if sc != SCORERS[-1][0] else r"\bottomrule")
    return "\n".join(lines) + "\n"


def selected_table(cs: dict) -> str:
    """LaTeX rows of the selected weight and temperature: one row per scorer, method and loss, one column per alpha."""
    lines = []
    for sc, name in SCORERS:
        first = True
        for m, mname in (("conftr", "ConfTr"), ("dpsm", "DPSM")):
            for f, label in (("prob", r"$\Lprob$"), ("log", r"$\Llog$")):
                row = [name if first else "", mname if f == "prob" else "", label]
                row += [rf"$\lambda={num(cs[m][sc][f][a][2]['weight'])}$, $\tau={num(cs[m][sc][f][a][2]['tau'])}$" for a in ALPHAS]
                lines.append(" & ".join(row) + r" \\")
                first = False
        lines.append(r"\midrule" if sc != SCORERS[-1][0] else r"\bottomrule")
    return "\n".join(lines) + "\n"


RECIPES = Path("assets/experiments/c006_conformal_training_prm800k/cp_ce_recipe_grid/results.json")
SELECTED_RECIPE = {"lr": 1e-4, "schedule": "step", "weight_decay": 0.1, "input_dropout": 0.3}
SCHEDULES = {"constant": "constant", "step": "step decay", "cosine": "cosine"}


def recipe_table() -> str:
    """LaTeX rows of the cross-entropy recipes that pass the rule, ranked per scorer by the lowest validation
    cross-entropy and then by the gap to the last epoch; the selected recipe is bold."""
    g = json.loads(RECIPES.read_text())
    runs = {r["tag"]: r for r in g["runs"]}
    lines = []
    for sc, name in SCORERS:
        for i, tag in enumerate(g["ranked"][sc]):
            r = runs[tag]
            assert r["pass"] and r["input_dropout"] == 0.3
            t = r["test"]
            row = [str(i + 1), f"{r['lr']:g}".replace("0.001", r"$10^{-3}$").replace("0.0003", r"$3\!\cdot\!10^{-4}$").replace("0.0001", r"$10^{-4}$"),
                   SCHEDULES[r["schedule"]], num(r["weight_decay"]), f"{r['val_loss']['min']:.4f}", str(r["val_loss"]["min_epoch"]),
                   str(r["val_loss"]["descent_epochs"]), f"{100 * r['train']['rel_change']:.2f}\\%",
                   f"{t['min_loss']['0.1']['size_rel']:.3f}", f"{t['last']['0.1']['size_rel']:.3f}"]
            if all(r[k] == v for k, v in SELECTED_RECIPE.items()):
                row = [rf"\textbf{{\boldmath {x}}}" for x in row]
            lines.append(" & ".join([name if i == 0 else ""] + row) + r" \\")
        lines.append(r"\midrule" if sc != SCORERS[-1][0] else r"\bottomrule")
    return "\n".join(lines) + "\n"


def history(scorer: str, method: str, alpha: str, d: dict | None) -> list[dict]:
    if d is None:
        path = GRID / scorer / "control" / f"qwen3_5_9b_a{alpha}.json"
    else:
        path = GRID / scorer / f"{method}_{d['loss']}" / f"qwen3_5_9b_a{alpha}_w{float(d['weight'])}.json"
    return json.loads(path.read_text())["history"]


STYLE = {"font.size": 7, "axes.linewidth": 0.5, "lines.linewidth": 0.9, "font.family": "serif"}
COLORS = {"ce": "#555555", "prob": "#0072B2", "log": "#D55E00"}
NAMES = {"ce": "CE (continued)", "prob": r"CE + $L^{\mathrm{prob}}_{\mathrm{size}}$", "log": r"CE + $L^{\log}_{\mathrm{size}}$"}


def _finish(fig, axes, titles, xlabel, xmax, ncol) -> None:
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=7, pad=2)
        ax.tick_params(length=2, width=0.5, pad=1.5)
        ax.grid(True, linewidth=0.3, alpha=0.5)
        ax.set_xlim(0, xmax)
        ax.set_xlabel(xlabel, labelpad=1)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False, fontsize=6.5, handlelength=2.2, columnspacing=1.5, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.86), pad=0.4, w_pad=1.0)


def epochs_of(h: list[dict]) -> list[int]:
    """Epochs counted from 1 (the history counts from 0)."""
    return [r["epoch"] + 1 for r in h] if h[0]["epoch"] == 0 else [r["epoch"] for r in h]


def figure(c: dict, method: str, scorer: str, out: Path, alpha: str = "0.1") -> None:
    """The set-size stage of one scorer at one alpha, 1 x 4 panels: training cross-entropy, training set-size loss,
    validation cross-entropy, validation relative set size. One line per loss; a ring marks the selected epoch."""
    plt.rcParams.update(STYLE)
    panels = [("cls", "Training cross-entropy"), ("size", "Training set-size loss"), ("val_loss", "Validation cross-entropy"),
              ("val_size_rel", "Validation relative set size")]
    fig, axes = plt.subplots(1, 4, figsize=(7.3, 1.9))
    for fam in ("ce", "prob", "log"):
        d = None if fam == "ce" else c[scorer][fam][alpha][2]
        h = history(scorer, method, alpha, d)
        x = epochs_of(h)
        for ax, (key, _) in zip(axes, panels):
            if key == "size" and fam == "ce":
                continue
            y = [r[key] for r in h]
            ax.plot(x, y, color=COLORS[fam], marker="o", markersize=1.0, markeredgewidth=0, label=NAMES[fam])
            if d is not None:
                e = d["epoch"]
                ax.plot([e], [y[e - 1]], marker="o", markersize=4.5, markerfacecolor="none", markeredgecolor=COLORS[fam], markeredgewidth=0.9, linestyle="none")
    _finish(fig, axes, [t for _, t in panels], "Set-size stage epoch", EPOCHS + 3, 3)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def ce_figure(scorer: str, best_epoch: int, out: Path) -> None:
    """The cross-entropy stage of one scorer, 1 x 3 panels: training cross-entropy, validation cross-entropy,
    validation relative set size at the three alphas. The dashed vertical line is the selected epoch."""
    plt.rcParams.update(STYLE)
    h = json.loads((CE / f"ce_{scorer}" / "sweep" / "qwen3_5_9b.json").read_text())["history"]
    x = epochs_of(h)
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 1.9))
    axes[0].plot(x, [r["cls"] for r in h], color=COLORS["ce"], marker="o", markersize=0.8, markeredgewidth=0)
    axes[1].plot(x, [r["val_loss"] for r in h], color=COLORS["ce"], marker="o", markersize=0.8, markeredgewidth=0)
    for a, col in zip(ALPHAS, ("#009E73", "#0072B2", "#D55E00")):
        axes[2].plot(x, [r[f"val_size_rel_a{a}"] for r in h], color=col, marker="o", markersize=0.8, markeredgewidth=0, label=rf"$\alpha$ = {a}")
    for ax in axes:
        ax.axvline(best_epoch, color="black", linewidth=0.6, linestyle=(0, (3, 2)), label="selected epoch (lowest validation cross-entropy)" if ax is axes[2] else None)
    _finish(fig, axes, ["Training cross-entropy", "Validation cross-entropy", "Validation relative set size"], "Cross-entropy stage epoch", 505, 4)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    res = json.loads((GRID / "results.json").read_text())
    (HERE / "generated").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    for sc, _ in SCORERS:
        ce_figure(sc, res["baseline"]["qwen3_5_9b"][sc]["0.1"]["best"]["epoch"], HERE / "figures" / f"ce_{sc}.pdf")
    picks, cs = {}, {}
    (HERE / "generated" / "table_ce_recipes.tex").write_text(recipe_table())
    for name, method in METHODS.items():
        c = cs[name] = cells(res, method)
        (HERE / "generated" / f"table_{name}.tex").write_text(table(c))
        for sc, _ in SCORERS:
            figure(c, method, sc, HERE / "figures" / f"dyn_{name}_{sc}.pdf")
        picks[name] = {sc: {f: {a: {"test_size": round(v[0], 4), "coverage": round(v[1], 4), **v[2]} for a, v in fa.items()} for f, fa in fams.items()} for sc, fams in c.items()}
    (HERE / "generated" / "table_selected.tex").write_text(selected_table(cs))
    (HERE / "generated" / "picks.json").write_text(json.dumps(picks, indent=1))
    print((HERE / "generated" / "table_ce_recipes.tex").read_text())
    print((HERE / "generated" / "table_selected.tex").read_text())
    for name in METHODS:
        print(name)
        print((HERE / "generated" / f"table_{name}.tex").read_text())
        for sc, _ in SCORERS:
            for f in ("prob", "log"):
                print(" ", sc, f, {a: {k: picks[name][sc][f][a][k] for k in ("tau", "weight", "epoch")} for a in ALPHAS})


if __name__ == "__main__":
    main()
