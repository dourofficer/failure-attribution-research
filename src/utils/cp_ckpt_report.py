"""Helpers for reports that evaluate a run at its best and at its last checkpoint (campaign C005).

Inputs
    logits    {split: {"logits": [array per trace], "y": array}} as read by cp_sweep.load_logits, with at least
              the splits val, cal and test
    history   one dict per epoch, as returned by cp_train.train

Outputs
    eval_at()       {val, test, probe} at one alpha: val = cp_eval.two_fold on the validation split (the selection
                    protocol); test = calibrated on `cal`, evaluated on `test`; probe = test hit rates top-1/3/5/8 and
                    the soft relative set sizes of the three set-size losses of C005 at the calibrated test threshold
    soft_sizes()    those three soft sizes for one list of step distributions and a threshold q
    convergence()   cp_convergence.summary with the absolute change, for the classification loss and, when the run
                    trains on it, the set-size loss (None otherwise)
    conv_cells()    markdown cells of one convergence summary
    fmt()           a number with fixed digits, "" for None
    epoch_line()    one per-epoch curve: every epoch drawn (raw, thin) and, for long runs, a light centred rolling
                    mean over it; no point is dropped
    sequential()    n colours of one sequential ramp, for lines ordered by a number
"""

from __future__ import annotations

import numpy as np

from src.utils import cp_convergence, cp_eval
from src.utils.cp_alpha_report import hit_rates, soft_size_log, soft_size_old

SOFT_FORMS = {                     # key: (space, tau), the three set-size losses of C005
    "soft_log_tau0.5": ("log", 0.5),
    "soft_prob_tau0.1": ("prob", 0.1),
    "soft_prob_tau1": ("prob", 1.0),
}


def soft_key(space: str, tau: float) -> str:
    return f"soft_{space}_tau{tau:g}"


def soft_sizes(pi: list[np.ndarray], q: float) -> dict:
    out = {}
    for key, (space, tau) in SOFT_FORMS.items():
        f = soft_size_log if space == "log" else soft_size_old
        out[key] = float(np.mean([f(p, q, tau) for p in pi]))
    return out


def eval_at(logits: dict, alpha: float) -> dict:
    pi = {s: [cp_eval.softmax(l) for l in logits[s]["logits"]] for s in ("val", "cal", "test")}
    scores = {s: [cp_eval.hps(p) for p in ps] for s, ps in pi.items()}
    y = {s: np.asarray(logits[s]["y"]) for s in pi}
    test = cp_eval.cal_then_eval(scores["cal"], y["cal"], scores["test"], y["test"], alpha)
    test = {k: v for k, v in test.items() if not isinstance(v, list)}
    return {
        "val": cp_eval.two_fold(scores["val"], y["val"], alpha, seed=0),
        "test": test,
        "probe": {**hit_rates(pi["test"], y["test"]), **soft_sizes(pi["test"], test["q"])},
    }


def convergence(history: list[dict], mode: str) -> dict:
    return {"cls": cp_convergence.summary(history, "cls", absolute=True),
            "size": None if mode == "ce" else cp_convergence.summary(history, "size", absolute=True)}


def fmt(v, digits: int = 3) -> str:
    return "" if v is None else f"{v:.{digits}f}"


CONV_HEAD = "first N | stays from N | rel. change, last 10% | abs. change, last 10% | converged (1% rule)"


def conv_cells(c: dict | None) -> str:
    """Five markdown cells: first N, stays from N, relative change, absolute change, flag."""
    if c is None:
        return "not trained | | | | "
    flag = "yes" if c["converged"] else "**no**"
    pct = "" if c["rel_change"] is None else f"{100 * c['rel_change']:.2f}%"
    ab = "" if c.get("abs_change") is None else f"{c['abs_change']:+.4f}"
    return f"{c['first_converged'] or 'never'} | {c['stays_converged'] or 'never'} | {pct} | {ab} | {flag}"


def rolling(y, window: int) -> np.ndarray:
    """Centred rolling mean; the ends use the points available."""
    y = np.asarray(y, dtype=float)
    k = np.ones(window)
    num = np.convolve(y, k, mode="same")
    den = np.convolve(np.ones_like(y), k, mode="same")
    return num / den


def epoch_line(ax, x, y, color, label=None, ls="-", lw=1.4, smooth_over: int = 60, **kw):
    """Draw every point; for series longer than `smooth_over` the raw line is thin and light and a rolling mean
    (window ~2% of the points) is drawn over it, carrying the label."""
    y = np.asarray(y, dtype=float)
    if len(y) > smooth_over:
        ax.plot(x, y, color=color, ls=ls, lw=0.6, alpha=0.35, **kw)
        ax.plot(x, rolling(y, max(3, len(y) // 50)), color=color, ls=ls, lw=lw, label=label, **kw)
    else:
        ax.plot(x, y, color=color, ls=ls, lw=lw, label=label, **kw)


def sequential(n: int) -> list:
    """n colours of one sequential ramp (light to dark), for lines ordered by a number such as a weight or a size."""
    import matplotlib

    cmap = matplotlib.colormaps["viridis"]
    return [cmap(0.88 - 0.8 * i / max(1, n - 1)) for i in range(n)]
