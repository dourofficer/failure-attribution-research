"""Convergence of a training loss from its per-epoch history (campaign C005).

Inputs
    history   one dict per epoch, as returned by cp_train.train (keys such as `cls` and `size`, the mean training
              classification and set-size loss of the epoch)
    key       the loss to check

Outputs
    relative_change()   |mean of the last 10% of epochs - mean of the 10% before| / |mean of the 10% before|, with
                        the window k = max(1, round(0.1 N)) epochs for N epochs; None when N < 2k or the earlier
                        mean is 0 (a loss that is not trained, such as `size` under cross-entropy alone)
    converged()         relative_change < 1%
    first_converged()   the smallest N >= min_epochs such that training for N epochs would have counted as
                        converged (the criterion applied to the first N epochs only); None if no N does
    stays_converged()   the smallest N >= min_epochs from which every longer prefix up to the full history also
                        counts as converged; None if the full history does not
    absolute_change()   mean of the last 10% of epochs - mean of the 10% before (signed, in the loss's own units);
                        None when N < 2k. Near zero, a noisy loss can fail the relative rule while its absolute
                        change is negligible, so reports give both
    summary()           the four numbers above for one key, as a dict; with absolute=True also "abs_change"

min_epochs defaults to 10, the shortest history whose 10% window is one whole epoch.
"""

from __future__ import annotations

import math

import numpy as np

FRAC, TOL, MIN_EPOCHS = 0.1, 0.01, 10


def window(n: int, frac: float = FRAC) -> int:
    return max(1, math.floor(frac * n + 0.5))


def relative_change(values, frac: float = FRAC) -> float | None:
    v = np.asarray(values, dtype=float)
    k = window(len(v), frac)
    if len(v) < 2 * k:
        return None
    before, last = v[-2 * k : -k].mean(), v[-k:].mean()
    if before == 0:
        return None
    return float(abs(last - before) / abs(before))


def absolute_change(values, frac: float = FRAC) -> float | None:
    v = np.asarray(values, dtype=float)
    k = window(len(v), frac)
    if len(v) < 2 * k:
        return None
    return float(v[-k:].mean() - v[-2 * k : -k].mean())


def _series(history: list[dict], key: str) -> list[float]:
    return [h[key] for h in history]


def converged(history: list[dict], key: str, frac: float = FRAC, tol: float = TOL) -> bool:
    r = relative_change(_series(history, key), frac)
    return r is not None and r < tol


def _flags(values: list[float], frac: float, tol: float, min_epochs: int) -> dict[int, bool]:
    out = {}
    for n in range(min_epochs, len(values) + 1):
        r = relative_change(values[:n], frac)
        out[n] = r is not None and r < tol
    return out


def first_converged(history: list[dict], key: str, frac: float = FRAC, tol: float = TOL, min_epochs: int = MIN_EPOCHS) -> int | None:
    flags = _flags(_series(history, key), frac, tol, min_epochs)
    return next((n for n, ok in flags.items() if ok), None)


def stays_converged(history: list[dict], key: str, frac: float = FRAC, tol: float = TOL, min_epochs: int = MIN_EPOCHS) -> int | None:
    flags = _flags(_series(history, key), frac, tol, min_epochs)
    start = None
    for n in sorted(flags, reverse=True):
        if not flags[n]:
            break
        start = n
    return start


def summary(history: list[dict], key: str, frac: float = FRAC, tol: float = TOL, min_epochs: int = MIN_EPOCHS, absolute: bool = False) -> dict:
    values = _series(history, key)
    r = relative_change(values, frac)
    out = {
        "rel_change": r,
        "converged": r is not None and r < tol,
        "first_converged": first_converged(history, key, frac, tol, min_epochs),
        "stays_converged": stays_converged(history, key, frac, tol, min_epochs),
    }
    if absolute:
        out["abs_change"] = absolute_change(values, frac)
    return out
