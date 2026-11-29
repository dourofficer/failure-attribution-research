"""Does the soft set-size loss track the real set size? A post-hoc check on the saved final runs (no GPU).

Inputs
    the final-seed logits of four models per backbone: the cross-entropy baseline, the raw-embedding reference,
    the learned-threshold arm and the in-batch quantile arm (paths in MODELS, under assets/experiments/<campaign>/)

Outputs
    <out>/surrogate_check.json   per backbone and model, mean over seeds on the test split at alpha:
        hard_rel_size          real relative set size at the calibrated threshold
        soft_tau<t>            mean sigmoid((q - s) / t) with s = 1 - pi, the loss the conformal arms trained on
        soft_log_tau<t>        mean sigmoid((log pi - log(1 - q)) / t), the same set on log-probabilities
        within_one_tau<t>      share of steps whose score lies within one temperature of the threshold
        top<k>                 share of traces whose true step is among the k highest-scored steps
    <out>/surrogate_check.md     the same as two tables

Usage
    uv run python -m src.experiments.c003_conformal_training_reduced_scorer.cp_dpsm_8to2.surrogate_check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.utils import cp_eval
from src.utils.cp_sweep import load_logits

ROOT = Path("assets/experiments/c003_conformal_training_reduced_scorer")
MODELS = {
    "cross-entropy baseline": "cp_ce_select/transformer/final",
    "reference: raw 4,096-wide embeddings": "cp_ce_select/full_width/final",
    "conformal training, learned threshold": "cp_dpsm_8to2/dpsm/final",
    "conformal training, in-batch quantile": "cp_inbatch_quantile/inbatch/final",
}
BACKBONES = ["qwen3_5_9b", "qwen3_emb8b"]
TAUS, LOG_TAUS, KS = [0.1, 0.05, 0.01], [0.5], [1, 3, 5, 8]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def soft_size(pi: np.ndarray, q: float, tau: float, log_space: bool = False) -> float:
    """Soft relative set size of one trace: the mean soft indicator of `1 - pi <= q`."""
    if log_space:
        return float(sigmoid((np.log(pi) - np.log(1 - q)) / tau).mean())
    return float(sigmoid((q - (1 - pi)) / tau).mean())


def check(logits: dict, alpha: float) -> dict:
    pi = {k: [cp_eval.softmax(l) for l in d["logits"]] for k, d in logits.items()}
    q = cp_eval.calibrate(cp_eval.label_scores([1 - p for p in pi["cal"]], logits["cal"]["y"]), alpha)
    test, y = pi["test"], logits["test"]["y"]
    rank = np.array([(p > p[t]).sum() for p, t in zip(test, y)])
    out = {"q": q, "hard_rel_size": float(np.mean([((1 - p) <= q).mean() for p in test]))}
    for tau in TAUS:
        out[f"soft_tau{tau}"] = float(np.mean([soft_size(p, q, tau) for p in test]))
        out[f"within_one_tau{tau}"] = float(np.mean(np.concatenate([np.abs(q - (1 - p)) < tau for p in test])))
    for tau in LOG_TAUS:
        out[f"soft_log_tau{tau}"] = float(np.mean([soft_size(p, q, tau, log_space=True) for p in test]))
    for k in KS:
        out[f"top{k}"] = float((rank < k).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "cp_dpsm_8to2")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    results: dict = {}
    for b in BACKBONES:
        for name, folder in MODELS.items():
            runs = [check(load_logits(ROOT / folder / f"{b}_seed{s}.npz"), args.alpha) for s in args.seeds]
            results.setdefault(b, {})[name] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    (args.out / "surrogate_check.json").write_text(json.dumps({"alpha": args.alpha, "seeds": args.seeds, "results": results}, indent=1))
    cols = ["hard_rel_size", "soft_tau0.1", "soft_tau0.05", "soft_tau0.01", "soft_log_tau0.5", "within_one_tau0.05", "top1", "top3", "top5", "top8"]
    lines = []
    for b, models in results.items():
        lines += [f"## {b}", "", "| Model | " + " | ".join(cols) + " |", "| --- |" + " --- |" * len(cols)]
        lines += [f"| {name} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |" for name, r in models.items()] + [""]
    (args.out / "surrogate_check.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
