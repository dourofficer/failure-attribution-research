"""Numbers of notes/implementation/set_size_loss_diagnosis.md, recomputed from the saved runs of campaign C003.

Inputs   assets/experiments/c003_conformal_training_reduced_scorer/{cp_ce_select,cp_dpsm_8to2,cp_inbatch_quantile}
Outputs  printed tables: score ranges, one example trace, steps kept per trace, soft against real set size,
         the selected runs' curves at chosen epochs, and gradient norms of the two losses.

Usage    PYTHONPATH=. uv run python notes/implementation/scripts/set_size_loss_diagnosis.py   (from the repo root)
"""

import json
from pathlib import Path

import numpy as np

from src.utils import cp_eval
from src.utils.cp_sweep import load_logits

ROOT = Path("assets/experiments/c003_conformal_training_reduced_scorer")
ARMS = {
    "cross-entropy baseline": "cp_ce_select/transformer",
    "learned threshold": "cp_dpsm_8to2/dpsm",
    "in-batch quantile": "cp_inbatch_quantile/inbatch",
    "raw 4,096-wide reference": "cp_ce_select/full_width",
}
BACKBONES = ["qwen3_5_9b", "qwen3_emb8b"]
ALPHA = 0.1
sigmoid = lambda x: 1 / (1 + np.exp(-x))


def load(arm: str, backbone: str, seed: int):
    stem = ROOT / ARMS[arm] / "final" / f"{backbone}_seed{seed}"
    logits = load_logits(stem.with_name(stem.name + ".npz"))
    pi = {k: [cp_eval.softmax(l) for l in d["logits"]] for k, d in logits.items()}
    y = {k: d["y"] for k, d in logits.items()}
    q = cp_eval.calibrate(cp_eval.label_scores([1 - p for p in pi["cal"]], y["cal"]), ALPHA)
    meta = json.loads(stem.with_name(stem.name + ".json").read_text())
    return pi, y, q, meta


def score_ranges():
    print("\n== Score ranges, learned-threshold runs, test split, 3 seeds pooled (percentiles 0 5 25 50 75 95 100)")
    pct = [0, 5, 25, 50, 75, 95, 100]
    for b in BACKBONES:
        every, label, lowest = [], [], []
        for s in range(3):
            pi, y, _, _ = load("learned threshold", b, s)
            sc = [1 - p for p in pi["test"]]
            every.append(np.concatenate(sc)); label.append(cp_eval.label_scores(sc, y["test"])); lowest.append([x.min() for x in sc])
        for name, v in [("every step", every), ("true error step", label), ("lowest in a trace", lowest)]:
            print(f"  {b:12s} {name:18s} " + " ".join(f"{x:.4f}" for x in np.percentile(np.concatenate(v), pct)))


def example_trace(index: int = 59):
    pi, y, q, _ = load("learned threshold", "qwen3_5_9b", 0)
    p, t = pi["test"][index], y["test"][index]
    print(f"\n== Example: Qwen3.5-9B, learned threshold, seed 0, test trace {index}: {len(p)} steps, true step {t}, threshold {q:.4f} (keep pi >= {1 - q:.4f})")
    print(f"  sum of probabilities {p.sum():.4f}, sum of scores {(1 - p).sum():.3f}, set size {int(((1 - p) <= q).sum())}")
    for i, v in enumerate(p):
        print(f"  {i:2d}  pi {v:.4f}  score {1 - v:.4f}  {'in ' if 1 - v <= q else 'out'}{'  <- true error' if i == t else ''}")


def steps_kept():
    print("\n== Steps kept per trace, learned-threshold runs, test split (mean over 3 seeds)")
    for b in BACKBONES:
        rows = {"learned in training": [], "recalibrated": []}
        for s in range(3):
            pi, y, q_cal, meta = load("learned threshold", b, s)
            q_train = meta["history"][meta["best_epoch"]]["q"]
            for name, q in [("learned in training", q_train), ("recalibrated", q_cal)]:
                n = np.array([((1 - p) <= q).sum() for p in pi["test"]])
                T = np.array([len(p) for p in pi["test"]])
                cov = np.mean([(1 - p[t]) <= q for p, t in zip(pi["test"], y["test"])])
                rows[name].append([q, n.mean(), (n / T).mean(), cov, (n == 0).mean(), T.mean()])
        for name, r in rows.items():
            m, sd = np.mean(r, 0), np.std(r, 0)
            print(f"  {b:12s} {name:20s} threshold {m[0]:.3f}  steps {m[1]:.2f} ± {sd[1]:.2f}  share {m[2]:.3f}  coverage {m[3]:.3f}  empty {m[4]:.3f}  trace length {m[5]:.2f}")


def soft_against_real():
    print("\n== Real relative set size against the soft set size, test split, alpha 0.1 (mean over 3 seeds)")
    for b in BACKBONES:
        for arm in ARMS:
            out = []
            for s in range(3):
                pi, _, q, _ = load(arm, b, s)
                t = pi["test"]
                real = np.mean([((1 - p) <= q).mean() for p in t])
                soft = [np.mean([sigmoid((q - (1 - p)) / tau).mean() for p in t]) for tau in (0.1, 0.05, 0.01)]
                soft_log = np.mean([sigmoid((np.log(p) - np.log(1 - q)) / 0.5).mean() for p in t])
                near = np.mean(np.concatenate([np.abs(q - (1 - p)) < 0.05 for p in t]))
                out.append([real, *soft, soft_log, near, q])
            m = np.mean(out, 0)
            print(f"  {b:12s} {arm:26s} real {m[0]:.3f}  soft tau 0.1 {m[1]:.3f}  tau 0.05 {m[2]:.3f}  tau 0.01 {m[3]:.3f}  log-space tau 0.5 {m[4]:.3f}  steps within 0.05 of threshold {m[5]:.2f}  threshold {m[6]:.4f}")


def selected_curves(backbone: str = "qwen3_5_9b", epochs=(0, 2, 5, 9, 12, 15, 19)):
    print(f"\n== Selected sweep runs of {backbone} (seed 0) at chosen epochs")
    for arm in list(ARMS)[:3]:
        best = json.loads((ROOT / ARMS[arm] / "best.json").read_text())[backbone]
        stem = ROOT / ARMS[arm] / "sweep" / best["tag"]
        meta = json.loads(stem.with_name(stem.name + ".json").read_text())
        steps = [json.loads(l) for l in stem.with_name(stem.name + ".steps.jsonl").read_text().splitlines()]
        print(f"  {arm}: {best['tag']}, selected epoch {meta['best_epoch']}")
        for h in meta["history"]:
            if h["epoch"] in epochs or h["epoch"] == meta["best_epoch"]:
                rec = [r for r in steps if r["epoch"] == h["epoch"]]
                probe = np.mean([r["size_tau0.05"] for r in rec]) if rec and "size_tau0.05" in rec[0] else h["size"]
                q = h["q"] if h["q"] is not None else float("nan")
                print(f"    epoch {h['epoch']:2d}  cls {h['cls']:.3f}  set-size {probe:.3f}  threshold {q:.3f}  exact quantile {h.get('q_exact_d1', float('nan')):.3f}  val rel size {h['val_size_rel']:.3f}  val top-1 {h['val_top1']:.3f}")
        after = [r for r in steps if r["epoch"] >= 1]
        size_key = "grad_size" if "grad_size" in after[0] else "grad_size_tau0.05"
        g = np.array([[r["grad_cls"], r[size_key]] for r in after])
        print(f"    gradient norms after the first epoch (median): classification {np.median(g[:, 0]):.2f}, set-size ({size_key}) {np.median(g[:, 1]):.3f}, ratio {np.median(g[:, 0] / g[:, 1]):.1f}")


if __name__ == "__main__":
    score_ranges(); example_trace(); steps_kept(); soft_against_real(); selected_curves()
