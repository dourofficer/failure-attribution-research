"""Train the step scorer with cross-entropy, optionally with a soft set-size loss (Work Package 1, Algorithm 1).

Inputs
    splits   {name: Split} on the training device (see cp_data), with at least `val` and the training splits
    hp       dict of hyperparameters:
               mode        "ce" | "size_fixed" | "dpsm" | "inbatch"
               cls_splits  splits carrying the classification loss (D_1, or D_1 and D_2 for full-data "ce")
               size_splits splits carrying the set-size loss (D_2); unused for "ce"
               lr, weight_decay, batch_size, epochs, alpha
               lam, tau    set-size loss weight and temperature ("size_fixed", "dpsm")
               q_fix       the constant threshold ("size_fixed")
               gamma, q0   threshold step size and initial value ("dpsm")
               arch, width, dropout   the scorer (see cp_scorer.build_scorer); defaults give the C002 scorer
               log_every   0 (default) or n: every n optimiser steps call on_step with both losses, the
                           threshold and the gradient norm of each loss
               probe_taus  "ce" only: temperatures at which the set-size loss, which this mode does not train
                           on, is measured at logging steps (threshold = the batch's (1 - alpha) label-score
                           quantile). Gives the gradient-norm ratio of the two losses.
               epoch_exact_q   log the exact (1 - alpha) label-score quantile on the labelled training split
                           every epoch (always on for "dpsm")
    seed
    on_step  optional callable receiving one dict per logging step

Outputs
    train()   {"logits": {split: [np.ndarray per trace]} at the best epoch, "history": one dict per epoch,
               "best_epoch", "best_val"}. The best epoch is the one with the lowest calibrated relative set
               size on validation at hp["alpha"] (two fixed halves, calibrate on one, score the other, both ways).

Losses (pi = softmax of the logits over the real steps of a trace, S = 1 - pi)
    classification   mean over B1 of -log(pi_y + eps)
    set size         mean over B2 of (1/T) sum_t sigmoid((q - 1 + pi_t) / tau), q not differentiated
    threshold step   q <- clip(q - gamma * (alpha - fraction of B1 with 1 - pi_y >= q), 0, 1), using pi from
                     before the encoder step
    in-batch ("inbatch", Algorithm 2): each batch of cls_splits is cut in two halves. The threshold is the exact
                     (1 - alpha)(1 + 1/n) quantile of the label scores of the first half (linear interpolation,
                     differentiated through the selected scores); both losses are taken on the second half with
                     that threshold. No threshold state, no set-size split; the last incomplete batch is dropped.

Logging never changes training: gradient norms come from extra backward passes over graphs that already exist,
and no extra forward pass (so no extra dropout draw) is made.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from src.utils import cp_eval
from src.utils.cp_data import Split, merge, pad_batch
from src.utils.cp_scorer import build_scorer

EPS = 1e-6


def cls_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    pi_y = torch.softmax(logits, dim=1).gather(1, y[:, None]).squeeze(1)
    return -torch.log(pi_y + EPS).mean()


def size_loss(logits: torch.Tensor, mask: torch.Tensor, q: float, tau: float) -> torch.Tensor:
    pi = torch.softmax(logits, dim=1)
    soft = torch.sigmoid((q - 1 + pi) / tau) * mask
    return (soft.sum(1) / mask.sum(1)).mean()


def threshold_step(q: float, s_label: torch.Tensor, alpha: float, gamma: float) -> float:
    miss = (s_label >= q).float().mean().item()
    return min(1.0, max(0.0, q - gamma * (alpha - miss)))


def inbatch_quantile(s_label: torch.Tensor, alpha: float) -> torch.Tensor:
    """The (1 - alpha)(1 + 1/n) empirical quantile of s_label [n], capped at the maximum; differentiable."""
    level = min(1.0, (1 - alpha) * (1 + 1 / len(s_label)))
    return torch.quantile(s_label, level, interpolation="linear")


def grad_norm(loss: torch.Tensor, params: list) -> float:
    """L2 norm of d loss / d params, leaving the graph in place for the training backward pass."""
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return math.sqrt(sum(float((g.double() ** 2).sum()) for g in grads if g is not None))


@torch.no_grad()
def predict(model, split: Split, batch_size: int = 256) -> list[np.ndarray]:
    model.eval()
    out = []
    for a in range(0, len(split), batch_size):
        idx = range(a, min(a + batch_size, len(split)))
        h, mask, _ = pad_batch(split, idx)
        logits = model(h, mask).cpu().numpy()
        out.extend(logits[b, : int(mask[b].sum())] for b in range(len(idx)))
    return out


def val_metric(logits: list[np.ndarray], y: np.ndarray, alpha: float) -> dict:
    scores = [cp_eval.hps(cp_eval.softmax(l)) for l in logits]
    return cp_eval.two_fold(scores, y, alpha, seed=0)


def train(splits: dict[str, Split], hp: dict, seed: int, eval_splits: list[str], progress=None, on_step=None) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d1 = merge(splits, hp["cls_splits"])
    d2 = merge(splits, hp["size_splits"]) if hp["mode"] in ("size_fixed", "dpsm") else None
    dev = d1.emb[0].device
    model = build_scorer(d1.emb[0].shape[1], hp).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    b = hp["batch_size"]
    inbatch = hp["mode"] == "inbatch"
    steps_per_epoch = len(d1) // b if inbatch else math.ceil(len(d1) / b)
    if steps_per_epoch == 0:
        raise ValueError(f"batch size {b} exceeds the {len(d1)} training traces")
    log_every, step = hp.get("log_every", 0), 0
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_epoch * hp["epochs"])
    q = hp.get("q0", 0.5) if hp["mode"] == "dpsm" else hp.get("q_fix")
    val_y = np.array(splits["val"].y)

    history, best = [], None
    for epoch in range(hp["epochs"]):
        model.train()
        perm1 = rng.permutation(len(d1))
        tot_cls = tot_size = tot_q = 0.0
        for s in range(steps_per_epoch):
            h, mask, y = pad_batch(d1, perm1[s * b : (s + 1) * b])
            logits = model(h, mask)
            if inbatch:
                half = len(y) // 2
                s_cal = 1 - torch.softmax(logits[:half], dim=1).gather(1, y[:half, None]).squeeze(1)
                q_batch = inbatch_quantile(s_cal, hp["alpha"])
                loss_c = cls_loss(logits[half:], y[half:])
                loss_s = size_loss(logits[half:], mask[half:], q_batch, hp["tau"])
                q = q_batch.item()
            else:
                loss_c = cls_loss(logits, y)
                loss_s = None
                if d2 is not None:
                    h2, mask2, _ = pad_batch(d2, rng.integers(0, len(d2), size=b))
                    loss_s = size_loss(model(h2, mask2), mask2, q, hp["tau"])
            loss = loss_c if loss_s is None else loss_c + hp["lam"] * loss_s
            if log_every and step % log_every == 0 and on_step is not None:
                rec = {"step": step, "epoch": epoch, "cls": loss_c.item(), "grad_cls": grad_norm(loss_c, params)}
                if loss_s is not None:
                    rec.update(size=loss_s.item(), q=q, grad_size=grad_norm(loss_s, params))
                for tau in hp.get("probe_taus", []) if loss_s is None else []:
                    s_lab = 1 - torch.softmax(logits.detach(), dim=1).gather(1, y[:, None]).squeeze(1)
                    q_probe = float(torch.quantile(s_lab, 1 - hp["alpha"]))
                    probe = size_loss(logits, mask, q_probe, tau)
                    rec.update({f"size_tau{tau}": probe.item(), f"grad_size_tau{tau}": grad_norm(probe, params), "q_probe": q_probe})
                on_step(rec)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if hp["mode"] == "dpsm":
                s_label = 1 - torch.softmax(logits.detach(), dim=1).gather(1, y[:, None]).squeeze(1)
                q = threshold_step(q, s_label, hp["alpha"], hp["gamma"])
            tot_cls += loss_c.item()
            tot_size += loss_s.item() if loss_s is not None else 0.0
            tot_q += q if inbatch else 0.0
        val_logits = predict(model, splits["val"])
        vm = val_metric(val_logits, val_y, hp["alpha"])
        row = {"epoch": epoch, "cls": tot_cls / steps_per_epoch, "size": tot_size / steps_per_epoch, "q": tot_q / steps_per_epoch if inbatch else q, **{f"val_{k}": v for k, v in vm.items()}}
        if hp["mode"] == "dpsm" or hp.get("epoch_exact_q"):   # pinball lag: the exact (1 - alpha) quantile of the label scores on D_1
            d1_scores = cp_eval.label_scores([cp_eval.hps(cp_eval.softmax(l)) for l in predict(model, d1)], np.array(d1.y))
            row["q_exact_d1"] = float(np.quantile(d1_scores, 1 - hp["alpha"]))
        history.append(row)
        if best is None or vm["size_rel"] < best["val"]["size_rel"]:
            best = {"epoch": epoch, "val": vm, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        if progress is not None:
            progress(row)

    model.load_state_dict(best["state"])
    return {
        "logits": {name: predict(model, splits[name]) for name in eval_splits},
        "history": history,
        "best_epoch": best["epoch"],
        "best_val": best["val"],
    }
