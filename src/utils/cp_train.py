"""Train the step scorer with cross-entropy, optionally with a soft set-size loss (Work Package 1, Algorithm 1).

Inputs
    splits   {name: Split} on the training device (see cp_data), with at least `val` and the training splits
    hp       dict of hyperparameters:
               mode        "ce" | "size_fixed" | "dpsm" | "inbatch" | "dpsm_half"
               cls_splits  splits carrying the classification loss (D_1, or D_1 and D_2 for full-data "ce")
               size_splits splits carrying the set-size loss (D_2); unused for "ce"
               lr, weight_decay, batch_size, epochs, alpha
               lam, tau    set-size loss weight and temperature ("size_fixed", "dpsm", "inbatch")
               size_space  "prob" (default): soft membership sigmoid((q - 1 + pi) / tau), the loss of C002 / C003;
                           "log": sigmoid((log pi - log(1 - q)) / tau), the same sets measured in log-probability
               size_form   "mean" (default): the mean soft relative set size; "budget": per trace, the soft count
                           above its budget ceil((1 - budget_rho) * T), divided by T, zero when under budget
               budget_rho  target reduction of the set for size_form "budget" (0.7 keeps at most 30% of the steps)
               q_fix       the constant threshold ("size_fixed")
               gamma, q0   threshold step size and initial value ("dpsm", "dpsm_half"); q0 "exact" starts at the exact
                           (1 - alpha) quantile of the initial model's label scores on cls_splits
               arch, width, dropout, layers   the scorer (see cp_scorer.build_scorer); defaults give the C002 scorer
               standardize false (default) or true: every input dimension is standardised with the mean and std over
                           all real steps of cls_splits (input_stats), held as buffers of the model
               schedule    "cosine" (default: cosine annealing to 0 over all steps; with `warmup_epochs` > 0, a linear
                           warm-up over those epochs, then cosine annealing to 0 over the remaining steps) or
                           "constant" (linear warm-up over `warmup_epochs` epochs, default 0, then the constant rate)
                           or "step" (the same warm-up, then the rate is multiplied by `lr_gamma`, default 0.1, after
                           each epoch count in `lr_milestones`, e.g. [100, 150])
               input_dropout, input_noise   0 (default) or p / s, with standardize only: during training, dropout of
                           share p (rescaled) or Gaussian noise of std s on the standardised inputs (cp_scorer)
               init_from   optional path of a saved state dict (as written by cp_sweep.save_run, `<stem>.last.pt`) to
                           start from; it includes the standardisation statistics
               save_last   false (default) or true: also return the logits and the model state of the last epoch
               save_every  0 (default) or n: also return the model state after every n-th epoch, as "periodic"
                           {epoch counted from 1: state dict (CPU tensors)}; it does not change training
               log_every   0 (default) or n: every n optimiser steps call on_step with both losses, the
                           threshold and the gradient norm of each loss
               log_grads   true (default) or false: with false the logging steps record the loss values and the
                           threshold only, without the extra backward passes of the gradient norms (cheap enough
                           for log_every 1)
               train_subset  0 / absent (default: every trace of cls_splits) or n: train on n traces of cls_splits,
                           the first n of a fixed permutation drawn with `subset_seed` (default 0), kept in their
                           original order; subsets of one seed are nested (n < m: the n traces are among the m).
                           Everything computed on cls_splits (standardisation statistics, the exact quantile) uses
                           the subset only
               best_alphas list of alphas (default none): also keep, for each, the epoch with the lowest calibrated
                           relative set size on validation at that alpha, with its logits and its model state; the
                           validation relative set size and coverage at each are added to every history row as
                           val_size_rel_a<alpha> and val_coverage_a<alpha>
               best_top1   false (default) or true: also keep the epoch with the highest validation top-1 (ties: the
                           earliest), with its logits and its model state; it does not depend on alpha
               best_val_loss  false (default) or true: also keep the epoch with the lowest `val_loss` (ties: the
                           earliest), with its logits and state; turns on `val_loss`
               val_soft    list (default none) of {name, size_space, tau}: soft set-size losses (size_form "mean")
                           evaluated on validation every epoch at the threshold calibrated on validation at alpha with
                           the two-fold protocol of the validation set size (two fixed halves; calibrate on one, take
                           the soft size on the other, both ways, average): `val_soft_size_<name>`. For each, the epoch
                           with the lowest value (ties: the earliest) is kept as "best_val_soft_size_<name>". It only
                           evaluates, so it also works under "ce" (for controls)
               log_val_loss  false (default) or true: add `val_loss`, the mean validation classification loss
                           -log(pi_y + eps) of the epoch (model in eval mode), to every history row
               probe_taus  "ce" only: temperatures at which the set-size loss, which this mode does not train
                           on, is measured at logging steps (threshold = the batch's (1 - alpha) label-score
                           quantile). Gives the gradient-norm ratio of the two losses.
               probes      "ce" only: list of {name, alpha, tau, size_space, size_form, budget_rho, through_q}. Each
                           is a set-size loss measured, not trained on, at logging steps (keys size_<name>,
                           grad_size_<name>, q_<name>). The threshold is the batch's (1 - alpha) label-score quantile,
                           held constant; with through_q it is the in-batch quantile of the first half of the batch,
                           differentiated, and the loss is taken on the second half (as in "inbatch").
               epoch_exact_q   log the exact (1 - alpha) label-score quantile on the labelled training split
                           every epoch (always on for "dpsm" and "dpsm_half")
    seed
    on_step  optional callable receiving one dict per logging step

Outputs
    train()   {"logits": {split: [np.ndarray per trace]} at the best epoch, "history": one dict per epoch,
               "best_epoch", "best_val"}; with save_last also "logits_last", "state_last" (CPU tensors),
               "last_epoch", "last_val"; with best_alphas also "best_by_alpha" {str(alpha): {"epoch", "val",
               "logits", "state"}}; with best_top1, best_val_loss and val_soft also "best_top1", "best_val_loss" and
               "best_val_soft_size_<name>" {"epoch", "val", "value", "logits", "state"} (value: the criterion at that epoch). The best epoch is the one with the lowest calibrated relative set
               size on validation at hp["alpha"] (two fixed halves, calibrate on one, score the other, both ways).

Losses (pi = softmax of the logits over the real steps of a trace, S = 1 - pi)
    classification   mean over B1 of -log(pi_y + eps)
    set size         mean over B2 of (1/T) sum_t m_t, with soft membership m_t = sigmoid((q - 1 + pi_t) / tau)
                     ("prob") or sigmoid((log pi_t - log(1 - q)) / tau) ("log"); q not differentiated
    budget           mean over B2 of max(0, sum_t m_t - ceil((1 - rho) T)) / T
    threshold step   q <- clip(q - gamma * (alpha - fraction of B1 with 1 - pi_y >= q), 0, 1), using pi from
                     before the encoder step
    in-batch ("inbatch", Algorithm 2): each batch of cls_splits is cut in two halves. The threshold is the exact
                     (1 - alpha)(1 + 1/n) quantile of the label scores of the first half (linear interpolation,
                     differentiated through the selected scores); both losses are taken on the second half with
                     that threshold. No threshold state, no set-size split; the last incomplete batch is dropped.
    half-batch learned threshold ("dpsm_half", the layout of the DPSM reference code): each batch of cls_splits is
                     cut in two halves; classification loss on the whole batch, set-size loss on the second half with
                     the current threshold q (not differentiated), then the threshold step on the first half's label
                     scores from before the encoder step. No set-size split; the last incomplete batch is dropped.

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


def soft_membership(logits: torch.Tensor, mask: torch.Tensor, q, tau: float, space: str = "prob") -> torch.Tensor:
    """Soft indicator of pi_t >= 1 - q per step [B, T], zero on padding. q is a float or a 0-dim tensor."""
    if space == "log":
        log_pi = torch.log_softmax(logits, dim=1)
        log_cut = torch.log(torch.clamp(1 - torch.as_tensor(q, dtype=logits.dtype, device=logits.device), min=EPS))
        return torch.sigmoid((log_pi - log_cut) / tau) * mask
    if space != "prob":
        raise ValueError(f"unknown size_space {space!r}")
    return torch.sigmoid((q - 1 + torch.softmax(logits, dim=1)) / tau) * mask


def size_loss(logits: torch.Tensor, mask: torch.Tensor, q, tau: float, space: str = "prob", form: str = "mean", rho: float | None = None) -> torch.Tensor:
    count = soft_membership(logits, mask, q, tau, space).sum(1)
    length = mask.sum(1)
    if form == "budget":
        budget = torch.ceil((1 - rho) * length - 1e-9)      # the target number of kept steps, rounded up
        return (torch.relu(count - budget) / length).mean()
    if form != "mean":
        raise ValueError(f"unknown size_form {form!r}")
    return (count / length).mean()


def size_args(hp: dict) -> dict:
    return {"tau": hp["tau"], "space": hp.get("size_space", "prob"), "form": hp.get("size_form", "mean"), "rho": hp.get("budget_rho")}


def probe_loss(logits: torch.Tensor, mask: torch.Tensor, y: torch.Tensor, probe: dict) -> tuple[torch.Tensor, float]:
    """One measured set-size loss and its threshold (see `probes` in the module docstring)."""
    kw = size_args(probe)
    if probe.get("through_q"):
        half = len(y) // 2
        s_cal = 1 - torch.softmax(logits[:half], dim=1).gather(1, y[:half, None]).squeeze(1)
        q = inbatch_quantile(s_cal, probe["alpha"])
        return size_loss(logits[half:], mask[half:], q, **kw), q.item()
    s_lab = 1 - torch.softmax(logits.detach(), dim=1).gather(1, y[:, None]).squeeze(1)
    q = float(torch.quantile(s_lab, 1 - probe["alpha"]))
    return size_loss(logits, mask, q, **kw), q


def threshold_step(q: float, s_label: torch.Tensor, alpha: float, gamma: float) -> float:
    miss = (s_label >= q).float().mean().item()
    return min(1.0, max(0.0, q - gamma * (alpha - miss)))


def inbatch_quantile(s_label: torch.Tensor, alpha: float) -> torch.Tensor:
    """The (1 - alpha)(1 + 1/n) empirical quantile of s_label [n], capped at the maximum; differentiable."""
    level = min(1.0, (1 - alpha) * (1 + 1 / len(s_label)))
    return torch.quantile(s_label, level, interpolation="linear")


def input_stats(split: Split) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-dimension mean and standard deviation over all real steps of a split (float64, two passes, float32 out).
    A dimension with zero spread gets std 1."""
    n = sum(len(e) for e in split.emb)
    mean = sum(e.double().sum(0) for e in split.emb) / n
    var = sum(((e.double() - mean) ** 2).sum(0) for e in split.emb) / n
    std = var.sqrt()
    std = torch.where(std > 0, std, torch.ones_like(std))
    return mean.float(), std.float()


def nested_subset(split: Split, n: int, seed: int = 0) -> Split:
    """The first n traces of a fixed permutation of the split (seeded), in their original order. For one seed and
    split, the subset of n traces is contained in the subset of any m > n."""
    if not 0 < n <= len(split):
        raise ValueError(f"train_subset {n} is not between 1 and the {len(split)} training traces")
    keep = np.sort(np.random.default_rng(seed).permutation(len(split))[:n])
    return Split([split.emb[i] for i in keep], [split.y[i] for i in keep], [split.ids[i] for i in keep])


def make_scheduler(opt, hp: dict, steps_per_epoch: int):
    total = steps_per_epoch * hp["epochs"]
    kind = hp.get("schedule", "cosine")
    warm = hp.get("warmup_epochs", 0) * steps_per_epoch
    if kind == "cosine" and not warm:
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    if kind == "cosine":   # linear warm-up, then cosine annealing to 0 over the remaining steps
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    if kind == "step":     # linear warm-up, then the rate times lr_gamma after each epoch of lr_milestones
        edges, gamma = [m * steps_per_epoch for m in hp["lr_milestones"]], hp.get("lr_gamma", 0.1)
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (min(1.0, (s + 1) / warm) if warm else 1.0) * gamma ** sum(s >= e for e in edges))
    if kind != "constant":
        raise ValueError(f"unknown schedule {kind!r}")
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) if warm else 1.0)


def label_quantile(model, split: Split, alpha: float) -> float:
    """The exact (1 - alpha) quantile of the label scores 1 - pi_y of a split."""
    scores = cp_eval.label_scores([cp_eval.hps(cp_eval.softmax(l)) for l in predict(model, split)], np.array(split.y))
    return float(np.quantile(scores, 1 - alpha))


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


def val_loss(logits: list[np.ndarray], y: np.ndarray) -> float:
    """Mean over traces of -log(pi_y + EPS), the classification loss of training, on saved logits."""
    return float(np.mean([-np.log(cp_eval.softmax(l)[t] + EPS) for l, t in zip(logits, y)]))


def soft_size_np(logits: list[np.ndarray], q: float, tau: float, space: str = "prob") -> float:
    """The mean soft relative set size (size_form "mean") of saved logits at threshold q, as size_loss computes it."""
    from scipy.special import expit

    vals = []
    for l in logits:
        pi = cp_eval.softmax(l)
        if space == "log":
            with np.errstate(divide="ignore"):
                x = (np.log(pi) - np.log(max(1 - q, EPS))) / tau
        elif space == "prob":
            x = (q - 1 + pi) / tau
        else:
            raise ValueError(f"unknown size_space {space!r}")
        vals.append(float(expit(x).mean()))
    return float(np.mean(vals))


KEEP = {"best_top1": ("val_top1", 1), "best_val_loss": ("val_loss", -1)}


def two_fold_soft(logits: list[np.ndarray], y: np.ndarray, alpha: float, tau: float, space: str, seed: int = 0) -> float:
    """Soft relative set size on validation with the protocol of cp_eval.two_fold: the same two fixed halves; the
    threshold is calibrated on one half (split conformal at alpha) and the soft size taken on the other, both ways."""
    perm = np.random.default_rng(seed).permutation(len(logits))
    a, b = perm[: len(perm) // 2], perm[len(perm) // 2 :]
    scores = [cp_eval.hps(cp_eval.softmax(l)) for l in logits]
    out = []
    for cal, ev in ((a, b), (b, a)):
        q = cp_eval.calibrate(cp_eval.label_scores([scores[i] for i in cal], y[cal]), alpha)
        out.append(soft_size_np([logits[i] for i in ev], q, tau, space))
    return float(np.mean(out))


def train(splits: dict[str, Split], hp: dict, seed: int, eval_splits: list[str], progress=None, on_step=None) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d1 = merge(splits, hp["cls_splits"])
    if hp.get("train_subset"):
        d1 = nested_subset(d1, hp["train_subset"], hp.get("subset_seed", 0))
    d2 = merge(splits, hp["size_splits"]) if hp["mode"] in ("size_fixed", "dpsm") else None
    dev = d1.emb[0].device
    model = build_scorer(d1.emb[0].shape[1], hp).to(dev)
    if hp.get("standardize"):
        mean, std = input_stats(d1)
        model.mean.copy_(mean)
        model.std.copy_(std)
    if hp.get("init_from"):
        model.load_state_dict(torch.load(hp["init_from"], map_location=dev))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    b = hp["batch_size"]
    inbatch = hp["mode"] == "inbatch"
    halves = hp["mode"] in ("inbatch", "dpsm_half")
    learned = hp["mode"] in ("dpsm", "dpsm_half")
    steps_per_epoch = len(d1) // b if halves else math.ceil(len(d1) / b)
    if steps_per_epoch == 0:
        raise ValueError(f"batch size {b} exceeds the {len(d1)} training traces")
    log_every, step = hp.get("log_every", 0), 0
    log_grads = hp.get("log_grads", True)
    best_alphas = [float(a) for a in hp.get("best_alphas") or []]
    best_at: dict[float, dict] = {}
    keep = {name: crit for name, crit in KEEP.items() if hp.get(name)}
    soft_forms = hp.get("val_soft") or []
    keep.update({f"best_val_soft_size_{f['name']}": (f"val_soft_size_{f['name']}", -1) for f in soft_forms})
    kept: dict[str, dict] = {}
    want_loss = hp.get("log_val_loss") or hp.get("best_val_loss")
    sched = make_scheduler(opt, hp, steps_per_epoch)
    q = hp.get("q0", 0.5) if learned else hp.get("q_fix")
    if learned and q == "exact":
        q = label_quantile(model, d1, hp["alpha"])
    val_y = np.array(splits["val"].y)

    history, best, periodic = [], None, {}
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
                loss_s = size_loss(logits[half:], mask[half:], q_batch, **size_args(hp))
                q = q_batch.item()
            elif hp["mode"] == "dpsm_half":
                half = len(y) // 2
                loss_c = cls_loss(logits, y)
                loss_s = size_loss(logits[half:], mask[half:], q, **size_args(hp))
            else:
                loss_c = cls_loss(logits, y)
                loss_s = None
                if d2 is not None:
                    h2, mask2, _ = pad_batch(d2, rng.integers(0, len(d2), size=b))
                    loss_s = size_loss(model(h2, mask2), mask2, q, **size_args(hp))
            loss = loss_c if loss_s is None else loss_c + hp["lam"] * loss_s
            if log_every and step % log_every == 0 and on_step is not None and not log_grads:
                rec = {"step": step, "epoch": epoch, "cls": loss_c.item()}   # loss values only, no extra backward pass
                if loss_s is not None:
                    rec.update(size=loss_s.item(), q=q)
                on_step(rec)
            elif log_every and step % log_every == 0 and on_step is not None:
                rec = {"step": step, "epoch": epoch, "cls": loss_c.item(), "grad_cls": grad_norm(loss_c, params)}
                if loss_s is not None:
                    rec.update(size=loss_s.item(), q=q, grad_size=grad_norm(loss_s, params))
                for tau in hp.get("probe_taus", []) if loss_s is None else []:
                    s_lab = 1 - torch.softmax(logits.detach(), dim=1).gather(1, y[:, None]).squeeze(1)
                    q_probe = float(torch.quantile(s_lab, 1 - hp["alpha"]))
                    probe = size_loss(logits, mask, q_probe, tau)
                    rec.update({f"size_tau{tau}": probe.item(), f"grad_size_tau{tau}": grad_norm(probe, params), "q_probe": q_probe})
                for pr in hp.get("probes", []) if loss_s is None else []:
                    probe, q_probe = probe_loss(logits, mask, y, pr)
                    g = grad_norm(probe, params) if probe.requires_grad and probe.grad_fn is not None else 0.0
                    rec.update({f"size_{pr['name']}": probe.item(), f"grad_size_{pr['name']}": g, f"q_{pr['name']}": q_probe})
                on_step(rec)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if learned:
                n_upd = len(y) // 2 if hp["mode"] == "dpsm_half" else len(y)
                s_label = 1 - torch.softmax(logits[:n_upd].detach(), dim=1).gather(1, y[:n_upd, None]).squeeze(1)
                q = threshold_step(q, s_label, hp["alpha"], hp["gamma"])
            tot_cls += loss_c.item()
            tot_size += loss_s.item() if loss_s is not None else 0.0
            tot_q += q if inbatch else 0.0
        val_logits = predict(model, splits["val"])
        vm = val_metric(val_logits, val_y, hp["alpha"])
        row = {"epoch": epoch, "cls": tot_cls / steps_per_epoch, "size": tot_size / steps_per_epoch, "q": tot_q / steps_per_epoch if inbatch else q, **{f"val_{k}": v for k, v in vm.items()}}
        if learned or hp.get("epoch_exact_q"):   # pinball lag: the exact (1 - alpha) quantile of the label scores on D_1
            row["q_exact_d1"] = label_quantile(model, d1, hp["alpha"])
        if want_loss:
            row["val_loss"] = val_loss(val_logits, val_y)
        for f in soft_forms:
            row[f"val_soft_size_{f['name']}"] = two_fold_soft(val_logits, val_y, hp["alpha"], f["tau"], f.get("size_space", "prob"))
        for name, (key, sign) in keep.items():     # strict improvement: ties keep the earliest epoch
            if key in row and (name not in kept or sign * row[key] > sign * kept[name]["value"]):
                kept[name] = {"epoch": epoch, "val": vm, "value": row[key], "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        for a in best_alphas:                    # the best epoch at each further alpha
            va = vm if a == hp["alpha"] else val_metric(val_logits, val_y, a)
            row.update({f"val_size_rel_a{a}": va["size_rel"], f"val_coverage_a{a}": va["coverage"]})
            if a not in best_at or va["size_rel"] < best_at[a]["val"]["size_rel"]:
                best_at[a] = {"epoch": epoch, "val": va, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        history.append(row)
        if hp.get("save_every") and (epoch + 1) % hp["save_every"] == 0:
            periodic[epoch + 1] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best is None or vm["size_rel"] < best["val"]["size_rel"]:
            best = {"epoch": epoch, "val": vm, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        if progress is not None:
            progress(row)

    last = {}
    if hp.get("save_last"):
        last = {
            "logits_last": {name: predict(model, splits[name]) for name in eval_splits},
            "state_last": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "last_epoch": len(history) - 1,
            "last_val": vm,
        }
    if periodic:
        last["periodic"] = periodic
    by_alpha = {}
    for a, b_a in best_at.items():
        model.load_state_dict(b_a["state"])
        by_alpha[str(a)] = {"epoch": b_a["epoch"], "val": b_a["val"], "logits": {name: predict(model, splits[name]) for name in eval_splits},
                            "state": {k: v.cpu() for k, v in b_a["state"].items()}}
    top1 = {}
    for name, b in kept.items():
        model.load_state_dict(b["state"])
        top1[name] = {"epoch": b["epoch"], "val": b["val"], "value": b["value"], "logits": {s: predict(model, splits[s]) for s in eval_splits},
                      "state": {k: v.cpu() for k, v in b["state"].items()}}
    model.load_state_dict(best["state"])
    return {
        "logits": {name: predict(model, splits[name]) for name in eval_splits},
        "history": history,
        "best_epoch": best["epoch"],
        "best_val": best["val"],
        **last,
        **({"best_by_alpha": by_alpha} if by_alpha else {}),
        **top1,
    }
