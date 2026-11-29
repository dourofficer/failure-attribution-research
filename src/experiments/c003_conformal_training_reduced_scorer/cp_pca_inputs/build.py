"""Fit whitened PCA on training steps and write the reduced step embeddings of every split.

Inputs
    config.resolved.yaml   params.caches {backbone: embedding cache dir}, params.splits_from (the backbone whose
                           cache defines which traces are used and their split), params.fit_splits, params.k
    <cache>/chunk*.npz     the caches written by the step-embedding experiments (see cp_step_embeddings_qwen3_emb8b)

Outputs, one pair per backbone and depth, skipped when already on disk
    <out>/<backbone>_L{idx}.npz       ids, dataset, split, lengths, y (as in the cache; split from `splits_from`)
                                      emb [sum(lengths), k] float16: whitened PCA scores, steps of all traces
                                      concatenated in order. Columns [:64] and [:128] are the smaller reductions.
    <out>/<backbone>_L{idx}.pca.npz   mean, components, eigvals, total_var, n_fit_steps

Usage
    uv run python -m src.experiments.c003_conformal_training_reduced_scorer.cp_pca_inputs.build \
        --config <resolved> --out <dir> [--smoke]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

from src.experiments.c003_conformal_training_reduced_scorer.cp_pca_inputs.pca import fit, transform


def read_meta(cache: Path) -> dict[str, np.ndarray]:
    """ids, dataset, split, lengths, y of every trace in a cache, in order, plus its layer indices."""
    files = sorted(cache.glob("chunk*.npz"))
    if not files:
        raise FileNotFoundError(f"no chunk*.npz in {cache}")
    cols = {k: [] for k in ("ids", "dataset", "split", "lengths", "y")}
    for path in files:
        z = np.load(path)
        for k in cols:
            cols[k].append(z[k])
    meta = {k: np.concatenate(v) for k, v in cols.items()}
    meta["layers"] = np.load(files[0])["layers"]
    return meta


def select(meta: dict, ref: dict) -> np.ndarray:
    """Positions in `meta` of the reference traces, in reference order. Lengths and labels must agree."""
    pos = {tid: i for i, tid in enumerate(meta["ids"].tolist())}
    missing = [tid for tid in ref["ids"].tolist() if tid not in pos]
    if missing:
        raise ValueError(f"{len(missing)} reference traces are not in the cache, e.g. {missing[:3]}")
    idx = np.array([pos[tid] for tid in ref["ids"].tolist()])
    if (meta["lengths"][idx] != ref["lengths"]).any() or (meta["y"][idx] != ref["y"]).any():
        raise ValueError("lengths or labels differ between the cache and the reference")
    return idx


def load_layer(cache: Path, layer: int, keep: np.ndarray, desc: str) -> list[np.ndarray]:
    """Per-trace [T, d] float16 arrays of one layer for the traces at positions `keep`, in that order."""
    want = {int(i): r for r, i in enumerate(keep)}
    out: list = [None] * len(keep)
    start = 0
    for path in tqdm(sorted(cache.glob("chunk*.npz")), desc=desc, unit="chunk"):
        z = np.load(path)
        lengths = z["lengths"]
        hits = [i for i in range(len(lengths)) if start + i in want]
        if hits:
            emb, bounds = z[f"emb_L{layer}"], np.concatenate([[0], np.cumsum(lengths)])
            for i in hits:
                out[want[start + i]] = emb[bounds[i] : bounds[i + 1]]
        start += len(lengths)
    return out


def blocks_of(traces: list[np.ndarray], rows: int = 16384):
    """Concatenate per-trace arrays into blocks of about `rows` steps."""
    buf, n = [], 0
    for t in traces:
        buf.append(t)
        n += len(t)
        if n >= rows:
            yield np.concatenate(buf)
            buf, n = [], 0
    if buf:
        yield np.concatenate(buf)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    p = yaml.safe_load(args.config.read_text())["params"]
    caches = {b: Path(d) for b, d in p["caches"].items()}
    ref_dir = caches[p["splits_from"]]
    if args.smoke:   # the smoke cache of the reference backbone names a handful of traces per split
        ref_dir = ref_dir.parent / "smoke" / ref_dir.name
        caches[p["splits_from"]] = ref_dir
    ref = read_meta(ref_dir)
    fit_rows = np.isin(ref["split"], p["fit_splits"])
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(ref['ids'])} traces, {int(fit_rows.sum())} in the fitting splits {p['fit_splits']}, device {device}")

    for backbone, cache in caches.items():
        meta = read_meta(cache)
        keep = select(meta, ref)
        for layer in meta["layers"].tolist():
            dst = args.out / f"{backbone}_L{layer}.npz"
            if dst.exists() and dst.with_suffix(".pca.npz").exists():
                print(f"{dst.name}: on disk, skipping")
                continue
            traces = load_layer(cache, layer, keep, f"{backbone} L{layer}")
            pca = fit(blocks_of([t for t, f in zip(traces, fit_rows) if f]), p["k"], device)
            emb = np.concatenate([transform(pca, b).cpu().numpy() for b in blocks_of(traces)]).astype(np.float16)
            if not np.isfinite(emb).all():
                raise ValueError(f"{dst.name}: non-finite values after whitening")
            for path, arrays in (
                (dst.with_suffix(".pca.npz"), dict(
                    mean=pca.mean.cpu().numpy(), components=pca.components.cpu().numpy().astype(np.float32),
                    eigvals=pca.eigvals.cpu().numpy(), total_var=pca.total_var, n_fit_steps=pca.n)),
                (dst, dict(ids=ref["ids"], dataset=ref["dataset"], split=ref["split"], lengths=ref["lengths"],
                           y=ref["y"], emb=emb)),
            ):
                tmp = path.with_name("." + path.name + ".tmp.npz")
                np.savez(tmp, **arrays)
                os.replace(tmp, path)
            shares = "  ".join(f"k={k}: {pca.explained(k):.3f}" for k in (64, 128, 256) if k <= len(pca.eigvals))
            print(f"{dst.name}: {emb.shape[0]} steps -> {emb.shape[1]} dims, fitted on {pca.n} steps, variance kept {shares}")


if __name__ == "__main__":
    main()
