"""Check the PCA inputs against the reference cache and write a manifest.

Inputs
    config.resolved.yaml, <dir>/<backbone>_L{idx}.npz and .pca.npz written by build.py

Outputs
    <out>/manifest.json   per backbone and depth: steps, dims, fitting steps, share of variance kept at 64/128/256,
                          and the largest departure of the fitting-split covariance from the identity
    Exits non-zero if a file is missing, the traces of two files differ, a row count is wrong, a value is not
    finite, an input has fewer than params.k columns, or the fitting-split covariance is not the identity to
    within params.identity_tol. The smoke run is held to the same checks.

Usage
    uv run python -m src.experiments.c003_conformal_training_reduced_scorer.cp_pca_inputs.verify \
        --config <resolved> --dir <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def identity_gap(emb: np.ndarray) -> float:
    """Largest absolute entry of cov(emb) - I."""
    cov = np.cov(emb.astype(np.float64), rowvar=False)
    return float(np.abs(cov - np.eye(cov.shape[0])).max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    p = yaml.safe_load(args.config.read_text())["params"]
    files = sorted(f for f in args.dir.glob("*_L*.npz") if not f.name.endswith(".pca.npz"))
    backbones = {f.name.rsplit("_L", 1)[0] for f in files}
    if backbones != set(p["caches"]):
        raise SystemExit(f"backbones on disk {sorted(backbones)} differ from the config {sorted(p['caches'])}")
    first, items = None, {}
    for f in files:
        z, pz = np.load(f), np.load(f.with_suffix(".pca.npz"))
        meta = {k: z[k] for k in ("ids", "dataset", "split", "lengths", "y")}
        if first is None:
            first = meta
        elif any((meta[k] != first[k]).any() for k in meta):
            raise SystemExit(f"{f.name}: traces differ from {files[0].name}")
        emb = z["emb"]
        if emb.shape[0] != int(meta["lengths"].sum()) or not np.isfinite(emb).all():
            raise SystemExit(f"{f.name}: wrong rows or non-finite values")
        fit_steps = np.repeat(np.isin(meta["split"], p["fit_splits"]), meta["lengths"])
        if int(fit_steps.sum()) != int(pz["n_fit_steps"]):
            raise SystemExit(f"{f.name}: fitted on {int(pz['n_fit_steps'])} steps, the fitting splits hold {int(fit_steps.sum())}")
        gap = identity_gap(emb[fit_steps])
        if emb.shape[1] != p["k"] or gap > p["identity_tol"]:
            raise SystemExit(f"{f.name}: {emb.shape[1]} dims, fitting covariance off the identity by {gap:.4f}")
        vals, total = pz["eigvals"], float(pz["total_var"])
        items[f.stem] = {
            "steps": int(emb.shape[0]),
            "dims": int(emb.shape[1]),
            "fit_steps": int(pz["n_fit_steps"]),
            "variance_kept": {str(k): round(float(vals[:k].sum() / total), 4) for k in (64, 128, 256) if k <= len(vals)},
            "identity_gap_fit": round(gap, 5),
        }
    if len(files) != sum(1 for _ in args.dir.glob("*.pca.npz")) or not files:
        raise SystemExit("an output file is missing its PCA file, or nothing was written")
    traces = {}
    for d, s in zip(first["dataset"], first["split"]):
        traces[f"{d}/{s}"] = traces.get(f"{d}/{s}", 0) + 1
    manifest = {"traces": traces, "total_traces": int(len(first["ids"])), "fit_splits": p["fit_splits"], "inputs": items}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
