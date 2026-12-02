"""Check the embedding cache against the splits, write a manifest and the final results.md.

Inputs
    config.resolved.yaml, <splits>/<dataset_id>.jsonl, <splits>/summary.json, <emb>/chunk*.npz,
    <emb>/kernels_shard*.json, params.check_layer (the layer read back through src.utils.cp_data.load_cache)

Outputs
    <out>/manifest.json   traces and steps per (dataset, split), layers, width, token-count quantiles, chunks,
                          bytes on disk, linear-attention kernels
    <out>/results.md      the split summary of splits.py plus the cache description
    Exits non-zero if a chunk is missing, ids are out of order, a length or label disagrees with the splits,
    an embedding array has the wrong number of rows, a value is not finite, a problem sits in two splits,
    the shards ran on different kernels, or load_cache(<emb>, check_layer) does not return the split traces.

Usage
    uv run python -m src.experiments.c006_conformal_training_prm800k.cp_step_embeddings_prm800k.verify \
        --config <resolved> --splits <dir> --emb <dir> --out <dir> [--smoke]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from src.experiments.c006_conformal_training_prm800k.cp_step_embeddings_prm800k.extract import chunks_of, load_rows
from src.experiments.c006_conformal_training_prm800k.cp_step_embeddings_prm800k.splits import results_md
from src.utils.cp_data import load_cache


def problem_overlap(rows: list[dict]) -> list[str]:
    """Problems whose traces sit in more than one split."""
    splits_of = defaultdict(set)
    for r in rows:
        splits_of[r["task_id"]].add(r["split"])
    return sorted(p for p, s in splits_of.items() if len(s) > 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--emb", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    rows = load_rows(cfg, args.splits)
    if bad := problem_overlap(rows):
        raise SystemExit(f"{len(bad)} problems sit in two splits, e.g. {bad[:3]}")
    traces, steps, n_tokens = Counter(), Counter(), []
    layers = width = None
    chunks = chunks_of(len(rows), cfg["params"]["chunk_size"])
    for c, rng in enumerate(tqdm(chunks, desc="verify", unit="chunk")):
        path = args.emb / f"chunk{c:05d}.npz"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        z = np.load(path)
        chunk = [rows[i] for i in rng]
        if list(z["ids"]) != [r["id"] for r in chunk] or list(z["split"]) != [r["split"] for r in chunk]:
            raise SystemExit(f"{path}: ids or splits differ from the splits")
        if list(z["lengths"]) != [r["num_steps"] for r in chunk] or list(z["y"]) != [r["y"] for r in chunk]:
            raise SystemExit(f"{path}: lengths or labels differ from the splits")
        if layers is None:
            layers = z["layers"].tolist()
        elif z["layers"].tolist() != layers:
            raise SystemExit(f"{path}: layers {z['layers'].tolist()} differ from {layers}")
        for idx in layers:
            emb = z[f"emb_L{idx}"]
            if emb.shape[0] != int(z["lengths"].sum()) or not np.isfinite(emb).all():
                raise SystemExit(f"{path}: emb_L{idx} has wrong rows or non-finite values")
            width = emb.shape[1]
        for r in chunk:
            traces[f"{r['dataset']}/{r['split']}"] += 1
            steps[f"{r['dataset']}/{r['split']}"] += r["num_steps"]
        n_tokens.extend(z["n_tokens"].tolist())
    extra = sorted(p.name for p in args.emb.glob("chunk*.npz"))[len(chunks):]
    if extra:
        raise SystemExit(f"chunks beyond the splits: {extra[:3]}")

    kernels = {json.dumps(json.loads(p.read_text()), sort_keys=True) for p in args.emb.glob("kernels_shard*.json")}
    if len(kernels) > 1:
        raise SystemExit(f"shards ran on different linear-attention kernels: {kernels}")

    # the training code's loader, with no split_of: the cache's own split labels must give back the splits
    check_layer = cfg["params"]["check_layer"]
    loaded = load_cache(args.emb, check_layer)
    want = defaultdict(list)
    for r in rows:
        want[r["split"]].append((r["id"], r["y"], r["num_steps"]))
    got = {s: list(zip(sp.ids, sp.y, sp.lengths.tolist())) for s, sp in loaded.items()}
    if got != dict(want):
        raise SystemExit(f"load_cache(emb, {check_layer}) disagrees with the splits")

    manifest = {
        "traces": dict(traces),
        "steps": dict(steps),
        "total_traces": len(rows),
        "layers": layers,
        "width": width,
        "n_tokens_q50_q99_max": np.quantile(n_tokens, [0.5, 0.99, 1.0]).astype(int).tolist(),
        "chunks": len(chunks),
        "bytes": sum(p.stat().st_size for p in args.emb.glob("chunk*.npz")),
        "kernels": json.loads(kernels.pop()) if kernels else "unknown (no kernels_shard*.json)",
        "load_cache_check": {"layer": check_layer, "splits": {s: len(v) for s, v in got.items()}},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    summaries = json.loads((args.splits / "summary.json").read_text())
    (args.out / "results.md").write_text(results_md(summaries, manifest, smoke=args.smoke))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
