"""Check the embedding cache against the splits and write a manifest.

Inputs
    config.resolved.yaml, <splits>/<dataset_id>.jsonl, <emb>/chunk*.npz
    params.reference_cache   the Qwen3.5-9B cache of campaign C002 (ids, lengths and labels are read, no embeddings)

Outputs
    <out>/manifest.json   traces and steps per (dataset, split), layers, embedding width, token-count quantiles
    Exits non-zero if a chunk is missing, ids are out of order, a length or label disagrees with the splits,
    an embedding array has the wrong number of rows, a value is not finite, or the traces do not line up with
    the reference cache (same ids, lengths and labels in the same order; with --smoke, an ordered subset).

Usage
    uv run python -m src.experiments.c003_conformal_training_reduced_scorer.cp_step_embeddings_qwen3_emb8b.verify --config <resolved> --splits <dir> --emb <dir> --out <dir> [--smoke]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from src.experiments.c003_conformal_training_reduced_scorer.cp_step_embeddings_qwen3_emb8b.extract import chunks_of, load_rows


def reference_rows(emb_dir: Path) -> list[tuple[str, int, int]]:
    """(id, length, label) of every trace in a cache, in cache order."""
    out = []
    for path in sorted(Path(emb_dir).glob("chunk*.npz")):
        z = np.load(path)
        out.extend(zip(z["ids"].tolist(), z["lengths"].tolist(), z["y"].tolist()))
    return out


def misalignment(rows: list[tuple[str, int, int]], ref: list[tuple[str, int, int]], subset: bool) -> str | None:
    """None if `rows` equals `ref` (or, with `subset`, is an ordered subsequence of it), else what differs."""
    if not subset:
        if len(rows) != len(ref):
            return f"{len(rows)} traces against {len(ref)} in the reference"
        bad = next((i for i, (a, b) in enumerate(zip(rows, ref)) if a != b), None)
        return None if bad is None else f"row {bad}: {rows[bad]} against {ref[bad]}"
    it = iter(ref)
    for r in rows:
        if not any(r == x for x in it):   # consumes the reference up to the match
            return f"{r} is missing from the reference, or out of order"
    return None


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
    traces, steps, n_tokens = Counter(), Counter(), []
    layers = width = None
    for c, rng in enumerate(tqdm(chunks_of(len(rows), cfg["params"]["chunk_size"]), desc="verify", unit="chunk")):
        path = args.emb / f"chunk{c:05d}.npz"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        z = np.load(path)
        chunk = [rows[i] for i in rng]
        if list(z["ids"]) != [r["id"] for r in chunk]:
            raise SystemExit(f"{path}: ids differ from the splits")
        if list(z["lengths"]) != [r["num_steps"] for r in chunk] or list(z["y"]) != [r["y"] for r in chunk]:
            raise SystemExit(f"{path}: lengths or labels differ from the splits")
        if layers is None:
            layers = z["layers"].tolist()
        for idx in layers:
            emb = z[f"emb_L{idx}"]
            if emb.shape[0] != int(z["lengths"].sum()) or not np.isfinite(emb).all():
                raise SystemExit(f"{path}: emb_L{idx} has wrong rows or non-finite values")
            width = emb.shape[1]
        for r in chunk:
            traces[f"{r['dataset']}/{r['split']}"] += 1
            steps[f"{r['dataset']}/{r['split']}"] += r["num_steps"]
        n_tokens.extend(z["n_tokens"].tolist())

    ref = reference_rows(Path(cfg["params"]["reference_cache"]))
    if not ref:
        raise SystemExit(f"no reference cache at {cfg['params']['reference_cache']}")
    why = misalignment([(r["id"], r["num_steps"], r["y"]) for r in rows], ref, subset=args.smoke)
    if why is not None:
        raise SystemExit(f"cache does not line up with the reference: {why}")

    q = np.quantile(n_tokens, [0.5, 0.99, 1.0]).astype(int).tolist()
    manifest = {
        "traces": dict(traces),
        "steps": dict(steps),
        "total_traces": len(rows),
        "layers": layers,
        "width": width,
        "n_tokens_q50_q99_max": q,
        "aligned_with": cfg["params"]["reference_cache"],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
