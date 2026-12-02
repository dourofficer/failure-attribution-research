"""Build problem-disjoint splits of failed, first-error-labelled PRM800K traces, keeping every kept trace of a problem.

Inputs
    config.resolved.yaml   the dataset setup (path, filter, exclude_prompts_of, group_key, seed, splits) and
                           params.smoke_per_split
    the normalized JSONL file the setup points to, and the one named by `exclude_prompts_of`

Outputs
    <out>/<dataset_id>.jsonl   one record per kept trace: id, task_id, dataset, subset, split, prompt, steps,
                               num_steps, y (first error step, 0-indexed); grouped by split in setup order,
                               problems in seeded order, the traces of a problem sorted by id
    <out>/summary.json         per dataset: traces seen, dropped per reason, problems and traces per split,
                               length statistics per split (see length_stats)
    <results>                  results.md, the same numbers as tables (rewritten later by verify.py with the cache)

Rules
    1. A trace is dropped by the filter (no_error, too_short, too_long, empty_step), first match wins.
    2. A problem is dropped whole if the whitespace-normalised prompt of any of its kept traces appears in the
       `exclude_prompts_of` file (reason processbench_overlap, counted in traces and in problems).
    3. Problems are ordered by a seeded hash of their group key and cut in the order the setup lists its
       splits; a size of `rest` (or `all`) takes every remaining problem. Every kept trace of a problem goes
       to the problem's split.

Usage
    uv run python -m src.experiments.c006_conformal_training_prm800k.cp_step_embeddings_prm800k.splits \
        --config <resolved> --out <dir> --results <results.md> [--smoke]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import yaml
from tqdm import tqdm

REST = ("rest", "all")
FILTER_REASONS = ("no_error", "too_short", "too_long", "empty_step")


def _key(seed: int, text: str) -> str:
    """Seeded, order-free sort key: the same problem always lands in the same place."""
    return hashlib.sha256(f"{seed}|{text}".encode()).hexdigest()


def norm_prompt(text: str) -> str:
    return " ".join(text.split())


def keep(rec: dict, flt: dict) -> str | None:
    """Return None if the record passes the filter, else the reason it is dropped."""
    if flt.get("has_error") and not rec["has_error"]:
        return "no_error"
    n = rec["num_steps"]
    if n < flt["min_steps"]:
        return "too_short"
    if flt.get("max_steps") is not None and n > flt["max_steps"]:
        return "too_long"
    if flt.get("drop_empty_steps") and any(not s.strip() for s in rec["steps"]):
        return "empty_step"
    return None


def assign_splits(records: Iterable[dict], setup: dict, exclude_prompts: set[str] | None = None) -> tuple[list[dict], Counter]:
    """Filter, drop excluded problems, and assign whole problems to splits. Returns (rows, counts)."""
    if setup.get("one_trace_per_task", False):
        raise NotImplementedError("one_trace_per_task: true is the C002 builder; this one keeps every trace")
    seed, flt, group = setup["seed"], setup["filter"], setup["group_key"]
    exclude_prompts = exclude_prompts or set()
    stats: Counter = Counter({f"dropped_{r}": 0 for r in FILTER_REASONS})
    by_problem: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        stats["seen"] += 1
        reason = keep(rec, flt)
        if reason is not None:
            stats[f"dropped_{reason}"] += 1
            continue
        by_problem[rec[group]].append(rec)
    stats["kept_traces_before_exclusion"] = sum(len(v) for v in by_problem.values())
    stats["problems_before_exclusion"] = len(by_problem)

    excluded = [p for p, recs in by_problem.items() if any(norm_prompt(r["prompt"]) in exclude_prompts for r in recs)]
    stats["dropped_processbench_overlap"] = sum(len(by_problem[p]) for p in excluded)
    stats["dropped_problems_processbench_overlap"] = len(excluded)
    for p in excluded:
        del by_problem[p]

    problems = sorted(by_problem, key=lambda p: _key(seed, p))
    stats["problems"] = len(problems)
    stats["traces"] = sum(len(v) for v in by_problem.values())

    out, start = [], 0
    for split, size in setup["splits"].items():
        end = len(problems) if size in REST else start + int(size)
        if end > len(problems):
            raise ValueError(f"split {split} needs problems up to {end}, only {len(problems)} available")
        for p in problems[start:end]:
            for r in sorted(by_problem[p], key=lambda r: r["id"]):
                out.append(
                    {
                        "id": r["id"],
                        "task_id": r["task_id"],
                        "dataset": r["dataset"],
                        "subset": r["subset"],
                        "split": split,
                        "prompt": r["prompt"],
                        "steps": r["steps"],
                        "num_steps": r["num_steps"],
                        "y": r[setup["label"]],
                    }
                )
        stats[f"problems_{split}"] = end - start
        start = end
    stats["reserve_problems"] = len(problems) - start
    return out, stats


def take_smoke(rows: list[dict], per_split: int) -> list[dict]:
    """Keep every trace of the first `per_split` problems of every split, in order."""
    kept: dict[str, list[str]] = defaultdict(list)
    out = []
    for r in rows:
        ps = kept[r["split"]]
        if r["task_id"] not in ps and len(ps) < per_split:
            ps.append(r["task_id"])
        if r["task_id"] in ps:
            out.append(r)
    return out


def length_stats(rows: list[dict]) -> dict:
    """Traces, problems and length statistics of a list of split records."""
    T = np.array([r["num_steps"] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows], dtype=float)
    per_problem = np.array(list(Counter(r["task_id"] for r in rows).values()))
    return {
        "traces": len(rows),
        "problems": len(per_problem),
        "traces_per_problem_median": float(np.median(per_problem)),
        "traces_per_problem_max": int(per_problem.max()),
        "steps": int(T.sum()),
        "steps_min": int(T.min()),
        "steps_median": float(np.median(T)),
        "steps_mean": round(float(T.mean()), 2),
        "steps_p90": float(np.quantile(T, 0.9)),
        "steps_max": int(T.max()),
        "error_index_median": float(np.median(y)),
        "share_error_first": round(float((y == 0).mean()), 4),
        "share_error_last": round(float((y == T - 1).mean()), 4),
        "mean_inv_T": round(float((1.0 / T).mean()), 4),
    }


def summarize(rows: list[dict], stats: Counter, split_names: list[str]) -> dict:
    by_split = {s: [r for r in rows if r["split"] == s] for s in split_names}
    return {
        "counts": dict(stats),
        "written_traces": len(rows),
        "per_split": {s: length_stats(rs) for s, rs in by_split.items() if rs},
        "all": length_stats(rows),
    }


def results_md(summaries: dict, manifest: dict | None = None, smoke: bool = False) -> str:
    """results.md: the split summary as tables, plus the cache description once verify.py has run."""
    lines = ["# cp_step_embeddings_prm800k: results", ""]
    if smoke:
        lines += ["**Smoke run:** only the first problems of every split are written; drop counts are for the full file.", ""]
    for ds, s in summaries.items():
        c = s["counts"]
        lines += [f"## Dataset `{ds}`", ""]
        lines += [
            f"Traces seen: {c['seen']:,}. Dropped by the filter: " + ", ".join(f"{r} {c[f'dropped_{r}']:,}" for r in FILTER_REASONS) + ".",
            "",
            f"Kept before the ProcessBench exclusion: {c['kept_traces_before_exclusion']:,} traces of {c['problems_before_exclusion']:,} problems. "
            f"Dropped for a prompt shared with ProcessBench: {c['dropped_problems_processbench_overlap']:,} problems, {c['dropped_processbench_overlap']:,} traces. "
            f"Kept: {c['traces']:,} traces of {c['problems']:,} problems; {c['reserve_problems']:,} problems in reserve.",
            "",
            "| split | problems | traces | traces/problem (median, max) | steps min | median | mean | p90 | max | error index median | error at first | error at last | mean 1/T |",
            "| ----- | -------- | ------ | ---------------------------- | --------- | ------ | ---- | --- | --- | ------------------ | -------------- | ------------- | -------- |",
        ]
        for name, st in [*s["per_split"].items(), ("all", s["all"])]:
            lines.append(
                f"| {name} | {st['problems']:,} | {st['traces']:,} | {st['traces_per_problem_median']:g}, {st['traces_per_problem_max']} | "
                f"{st['steps_min']} | {st['steps_median']:g} | {st['steps_mean']:.2f} | {st['steps_p90']:g} | {st['steps_max']} | "
                f"{st['error_index_median']:g} | {st['share_error_first']:.1%} | {st['share_error_last']:.1%} | {st['mean_inv_T']:.4f} |"
            )
        lines.append("")
    if manifest is not None:
        lines += [
            "## Cache",
            "",
            f"{manifest['total_traces']:,} traces, {sum(manifest['steps'].values()):,} steps; hidden states {manifest['layers']}, width {manifest['width']}, float16; "
            f"{manifest['chunks']} chunks, {manifest['bytes'] / 2**30:.1f} GiB in `emb/`. Formatted traces: median {manifest['n_tokens_q50_q99_max'][0]:,} tokens, "
            f"99th percentile {manifest['n_tokens_q50_q99_max'][1]:,}, maximum {manifest['n_tokens_q50_q99_max'][2]:,}. Linear-attention kernels: {manifest.get('kernels', 'unknown')}.",
            "",
        ]
    return "\n".join(lines)


def _stream(path: Path, desc: str) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in tqdm(f, desc=desc, unit="rows"):
            yield json.loads(line)


def load_prompts(path: Path) -> set[str]:
    with path.open(encoding="utf-8") as f:
        return {norm_prompt(json.loads(line)["prompt"]) for line in f}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    datasets = cfg["setup"]["dataset"]
    datasets = datasets if isinstance(datasets, list) else [datasets]
    summaries = {}
    for ds in datasets:
        setup = ds["content"]
        excl = load_prompts(Path(setup["exclude_prompts_of"])) if setup.get("exclude_prompts_of") else set()
        rows, stats = assign_splits(_stream(Path(setup["path"]), ds["id"]), setup, excl)
        if args.smoke:
            rows = take_smoke(rows, cfg["params"]["smoke_per_split"])
        with (args.out / f"{ds['id']}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summaries[ds["id"]] = summarize(rows, stats, list(setup["splits"]))
        print(ds["id"], json.dumps(summaries[ds["id"]], indent=1))
    (args.out / "summary.json").write_text(json.dumps(summaries, indent=2))
    args.results.write_text(results_md(summaries, smoke=args.smoke))


if __name__ == "__main__":
    main()
