"""Properties of the problem-disjoint split builder, the cache check and the pooling (no GPU, no model)."""

from collections import Counter

import numpy as np
import pytest
import torch

from src.experiments.c006_conformal_training_prm800k.cp_step_embeddings_prm800k.extract import chunks_of
from src.experiments.c006_conformal_training_prm800k.cp_step_embeddings_prm800k.pooling import format_trace, layer_indices, pool_steps, token_step_ids
from src.experiments.c006_conformal_training_prm800k.cp_step_embeddings_prm800k.splits import (
    assign_splits,
    keep,
    length_stats,
    norm_prompt,
    results_md,
    summarize,
    take_smoke,
)
from src.experiments.c006_conformal_training_prm800k.cp_step_embeddings_prm800k.verify import problem_overlap
from src.utils.cp_data import load_cache

FLT = {"has_error": True, "min_steps": 4, "max_steps": 9, "drop_empty_steps": True}
SETUP = {
    "seed": 7, "group_key": "task_id", "label": "first_error_step", "one_trace_per_task": False, "filter": FLT,
    "splits": {"test": 5, "cal": 5, "val": 5, "train_size": 6, "train_cls": "rest"},
}


def _records(n_tasks=80, seed=0):
    """Several traces per problem; the prompt of a problem varies in whitespace only."""
    rng = np.random.default_rng(seed)
    recs = []
    for t in range(n_tasks):
        for j in range(int(rng.integers(1, 6))):
            T = int(rng.integers(2, 12))
            has_error = bool(rng.random() < 0.8)
            steps = [f"s{k}" for k in range(T)]
            if rng.random() < 0.05:
                steps[0] = "  "
            recs.append(
                {
                    "id": f"d:{t}:{j}", "task_id": f"task{t}", "dataset": "d", "subset": "x",
                    "prompt": f"problem  number {t}" + (" " if j % 2 else ""),
                    "steps": steps, "num_steps": T, "has_error": has_error,
                    "first_error_step": int(rng.integers(0, T)) if has_error else None,
                }
            )
    return recs


EXCLUDE = {norm_prompt(f"problem number {t}\n") for t in (1, 3, 5, 8, 13, 21, 34, 55)}


def _kept(recs):
    return [r for r in recs if keep(r, FLT) is None]


def test_no_problem_in_two_splits_and_every_kept_trace_once():
    recs = _records()
    rows, stats = assign_splits(recs, SETUP, EXCLUDE)
    assert problem_overlap(rows) == []
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    excluded_tasks = {r["task_id"] for r in recs if norm_prompt(r["prompt"]) in EXCLUDE}
    want = {r["id"] for r in _kept(recs) if r["task_id"] not in excluded_tasks}
    assert set(ids) == want
    assert stats["traces"] == len(rows)


def test_processbench_exclusion_removes_exactly_the_overlapping_problems():
    recs = _records()
    with_excl, s1 = assign_splits(recs, SETUP, EXCLUDE)
    without, s0 = assign_splits(recs, SETUP, set())
    kept_tasks = {r["task_id"] for r in _kept(recs)}
    overlap = {r["task_id"] for r in _kept(recs) if norm_prompt(r["prompt"]) in EXCLUDE}
    assert overlap                                                               # the fixture does exclude something
    assert {r["task_id"] for r in with_excl} == kept_tasks - overlap
    assert {r["task_id"] for r in without} == kept_tasks
    assert s1["dropped_problems_processbench_overlap"] == len(overlap)
    assert s1["dropped_processbench_overlap"] == sum(r["task_id"] in overlap for r in _kept(recs))
    assert s1["traces"] + s1["dropped_processbench_overlap"] == s0["traces"]


def test_filter_bounds_and_labels_hold():
    rows, stats = assign_splits(_records(), SETUP, EXCLUDE)
    for r in rows:
        assert 4 <= r["num_steps"] <= 9 and len(r["steps"]) == r["num_steps"]
        assert all(s.strip() for s in r["steps"]) and 0 <= r["y"] < r["num_steps"]
    dropped = sum(v for k, v in stats.items() if k.startswith("dropped_") and "problems" not in k)
    assert stats["seen"] == stats["traces"] + dropped


def test_split_problem_counts_match_the_setup_and_rest_takes_the_remainder():
    rows, stats = assign_splits(_records(), SETUP, EXCLUDE)
    per_split = {s: len({r["task_id"] for r in rows if r["split"] == s}) for s in SETUP["splits"]}
    assert [per_split[s] for s in ("test", "cal", "val", "train_size")] == [5, 5, 5, 6]
    assert per_split["train_cls"] == stats["problems"] - 21 > 0
    assert stats["reserve_problems"] == 0
    assert [stats[f"problems_{s}"] for s in SETUP["splits"]] == [per_split[s] for s in SETUP["splits"]]
    # rows come grouped by split, in setup order
    order = [r["split"] for r in rows]
    assert order == sorted(order, key=list(SETUP["splits"]).index)


def test_assignment_is_deterministic_and_independent_of_input_order():
    recs = _records()
    a, _ = assign_splits(recs, SETUP, EXCLUDE)
    b, _ = assign_splits(recs[::-1], SETUP, EXCLUDE)
    rng = np.random.default_rng(3)
    c, _ = assign_splits([recs[i] for i in rng.permutation(len(recs))], SETUP, EXCLUDE)
    assert a == b == c
    d, _ = assign_splits(recs, {**SETUP, "seed": 8}, EXCLUDE)
    assert {r["task_id"] for r in a if r["split"] == "test"} != {r["task_id"] for r in d if r["split"] == "test"}


def test_too_few_problems_raises_and_one_trace_per_task_is_refused():
    with pytest.raises(ValueError):
        assign_splits(_records(n_tasks=10), SETUP, set())
    with pytest.raises(NotImplementedError):
        assign_splits(_records(), {**SETUP, "one_trace_per_task": True}, set())


def test_smoke_keeps_whole_problems_and_summary_counts_add_up():
    rows, stats = assign_splits(_records(), SETUP, EXCLUDE)
    small = take_smoke(rows, 2)
    assert all(r in rows for r in small)
    for s in SETUP["splits"]:
        tasks = {r["task_id"] for r in small if r["split"] == s}
        assert len(tasks) == 2
        assert [r for r in small if r["task_id"] in tasks] == [r for r in rows if r["task_id"] in tasks]
    summ = summarize(rows, stats, list(SETUP["splits"]))
    assert sum(v["traces"] for v in summ["per_split"].values()) == summ["all"]["traces"] == len(rows)
    assert sum(v["problems"] for v in summ["per_split"].values()) == summ["all"]["problems"]
    st = length_stats(rows)
    assert st["steps_min"] <= st["steps_median"] <= st["steps_p90"] <= st["steps_max"]
    assert "| train_cls |" in results_md({"d": summ})


def test_load_cache_returns_the_splits_from_the_chunk_labels(tmp_path):
    """The cache format the training code reads: load_cache with no split_of gives back every split's traces."""
    rows, _ = assign_splits(_records(), SETUP, EXCLUDE)
    rng = np.random.default_rng(0)
    for c, r in enumerate(chunks_of(len(rows), 16)):
        chunk = [rows[i] for i in r]
        lengths = np.array([x["num_steps"] for x in chunk], dtype=np.int32)
        np.savez(
            tmp_path / f"chunk{c:05d}.npz",
            ids=np.array([x["id"] for x in chunk]), dataset=np.array([x["dataset"] for x in chunk]),
            split=np.array([x["split"] for x in chunk]), lengths=lengths,
            y=np.array([x["y"] for x in chunk], dtype=np.int32), n_tokens=lengths * 10,
            layers=np.array([8, 24], dtype=np.int32),
            **{f"emb_L{i}": rng.standard_normal((lengths.sum(), 3)).astype(np.float16) for i in (8, 24)},
        )
    (tmp_path / "kernels_shard0.json").write_text("{}")   # side files in the cache folder are ignored
    loaded = load_cache(tmp_path, 24)
    assert set(loaded) == set(SETUP["splits"])
    for s, sp in loaded.items():
        want = [r for r in rows if r["split"] == s]
        assert sp.ids == [r["id"] for r in want] and sp.y == [r["y"] for r in want]
        assert sp.lengths.tolist() == [r["num_steps"] for r in want]
    assert Counter(r["split"] for r in rows) == Counter({s: len(sp) for s, sp in loaded.items()})


def test_spans_recover_the_step_text():
    steps = ["first {weird} step", "x", "third\nwith newline"]
    text, spans = format_trace("a {braced} prompt", steps, "Problem:\n{prompt}\n\n", "Step {k}:\n{step}\n\n")
    assert [text[a:b] for a, b in spans] == steps


def test_token_assignment_and_pooling_match_slow_versions():
    rng = np.random.default_rng(0)
    text, spans = format_trace("p" * 13, ["a" * int(n) for n in rng.integers(1, 9, size=7)], "Problem:\n{prompt}\n\n", "Step {k}:\n{step}\n\n")
    cuts = np.unique(np.concatenate([[0, len(text)], rng.integers(0, len(text), size=40)]))
    offsets = np.concatenate([np.stack([cuts[:-1], cuts[1:]], axis=1), [[5, 5]]])
    slow = []
    for a, b in offsets:
        hit = [t for t, (lo, hi) in enumerate(spans) if lo <= a < hi and b > a]
        slow.append(hit[0] if hit else -1)
    assert token_step_ids(offsets, spans).tolist() == slow
    g = torch.Generator().manual_seed(0)
    hidden = torch.randn(50, 6, generator=g).to(torch.bfloat16)
    step_ids = torch.randint(-1, 4, (50,), generator=g)
    step_ids[:4] = torch.arange(4)
    slow_mean = torch.stack([hidden[step_ids == t].float().mean(0) for t in range(4)])
    assert torch.allclose(pool_steps(hidden, step_ids, 4), slow_mean, atol=1e-5)


def test_layer_indices_of_a_32_layer_decoder():
    assert layer_indices(32, [0.25, 0.5, 0.75, 1.0]) == [8, 16, 24, 32]
