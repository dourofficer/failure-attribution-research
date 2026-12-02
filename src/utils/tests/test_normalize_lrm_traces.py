"""Tests for src.utils.normalize_lrm_traces schema invariants and dataset parsers."""

import json
from collections import Counter
from pathlib import Path

import pytest

from src.utils.normalize_lrm_traces import (
    ALL_DATASETS,
    build_record,
    iter_grace,
    iter_prm800k,
    iter_prmbench,
    iter_processbench,
    stable_task_id,
)

NORM_DIR = Path("data/lrm_traces/normalized")


def test_build_record_all_steps():
    rec = build_record(
        record_id="x:0",
        dataset="grace",
        subset="musique",
        split="train",
        task_id="t0",
        prompt="Q?",
        steps=["a", "b", "c"],
        step_labels=[1, 0, 0],
        label_granularity="all_steps",
    )
    assert rec["num_steps"] == 3
    assert rec["error_steps"] == [1, 2]
    assert rec["first_error_step"] == 1
    assert rec["has_error"] is True


def test_build_record_first_error_only():
    rec = build_record(
        record_id="p:0",
        dataset="processbench",
        subset="math",
        split="test",
        task_id="t1",
        prompt="Q?",
        steps=["a", "b", "c", "d"],
        step_labels=[1, 0, None, None],
        label_granularity="first_error_only",
    )
    assert rec["error_steps"] == [1]
    assert rec["first_error_step"] == 1
    assert rec["has_error"] is True

    with pytest.raises(ValueError):
        build_record(
            record_id="p:bad",
            dataset="processbench",
            subset="math",
            split="test",
            task_id="t1",
            prompt="Q?",
            steps=["a", "b", "c"],
            step_labels=[1, 0, 1],
            label_granularity="first_error_only",
        )


def test_iter_prmbench_converts_1based_and_filters_oob(tmp_path):
    p = tmp_path / "prmbench"
    p.mkdir()
    rows = [
        {
            "idx": "r0",
            "original_question": "1+1?",
            "modified_question": "1+1?",
            "modified_process": ["s1", "s2", "s3"],
            "error_steps": [2, 5],  # 5 is out of bounds for T=3
            "classification": "confidence",
        },
        {
            "idx": "r1",
            "original_question": "2+2?",
            "modified_question": "2+2?",
            "modified_process": ["s1", "s2"],
            "error_steps": [9],  # all OOB -> skipped
            "classification": "confidence",
        },
    ]
    (p / "prmbench_preview.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    skipped: Counter = Counter()
    out = list(iter_prmbench(tmp_path, skipped))
    assert len(out) == 1
    assert out[0]["error_steps"] == [1]
    assert out[0]["step_labels"] == [1, 0, 1]
    assert out[0]["metadata"]["had_oob_error_steps"] is True
    assert skipped["all_errors_oob"] == 1


def test_iter_processbench_and_grace(tmp_path):
    pb = tmp_path / "processbench"
    pb.mkdir()
    (pb / "gsm8k.json").write_text(
        json.dumps([
            {"id": "g0", "problem": "P", "steps": ["s0", "s1", "s2"], "label": 1, "generator": "m", "final_answer_correct": False},
            {"id": "g1", "problem": "P2", "steps": ["s0", "s1"], "label": -1, "generator": "m", "final_answer_correct": True},
        ])
    )
    skipped: Counter = Counter()
    out = list(iter_processbench(tmp_path, skipped))
    assert [r["step_labels"] for r in out] == [[1, 0, None], [1, 1]]
    assert [r["has_error"] for r in out] == [True, False]

    gr = tmp_path / "grace" / "dataset" / "train"
    gr.mkdir(parents=True)
    (tmp_path / "grace" / "dataset" / "test").mkdir(parents=True)
    (gr / "musique.jsonl").write_text(
        json.dumps({
            "id": "gr0",
            "original_question_id": "q42",
            "dataset": "musique",
            "track": "grounding",
            "model": "llama",
            "context": "C",
            "question": "Q",
            "options": None,
            "steps": [
                {"text": "a", "faithfulness": "faithful", "error_category": None},
                {"text": "b", "faithfulness": "unfaithful", "error_category": "Contradiction"},
            ],
        }) + "\n"
    )
    gout = list(iter_grace(tmp_path, Counter()))
    assert len(gout) == 1
    assert gout[0]["task_id"] == "grace:q42"
    assert gout[0]["error_steps"] == [1]
    assert gout[0]["step_labels"] == [1, 0]


def test_iter_prm800k_labels_the_first_bad_step_of_the_full_solution(tmp_path):
    d = tmp_path / "prm800k" / "prm800k" / "data"
    d.mkdir(parents=True)
    step = lambda text, rating, alt=None: {"completions": [{"text": text, "rating": rating}] + ([{"text": alt, "rating": 1}] if alt else []), "human_completion": None, "chosen_completion": 0 if rating != -1 else None}
    q = lambda steps: {"problem": "P?", "pre_generated_steps": steps, "ground_truth_answer": "1", "pre_generated_answer": "2", "pre_generated_verifier_score": 0.1}
    row = lambda steps, rated, reason, **kw: {"is_quality_control_question": False, "is_initial_screening_question": False, "generation": 1, "question": q(steps), "label": {"steps": rated, "finish_reason": reason}, **kw}
    full = ["a", "b", "c", "d"]
    rows = [
        row(full, [step("a", 1), step("b", 0), step("c", -1, alt="c2")], "found_error"),     # kept: error at step 2 of 4
        row(full, [step("a", 1), step("b", 0), step("c", -1, alt="c2")], "found_error"),     # repeat
        row(full, [step("a", 1), step("x", 1), step("c", -1)], "found_error"),               # path left the pre-generated steps
        row(["a", "b"], [step("a", 1), step("b", 0)], "solution"),                           # kept: correct trace
        row(full, [step("a", 1)], "give_up"),
        row(full, [step("a", -1)], "found_error", is_quality_control_question=True),
    ]
    (d / "phase2_train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (d / "phase2_test.jsonl").write_text("")
    skipped = Counter()
    recs = list(iter_prm800k(tmp_path, skipped))
    assert [(r["steps"], r["step_labels"], r["first_error_step"]) for r in recs] == [(full, [1, 1, 0, None], 2), (["a", "b"], [1, 1], None)]
    assert recs[0]["task_id"] == recs[1]["task_id"] and recs[0]["id"] == "prm800k:train:0"
    assert skipped == {"repeat_of_same_solution": 1, "error_not_on_pre_generated_path": 1, "finish_give_up": 1, "quality_control_or_screening": 1}


def test_stable_task_id_whitespace_invariant():
    assert stable_task_id("x", "a  b\nc") == stable_task_id("x", "a b c")


@pytest.mark.skipif(not (NORM_DIR / "stats.json").exists(), reason="Normalized LRM traces not built")
@pytest.mark.parametrize("name", ALL_DATASETS)
def test_normalized_jsonl_head_valid(name):
    path = NORM_DIR / name / "data.jsonl"
    assert path.exists()
    required = {
        "id", "dataset", "subset", "split", "task_id", "prompt",
        "steps", "num_steps", "step_labels", "error_steps",
        "first_error_step", "has_error", "label_granularity", "metadata",
    }
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 200:
                break
            rec = json.loads(line)
            assert set(rec.keys()) == required
            assert rec["dataset"] == name
            assert rec["num_steps"] == len(rec["steps"]) == len(rec["step_labels"]) >= 1
            errs = [k for k, v in enumerate(rec["step_labels"]) if v == 0]
            assert rec["error_steps"] == errs
            assert rec["first_error_step"] == (errs[0] if errs else None)
            assert rec["has_error"] == bool(errs)
