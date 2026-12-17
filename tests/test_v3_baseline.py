import hashlib

import pytest

from navisec.choice_panel import prompt_for
from navisec.v3_baseline import (
    audit_predictions, checked, generation_counts, generation_label, paired, pick_cti,
    select_mmlu, summarize, verify_seed,
)


def row(key="a", task="defensive_cti_mcq", answer="B", subject="s"):
    return {"id": key, "task": task, "answer": answer, "subject": subject,
            "question_text": f"Which unique concept is associated with {key}?",
            "choices": ["one", "two", "three", "four"], "source_url": f"https://example.org/{key}"}


def prediction(r, correct=True):
    letter = r["answer"] if correct else "A"
    return {"id": r["id"], "task": r["task"], "answer": r["answer"], "prediction": letter,
            "scores": [float(x == letter) for x in "ABCD"],
            "prompt_sha256": hashlib.sha256(prompt_for(r).encode()).hexdigest()}


def test_reject_invalid_or_duplicate_questions():
    assert checked([row()])
    for values in ([row(), row()], [dict(row(), answer="AB")], [dict(row(), choices=["a"] * 4)]):
        with pytest.raises(ValueError):
            checked(values)


@pytest.mark.parametrize("text,truncated,want", [
    (" B\n", False, "B"), ("b", False, None), ("B. two", False, None),
    ("B", True, None), ("<think></think>B", False, None), ("", False, None),
])
def test_strict_free_generation(text, truncated, want):
    assert generation_label(text, truncated) == want


def test_independent_audit_recomputes_scores_and_checks_order():
    rows = [row("a"), row("b")]
    preds = [prediction(r) for r in rows]
    audit_predictions(preds, rows)
    with pytest.raises(ValueError, match="mismatch"):
        audit_predictions(list(reversed(preds)), rows)
    preds[0]["prediction"] = "C"
    with pytest.raises(ValueError, match="mismatch"):
        audit_predictions(preds, rows)


def test_paired_statistics_and_subject_macro():
    rows = [row(str(i), subject="small" if i == 0 else "large") for i in range(4)]
    parent = [prediction(r, i != 0) for i, r in enumerate(rows)]
    adapted = [prediction(r, i in (0, 1)) for i, r in enumerate(rows)]
    p = paired(parent, adapted)
    assert p["parent_only_correct"] == 2
    assert p["adapter_only_correct"] == 1
    assert p["delta_percentage_points"] == -25
    assert p == paired(parent, adapted)
    summary = summarize(parent, rows)["defensive_cti_mcq"]
    assert summary["accuracy"] == .75
    assert summary["subject_macro"] == .5
    with pytest.raises(ValueError, match="Mismatched"):
        paired(parent, list(reversed(adapted)))


def test_mmlu_selection_is_order_independent_and_quota_strict():
    raw = [{"question": f"Distinct {i} question about {s}", "choices": ["a", "b", "c", "d"],
            "answer": 1, "subject": s} for s in ("math", "history") for i in range(5)]
    first, audit = select_mmlu(raw, ["unrelated tiny evaluation"], [], per_subject=2)
    second, _ = select_mmlu(list(reversed(raw)), ["unrelated tiny evaluation"], [], per_subject=2)
    assert [r["id"] for r in first] == [r["id"] for r in second]
    assert audit["subjects"] == 2
    with pytest.raises(ValueError, match="quota"):
        select_mmlu(raw, ["unrelated"], [], per_subject=6)


def test_seed_fingerprint_fails_closed(tmp_path):
    (tmp_path / "seed_manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="fingerprint"):
        verify_seed(tmp_path, "0" * 64)


def test_cti_requires_enough_independent_groups():
    with pytest.raises(ValueError, match="quota"):
        pick_cti([row()], [], [], n=2)


def test_cti_partition_is_source_disjoint_and_order_independent():
    pool = []
    for i in range(80):
        r = row(str(i))
        r["question_text"] = " ".join(hashlib.sha256(f"{i}:{j}".encode()).hexdigest()[:10] for j in range(12))
        pool.append(r)
    first, _ = pick_cti(pool, [], [], n=10)
    second, _ = pick_cti(list(reversed(pool)), [], [], n=10)
    assert first == second
    assert not ({r["source_url"] for r in first["development"]}
                & {r["source_url"] for r in first["confirmation"]})


def test_generation_counts_include_invalid_as_wrong():
    records = [{"prediction": "B", "answer": "B", "truncated": False},
               {"prediction": None, "answer": "A", "truncated": True}]
    assert generation_counts(records) == {"n": 2, "correct": 1, "invalid": 1, "truncated": 1}


def test_same_stem_different_choices_have_distinct_ids():
    raw = [{"question": "Which statement is true?", "choices": ["a", "b", "c", "d"],
            "answer": 1, "subject": "history"},
           {"question": "Which statement is true?", "choices": ["e", "f", "g", "h"],
            "answer": 0, "subject": "history"}]
    selected, _ = select_mmlu(raw, ["unrelated tiny"], [], per_subject=2)
    assert len({r["id"] for r in selected}) == 2


def test_identical_mmlu_items_deduplicated_but_conflicting_labels_fail():
    raw = {"question": "An independent question?", "choices": ["a", "b", "c", "d"],
           "answer": 1, "subject": "math"}
    selected, audit = select_mmlu([raw, raw], ["unrelated tiny"], [], per_subject=1)
    assert len(selected) == 1 and audit["rejected"]["duplicate_full_item"] == 1
    with pytest.raises(ValueError, match="Conflicting"):
        select_mmlu([raw, dict(raw, answer=2)], ["unrelated tiny"], [], per_subject=1)


def test_opt_in_conflict_filter_excludes_all_copies_before_selection():
    ambiguous = {"question": "Ambiguous source question?", "choices": ["a", "b", "c", "d"],
                 "answer": 1, "subject": "math"}
    clean_math = dict(ambiguous, question="Clean arithmetic item?")
    clean_history = dict(ambiguous, question="Clean historical item?", subject="history")
    rows = [ambiguous, dict(ambiguous, answer=2, subject="history"), ambiguous,
            clean_math, clean_history]
    selected, audit = select_mmlu(rows, ["unrelated tiny"], [], per_subject=1, exclude_conflicts=True)
    reversed_selected, _ = select_mmlu(list(reversed(rows)), ["unrelated tiny"], [],
                                      per_subject=1, exclude_conflicts=True)
    assert {r["question_text"] for r in selected} == {clean_math["question"], clean_history["question"]}
    assert [r["id"] for r in selected] == [r["id"] for r in reversed_selected]
    assert audit["rejected"]["conflicting_full_items"] == 1
    assert audit["rejected"]["conflicting_label_rows"] == 3


def test_final_literal_validation_preserves_operators():
    from navisec.v3_baseline import checked, literal_key
    row = {"id": "symbol-test", "question_text": "Choose the expression.", "answer": "A",
           "choices": ["x+y", "x-y", "x*y", "x/y"]}
    assert checked([row], choice_key=literal_key) == [row]
    with pytest.raises(ValueError, match="Malformed"):
        checked([dict(row, choices=["x+y", "x+y", "x*y", "x/y"])], choice_key=literal_key)
    raw = {"question": "Is x+y correct?", "choices": row["choices"], "answer": 0, "subject": "math"}
    alternate = dict(raw, question="Is x-y correct?", answer=1)
    selected, audit = select_mmlu([raw, alternate], ["unrelated tiny"], [], per_subject=2,
                                  exclude_conflicts=True, preserve_symbols=True)
    assert len({r["id"] for r in selected}) == 2
    assert audit["rejected"]["conflicting_full_items"] == 0
