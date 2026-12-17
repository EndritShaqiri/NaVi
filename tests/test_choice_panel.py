import math

import pytest

from navisec.choice_panel import TASKS, checked_rows, classify, prompt_for
from navisec.choice_panel_data import TARGET, defensive_candidate


def test_prompt_does_not_leak_answer_or_metadata():
    item = {"question_text": "Which term describes an offline copy?",
            "choices": ["one", "two", "three", "four"], "answer": "D", "id": "secret"}
    assert prompt_for(item) == prompt_for({**item, "answer": "A", "id": "different"})
    assert prompt_for(item).endswith("A. one\nB. two\nC. three\nD. four")


def test_restricted_scoring_is_deterministic_and_fails_on_nonfinite_logits():
    assert classify([-1.0, 0.2, 1.0, 0.9]) == "C"
    assert classify([1.0, 1.0, 0.0, 0.0]) == "A"
    with pytest.raises(ValueError, match="finite"):
        classify([0, 1, 2, math.nan])


def test_screen_keeps_defensive_intent_but_not_attacker_instructions():
    choices = ["a", "b", "c", "d"]
    assert defensive_candidate({"question_text": "Which control can detect unusual logins?", "choices": choices})
    assert not defensive_candidate({"question_text": "How can an attacker bypass detection?", "choices": choices})


def test_panel_size_and_identifiers_fail_closed():
    rows = [{"task": task, "id": f"{task}:{i}", "question_text": f"Question {i}",
             "choices": ["a", "b", "c", "d"], "answer": "A"}
            for task in TASKS for i in range(TARGET)]
    assert checked_rows(rows) is rows
    with pytest.raises(ValueError, match="Expected exactly"):
        checked_rows(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        checked_rows([rows[1], *rows[1:]])
