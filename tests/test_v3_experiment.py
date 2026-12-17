from copy import deepcopy

import pytest

from navisec.v3_baseline import TASKS
from navisec.v3_experiment import promotion


def baseline():
    return {"tasks": {TASKS[0]: {"n": 200, "correct": 150}, TASKS[1]: {"n": 570, "subject_macro": .75}},
            "free_generation": {"invalid": 0, "truncated": 0}}


def test_promotion_requires_cyber_gain_and_general_and_format_retention():
    parent = baseline()
    model = deepcopy(parent)
    assert not promotion(parent, model)["pass"]
    model["tasks"][TASKS[0]]["correct"] = 156
    assert promotion(parent, model)["pass"]
    model["tasks"][TASKS[1]]["subject_macro"] = .74
    assert not promotion(parent, model)["pass"]
    model["tasks"][TASKS[1]]["subject_macro"] = .75
    model["free_generation"]["invalid"] = 1
    assert not promotion(parent, model)["pass"]


def test_promotion_refuses_subset():
    parent = baseline()
    parent["tasks"][TASKS[0]]["n"] = 100
    with pytest.raises(ValueError, match="full development"):
        promotion(parent, parent)
