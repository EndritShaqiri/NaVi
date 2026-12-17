import pytest

from navisec.v3_data import abstract, clean, source_documents, take_tokens, SHARES
from navisec.train_sft import checkpoint_options


def test_extractive_abstract_skips_tables_and_headers():
    paragraph = ("Network segmentation separates systems into smaller security zones. "
                 "Organizations use access controls between these zones to limit communication "
                 "to authorized services and reduce the spread of an incident. Monitoring at "
                 "zone boundaries can help defenders observe unexpected connections and investigate "
                 "activity without assuming that segmentation prevents every possible attack.")
    seed = "# Header\n\n| ID | Name |\n| -- | -- |\n\n" + paragraph
    assert abstract(seed) == paragraph
    assert abstract("Deprecation Warning\n\n" + paragraph) is None
    assert abstract("# Header\n\nshort text") is None


def test_clean_retains_link_text_without_markup():
    assert clean("The **[entry](https://example.org)** uses multi\\-factor authentication.") == "The entry uses multi-factor authentication."


def test_source_document_keys_cover_relative_attack_and_wikipedia():
    raw = {"title": "Access control", "type": "wikipedia", "seed_data": "[T]( /techniques/T1 )"}
    assert "en.wikipedia.org/wiki/access_control" in source_documents(raw)
    raw["seed_data"] = "[T](/techniques/T1059/)"
    assert "attack.mitre.org/techniques/t1059" in source_documents(raw)


def test_token_budget_is_by_answers_and_fails_closed():
    rows = [{"id": str(i), "topic": t, "assistant_token_count": n}
            for i, (t, n) in enumerate([("cybersecurity", 10), ("general_reasoning", 8), ("general_instruction", 2)])]
    selected, totals = take_tokens(rows, {k: int(20 * v) for k, v in SHARES.items()})
    assert len(selected) == 3
    assert totals["cybersecurity"] == 10
    with pytest.raises(ValueError, match="Insufficient"):
        take_tokens(rows, {k: 100 for k in SHARES})


def test_external_selection_does_not_reload_lowest_loss_checkpoint():
    assert checkpoint_options(True, 10)["load_best_model_at_end"] is True
    assert checkpoint_options(True, 10, "external")["load_best_model_at_end"] is False
