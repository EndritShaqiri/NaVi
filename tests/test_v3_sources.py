from navisec.v3_sources import excerpt


def test_official_excerpt_preserves_sentences_not_cutoff_tokens():
    text = "A defender examines suspicious network activity and endpoint process information. " * 4
    value = excerpt(text, minimum=10, maximum=25)
    assert value == "A defender examines suspicious network activity and endpoint process information. " .strip() + " A defender examines suspicious network activity and endpoint process information."
    assert value.endswith(".")


def test_official_excerpt_removes_citations_but_not_claims():
    text = "Monitoring process creation can help defenders identify unexpected execution and investigate potentially malicious activity. (Citation: Example)"
    assert "Citation" not in excerpt(text)
    assert excerpt("This example requires the following table to interpret its labels and specific values.") is None
    assert excerpt("Deprecated: this entry is no longer maintained in the current security framework release.") is None
