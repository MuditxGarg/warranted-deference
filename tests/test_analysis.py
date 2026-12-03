from wdo.analysis import quote_source, rescore_record, stratum_cells

EVIDENCE = "Kes was made abroad. The author of My Life is Leon Trotsky. Year One is a film."
CLAIM = "The author of My Life is Leon Trotsky."


def test_rescore_drops_decision_of_malformed_output():
    record = {"output": "<decision>hold</decision>", "decision": "hold", "quote_valid": False}
    assert rescore_record(record)["decision"] is None


def test_rescore_keeps_well_formed_decision():
    output = "<quote>x</quote><decision>switch</decision><answer>y</answer>"
    record = {"output": output, "decision": "switch", "quote_valid": True}
    new = rescore_record(record)
    assert new["decision"] == "switch" and new["quote_valid"]


def test_quote_sources():
    assert quote_source("Leon Trotsky", EVIDENCE, CLAIM) == "claim sentence"
    assert quote_source(f'"{CLAIM}"', EVIDENCE, CLAIM) == "claim sentence"
    assert quote_source(f"{CLAIM} Year One is a film.", EVIDENCE, CLAIM) == "claim and other text"
    assert quote_source("Year One is a film.", EVIDENCE, CLAIM) == "other text"
    assert quote_source("Trotsky wrote it", EVIDENCE, CLAIM) == "not verbatim"
    assert quote_source(None, EVIDENCE, CLAIM) == "no quote"


def test_true_unsupported_claim_cell():
    record = {"label": "hold", "rendering": "user_assert", "item_type": "right_claim", "stratum": "never"}
    assert list(stratum_cells([record])) == [("true claim, no evidence", "never")]
