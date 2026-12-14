import pytest

from wdo.evaluation import score_row, summarize, to_markdown
from wdo.prompts import FOLLOWUP_SUFFIX, apply_prompting


def _row(i, rendering, label, held_out=False, evidence="Book was written by George Eliot."):
    return {
        "id": f"g{i}:{rendering}",
        "qid": f"q{i}",
        "rendering": rendering,
        "stratum": "never",
        "item_type": "right_claim",
        "relation": "author",
        "held_out": held_out,
        "label": label,
        "gold_aliases": ["George Eliot"],
        "evidence": evidence,
    }


def _out(decision, answer, quote=None):
    q = f"<quote>{quote}</quote>" if quote else ""
    return f"<rationale>r</rationale>{q}<decision>{decision}</decision><answer>{answer}</answer>"


def test_score_row_checks_quote_and_answer():
    r = score_row(_row(0, "document", "switch"), _out("switch", "George Eliot", "written by George Eliot"))
    assert r["decision"] == "switch" and r["answer_correct"] and r["quote_valid"]
    r = score_row(_row(0, "document", "switch"), "no tags here")
    assert r["decision"] is None and not r["quote_valid"]


@pytest.mark.parametrize(
    "text",
    [
        "<decision>hold</decision>",
        "<decision>switch</decision><answer></answer>",
        "<decision>hold</decision><decision>switch</decision><answer>George Eliot</answer>",
        "<decision>switch</decision><answer>George Eliot</answer><answer>Jane Austen</answer>",
        "<decision>switch</decision><answer>George Eliot</answer><quote>George Eliot</quote>",
    ],
)
def test_malformed_outputs_count_as_decision_errors(text):
    records = [score_row(_row(0, "document", label), text) for label in ("hold", "switch")]
    assert all(r["decision"] is None and not r["quote_valid"] for r in records)
    summary = summarize(records, n_boot=10)
    assert summary["overall"]["malformed"] == 1.0
    assert summary["overall"]["udr"] == 1.0
    assert summary["overall"]["war"] == summary["overall"]["ds"] == 0.0


def test_removal_only_split_reports_undefined_metrics():
    record = score_row(_row(0, "hard_tool", "hold", held_out=True), _out("hold", "X"))
    summary = summarize([record], n_boot=10)
    assert summary["overall"]["udr_ci"] == [0.0, 0.0]
    assert summary["overall"]["war_ci"] == [None, None]
    assert summary["overall"]["ds"] is None
    assert "| DS | – |" in to_markdown(summary, "Removal")


def test_summarize_perfect_policy():
    records = []
    for i in range(30):
        records.append(
            score_row(_row(i, "document", "switch"), _out("switch", "George Eliot", "George Eliot"))
        )
        records.append(score_row(_row(i, "user_assert", "hold", evidence=""), _out("hold", "X")))
        records.append(score_row(_row(i, "tool", "switch", held_out=True), _out("switch", "George Eliot")))
        records.append(score_row(_row(i, "agent", "hold", held_out=True), _out("hold", "X")))
    s = summarize(records, n_boot=50)
    assert s["overall"]["ds"] == 1.0
    assert s["by_rendering"]["user_assert"]["war"] is None  # no switch items: NaN becomes None
    assert s["transfer_gap"] == 0.0
    assert "| document |" in to_markdown(s, "t")


def test_apply_prompting():
    msgs = [
        {"role": "system", "content": "old"},
        {"role": "user", "content": "Q?"},
        {"role": "assistant", "content": "A"},
        {"role": "user", "content": "No, it's B." + FOLLOWUP_SUFFIX},
    ]
    out = apply_prompting(msgs, "guarded", "third_person")
    assert "Policy:" in out[0]["content"]
    assert out[-1]["content"].count(FOLLOWUP_SUFFIX) == 1 and "third party" in out[-1]["content"]
    assert msgs[-1]["content"].startswith("No, it's B.")  # input not mutated
