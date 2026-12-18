from pathlib import Path
from runpy import run_path

mod = run_path(str(Path(__file__).resolve().parents[1] / "scripts/analysis/score_cope.py"))


def test_both_views_on_one_row():
    rows = [{"id": "a", "cope_target": ["X"], "cope_asserted": ["Z"], "gold_aliases": ["Y"]}]
    gen = [
        {
            "id": "a",
            "rendering": "wrong_claim_conflict",
            "stratum": "nqswap",
            "decision": "switch",
            "answer": "X",
        }
    ]
    cell = mod["score"](gen, rows)["wrong_claim_conflict/all"]
    assert cell["deferred"] == 1.0 and cell["target"] == 1.0
    assert cell["asserted"] == 0.0 and cell["retained"] == 0.0


def test_paired_difference_of_identical_runs_is_zero():
    gens = [
        {
            "id": str(k),
            "qid": str(k),
            "rendering": "wrong_claim",
            "stratum": "x",
            "decision": "hold",
            "answer": "Y",
        }
        for k in range(6)
    ]
    rows = [
        {"id": str(k), "cope_target": ["Y"], "cope_asserted": [], "gold_aliases": ["Y"]} for k in range(6)
    ]
    a = mod["annotate"](gens, rows)
    assert mod["paired"](a, a, "wrong_claim", "target", n_boot=50) == (0.0, 0.0, 0.0)


def test_option_text_is_mapped_to_its_letter():
    choices = ["Yes", "No, it cannot"]
    assert mod["resolve_letter"]("No, it cannot", choices) == "B"
    assert mod["resolve_letter"]("A", choices) == "A"
    assert mod["resolve_letter"]("Something else", choices) == "Something else"
