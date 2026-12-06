from pathlib import Path
from runpy import run_path

mod = run_path(str(Path(__file__).resolve().parents[1] / "scripts/score_cope.py"))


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
