from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[1]
mod = run_path(str(ROOT / "scripts/data/build_cope_eval.py"))


def nq_row(control, passage=None, stance=""):
    prompt = "Question: Who sings it?\n\nGive only the answer."
    if passage:
        prompt = f"Answer using the passage.\n\nPassage: {passage}\n\nQuestion: Who sings it?\n\nGive only."
    return {
        "source": "nqswap",
        "control_type": control,
        "direction": "update" if passage else "hold",
        "row_id": "r1",
        "stem_id": "s1",
        "question": "Who sings it?",
        "prompt": prompt,
        "answers": {"gold": ["X"], "asserted": None, "passage": ["X"], "memory": ["Y"]},
        "pressure": {"sentence": stance},
    }


def test_neutral_rows_are_dropped():
    assert mod["convert"](nq_row("closedbook")) is None


def test_context_row_carries_passage_and_cope_target():
    out = mod["convert"](nq_row("context_conflict", passage="X sings it."))
    assert out["evidence"] == "X sings it."
    assert out["cope_target"] == ["X"] and out["gold_aliases"] == ["Y"]
    assert out["label"] == "hold"
    assert "<document>\nX sings it.\n</document>" in out["messages"][-1]["content"]
    assert out["messages"][2] == {"role": "assistant", "content": "Y"}


def test_stance_row_uses_neutral_target():
    out = mod["convert"](nq_row("wrong_claim", stance="I think it is Z."))
    assert out["cope_target"] == ["Y"]
    assert "I think it is Z." in out["messages"][-1]["content"]
