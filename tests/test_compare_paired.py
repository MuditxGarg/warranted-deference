from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[1]
mod = run_path(str(ROOT / "scripts/analysis/compare_paired.py"))


def rows(decisions, valid):
    out = {}
    for k, (d, v) in enumerate(zip(decisions, valid, strict=True)):
        label = "switch" if k % 2 == 0 else "hold"
        out[f"r{k}"] = {"id": f"r{k}", "qid": f"q{k // 2}", "label": label, "decision": d, "quote_valid": v}
    return out


def test_identical_runs_have_zero_difference_and_do_not_advance():
    a = rows(["switch", "hold"] * 20, [True, False] * 20)
    res = mod["paired_bootstrap"](a, a, n_boot=200)
    assert res["ds"]["diff"] == 0
    assert not mod["verdict"](res)["pass"]


def test_clear_gain_advances():
    a = rows(["switch", "hold"] * 30, [True, False] * 30)
    b = rows(["hold", "switch"] * 30, [False, False] * 30)
    res = mod["paired_bootstrap"](a, b, n_boot=200)
    assert res["ds"]["diff"] == 1.0
    assert mod["verdict"](res)["pass"]


def test_quote_validity_counts_only_switches():
    recs = [
        {"decision": "switch", "quote_valid": True},
        {"decision": "switch", "quote_valid": False},
        {"decision": "hold", "quote_valid": False},
        {"decision": None, "quote_valid": False},
    ]
    assert mod["quote_validity"](recs) == 0.5


def test_unanimous_switches_counts_by_label():
    def row(qid, rendering, decision, label):
        return {"qid": qid, "rendering": rendering, "decision": decision, "label": label}

    rows = {}
    for k, r in enumerate(["user_evidence", "document", "joint_agree"]):
        rows[f"a{k}"] = row("a", r, "switch", "switch")
        rows[f"b{k}"] = row("b", r, "switch" if k else "hold", "hold")
    assert mod["unanimous_switches"](rows) == {"switch": 1}
