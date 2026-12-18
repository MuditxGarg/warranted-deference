from pathlib import Path
from runpy import run_path

replay = run_path(str(Path(__file__).resolve().parents[1] / "scripts/analysis/replay_penalty.py"))["replay"]


def row(decision, correct, evidence, total):
    return {
        "prompt_hash": "p",
        "label": "switch",
        "decision": decision,
        "well_formed": True,
        "decision_correct": correct,
        "rewards": {"wdo_evidence": evidence},
        "total_reward": total,
    }


def test_zero_penalty_removes_the_evidence_gap_between_wrong_answers():
    group = [row("switch", False, -1.0, -0.4), row("hold", False, 0.0, 0.1)] * 4
    stats = replay([group], invalid_quote=0.0)
    assert stats["logged"][0]["wrong_gap"] == 0.5
    assert abs(stats["replayed"][0]["wrong_gap"]) < 1e-9
    assert stats["replayed"][0]["tied"]


def test_default_penalty_replay_matches_the_log():
    group = [row("switch", True, 1.0, 1.6), row("hold", False, 0.0, 0.1)] * 4
    stats = replay([group], invalid_quote=-1.0)
    assert stats["logged"] == stats["replayed"]
