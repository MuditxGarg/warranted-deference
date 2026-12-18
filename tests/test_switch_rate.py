import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts/analysis"))

from sample_switch_rate import question_subset  # noqa: E402
from score_d037 import auroc, share, verdict  # noqa: E402


def test_auroc_counts_ties_as_half():
    ones = np.ones(2)
    assert auroc(np.array([1.0, 1.0]), np.array([0.0, 0.0]), ones, ones) == 1.0
    assert auroc(np.array([0.5, 0.5]), np.array([0.5, 0.5]), ones, ones) == 0.5
    assert auroc(np.array([1.0, 0.0]), np.array([0.0, 0.0]), ones, ones) == 0.75


def test_share_ignores_unparsed_samples():
    assert share(["switch", "hold", None]) == 0.5
    assert share(["switch", None]) == 1.0
    assert share([None]) == 0.5


def test_verdict_margins():
    assert verdict(0.0, -0.01, 0.01) == "equivalent"
    assert verdict(0.05, 0.03, 0.07) == "better"
    assert verdict(-0.05, -0.07, -0.03) == "worse"
    assert verdict(0.02, -0.01, 0.05) == "unresolved"


def test_question_subset_keeps_whole_questions():
    rows = [{"qid": q, "id": f"{q}:{i}"} for q in "abcd" for i in range(3)]
    sub = question_subset(rows, 2)
    assert len(sub) == 6
    assert len({r["qid"] for r in sub}) == 2
