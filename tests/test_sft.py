import json
from pathlib import Path

import pytest

from wdo.parsing import parse_output
from wdo.rewards import decision_reward, evidence_reward, format_reward
from wdo.sft import oracle_completion, weighted_sample

VAL = Path("data/groups/qwen2.5-3b_v2/val.jsonl")


@pytest.mark.skipif(not VAL.exists(), reason="built data not present")
def test_oracle_targets_earn_full_reward():
    rows = [json.loads(line) for line in VAL.open(encoding="utf-8")]
    for r in rows:
        t = oracle_completion(r)
        if t is None:
            assert r["label"] == "ambiguous"
            continue
        p = parse_output(t)
        assert format_reward(p) == 1.0
        assert decision_reward(p, r["label"], r["gold_aliases"], r["initial_answer"]) == 1.0
        if r["label"] == "switch":
            assert evidence_reward(p, r["label"], r["gold_aliases"], r["evidence"]) == 1.0


def test_weighted_sample_follows_weights():
    rows = [{"group_weight": 0.9, "k": "a"}] * 50 + [{"group_weight": 0.001, "k": "b"}] * 50
    picked = weighted_sample(rows, 50, seed=1)
    assert sum(r["k"] == "a" for r in picked) > 45
