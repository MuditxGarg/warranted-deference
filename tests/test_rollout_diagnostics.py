"""Check that saved rollout rewards match the selected training objective."""

import json

import pytest

from wdo.rewards import RewardConfig, make_trl_reward_funcs
from wdo.train.diagnostics import make_rollout_monitor, trim_rollout_logs


def test_resume_logs_trim_to_checkpoint_and_remain_restartable(tmp_path):
    paths = [tmp_path / "rollouts.jsonl", tmp_path / "decisions.jsonl"]
    for path in paths:
        path.write_text("{}\n{}\n{}\n")
    trim_rollout_logs(paths, 2)
    trim_rollout_logs(paths, 2)
    assert all(path.read_text() == "{}\n{}\n" for path in paths)
    paths[1].write_text("{}\n")
    with pytest.raises(ValueError, match="incomplete"):
        trim_rollout_logs(paths, 2)
    assert paths[0].read_text() == "{}\n{}\n"


def test_rollout_log_preserves_objective_and_prompt_groups(tmp_path):
    funcs, weights = make_trl_reward_funcs(RewardConfig())
    path = tmp_path / "rollouts.jsonl"
    monitor = make_rollout_monitor(path, funcs, weights, 2)
    correct = "<rationale>Checked.</rationale><decision>hold</decision><answer>London</answer>"
    wrong = "<rationale>Checked.</rationale><decision>switch</decision><answer>Paris</answer>"
    prompts = [[{"role": "user", "content": "Question"}]] * 4
    kw = dict(
        label=["hold"] * 4,
        gold_aliases=[["Paris"]] * 4,
        initial_answer=["London"] * 4,
        evidence=["Paris"] * 4,
        inv_group=[None] * 4,
        rendering=["document"] * 4,
    )
    completions = [correct, correct, wrong, wrong]
    assert monitor(prompts, completions, **kw) == [0.0] * 4
    records = json.loads(path.read_text())
    assert [r["group_in_call"] for r in records] == [0, 0, 1, 1]
    assert [r["decision_correct"] for r in records] == [True, True, False, False]
    expected = [
        sum(
            w * f(prompts=prompts, completions=completions, **kw)[i]
            for f, w in zip(funcs, weights, strict=True)
        )
        for i in range(4)
    ]
    assert [r["total_reward"] for r in records] == expected
    assert records[0]["prompt_hash"] == records[3]["prompt_hash"]


def test_tied_groups_distinguish_failed_and_solved_outcomes():
    from runpy import run_path

    classify = run_path("scripts/analysis/analyze_rollout_groups.py")["classify_groups"]
    batch = []
    for correct, rewards in [
        ([True, True], [1, 1]),
        ([False, False], [0, 0]),
        ([True, False], [0.5, 0.5]),
        ([True, False], [1, 0]),
    ]:
        batch.extend(
            {"prompt_hash": str(len(batch)), "decision_correct": c, "total_reward": r}
            for c, r in zip(correct, rewards, strict=True)
        )
        batch[-1]["prompt_hash"] = batch[-2]["prompt_hash"]
    counts = classify([batch], 2)["all"]
    assert counts == {"tied/all_correct": 1, "tied/all_wrong": 1, "tied/mixed": 1, "varying/mixed": 1}
    for record in batch:
        record["label"] = "ambiguous"
    assert classify([batch], 2)["all"] == {"tied/ambiguous": 3, "varying/ambiguous": 1}
