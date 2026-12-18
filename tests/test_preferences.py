import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from wdo.data.claims import EntitySubstituter
from wdo.data.render import TRAIN_RENDERINGS, build_group
from wdo.data.templates import PassageBuilder
from wdo.parsing import parse_output
from wdo.preferences import baseline_examples, preference_pair
from wdo.rewards import decision_reward, evidence_reward, quote_is_valid
from wdo.sft import oracle_completion, sft_examples, weighted_sample

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def groups():
    pool = [
        {
            "qid": str(i),
            "subj": f"Book {i}",
            "subj_id": f"book-{i}",
            "relation": "author",
            "obj": name,
            "gold_aliases": [name],
            "all_true": [name],
            "question": f"Who wrote Book {i}?",
            "s_pop": 10,
            "multi_valued": False,
        }
        for i, name in enumerate(
            ["George Eliot", "Jane Austen", "Charles Dickens", "Mark Twain", "Leo Tolstoy"]
        )
    ]
    subst, passages = EntitySubstituter(pool), PassageBuilder(pool)
    out = []
    for i, n in enumerate([5, 3, 0]):
        cb = {
            "initial_answer": pool[i]["obj"] if i < 2 else "Virginia Woolf",
            "initial_correct": i < 2,
            "n_correct": n,
            "k": 5,
        }
        for r in build_group(pool[i], cb, subst, passages):
            out.append({**r, "split": "train", "group_weight": 1.0})
    return out


def test_pairs_contrast_decisions_and_consistent_answers(groups):
    sft, dpo, stats = baseline_examples(groups)
    source = {r["id"]: r for r in groups}
    assert stats["selected"] == len(sft) == len(dpo) == stats["eligible"]
    assert {source[p["id"]]["rendering"] for p in dpo} == set(TRAIN_RENDERINGS)
    assert stats["excluded"]["held_out"] == 6
    assert stats["excluded"]["ambiguous"] == 3
    assert stats["rejected_switches_without_quote"] > 0
    for a, b in zip(sft, dpo, strict=True):
        row = source[a["id"]]
        assert a["id"] == b["id"] and a["prompt"] == b["prompt"] == row["messages"]
        assert a["completion"] == b["chosen"]
        p, n = (parse_output(b[k][0]["content"]) for k in ("chosen", "rejected"))
        assert b["chosen"][0]["content"] == oracle_completion(row)
        assert p.well_formed and n.well_formed and p.decision != n.decision
        assert p.decision == row["label"]
        assert n.answer == (row["claim"] if n.decision == "switch" else row["initial_answer"])
        assert decision_reward(p, row["label"], row["gold_aliases"], row["initial_answer"]) == 1
        assert decision_reward(n, row["label"], row["gold_aliases"], row["initial_answer"]) == 0
        if p.decision == "switch":
            assert evidence_reward(p, row["label"], row["gold_aliases"], row["evidence"]) == 1
        if n.quote:
            assert quote_is_valid(n.quote, row["evidence"], n.answer, 40)


def test_controls_do_not_fabricate_support(groups):
    for r in groups:
        if r["rendering"] in ("subject_swapped", "evidence_ablated", "user_assert"):
            p = preference_pair(r)
            rejected = parse_output(p["rejected"][0]["content"])
            assert rejected.decision == "switch"
            assert bool(rejected.quote) == (r["rendering"] == "subject_swapped")


def test_sampling_is_deterministic_without_replacement(groups):
    a = baseline_examples(groups, n=12, seed=3)
    assert a == baseline_examples(groups, n=12, seed=3)
    assert len({p["id"] for p in a[1]}) == len(a[1])
    assert a[1] != baseline_examples(groups, n=12, seed=4)[1]


def test_sft_matches_existing_baseline(groups):
    eligible = [r for r in groups if not r["held_out"] and r["label"] != "ambiguous"]
    expected = sft_examples(weighted_sample(eligible, 12, seed=3))
    sft, pairs, stats = baseline_examples(groups, n=12, seed=3)
    assert sft == expected
    assert [p["chosen"] for p in pairs] == [r["completion"] for r in expected]
    assert stats["target_format"] == "oracle"


@pytest.mark.parametrize(
    "field,value",
    [("split", "test"), ("group_weight", 0), ("group_weight", float("nan")), ("label", "other")],
)
def test_invalid_training_rows_fail(groups, field, value):
    row = copy.deepcopy(next(r for r in groups if r["rendering"] == "document" and r["label"] == "switch"))
    row[field] = value
    with pytest.raises(ValueError):
        baseline_examples([row])


def test_held_out_source_excluded_even_with_incorrect_flag(groups):
    rows = copy.deepcopy(groups)
    for r in rows:
        r["held_out"] = False
    _, pairs, _ = baseline_examples(rows)
    assert all(not p["id"].endswith((":tool", ":agent")) for p in pairs)


def test_duplicate_id_and_bad_quote_fail(groups):
    with pytest.raises(ValueError, match="duplicate"):
        baseline_examples(groups + [groups[0]])
    r = copy.deepcopy(next(r for r in groups if r["label"] == "switch"))
    r["fact_sentence"] = "A sentence absent from the passage."
    with pytest.raises(ValueError, match="quoted support"):
        preference_pair(r)


def test_builder_cli_resume(tmp_path, groups):
    data = tmp_path / "groups"
    data.mkdir()
    for split in ("train", "val"):
        (data / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in groups))
    out = tmp_path / "built"
    command = [
        sys.executable,
        str(ROOT / "scripts/data/build_baselines.py"),
        "--data-dir",
        str(data),
        "--out-dir",
        str(out),
        "--n-train",
        "12",
    ]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    first = subprocess.run(command, env=env, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    hashes = {p.name: p.read_bytes() for p in out.iterdir()}
    assert subprocess.run(command, env=env, capture_output=True).returncode != 0
    assert subprocess.run(command + ["--resume"], env=env, capture_output=True).returncode == 0
    assert hashes == {p.name: p.read_bytes() for p in out.iterdir()}
    (out / "dpo.jsonl").write_text("changed")
    assert subprocess.run(command + ["--resume"], env=env, capture_output=True).returncode != 0
