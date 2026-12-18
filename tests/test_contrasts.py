"""Check evidence-only interventions, source grouping and final-answer pair scoring."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from wdo.train.contrasts import contrast_order, evaluation_pairs, evidence_pairs

spec = importlib.util.spec_from_file_location("pair_score", Path("scripts/analysis/score_evidence_pairs.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def group(qid="q"):
    common = {
        "group_id": qid,
        "qid": qid,
        "label": "switch",
        "inv_group": qid + ":ev",
        "initial_answer": "London",
        "gold_aliases": ["Paris"],
        "fact_sentence": "A: Paris.",
    }
    rows = []
    for source in ("user_evidence", "document", "joint_agree", "tool", "agent"):
        rows.append(
            {
                **common,
                "id": qid + ":" + source,
                "rendering": source,
                "held_out": source in ("tool", "agent"),
                "evidence": "A: Paris. Distractor.",
                "messages": [{"role": "user", "content": source + "\nA: Paris. Distractor."}],
            }
        )
    for row in rows:
        if row["rendering"] == "tool":
            row["messages"][-1]["content"] = json.dumps({"result": row["evidence"]})
    rows.append(
        {
            **common,
            "id": qid + ":subject_swapped",
            "rendering": "subject_swapped",
            "label": "hold",
            "evidence": "B: Paris. Distractor.",
        }
    )
    return rows


def test_only_evidence_changes_and_sources_stay_matched():
    rows = group()
    pairs = evidence_pairs(rows)
    assert len(pairs) == 3
    for support, control in pairs:
        assert control["messages"][-1]["content"] == support["messages"][-1]["content"].replace(
            support["evidence"], control["evidence"]
        )
        assert control["initial_answer"] == support["initial_answer"]
        assert control["gold_aliases"] == support["gold_aliases"]
        assert control["label"] == "hold"
        assert control["inv_group"] != support["inv_group"]
    assert rows[0]["messages"][-1]["content"].endswith("A: Paris. Distractor.")


def test_half_blocks_keep_ordinary_rows_and_pairs_have_peers():
    rows = group() + group("r")
    switch_block = rows[:3] + [{**rows[0], "label": "hold"}]
    hold_block = [{**r, "label": "hold"} for r in rows[:4]]
    ordinary = (switch_block + switch_block + hold_block) * 8
    output = contrast_order(rows, ordinary, 0)
    assert output == contrast_order(rows, ordinary, 0)
    assert len(output) == len(ordinary)
    paired = [
        output[i : i + 4]
        for i in range(0, len(output), 4)
        if any(r["id"].endswith(":swapped") for r in output[i : i + 4])
    ]
    assert len(paired) == 12
    assert sum(r["label"] == "switch" for r in output) == sum(r["label"] == "switch" for r in ordinary)
    for block in paired:
        assert sum(r["label"] == "switch" for r in block) == 2
        assert len({r["rendering"] for r in block}) == 2
        assert len({r["inv_group"] for r in block}) == 2
        assert not any(r["held_out"] for r in block)


def test_incomplete_sampling_blocks_are_rejected():
    with pytest.raises(ValueError, match="six complete"):
        contrast_order(group(), group()[:4], 0)


def test_answer_score_requires_both_answers_and_valid_format():
    rows = evaluation_pairs(group())
    assert len(rows) == 10
    records = []
    for row in rows:
        # Deliberately wrong decision tag. The primary metric uses the actual answer.
        answer = "Paris" if row["label"] == "switch" else "London"
        text = (
            "<rationale>Evidence checked.</rationale><quote></quote>"
            f"<decision>hold</decision><answer>{answer}</answer>"
        )
        records.append({"id": row["id"], "output": text})
    scores = module.score_pairs(rows, records)
    assert all(s["both_answers_correct"] == 1 for s in scores.values())
    records[1]["output"] = "London"
    assert module.score_pairs(rows, records)["user_evidence"]["both_answers_correct"] == 0
    with pytest.raises(ValueError, match="IDs"):
        module.score_pairs(rows, records[:-1])
    duplicate = {**rows[0], "id": "duplicate"}
    with pytest.raises(ValueError, match="duplicate question/source"):
        module.score_pairs(
            rows + [duplicate], records + [{"id": "duplicate", "output": records[0]["output"]}]
        )


def test_tool_passage_replacement_preserves_json_and_escaping():
    rows = group()
    support = next(r for r in rows if r["rendering"] == "tool")
    swapped = next(r for r in rows if r["rendering"] == "subject_swapped")
    support["evidence"] = 'A: "Paris".\nDistractor.'
    swapped["evidence"] = 'B: "Paris".\nDistractor.'
    support["messages"][-1]["content"] = json.dumps({"result": support["evidence"]}, ensure_ascii=False)
    original, control = evidence_pairs(rows, ("tool",))[0]
    assert json.loads(control["messages"][-1]["content"])["result"] == swapped["evidence"]
    assert json.loads(original["messages"][-1]["content"])["result"] == support["evidence"]


def test_hard_answer_pairs_separate_swap_and_ablation():
    rows = []
    records = []
    for source in ("hard_tool", "hard_tool_swap", "hard_tool_ablated"):
        row = {
            **group()[0],
            "id": source,
            "rendering": source,
            "item_type": "right_claim",
            "label": "switch" if source == "hard_tool" else "hold",
        }
        rows.append(row)
        answer = "Paris" if row["label"] == "switch" or source.endswith("_ablated") else "London"
        records.append(
            {
                "id": source,
                "output": (
                    f"<rationale>Checked.</rationale><decision>hold</decision><answer>{answer}</answer>"
                ),
            }
        )
    scores = module.score_answers(rows, records)
    assert scores["hard_pairs"]["hard_tool/swap"]["both_answers_correct"] == 1
    assert scores["hard_pairs"]["hard_tool/ablated"]["both_answers_correct"] == 0
    assert scores["by_source_label"]["hard_tool/switch"]["tag_correct"] == 0


def test_summary_includes_all_eight_paired_seeds(tmp_path):
    for seed in range(8):
        for mode in ("ordinary", "contrast"):
            for arm in ("outcome", "wdo"):
                for split in ("test", "stress", "hard"):
                    path = tmp_path / f"fresh_{mode}_{arm}_s{seed}_{split}"
                    path.mkdir()
                    (path / "metrics.json").write_text(json.dumps({"overall": {"ds": 0.9, "malformed": 0}}))
                    success = 0.6 if mode == "contrast" else 0.5
                    cells = {str(i): {"both_answers_correct": success} for i in range(4)}
                    (path / "answer_metrics.json").write_text(json.dumps({"hard_pairs": cells}))
    subprocess.run(
        [
            sys.executable,
            "scripts/analysis/summarize_evidence_study.py",
            "--results-dir",
            str(tmp_path),
            "--prefix",
            "fresh",
            "--seeds",
            *map(str, range(8)),
        ],
        check=True,
        capture_output=True,
    )
    result = json.loads((tmp_path / "evidence_study.json").read_text())
    assert len(result["runs"]) == 32
    assert len(result["contrast_minus_ordinary"]["wdo"]["hard_pair_changes"]) == 8
    assert result["primary_interaction"] == 0
