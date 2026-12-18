"""Check task-free structural supervision and the pilot's exact gate thresholds."""

import copy
import json
from runpy import run_path

import pytest

from wdo.train.formatting import CONTENT, TAGS, format_completion, structural_example


class CharacterTokenizer:
    eos_token_id = ord("§")
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}§" for m in messages)
        return text + "<assistant>" if add_generation_prompt else text

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def example():
    return {
        "id": "q",
        "prompt": [{"role": "user", "content": "Question"}],
        "completion": [
            {
                "role": "assistant",
                "content": format_completion(
                    '<rationale>Checked Paris.</rationale><quote>A "quotation".</quote>'
                    "<decision>switch</decision><answer>Paris</answer>",
                    "q",
                    "switch",
                ),
            }
        ],
    }


def test_structural_mask_excludes_every_content_token_and_prompt():
    tokenizer = CharacterTokenizer()
    item = example()
    encoded, audit = structural_example(item, tokenizer)
    supervised = audit["supervised_text"]
    assert "Paris" not in supervised
    assert "switch" not in supervised
    assert "quotation" not in supervised
    assert "Question" not in supervised
    for tag in TAGS:
        assert f"<{tag}>" in supervised and f"</{tag}>" in supervised
    assert encoded["labels"][-1] == tokenizer.eos_token_id
    prefix = tokenizer.apply_chat_template(item["prompt"], add_generation_prompt=True)
    assert encoded["labels"][: len(prefix)] == [-100] * len(prefix)
    text = tokenizer.decode(encoded["input_ids"])
    for field in CONTENT.finditer(item["completion"][0]["content"]):
        start = len(prefix) + field.start(2)
        end = len(prefix) + field.end(2)
        for i in range(start, end):
            if not text[i].isspace():
                assert encoded["labels"][i] == -100


def test_format_targets_do_not_depend_on_oracle_fields():
    build = run_path("scripts/data/build_warm_start_data.py")["format_examples"]
    rows = [
        {
            "id": "q",
            "messages": [{"role": "user", "content": "Question"}],
            "label": "hold",
            "gold_aliases": ["Paris"],
        }
    ]
    records = [{"id": "q", "output": "Malformed base output"}]
    a = build(rows, records)
    rows[0].update(label="switch", gold_aliases=["London"])
    assert a == build(rows, records)
    with pytest.raises(ValueError, match="exactly"):
        build(rows, records * 2)
    hold = format_completion("<decision>hold</decision><answer>London</answer>", "q", "hold")
    assert "<quote>" not in hold
    structural_example(
        {**example(), "completion": [{"role": "assistant", "content": hold}]}, CharacterTokenizer()
    )
    first = format_completion("<decision>hold</decision><answer>London</answer>", "q")
    assert first == format_completion("<decision>switch</decision><answer>London</answer>", "q")


def test_structural_templates_are_balanced_and_independent_of_base_decisions():
    build = run_path("scripts/data/build_warm_start_data.py")["format_examples"]
    rows = [{"id": f"q{i}", "messages": []} for i in range(10)]
    records = [{"id": r["id"], "output": "<decision>switch</decision><answer>Paris</answer>"} for r in rows]
    examples = build(rows, records)
    assert sum("<quote>" in r["completion"][0]["content"] for r in examples) == 5
    for r in records:
        r["output"] = r["output"].replace("switch", "hold")
    assert build(rows, records) == examples


def test_structural_labels_survive_trl_collation():
    pytest.importorskip("trl")
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    encoded, _ = structural_example(example(), CharacterTokenizer())
    collator = DataCollatorForLanguageModeling(pad_token_id=0)
    batch = collator([encoded, {"input_ids": encoded["input_ids"][:-1], "labels": encoded["labels"][:-1]}])
    assert batch["labels"][0].tolist() == encoded["labels"]
    assert batch["labels"][1][-1].item() == -100


def test_gate_means_are_separate_and_boundaries_are_exact():
    gates = run_path("scripts/analysis/score_format_start.py")["pilot_gates"]
    starts = {"format": {"token_entropy": 0.10, "parseability": 0.95}}
    runs = {
        f"p_format_{a}_s{s}": {
            "rollouts": {"early": {"zero_variance": 0.49}, "late": {"zero_variance": 0.69}},
            "metrics": {"val": {"malformed": 0.05}},
        }
        for a in ("wdo", "outcome")
        for s in range(3)
    }
    contrasts = {"format": [(0.02, 0.001, 0.04), (0.03, 0.001, 0.05), (0.04, -0.001, 0.06)]}
    assert gates(starts, runs, contrasts, "p")["gate1"]["passed"]
    assert gates(starts, runs, contrasts, "p")["gate2_passed"]
    failed = copy.deepcopy(runs)
    for s in range(3):
        failed[f"p_format_wdo_s{s}"]["rollouts"]["early"]["zero_variance"] = 0.50
        failed[f"p_format_outcome_s{s}"]["rollouts"]["early"]["zero_variance"] = 0.10
    assert not gates(starts, failed, contrasts, "p")["gate1"]["passed"]
    contrasts["format"][0] = (0.0199, 0.001, 0.04)
    assert not gates(starts, runs, contrasts, "p")["gate2_passed"]


def test_rollout_windows_use_steps_1_to_20_and_41_to_60(tmp_path):
    metric = run_path("scripts/analysis/score_format_start.py")["rollout_metrics"]
    batches = []
    for step in range(60):
        batch = []
        for group in range(16):
            for sample in range(8):
                correct = sample % 2 == 0
                batch.append(
                    {
                        "prompt_hash": str(group),
                        "decision_correct": correct,
                        "answer_correct": correct,
                        "total_reward": float(correct) if step < 40 else 0.0,
                    }
                )
        batches.append(batch)
    path = tmp_path / "rollouts.jsonl"
    path.write_text("".join(json.dumps(b) + "\n" for b in batches))
    result = metric(path)
    assert result["early"]["zero_variance"] == 0
    assert result["late"]["zero_variance"] == 1
    assert result["late"]["correct_answer_coverage"] == 1
    assert result["late"]["mixed_answer_groups"] == 1


def test_completed_inference_requires_unchanged_output_artifacts(tmp_path):
    helpers = run_path("scripts/analysis/check_format_start.py")
    marker, output = tmp_path / "done.json", tmp_path / "generations.jsonl"
    output.write_text("saved output")
    assert not helpers["stage_complete"](marker)
    helpers["record_stage"](marker, [output])
    assert helpers["stage_complete"](marker)
    output.write_text("changed output")
    assert not helpers["stage_complete"](marker)
    output.unlink()
    assert not helpers["stage_complete"](marker)
    output.write_text("output")
    dependency = tmp_path / "samples.jsonl"
    dependency.write_text("original inputs")
    helpers["record_stage"](marker, [output], ["python", str(dependency)])
    assert helpers["stage_complete"](marker)
    dependency.write_text("newly regenerated inputs")
    assert not helpers["stage_complete"](marker)


def test_text_disjoint_secondary_scores_exclude_only_matching_questions(tmp_path):
    scorer = run_path("scripts/analysis/score_format_start.py")["text_disjoint_scores"]
    rows = [
        {"qid": "clean", "label": "hold", "decision": "hold"},
        {"qid": "clean", "label": "switch", "decision": "switch"},
        {"qid": "overlap", "label": "hold", "decision": "switch"},
        {"qid": "overlap", "label": "switch", "decision": "hold"},
    ]
    for split in ("test", "hard"):
        folder = tmp_path / "eval" / f"run_{split}"
        folder.mkdir(parents=True)
        (folder / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert scorer(tmp_path, "run", {"test": [], "hard": []}) == {"test": 0.5, "hard": 0.5}
    assert scorer(tmp_path, "run", {"test": ["overlap"], "hard": ["overlap"]}) == {"test": 1.0, "hard": 1.0}
