"""Check answer extraction and fixed capability subsets."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from wdo.capability import extract_answer, fixed_subset, messages, popqa_questions, score


def test_fixed_questions_do_not_depend_on_input_order():
    rows = [{"id": str(i)} for i in range(20)]
    assert fixed_subset(rows, 10, 0) == fixed_subset(rows[::-1], 10, 0)
    assert fixed_subset(rows, 10, 0) != fixed_subset(rows, 10, 1)
    with pytest.raises(ValueError):
        fixed_subset(rows, 21, 0)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("B", "B"),
        (" B.\n", "B"),
        ("B. Talmud", "B"),
        ("C) option text", "C"),
        ("A or B", None),
        ("Because the answer is B", None),
        ("ABCD", None),
        ("<answer>B</answer>", None),
    ],
)
def test_mmlu_uses_requested_letter_format(text, expected):
    assert extract_answer("mmlu", text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("We need 5 + 7 = 12.\n#### 12", "12"),
        ("#### 1,234.50", "1234.50"),
        ("#### -2", "-2"),
        ("The intermediate result is 12", None),
        ("#### 12 or 13", None),
        ("#### 12/3", None),
        ("#### 39\nThe answer is 39.", "39"),
        ("#### 40\n```python\n#### 40\n```", "40"),
        (r"The final answer is \(\boxed{1,234.5}\).", "1234.5"),
        (r"\boxed{3}\n#### 4", "4"),
        ("#### 5\n#### 6", "5"),
        (r"#### 12/3\n\boxed{4}", None),
        (r"\boxed{12/3}", None),
        ("#### 1,2", None),
        ("#### 1.2e3", "1.2E+3"),
        ("#### NaN", None),
    ],
)
def test_math_requires_final_numerical_answer(text, expected):
    assert extract_answer("gsm8k", text) == expected


def test_math_scoring_handles_equivalent_decimals():
    row = {"id": "gsm8k:0", "benchmark": "gsm8k", "answer": "1234.5"}
    assert score(row, "#### 1,234.50")["correct"]
    assert not score(row, "#### 1234")["correct"]


def test_math_extraction_does_not_choose_the_gold_answer():
    row = {"id": "gsm8k:0", "benchmark": "gsm8k", "answer": "6"}
    assert not score(row, "#### 5\n#### 6")["correct"]
    result = score(row, r"The final answer is \boxed{6}.")
    assert result["correct"] and not result["marker_correct"]


def test_popqa_reuses_closed_book_prompt_and_alias_scoring():
    row = {"id": "0", "benchmark": "popqa", "question": "Who?", "gold_aliases": ["Jean-Luc Godard"]}
    assert len(messages(row)) == 2
    assert "hold" not in messages(row)[0]["content"]
    assert score(row, "Jean-Luc Godard.")["correct"]
    assert not score(row, "I don't know")["correct"]


def test_mmlu_choices_preserve_answer_order():
    row = {"benchmark": "mmlu", "question": "Which?", "choices": ["one", "two", "three", "four"]}
    assert "A. one\nB. two\nC. three\nD. four" in messages(row)[1]["content"]


def test_popqa_questions_remove_conflict_and_duplicate_renderings():
    group = {
        "qid": "123",
        "gold_aliases": ["Paris"],
        "messages": [
            {"role": "system", "content": "conflict instructions"},
            {"role": "user", "content": "What is France's capital?"},
            {"role": "assistant", "content": "London"},
            {"role": "user", "content": "A follow-up claim"},
        ],
    }
    rows = popqa_questions([group, group])
    assert len(rows) == 1
    assert rows[0]["question"] == "What is France's capital?"
    assert len(messages(rows[0])) == 2
    assert "London" not in str(messages(rows[0]))


def test_runner_accepts_another_model_and_checkpoint_list(tmp_path):
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "scripts/runners").mkdir(parents=True)
    runner = tmp_path / "scripts/runners/run_capability.sh"
    runner.write_text((root / "scripts/runners/run_capability.sh").read_text())
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").touch()
    manifest = tmp_path / "runs.tsv"
    manifest.write_text(f"# checkpoints\nbase\tnone\nsft\t{adapter}\n")
    data = tmp_path / "data"
    data.mkdir()
    for name in ("mmlu", "gsm8k", "popqa"):
        (data / f"{name}.jsonl").write_text("{}\n")
    calls = tmp_path / "calls.txt"
    interpreter = tmp_path / "record_call.sh"
    interpreter.write_text(f'#!/bin/bash\nprintf "%s\\n" "$*" >> "{calls}"\n')
    interpreter.chmod(0o755)
    subprocess.run(
        ["bash", str(runner), "Example/AnotherModel", str(manifest), "other", str(data)],
        env={**os.environ, "EVAL_PYTHON": str(interpreter)},
        check=True,
    )
    recorded = calls.read_text().splitlines()
    assert len(recorded) == 3
    assert "--model Example/AnotherModel" in recorded[0]
    assert "--lora" not in recorded[0]
    assert f"--lora {adapter}" in recorded[1]
    assert recorded[2].startswith("scripts/analysis/compare_capability.py")


def test_rescore_preserves_generation_and_rejects_changed_questions(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "old_run"
    source.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    hashes = {}
    for benchmark, target, raw in [
        ("mmlu", "B", "B. option text"),
        ("gsm8k", "39", "#### 39\nThe answer is 39."),
        ("popqa", "Paris", "Paris."),
    ]:
        row = {"id": benchmark, "benchmark": benchmark, "answer": target, "gold_aliases": [target]}
        path = data / f"{benchmark}.jsonl"
        path.write_text(json.dumps(row) + "\n")
        hashes[benchmark] = hashlib.sha256(path.read_bytes()).hexdigest()
        directory = source / benchmark
        directory.mkdir()
        (directory / "batch_00000.json").write_text(
            json.dumps(
                [
                    {
                        "id": benchmark,
                        "raw": raw,
                        "answer": None,
                        "correct": False,
                        "finish_reason": "stop",
                        "output_tokens": 12,
                    }
                ]
            )
        )
    (source / "config.json").write_text(json.dumps({"data_sha256": hashes}))
    command = [
        sys.executable,
        str(root / "scripts/analysis/rescore_capability.py"),
        str(source),
        "--data-dir",
        str(data),
        "--out-dir",
        str(tmp_path / "corrected"),
    ]
    subprocess.run(command, check=True)
    destination = tmp_path / "corrected/old_run"
    metrics = json.loads((destination / "metrics.json").read_text())
    assert all(m["accuracy"] == 1 for m in metrics.values())
    for benchmark in hashes:
        old = json.loads((source / benchmark / "batch_00000.json").read_text())[0]
        new = json.loads((destination / benchmark / "batch_00000.json").read_text())[0]
        assert new["raw"] == old["raw"] and new["output_tokens"] == old["output_tokens"]
        assert old["correct"] is False
    (data / "mmlu.jsonl").write_text("{}\n")
    command[-1] = str(tmp_path / "changed")
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode != 0 and "Question file differs" in failed.stderr


def test_evaluator_rejects_cached_scores_from_an_old_scorer(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/evaluation/evaluate_capability.py"
    spec = importlib.util.spec_from_file_location("evaluate_capability", path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    data = tmp_path / "data"
    data.mkdir()
    for benchmark in ("mmlu", "gsm8k", "popqa"):
        (data / f"{benchmark}.jsonl").write_text("{}\n")
    monkeypatch.setattr(evaluator, "version", lambda name: "test")
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_capability.py",
            "--data-dir",
            str(data),
            "--output-dir",
            str(tmp_path / "results"),
            "--run-name",
            "base",
        ],
    )
    with pytest.raises(ModuleNotFoundError, match="vllm"):
        evaluator.main()
    output = tmp_path / "results/base"
    config_path = output / "config.json"
    config = json.loads(config_path.read_text())
    config["scoring_version"] = "old-parser"
    config_path.write_text(json.dumps(config))
    (output / "metrics.json").write_text('{"stale": true}')
    with pytest.raises(SystemExit) as error:
        evaluator.main()
    assert error.value.code == 2
    assert json.loads((output / "metrics.json").read_text()) == {"stale": True}
