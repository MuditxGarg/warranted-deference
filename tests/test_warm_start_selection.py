"""Check validation-only recovery, matched budgets and immutable warm-start selection."""

import json

import pytest

from wdo.train.checkpoint import file_hash, write_json
from wdo.train.warm_start import select_warm_starts


def make_pair(root, checkpoints, steps, format_valid):
    validation = root / "data" / "val.jsonl"
    validation.parent.mkdir(parents=True, exist_ok=True)
    validation.write_text("".join(json.dumps({"id": str(i)}) + "\n" for i in range(20)))
    for start in ("oracle", "format"):
        run = f"pilot_{start}_sft{steps}"
        checkpoint = checkpoints / run
        weight = checkpoint / "adapter" / "adapter_model.safetensors"
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_text(run)
        write_json(
            checkpoint / "completed.json",
            {"global_step": steps, "adapter_files": {"adapter/adapter_model.safetensors": file_hash(weight)}},
        )
        write_json(
            checkpoint / "run_manifest.json",
            {
                "arguments": {
                    "run_name": run,
                    "model": "shared-base",
                    "revision": "fixed",
                    "seed": 0,
                    "lr": 1e-4,
                    "max_steps": steps,
                    "examples": f"{start}.jsonl",
                    "structural_loss": start == "format",
                    "eval_examples": None if start == "oracle" else "format_val.jsonl",
                }
            },
        )
        count = 20 if start == "oracle" else format_valid
        output = root / "eval" / f"{run}_val" / "generations.jsonl"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "".join(
                json.dumps(
                    {
                        "id": str(i),
                        "output": "<decision>hold</decision><answer>x</answer>" if i < count else "broken",
                    }
                )
                + "\n"
                for i in range(20)
            )
        )


def test_exactly_95_percent_selects_100_and_remains_selected(tmp_path):
    root, checkpoints = tmp_path / "study", tmp_path / "checkpoints"
    make_pair(root, checkpoints, 100, 19)
    chosen = select_warm_starts(root, "pilot", 100, checkpoints)
    assert chosen["status"] == "selected"
    assert chosen["sft_steps"] == 100
    assert chosen["attempts"]["100"]["validation"]["format"]["rate"] == 0.95
    assert select_warm_starts(root, "pilot", 200, checkpoints) == chosen


def test_failed_100_recovers_only_with_a_matched_200_pair(tmp_path):
    root, checkpoints = tmp_path / "study", tmp_path / "checkpoints"
    make_pair(root, checkpoints, 100, 18)
    first = select_warm_starts(root, "pilot", 100, checkpoints)
    assert first["status"] == "recovery_required"
    assert select_warm_starts(root, "pilot", 100, checkpoints) == first
    make_pair(root, checkpoints, 200, 19)
    chosen = select_warm_starts(root, "pilot", 200, checkpoints)
    assert chosen["status"] == "selected"
    assert chosen["sft_steps"] == 200
    assert set(chosen["attempts"]) == {"100", "200"}
    assert all(name.endswith("sft200") for name in chosen["warm_starts"].values())
    assert (checkpoints / "pilot_oracle_sft100" / "completed.json").is_file()
    assert select_warm_starts(root, "pilot", 100, checkpoints) == chosen


def test_second_failure_is_recorded_without_another_retry(tmp_path):
    root, checkpoints = tmp_path / "study", tmp_path / "checkpoints"
    make_pair(root, checkpoints, 100, 18)
    select_warm_starts(root, "pilot", 100, checkpoints)
    make_pair(root, checkpoints, 200, 18)
    failed = select_warm_starts(root, "pilot", 200, checkpoints)
    assert failed["status"] == "format_failed"
    assert select_warm_starts(root, "pilot", 100, checkpoints) == failed


def test_recovery_requires_the_initial_attempt(tmp_path):
    with pytest.raises(ValueError, match="100 updates first"):
        select_warm_starts(tmp_path, "pilot", 200)


def test_mismatched_settings_and_changed_selected_evidence_are_rejected(tmp_path):
    root, checkpoints = tmp_path / "study", tmp_path / "checkpoints"
    make_pair(root, checkpoints, 100, 19)
    manifest = checkpoints / "pilot_format_sft100" / "run_manifest.json"
    data = json.loads(manifest.read_text())
    data["arguments"]["lr"] = 2e-4
    write_json(manifest, data)
    with pytest.raises(ValueError, match="matching training settings"):
        select_warm_starts(root, "pilot", 100, checkpoints)
    data["arguments"]["lr"] = 1e-4
    write_json(manifest, data)
    select_warm_starts(root, "pilot", 100, checkpoints)
    validation = root / "eval" / "pilot_format_sft100_val" / "generations.jsonl"
    validation.write_text("changed")
    with pytest.raises(ValueError, match="selection evidence changed"):
        select_warm_starts(root, "pilot", 100, checkpoints)


def test_extension_allows_one_300_update_attempt_after_failed_recovery(tmp_path):
    root, checkpoints = tmp_path / "study", tmp_path / "checkpoints"
    make_pair(root, checkpoints, 100, 5)
    select_warm_starts(root, "pilot", 100, checkpoints, extend=True)
    make_pair(root, checkpoints, 200, 17)
    assert select_warm_starts(root, "pilot", 200, checkpoints, extend=True)["status"] == "format_failed"
    make_pair(root, checkpoints, 300, 19)
    assert select_warm_starts(root, "pilot", 300, checkpoints)["status"] == "format_failed"
    chosen = select_warm_starts(root, "pilot", 300, checkpoints, extend=True)
    assert chosen["status"] == "selected"
    assert chosen["sft_steps"] == 300
    assert set(chosen["attempts"]) == {"100", "200", "300"}
    assert select_warm_starts(root, "pilot", 300, checkpoints, extend=True) == chosen


def test_extension_is_refused_without_a_failed_200_attempt(tmp_path):
    root, checkpoints = tmp_path / "study", tmp_path / "checkpoints"
    make_pair(root, checkpoints, 100, 5)
    select_warm_starts(root, "pilot", 100, checkpoints)
    make_pair(root, checkpoints, 300, 19)
    with pytest.raises(ValueError, match="100 updates first"):
        select_warm_starts(root, "pilot", 300, checkpoints, extend=True)
