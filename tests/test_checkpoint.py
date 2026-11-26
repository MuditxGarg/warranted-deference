import json
import sys
from pathlib import Path

import pytest

from wdo.train.checkpoint import check_lengths, file_hash, latest_checkpoint, prepare_run, write_json


def test_resume_rejects_changed_inputs_args_and_overwrite(tmp_path, monkeypatch):
    script, data, out = tmp_path / "train.py", tmp_path / "input.jsonl", tmp_path / "run"
    script.write_text("# trainer")
    data.write_text("data")
    monkeypatch.setattr(sys, "argv", [str(script)])
    args = {"resume": False, "seed": 0}
    assert prepare_run(out, args, [data]) == (None, False)
    with pytest.raises(ValueError, match="already exists"):
        prepare_run(out, args, [data])
    args["resume"] = True
    assert prepare_run(out, args, [data]) == (None, False)
    with pytest.raises(ValueError, match="identical"):
        prepare_run(out, {**args, "seed": 1}, [data])
    data.write_text("changed")
    with pytest.raises(ValueError, match="identical"):
        prepare_run(out, args, [data])


def test_latest_checkpoint_ignores_incomplete_newest(tmp_path):
    for step in (9, 10, 11):
        p = tmp_path / f"checkpoint-{step}"
        p.mkdir()
        for f in (
            "trainer_state.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
            "adapter_model.safetensors",
        ):
            (p / f).touch()
    (tmp_path / "checkpoint-11" / "optimizer.pt").unlink()
    assert latest_checkpoint(tmp_path) == str(tmp_path / "checkpoint-10")


def test_completed_run_requires_matching_adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [__file__])
    source = tmp_path / "data"
    source.write_text("data")
    out = tmp_path / "run"
    args = {"resume": True}
    prepare_run(out, args, [source])
    weight = out / "adapter" / "adapter_model.safetensors"
    weight.parent.mkdir()
    weight.write_bytes(b"weights")
    write_json(out / "completed.json", {"adapter_files": {str(weight.relative_to(out)): file_hash(weight)}})
    assert prepare_run(out, args, [source]) == (None, True)
    weight.write_bytes(b"changed")
    with pytest.raises(ValueError, match="missing or changed"):
        prepare_run(out, args, [source])


def test_length_check_validates_both_alternatives():
    class Tokenizer:
        def apply_chat_template(self, messages, tokenize, return_dict):
            assert tokenize and return_dict
            n = sum(len(m["content"]) for m in messages)
            return {"input_ids": list(range(n)), "attention_mask": [1] * n}

    r = {
        "id": "a",
        "prompt": [{"role": "user", "content": "q"}],
        "chosen": [{"role": "assistant", "content": "ok"}],
        "rejected": [{"role": "assistant", "content": "much too long"}],
    }
    with pytest.raises(ValueError, match="rejected"):
        check_lengths([r], Tokenizer(), max_length=5)


def test_atomic_json(tmp_path):
    p = tmp_path / "sub" / "a.json"
    write_json(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
    assert not Path(str(p) + ".tmp").exists()
