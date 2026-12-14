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
        (p / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    (tmp_path / "checkpoint-11" / "optimizer.pt").unlink()
    assert latest_checkpoint(tmp_path) == str(tmp_path / "checkpoint-10")
    (tmp_path / "checkpoint-10" / "trainer_state.json").write_text('{"global_step":')
    assert latest_checkpoint(tmp_path) == str(tmp_path / "checkpoint-9")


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


def test_nonfinite_gradients_stop_before_optimizer_update():
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from wdo.train.runtime import finite_training_callback

    model = torch.nn.Linear(2, 1)
    model(torch.ones(1, 2)).sum().backward()
    callback = finite_training_callback()
    state = SimpleNamespace(global_step=7)
    callback.on_pre_optimizer_step(None, state, None, model=model)
    before = model.weight.detach().clone()
    model.weight.grad[0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="gradients before update 8"):
        callback.on_pre_optimizer_step(None, state, None, model=model)
    assert torch.equal(model.weight, before)
    model.weight.grad = None
    with torch.no_grad():
        model.weight[0, 0] = float("inf")
    with pytest.raises(FloatingPointError, match="parameters after update"):
        callback.on_step_end(None, state, None, model=model)


def test_nonfinite_adapter_cannot_be_marked_complete(tmp_path):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from wdo.train.checkpoint import finish_run

    model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight[0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="completed adapter"):
        finish_run(SimpleNamespace(model=model), tmp_path, {}, {})
    assert not (tmp_path / "completed.json").exists()


@pytest.mark.parametrize("major,cudnn,disabled", [(9, 91701, True), (9, 92600, False), (8, 91701, False)])
def test_attention_workaround_is_scoped_to_affected_runtime(monkeypatch, major, cudnn, disabled):
    torch = pytest.importorskip("torch")
    from wdo.train.runtime import configure_attention

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (major, 0))
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: cudnn)
    calls = []
    monkeypatch.setattr(torch.backends.cuda, "enable_cudnn_sdp", calls.append)
    configure_attention()
    assert calls == ([False] if disabled else [])
