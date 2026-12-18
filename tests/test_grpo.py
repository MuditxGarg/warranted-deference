import subprocess
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from runpy import run_path

import pytest

from wdo.rewards import make_trl_reward_funcs
from wdo.train import runtime


def test_vllm_missing_fails_before_model_loading(monkeypatch):
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(runtime, "version", missing)
    with pytest.raises(RuntimeError, match="training environment"):
        runtime.check_vllm()


def test_vllm_version_checked_against_installed_trl(monkeypatch):
    monkeypatch.setattr(runtime, "requires", lambda name: ['vllm>=0.20.0,<=0.30.0; extra == "vllm"'])
    monkeypatch.setattr(runtime, "version", lambda name: "0.8.5")
    with pytest.raises(RuntimeError, match="installed: 0.8.5"):
        runtime.check_vllm()
    monkeypatch.setattr(runtime, "version", lambda name: "0.20.0")
    runtime.check_vllm()


def test_grpo_dataset_fields_satisfy_actual_reward_functions():
    script = Path(__file__).resolve().parents[1] / "scripts/training" / "train_grpo.py"
    columns = run_path(str(script))["COLUMNS"]
    row = dict(
        label="hold",
        gold_aliases=["yes"],
        initial_answer="no",
        evidence="answer yes",
        inv_group="g",
        rendering="document",
    )
    kwargs = {key: [row[key], row[key]] for key in columns}
    kwargs["rendering"] = ["document", "user_evidence"]
    completions = [
        [{"role": "assistant", "content": text}]
        for text in (
            "<decision>hold</decision><answer>no</answer>",
            "<quote>answer yes</quote><decision>switch</decision><answer>yes</answer>",
        )
    ]
    funcs, _ = make_trl_reward_funcs()
    rewards = {f.__name__: f(prompts=[[], []], completions=completions, **kwargs) for f in funcs}
    assert rewards["wdo_format"] == [1.0, 1.0]
    assert rewards["wdo_decision"] == [1.0, 0.0]
    assert rewards["wdo_evidence"] == [0.0, 0.0]
    assert rewards["wdo_invariance"] == [-1.0, -1.0]


def test_runner_checks_validation_before_training(tmp_path):
    source = Path(__file__).resolve().parents[1] / "scripts/runners" / "run_grpo_comparison.sh"
    script = tmp_path / "scripts/runners" / source.name
    script.parent.mkdir(parents=True)
    script.write_text(source.read_text())
    data = tmp_path / "data" / "groups" / "example"
    data.mkdir(parents=True)
    (data / "train.jsonl").write_text("{}\n")
    result = subprocess.run(
        ["bash", str(script), "model", "example"], capture_output=True, text=True, check=False
    )
    assert result.returncode != 0 and "missing split: val" in result.stderr
    assert not (tmp_path / "logs").exists()
