import argparse
import json
from pathlib import Path
from runpy import run_path

import pytest

from wdo.train.runtime import parse_config_args

ROOT = Path(__file__).resolve().parents[1]


def grpo_args(arguments):
    return run_path(str(ROOT / "scripts/training/train_grpo.py"))["parse_args"](arguments)


def test_consistency_arm_keeps_format_and_excludes_task_rewards():
    script = run_path(str(ROOT / "scripts/training/train_grpo.py"))
    required = ["--data-dir", "data", "--run-name", "check"]
    parse_args = script["parse_args"]
    assert parse_args(required).rewards == "wdo"
    arm = parse_args([*required, "--rewards", "consistency"]).rewards
    assert script["REWARD_SETS"][arm] == ("wdo_format", "wdo_invariance")


@pytest.mark.parametrize("reward", ["outcome", "wdo"])
def test_config_matches_existing_cli(reward):
    config = ROOT / f"configs/grpo_3b_{reward}.json"
    loaded = grpo_args(["--config", str(config)])
    cli = grpo_args(
        [
            "--model",
            "Qwen/Qwen2.5-3B-Instruct",
            "--data-dir",
            "data/groups/qwen2.5-3b_isolated",
            "--run-name",
            f"qwen2.5-3b_isolated_grpo_{reward}_qwen2.5-3b_grpo180_s0",
            "--rewards",
            reward,
            "--steps",
            "180",
            "--init-adapter",
            "checkpoints/qwen2.5-3b_grpo180_sft_short/adapter",
            "--generation-backend",
            "transformers",
            "--resume",
        ],
    )
    assert vars(loaded) == vars(cli)
    override = grpo_args(["--config", str(config), "--steps", "12", "--run-name", "check"])
    assert override.steps == 12 and override.run_name == "check"


@pytest.mark.parametrize(
    "settings", [[], {"unknown": 1}, {"steps": "oops"}, {"rewards": "invalid"}, {"steps": True}]
)
def test_invalid_config_rejected(tmp_path, settings):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(settings))
    with pytest.raises(SystemExit):
        grpo_args(["--config", str(config), "--data-dir", "data", "--run-name", "check"])


def test_missing_config_rejected(tmp_path):
    with pytest.raises(SystemExit):
        parse_config_args(argparse.ArgumentParser(), ["--config", str(tmp_path / "missing.json")])


def test_optimiser_defaults_match_trl_defaults():
    GRPOConfig = pytest.importorskip("trl").GRPOConfig

    args = grpo_args(["--data-dir", "data", "--run-name", "check"])
    default = GRPOConfig(output_dir="unused", use_cpu=True)
    assert args.loss_type == default.loss_type
    assert args.scale_rewards == default.scale_rewards
    assert args.aggregation == default.multi_objective_aggregation


def test_zero_penalty_arm_uses_all_wdo_terms():
    script = run_path(str(ROOT / "scripts/training/train_grpo.py"))
    assert script["REWARD_SETS"]["wdo_q0"] == script["REWARD_SETS"]["wdo"]
