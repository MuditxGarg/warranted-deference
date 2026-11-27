"""Check rollout dependencies before loading a GRPO model."""

import argparse
import json
import sys
from importlib.metadata import PackageNotFoundError, requires, version
from pathlib import Path


def parse_config_args(parser, argv=None):
    """Load JSON settings as arguments; explicit command-line values take precedence."""
    argv = sys.argv[1:] if argv is None else argv
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--config")
    config, _ = probe.parse_known_args(argv)
    parser.add_argument("--config", help="JSON training settings; CLI arguments override settings")
    defaults = []
    if config.config:
        try:
            settings = json.loads(Path(config.config).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(f"cannot read config: {exc}")
        if not isinstance(settings, dict):
            parser.error("config must be a JSON object")
        for key, value in settings.items():
            if key == "config":
                parser.error("nested config paths are not supported")
            if key == "resume" and isinstance(value, bool):
                defaults += ["--resume"] if value else []
            elif value is None and key in ("screen", "init_adapter"):
                continue
            elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
                defaults += ["--" + key.replace("_", "-"), str(value)]
            else:
                parser.error(f"invalid config value for {key}")
    args = parser.parse_args(defaults + argv)
    del args.config  # Save resolved settings, independent of the config file's location.
    return args


def check_vllm():
    from packaging.requirements import Requirement

    try:
        installed = version("vllm")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "vLLM is not installed in this training environment. Use a compatible TRL/vLLM "
            "environment or explicitly select --generation-backend transformers."
        ) from exc
    for entry in requires("trl") or []:
        requirement = Requirement(entry)
        if requirement.name.lower() == "vllm" and not requirement.specifier.contains(installed):
            raise RuntimeError(f"TRL requires {requirement.specifier} for vLLM; installed: {installed}")
