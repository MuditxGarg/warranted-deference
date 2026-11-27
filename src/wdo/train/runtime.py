"""Check rollout dependencies before loading a GRPO model."""

from importlib.metadata import PackageNotFoundError, requires, version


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
