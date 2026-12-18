"""Freeze the pilot runtime and verify saved GPU smoke-run evidence."""

import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

from wdo.train.checkpoint import file_hash, write_json


def stage_complete(path):
    path = Path(path)
    if not path.exists():
        return False
    saved = json.loads(path.read_text())
    files = saved["files"] | saved["inputs"]
    return bool(files) and all(Path(p).is_file() and file_hash(p) == digest for p, digest in files.items())


def record_stage(path, files, command=()):
    inputs = []
    for argument in command:
        item = Path(argument)
        # Long inline command strings are not filesystem paths.
        if len(argument) > 240:
            continue
        if item.is_file():
            inputs.append(item)
        elif item.is_dir() and (item / "adapter_config.json").is_file():
            inputs.extend(sorted(item.glob("*.json")))
            inputs.extend(sorted(item.glob("*.safetensors")))
    write_json(
        path,
        {"files": {str(p): file_hash(p) for p in files}, "inputs": {str(p): file_hash(p) for p in inputs}},
    )


def freeze(root, revision):
    import torch

    from wdo.train.runtime import check_vllm, configure_attention

    check_vllm()
    configure_attention()

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("the pilot requires a CUDA GPU with native BF16")
    sources = sorted(Path("src").rglob("*.py")) + sorted(Path("scripts").rglob("*.py"))
    sources += [Path("scripts/runners/run_format_start.sh"), Path("configs/format_start_1.5b.json")]
    data = [root / "data" / f"{s}.jsonl" for s in ("train", "val", "test", "hard", "sft_rows", "probe")]
    data.append(root / "data" / "question_overlap.json")
    manifest = {
        "revision": revision,
        "python": sys.version,
        "gpu": torch.cuda.get_device_name(0),
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cudnn_sdpa": torch.backends.cuda.cudnn_sdp_enabled(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "flashinfer_sampler": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"),
        "versions": {
            p: version(p) for p in ("torch", "transformers", "trl", "peft", "vllm", "datasets", "accelerate")
        },
        "sources": {str(p): file_hash(p) for p in sources},
        "inputs": {str(p): file_hash(p) for p in data},
    }
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("pilot code, data, hardware or libraries changed; use a new study prefix")
    write_json(path, manifest)
    print(f"Frozen runtime: {manifest['gpu']}")


def verify_run(path, init_adapter=None):
    import torch
    from safetensors.torch import load_file

    path = Path(path)
    complete = json.loads((path / "completed.json").read_text())
    if complete["global_step"] != 2:
        raise ValueError("smoke run did not complete two optimizer updates")
    files = list((path / "adapter").glob("*.safetensors"))
    weights = {k: v for f in files for k, v in load_file(f).items()}
    if not weights or not all(torch.isfinite(v).all().item() for v in weights.values()):
        raise ValueError("adapter contains missing or nonfinite weights")
    if not any(v.count_nonzero().item() for k, v in weights.items() if "lora_B" in k):
        raise ValueError("LoRA output matrices did not receive an update")
    for filename, digest in complete["adapter_files"].items():
        if file_hash(path / filename) != digest:
            raise ValueError(f"saved adapter changed: {filename}")
    if init_adapter:
        original = {k: v for f in Path(init_adapter).glob("*.safetensors") for k, v in load_file(f).items()}
        if original.keys() != weights.keys() or not any(
            not torch.equal(weights[k], original[k]) for k in weights
        ):
            raise ValueError("GRPO did not change the starting adapter")
    if (path / "rollouts.jsonl").exists():
        batches = [json.loads(line) for line in (path / "rollouts.jsonl").read_text().splitlines()]
        if len(batches) != 2 or any(len(batch) != 128 for batch in batches):
            raise ValueError("smoke rollout groups do not match 16 prompts by 8 completions")
    print(f"Verified optimizer updates and finite adapter weights: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--revision")
    ap.add_argument("--verify-run")
    ap.add_argument("--init-adapter")
    ap.add_argument("--stage")
    ap.add_argument("--artifacts", nargs="+")
    ap.add_argument("--command", nargs=argparse.REMAINDER, default=[])
    ap.add_argument("--select-starts", action="store_true")
    ap.add_argument("--prefix", default="format60")
    ap.add_argument("--sft-steps", type=int, choices=(100, 200, 300))
    ap.add_argument("--extend", action="store_true", help="allow the D-044 300-update attempt")
    args = ap.parse_args()
    if args.select_starts:
        if not (args.root and args.sft_steps):
            ap.error("warm-start selection requires root and sft-steps")
        from wdo.train.warm_start import select_warm_starts

        selected = select_warm_starts(args.root, args.prefix, args.sft_steps, extend=args.extend)
        print(f"Warm-start selection: {selected['status']}, {selected['sft_steps']} updates")
    elif args.stage:
        if args.artifacts:
            record_stage(args.stage, args.artifacts, args.command)
        else:
            raise SystemExit(0 if stage_complete(args.stage) else 1)
    elif args.verify_run:
        verify_run(args.verify_run, args.init_adapter)
    else:
        if not (args.root and args.revision):
            ap.error("provide root and revision to freeze the runtime")
        freeze(Path(args.root), args.revision)


if __name__ == "__main__":
    main()
