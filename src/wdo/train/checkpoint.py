"""Save training runs and resume from complete checkpoints."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: str | Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def add_checkpoint_args(ap):
    ap.add_argument(
        "--resume", action="store_true", help="resume the latest complete checkpoint, or skip a completed run"
    )
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--save-total-limit", type=int, default=2)


def latest_checkpoint(out_dir: Path) -> str | None:
    candidates = []
    for p in out_dir.glob("checkpoint-*"):
        if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit():
            required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth")
            if all((p / name).is_file() for name in required) and any(p.glob("*.safetensors")):
                # Trainer state is written after weights, optimizer and RNG state.
                try:
                    state = json.loads((p / "trainer_state.json").read_text())
                except json.JSONDecodeError:
                    continue
                if state.get("global_step") == int(p.name.split("-")[-1]):
                    candidates.append(p)
    return str(max(candidates, key=lambda p: int(p.name.split("-")[-1]))) if candidates else None


def prepare_run(out_dir: Path, args: dict, inputs: list[Path]) -> tuple[str | None, bool]:
    """Refuse accidental overwrites or resume with changed inputs/settings/code/libraries."""
    versions = {}
    for name in ("torch", "transformers", "trl", "peft", "accelerate", "datasets"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    code = [Path(__file__), Path(sys.argv[0])]
    manifest = {
        "arguments": {k: v for k, v in args.items() if k != "resume"},
        "inputs": {str(p): file_hash(p) for p in inputs},
        "code": {str(p): file_hash(p) for p in code},
        "versions": versions,
    }
    path = out_dir / "run_manifest.json"
    if path.exists():
        if not args["resume"]:
            raise ValueError(f"{out_dir} already exists; use --resume or a new run name")
        if json.loads(path.read_text()) != manifest:
            raise ValueError(
                "resume requires identical arguments, inputs, training code and library versions"
            )
        done = out_dir / "completed.json"
        if done.exists():
            saved = json.loads(done.read_text())
            if not saved["adapter_files"] or any(
                not (out_dir / f).is_file() or file_hash(out_dir / f) != h
                for f, h in saved["adapter_files"].items()
            ):
                raise ValueError("completed adapter is missing or changed")
            return None, True
        return latest_checkpoint(out_dir), False
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"refusing to overwrite unrecognised output directory: {out_dir}")
    write_json(path, manifest)
    return None, False


def check_lengths(examples: list[dict], tokenizer, max_length: int = 1024):
    """Do not silently truncate a decision/answer tag from a constructed target."""
    for r in examples:
        for key in ("completion",) if "completion" in r else ("chosen", "rejected"):
            encoded = tokenizer.apply_chat_template(r["prompt"] + r[key], tokenize=True, return_dict=True)
            ids = encoded["input_ids"]
            if len(ids) > max_length:
                raise ValueError(
                    f"{r['id']}: {key} has {len(ids)} tokens, exceeds {max_length}; revise the data"
                )


def finish_run(trainer, out_dir: Path, args: dict, counts: dict):
    from wdo.train.runtime import check_finite

    check_finite(
        ((n, p) for n, p in trainer.model.named_parameters() if p.requires_grad), "completed adapter"
    )
    adapter = out_dir / "adapter"
    trainer.save_model(str(adapter))
    trainer.processing_class.save_pretrained(str(adapter))
    write_json(out_dir / "train_config.json", {**args, **counts})
    write_json(out_dir / "log_history.json", trainer.state.log_history)
    import torch

    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    write_json(
        out_dir / "completed.json",
        {
            "global_step": trainer.state.global_step,
            "source_commit": git.stdout.strip() if git.returncode == 0 else None,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "adapter_files": {
                str(p.relative_to(out_dir)): file_hash(p) for p in adapter.rglob("*") if p.is_file()
            },
        },
    )
