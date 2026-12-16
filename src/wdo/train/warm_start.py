"""Select a matched SFT pair using the predefined validation-format recovery rule."""

import json
from pathlib import Path

from wdo.parsing import parse_output
from wdo.train.checkpoint import file_hash, write_json


def select_warm_starts(root, prefix, steps, checkpoints=Path("checkpoints"), extend=False):
    """extend permits one 300-update attempt after a failed 200-update recovery (D-044)."""
    root, checkpoints = Path(root), Path(checkpoints)
    path = root / "warm_start_selection.json"
    saved = json.loads(path.read_text()) if path.exists() else {"attempts": {}, "files": {}}
    extension = (
        extend and steps == 300 and saved.get("status") == "format_failed" and saved.get("sft_steps") == 200
    )
    if saved.get("status") in ("selected", "format_failed") and not extension:
        if any(not Path(p).is_file() or file_hash(p) != h for p, h in saved["files"].items()):
            raise ValueError("warm-start selection evidence changed; use a new study prefix")
        return saved
    if not extension and (
        steps not in (100, 200) or (steps == 200 and saved.get("status") != "recovery_required")
    ):
        raise ValueError("evaluate 100 updates first, with at most one 200-update recovery")

    validation = root / "data" / "val.jsonl"
    ids = {json.loads(line)["id"] for line in validation.read_text().splitlines()}
    files = {str(validation): file_hash(validation)}
    warm_starts = {}
    rates = {}
    arguments = {}
    for start in ("oracle", "format"):
        run = f"{prefix}_{start}_sft{steps}"
        settings, rate, evidence = _inspect_warm_start(root, checkpoints, run, steps, ids)
        warm_starts[start] = run
        arguments[start] = settings
        rates[start] = rate
        files.update(evidence)
    if arguments["oracle"] != arguments["format"]:
        raise ValueError("warm starts must use matching training settings and update budgets")

    format_rate = rates["format"]
    passed = format_rate["parseable"] * 20 >= format_rate["total"] * 19
    if passed:
        status = "selected"
    elif steps == 100:
        status = "recovery_required"
    else:
        status = "format_failed"
    result = {
        "status": status,
        "sft_steps": steps,
        "warm_starts": warm_starts,
        "threshold": 0.95,
        "selection_metric": "format-only validation parseability",
        "attempts": {**saved["attempts"], str(steps): {"warm_starts": warm_starts, "validation": rates}},
        "files": {**saved["files"], **files},
    }
    write_json(path, result)
    return result


def _inspect_warm_start(root, checkpoints, run, steps, validation_ids):
    """Verify one adapter and count its parseable validation responses."""
    checkpoint = checkpoints / run
    files = {}
    complete = checkpoint / "completed.json"
    manifest = checkpoint / "run_manifest.json"
    completion = json.loads(complete.read_text())
    if completion["global_step"] != steps or not completion["adapter_files"]:
        raise ValueError(f"incomplete {steps}-update warm start: {run}")
    args = json.loads(manifest.read_text())["arguments"]
    settings = {
        name: value
        for name, value in args.items()
        if name not in ("run_name", "examples", "eval_examples", "structural_loss")
    }
    for name, digest in completion["adapter_files"].items():
        artifact = checkpoint / name
        if file_hash(artifact) != digest:
            raise ValueError(f"warm-start adapter changed: {artifact}")
        files[str(artifact)] = digest
    generations = root / "eval" / f"{run}_val" / "generations.jsonl"
    rows = [json.loads(line) for line in generations.read_text().splitlines()]
    if len(rows) != len(validation_ids) or {r["id"] for r in rows} != validation_ids:
        raise ValueError(f"validation generations are incomplete: {run}")
    valid = sum(parse_output(r["output"]).well_formed for r in rows)
    rate = {"parseable": valid, "total": len(rows), "rate": valid / len(rows)}
    files.update({str(p): file_hash(p) for p in (complete, manifest, generations)})
    return settings, rate, files
