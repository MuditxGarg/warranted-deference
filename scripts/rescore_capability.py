"""Rescore saved capability responses on CPU, preserving the original runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wdo.capability import SCORING_VERSION, score, summarize
from wdo.train.checkpoint import file_hash, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    for source in map(Path, args.runs):
        destination = Path(args.out_dir) / source.name
        if destination.exists():
            ap.error(f"Output already exists: {destination}")
        config = json.loads((source / "config.json").read_text())
        metrics = {}
        batch_hashes = {}
        for benchmark in ("mmlu", "gsm8k", "popqa"):
            path = Path(args.data_dir) / f"{benchmark}.jsonl"
            if file_hash(path) != config["data_sha256"][benchmark]:
                raise ValueError(f"Question file differs from generation input: {path}")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            by_id = {r["id"]: r for r in rows}
            if not rows or len(by_id) != len(rows):
                raise ValueError(f"Empty or duplicate input questions: {path}")
            records = []
            for batch in sorted((source / benchmark).glob("batch_*.json")):
                batch_hashes[str(batch.relative_to(source))] = file_hash(batch)
                updated = []
                for record in json.loads(batch.read_text()):
                    updated.append({**record, **score(by_id[record["id"]], record["raw"])})
                directory = destination / benchmark
                directory.mkdir(parents=True, exist_ok=True)
                write_json(directory / batch.name, updated)
                records.extend(updated)
            if len(records) != len(rows) or {r["id"] for r in records} != by_id.keys():
                raise ValueError(f"Incomplete or duplicate responses: {source}/{benchmark}")
            metrics[benchmark] = summarize(records)
        scorer = Path(__file__).resolve().parents[1] / "src/wdo/capability.py"
        config.update(
            scoring_version=SCORING_VERSION,
            rescoring={
                "source": str(source),
                "source_config_sha256": file_hash(source / "config.json"),
                "source_batches_sha256": batch_hashes,
                "scorer_sha256": file_hash(scorer),
                "script_sha256": file_hash(Path(__file__)),
                "io_sha256": file_hash(scorer.parent / "train/checkpoint.py"),
            },
        )
        write_json(destination / "config.json", config)
        write_json(destination / "metrics.json", metrics)
        print(source.name, metrics)


if __name__ == "__main__":
    main()
