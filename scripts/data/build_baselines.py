"""Prepare matched training examples for supervised and preference fine-tuning.

python scripts/data/build_baselines.py --data-dir data/groups/qwen2.5-3b_isolated \
    --out-dir data/baselines/qwen2.5-3b/seed_0
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from wdo.preferences import baseline_examples
from wdo.train.checkpoint import file_hash, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-train", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    source, out = Path(args.data_dir) / "train.jsonl", Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        stats = json.loads((out / "stats.json").read_text()) if (out / "stats.json").is_file() else {}
        expected = {
            "source_sha256": file_hash(source),
            "requested": args.n_train,
            "seed": args.seed,
            "target_format": "oracle",
        }
        if not args.resume or any(stats.get(k) != v for k, v in expected.items()):
            raise ValueError(f"output directory is not empty or inputs changed: {out}")
        if not stats.get("output_sha256") or any(
            not (out / name).is_file() or file_hash(out / name) != h
            for name, h in stats["output_sha256"].items()
        ):
            raise ValueError("saved baseline data are missing or changed")
        print(json.dumps(stats, indent=2))
        return
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    sft, pairs, stats = baseline_examples(rows, args.n_train, args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=out.name + ".") as temp:
        work = Path(temp) / "data"
        work.mkdir()
        for name, examples in (("sft.jsonl", sft), ("dpo.jsonl", pairs)):
            (work / name).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in examples), encoding="utf-8"
            )
        stats.update(
            {
                "kind": "constructed_opposite_decision",
                "source_train": str(source),
                "source_sha256": file_hash(source),
                "output_sha256": {name: file_hash(work / name) for name in ("sft.jsonl", "dpo.jsonl")},
            }
        )
        write_json(work / "stats.json", stats)
        if out.exists():
            out.rmdir()  # only an empty destination is allowed
        work.rename(out)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
