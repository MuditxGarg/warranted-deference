"""Prepare fixed MMLU, GSM8K and held-out PopQA questions for all checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from wdo.capability import extract_answer, fixed_subset, messages, popqa_questions
from wdo.train.checkpoint import file_hash, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--popqa-test", required=True, help="held-out matched-group test JSONL")
    ap.add_argument("--out-dir", default="tmp/capability/data")
    ap.add_argument("--n", type=int, default=1000, help="questions per external benchmark")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mmlu-revision", default="c30699e8356da336a370243923dbaf21066bb9fe")
    ap.add_argument("--gsm8k-revision", default="740312add88f781978c0658806c59bc2815b9866")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if out.exists():
        ap.error("Output directory already exists; reuse it or choose a fresh destination")

    from datasets import load_dataset

    sources = {}
    subsets = {}
    for benchmark, repo, config in [("mmlu", "cais/mmlu", "all"), ("gsm8k", "openai/gsm8k", "main")]:
        revision = getattr(args, f"{benchmark}_revision")
        data = load_dataset(repo, config, split="test", revision=revision)
        rows = []
        for i, row in enumerate(data):
            rec = {"id": f"{benchmark}:{i}", "benchmark": benchmark, "question": row["question"]}
            if benchmark == "mmlu":
                rec.update(choices=row["choices"], subject=row["subject"], answer="ABCD"[row["answer"]])
            else:
                rec["answer"] = extract_answer("gsm8k", row["answer"])
                if rec["answer"] is None:
                    raise ValueError(f"Invalid GSM8K reference: {rec['id']}")
            rows.append(rec)
        subsets[benchmark] = fixed_subset(rows, args.n, args.seed)
        sources[benchmark] = {"dataset": repo, "config": config, "split": "test", "revision": revision}

    popqa_path = Path(args.popqa_test)
    subsets["popqa"] = popqa_questions([json.loads(line) for line in popqa_path.read_text().splitlines()])
    if not subsets["popqa"]:
        raise ValueError("PopQA test file is empty")
    sources["popqa"] = {
        "path": str(popqa_path),
        "input_sha256": file_hash(popqa_path),
    }
    out.mkdir(parents=True)
    for benchmark, rows in subsets.items():
        for row in rows:
            row["messages"] = messages(row)
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (out / f"{benchmark}.jsonl").write_text(text)
        sources[benchmark].update(n=len(rows), sha256=hashlib.sha256(text.encode()).hexdigest())
    write_json(out / "manifest.json", {"seed": args.seed, "sources": sources})
    print(json.dumps(sources, indent=2))


if __name__ == "__main__":
    main()
