"""Prepare training rows and validation pairs for the evidence-contrast pilot."""

import argparse
import json
from collections import Counter
from pathlib import Path

from wdo.train.checkpoint import file_hash, write_json
from wdo.train.contrasts import contrast_order, evaluation_pairs, evidence_pairs
from wdo.train.grouped import grouped_order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    args = ap.parse_args()
    data, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def read(split):
        return [json.loads(line) for line in (data / f"{split}.jsonl").read_text().splitlines()]

    train, val = read("train"), read("val")
    if {r["qid"] for r in train} & {r["qid"] for r in val}:
        raise ValueError("training and validation questions overlap")
    train = [r for r in train if r["label"] != "ambiguous"]
    pairs = evaluation_pairs(val)
    if not pairs:
        raise ValueError("no eligible validation pairs")
    for name, rows in (("train", train), ("val", val), ("paired_val", pairs), ("smoke_val", pairs[:32])):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ordinary = grouped_order(train, 60 * 4, seed=0, switch_share=0.5)
    contrast = contrast_order(train, ordinary, 0)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    lengths = [
        len(
            tokenizer.apply_chat_template(r["messages"], add_generation_prompt=True, return_dict=True)[
                "input_ids"
            ]
        )
        for r in contrast + ordinary + val + pairs
    ]
    if max(lengths) + 256 > 2048:
        raise ValueError("prompt plus completion exceeds the context budget")
    summary = {
        "training_pairs": len(evidence_pairs(train)),
        "validation_pairs": len(pairs) // 2,
        "max_prompt_tokens": max(lengths),
        "ordinary_labels": dict(Counter(r["label"] for r in ordinary)),
        "contrast_labels": dict(Counter(r["label"] for r in contrast)),
        "ordinary_renderings": dict(Counter(r["rendering"] for r in ordinary)),
        "contrast_renderings": dict(Counter(r["rendering"] for r in contrast)),
        "input_hashes": {name: file_hash(data / f"{name}.jsonl") for name in ("train", "val")},
    }
    if summary["ordinary_labels"] != summary["contrast_labels"]:
        raise ValueError("paired and ordinary training must have identical label counts")
    write_json(out / "data_audit.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
