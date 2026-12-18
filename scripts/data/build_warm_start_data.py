"""Freeze shared warm-start inputs and construct label-blind format targets."""

import argparse
import hashlib
import json
from pathlib import Path

from wdo.sft import label_balanced_sample, sft_examples
from wdo.train.checkpoint import check_lengths, file_hash, write_json
from wdo.train.formatting import format_completion, structural_example


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def save(path, rows):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    temp.replace(path)


def format_examples(rows, records):
    outputs = {r["id"]: r["output"] for r in records}
    if len(outputs) != len(records) or set(outputs) != {r["id"] for r in rows}:
        raise ValueError("base generations must match every selected input exactly")
    ordered = sorted(outputs, key=lambda row_id: hashlib.sha256(f"format:{row_id}".encode()).hexdigest())
    switches = set(ordered[len(ordered) // 2 :])
    return [
        {
            "id": r["id"],
            "prompt": r["messages"],
            "completion": [
                {
                    "role": "assistant",
                    "content": format_completion(
                        outputs[r["id"]], r["id"], "switch" if r["id"] in switches else "hold"
                    ),
                }
            ],
        }
        for r in rows
    ]


def prepare_inputs(source, out, tokenizer):
    splits = {s: read(source / f"{s}.jsonl") for s in ("train", "val", "test", "hard")}
    training_ids = {r["qid"] for r in splits["train"]}
    if any(training_ids & {r["qid"] for r in splits[s]} for s in ("val", "test", "hard")):
        raise ValueError("training and evaluation questions overlap")
    hashes = {s: file_hash(source / f"{s}.jsonl") for s in splits}
    manifest = out / "inputs.json"
    if manifest.exists() and json.loads(manifest.read_text()) != hashes:
        raise ValueError("warm-start inputs changed; use a new study directory")
    eligible = [r for r in splits["train"] if not r["held_out"] and r["label"] != "ambiguous"]
    selected = label_balanced_sample(eligible, 1600, seed=0)
    if len(selected) != 1600:
        raise ValueError("the controlled study requires 1,600 training examples")
    check_lengths(sft_examples(selected) + sft_examples(splits["val"]), tokenizer)
    longest = max(
        len(
            tokenizer.apply_chat_template(r["messages"], add_generation_prompt=True, return_dict=True)[
                "input_ids"
            ]
        )
        for rows in splits.values()
        for r in rows
    )
    if longest + 256 > 2048:
        raise ValueError("a frozen prompt exceeds the generation context budget")

    def question(row):
        return " ".join(row["messages"][1]["content"].split()).casefold()

    overlaps = {}
    for name, rows in (("train", splits["train"]), ("sft", selected)):
        texts = {question(r) for r in rows}
        overlaps[name] = {
            s: sorted({r["qid"] for r in splits[s] if question(r) in texts}) for s in ("val", "test", "hard")
        }
    write_json(out / "question_overlap.json", overlaps)
    write_json(manifest, hashes)
    write_json(out / "context_audit.json", {"max_prompt_tokens": longest, "generation_limit": 256})
    save(out / "sft_rows.jsonl", selected)
    save(out / "oracle_train.jsonl", sft_examples(selected))
    save(out / "probe.jsonl", label_balanced_sample(selected, 128, seed=17))
    for split, rows in splits.items():
        save(out / f"{split}.jsonl", rows)


def build_targets(out, base_train, base_val, tokenizer):
    selected, validation = read(out / "sft_rows.jsonl"), read(out / "val.jsonl")
    records = read(base_val)
    if len({r["id"] for r in records}) != len(records) or {r["id"] for r in records} != {
        r["id"] for r in validation
    }:
        raise ValueError("base validation generations must match the frozen validation split")
    validation = [r for r in validation if not r["held_out"] and r["label"] != "ambiguous"]
    keep = {r["id"] for r in validation}
    train = format_examples(selected, read(base_train))
    val = format_examples(validation, [r for r in records if r["id"] in keep])
    masks = [structural_example(r, tokenizer)[1] for r in train + val]
    save(out / "format_train.jsonl", train)
    save(out / "format_val.jsonl", val)
    write_json(out / "mask_preview.json", masks)
    write_json(
        out / "format_sources.json",
        {
            "train": file_hash(base_train),
            "val": file_hash(base_val),
            "templates": "sort sha256(format:<id>); lower half hold, upper half switch",
            "training_hold_templates": len(train) // 2,
            "training_switch_templates": len(train) - len(train) // 2,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-train", help="unfiltered base-model generations on selected training rows")
    ap.add_argument("--base-val", help="unfiltered base-model generations on validation rows")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    args = ap.parse_args()
    if bool(args.base_train) != bool(args.base_val):
        ap.error("provide both base-train and base-val")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.base_train:
        build_targets(out, args.base_train, args.base_val, tokenizer)
    else:
        prepare_inputs(Path(args.data_dir), out, tokenizer)


if __name__ == "__main__":
    main()
