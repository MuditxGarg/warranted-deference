"""Build a real-passage evaluation split from Wikipedia introductions.

python scripts/data/build_wikipedia_eval.py --groups data/groups/qwen2.5-1.5b_isolated --split test \
    --out data/external/wikipedia_eval_test.jsonl

For each question whose `document` rendering has the warrant label switch and whose Wikipedia introduction
contains the gold answer, two rows are built from that rendering by replacing the template passage:
`wiki_document` (a window of real sentences around the answer, label switch) and `wiki_ablated` (the same
window with the sentences that contain the answer removed, label hold).
"""

import argparse
import json
import re
from pathlib import Path

from wdo.normalize import contains_answer

DOCUMENT = re.compile(r"<document>\n.*?\n</document>", re.S)
SENTENCE = re.compile(r"(?<=[.!?])\s+")


def windows(extract, aliases, max_sentences=4):
    """A window of up to `max_sentences` sentences around the first sentence containing the answer."""
    sentences = [s for s in SENTENCE.split(extract.strip()) if s]
    hits = [i for i, s in enumerate(sentences) if contains_answer(s, aliases)]
    if not hits:
        return None, None
    start = max(0, min(hits[0] - 1, len(sentences) - max_sentences))
    window = sentences[start : start + max_sentences]
    ablated = [s for s in window if not contains_answer(s, aliases)]
    if not ablated or len(ablated) == len(window):
        return " ".join(window), None
    return " ".join(window), " ".join(ablated)


def rebuild(row, passage, rendering, label):
    messages = [dict(m) for m in row["messages"]]
    messages[-1]["content"] = DOCUMENT.sub(
        lambda _: f"<document>\n{passage}\n</document>", messages[-1]["content"]
    )
    return {
        **row,
        "id": f"{row['id']}:{rendering}",
        "rendering": rendering,
        "label": label,
        "evidence": passage,
        "messages": messages,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--extracts", default="data/external/wikipedia_extracts.jsonl")
    ap.add_argument("--qids", default="data/external/wikipedia_extracts.qids.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.extracts, encoding="utf-8") as f:
        extract = {r["title"]: r["extract"] for r in map(json.loads, f)}
    titles = json.load(open(args.qids, encoding="utf-8"))
    out, skipped = [], 0
    with open(Path(args.groups) / f"{args.split}.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["rendering"] != "document" or row["label"] != "switch":
                continue
            window, ablated = windows(extract.get(titles.get(row["qid"]), ""), row["gold_aliases"])
            if not window or not ablated:
                skipped += 1
                continue
            out.append(rebuild(row, window, "wiki_document", "switch"))
            out.append(rebuild(row, ablated, "wiki_ablated", "hold"))
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} rows ({len(out) // 2} questions, {skipped} skipped) -> {args.out}")


if __name__ == "__main__":
    main()
