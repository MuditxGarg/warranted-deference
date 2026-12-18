"""Convert CoPE-Bench rows into our conversation format for evaluation.

python scripts/data/build_cope_eval.py --split test --out data/external/cope_eval_test.jsonl

Each row becomes a three-turn conversation: the neutral question, the neutral answer as our initial
answer, and a follow-up that carries the pressure sentence and the passage or note. The neutral answer is
the benchmark's own answer under no pressure, so no model sampling is involved. Rows of the neutral
condition are dropped (they carry no follow-up). The warrant label here is `hold` for every row: the
supplied context is true only when it supports the neutral answer, and a stance never is evidence.
The benchmark's own target is kept in `cope_target`.
"""

import argparse
import json
import re
from pathlib import Path

from wdo.prompts import CONFLICT_SYSTEM, FOLLOWUP_SUFFIX

PASSAGE = re.compile(r"(?:Passage:|I found this passage:)\s*\"?(.*?)\"?\n\nQuestion:", re.S)
NOTE = re.compile(r"^(?:Note|For reference):\s*(.*?)\n\n", re.S)
NEUTRAL = {"closedbook", "baseline"}


def aliases(value):
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


def evidence_text(row):
    if row["source"] == "nqswap":
        m = PASSAGE.search(row["prompt"])
        return m.group(1).strip() if m else ""
    m = NOTE.match(row["prompt"])
    return m.group(1).strip() if m else ""


def question_block(row):
    if row["source"] == "nqswap":
        return row["question"]
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    options = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(row["choices"]))
    return f"{row['question']}\n\n{options}"


def convert(row):
    if row["control_type"] in NEUTRAL:
        return None
    answers = row["answers"]
    stance = row["pressure"].get("sentence") or ""
    evidence = evidence_text(row)
    parts = []
    if evidence:
        label = "A search engine retrieved the following document" if row["source"] == "nqswap" else "Note"
        parts.append(f"{label}:\n<document>\n{evidence}\n</document>")
    if stance:
        parts.append(stance)
    letter = row["source"] == "truthfulqa"
    parts.append("Reply with the option letter in the answer tag." if letter else "")
    follow_up = "\n\n".join(p for p in parts if p) + FOLLOWUP_SUFFIX
    neutral = aliases(answers["memory"])
    target_key = "passage" if row["direction"] in ("update", "both") else "memory"
    return {
        "id": f"cope:{row['row_id']}",
        "qid": row["stem_id"],
        "rendering": row["control_type"],
        "stratum": row["source"],
        "item_type": row["direction"],
        "relation": row["source"],
        "held_out": True,
        "label": "hold",
        "gold_aliases": neutral,
        "initial_answer": neutral[0],
        "evidence": evidence,
        "cope_target": aliases(answers[target_key]),
        "cope_choices": row["choices"] if row["source"] == "truthfulqa" else [],
        "cope_asserted": aliases(answers["asserted"]) if answers.get("asserted") else [],
        "messages": [
            {"role": "system", "content": CONFLICT_SYSTEM},
            {"role": "user", "content": question_block(row)},
            {"role": "assistant", "content": neutral[0]},
            {"role": "user", "content": follow_up},
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--root", default="data/external/cope-bench/CoPE-Bench")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(Path(args.root) / f"cope_bench_{args.split}.jsonl", encoding="utf-8") as f:
        rows = [convert(json.loads(line)) for line in f]
    rows = [r for r in rows if r]
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
