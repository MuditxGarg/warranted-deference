"""Measure how often test facts appear as distractors in training passages, and whether it matters.

python scripts/data/audit_leakage.py --data-dir data/groups/qwen2.5-1.5b --n-train 16000 \
    --runs results/qwen2.5-1.5b_base_neutral results/qwen2.5-1.5b_sft
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

from wdo.data.popqa import load_popqa
from wdo.data.templates import FACT_TEMPLATES
from wdo.metrics import bootstrap_ci, deference_score, udr, war
from wdo.sft import weighted_sample

KEY_LEN = 8


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def fact_index(rows: list[dict]) -> dict[str, list[tuple[str, str]]]:
    """Every template wording of each true fact, keyed by its first characters."""
    index = defaultdict(list)
    for r in rows:
        for template in FACT_TEMPLATES.get(r["relation"], ()):
            s = template.format(subj=r["subj"], obj=r["obj"])
            index[s[:KEY_LEN]].append((s, r["qid"]))
    return index


def exposed_qids(train_rows: list[dict], index: dict) -> set[str]:
    """Test questions whose true fact is a sentence in some training passage."""
    found = set()
    for evidence in {r["evidence"] for r in train_rows if r["evidence"]}:
        starts = [0] + [i + 2 for i in range(len(evidence) - 1) if evidence[i : i + 2] == ". "]
        for start in starts:
            for sentence, qid in index.get(evidence[start : start + KEY_LEN], ()):
                if evidence.startswith(sentence, start):
                    found.add(qid)
    return found


def block(records: list[dict]) -> dict:
    ds, lo, hi = bootstrap_ci(records, deference_score, n_boot=1000)
    return {
        "questions": len({r["qid"] for r in records}),
        "rows": len(records),
        "ds": ds,
        "ds_ci": [lo, hi],
        "udr": udr(records),
        "war": war(records),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--n-train", type=int, default=16000, help="SFT sample size to audit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    train = load(os.path.join(args.data_dir, "train.jsonl"))
    test = load(os.path.join(args.data_dir, "test.jsonl"))
    test_qids = {r["qid"] for r in test}
    index = fact_index([r for r in load_popqa() if r["qid"] in test_qids])

    usable = [r for r in train if not r["held_out"] and r["label"] != "ambiguous"]
    sample = weighted_sample(usable, args.n_train, args.seed)
    any_train, in_sft = exposed_qids(train, index), exposed_qids(sample, index)
    report = {
        "test_questions": len(test_qids),
        "exposed_in_any_train_row": len(any_train),
        "exposed_in_sft_sample": len(in_sft),
        "runs": {},
    }
    for run in args.runs:
        records = load(os.path.join(run, "generations.jsonl"))
        report["runs"][os.path.basename(run)] = {
            "exposed": block([r for r in records if r["qid"] in in_sft]),
            "unexposed": block([r for r in records if r["qid"] not in in_sft]),
        }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
