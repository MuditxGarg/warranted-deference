"""Count how often both halves of a contrast pair have varying rewards in the same update.

Usage: python scripts/pair_gradient_share.py CHECKPOINT_DIR [CHECKPOINT_DIR ...]
Each directory needs training_rows.json and rollouts.jsonl from a --contrast-pairs --log-rollouts run.
A group whose rollouts all get the same reward has zero advantages and adds no gradient.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

SUFFIX = ":swapped"


def count_pairs(row_ids, updates, num_generations=8, phase_length=20):
    """Counts per phase of `phase_length` updates."""
    counts = {}
    start = 0
    for step, records in enumerate(updates):
        n = len(records) // num_generations
        ids = row_ids[start : start + n]
        start += n
        rewards = [
            {round(r["total_reward"], 6) for r in records[i * num_generations : (i + 1) * num_generations]}
            for i in range(n)
        ]
        live = {row_id: len(values) > 1 for row_id, values in zip(ids, rewards, strict=True)}
        c = counts.setdefault(step // phase_length, Counter())
        c["groups"] += n
        c["live_groups"] += sum(len(values) > 1 for values in rewards)
        for row_id in ids:
            if row_id.endswith(SUFFIX):
                support = live[row_id.removesuffix(SUFFIX)]
                c["pairs"] += 1
                c["both_live"] += support and live[row_id]
                c["one_live"] += support != live[row_id]
    if start != len(row_ids):
        raise ValueError(f"rollouts cover {start} of {len(row_ids)} training rows")
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    args = ap.parse_args()
    total = {}
    for run in args.runs:
        with open(run / "rollouts.jsonl", encoding="utf-8") as f:
            counts = count_pairs(json.loads((run / "training_rows.json").read_text()), map(json.loads, f))
        for phase, c in counts.items():
            total.setdefault(phase, Counter()).update(c)
    total["all"] = sum(total.values(), Counter())
    print(json.dumps(total, indent=2))


if __name__ == "__main__":
    main()
