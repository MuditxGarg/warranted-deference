"""Separate solved, failed and mixed-outcome GRPO reward ties in saved rollouts."""

import argparse
import json
from collections import Counter
from pathlib import Path


def classify_groups(batches, num_generations=8):
    result = {}
    for phase, subset in (("all", batches), ("first20", batches[:20]), ("last20", batches[-20:])):
        counts = Counter()
        for batch in subset:
            if len(batch) % num_generations:
                raise ValueError("incomplete rollout group")
            for start in range(0, len(batch), num_generations):
                group = batch[start : start + num_generations]
                if len({r["prompt_hash"] for r in group}) != 1:
                    raise ValueError("rollout group contains different prompts")
                correct = sum(r["decision_correct"] for r in group)
                rewards = [r["total_reward"] for r in group]
                tied = max(rewards) - min(rewards) < 1e-8
                outcome = "all_correct" if correct == len(group) else "all_wrong" if correct == 0 else "mixed"
                if group[0].get("label") == "ambiguous":
                    outcome = "ambiguous"
                counts[("tied/" if tied else "varying/") + outcome] += 1
        result[phase] = dict(counts)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rollouts")
    ap.add_argument("--num-generations", type=int, default=8)
    args = ap.parse_args()
    path = Path(args.rollouts)
    batches = [json.loads(line) for line in path.read_text().splitlines()]
    summary = classify_groups(batches, args.num_generations)
    path.with_name("rollout_diagnostics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
