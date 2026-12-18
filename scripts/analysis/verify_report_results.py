"""Check compact result consistency and print paired-seed comparisons.

python scripts/analysis/verify_report_results.py
"""

import csv
import itertools
import json
from pathlib import Path
from statistics import mean

from wdo.parsing import parse_output
from wdo.rewards import decision_reward, evidence_reward, format_reward

ROOT = Path("results/final")


def sign_flip(values):
    observed = abs(mean(values))
    return sum(
        abs(mean(v * s for v, s in zip(values, signs, strict=True))) >= observed - 1e-12
        for signs in itertools.product([-1, 1], repeat=len(values))
    ) / 2 ** len(values)


def main():
    with (ROOT / "h100_per_seed.csv").open() as file:
        rows = list(csv.DictReader(file))
    scores = {}
    for row in rows:
        name = f"evidence60_h100_{row['sampler']}_{row['arm']}_s{row['seed']}"
        study = "reward_ablations" if row["arm"] in ["no_ev", "no_inv"] else "contrast_sampling"
        folder = ROOT / study / name
        metrics = json.loads((folder / "metrics.json").read_text())
        for split in ["val", "test", "stress", "hard"]:
            for key in ["ds", "udr", "war"]:
                if (
                    abs(100 * metrics["evaluation"][split]["overall"][key] - float(row[f"{split}_{key}"]))
                    > 1e-10
                ):
                    raise ValueError(f"{name}: {split} {key} mismatch")
        paired = 100 * mean(v["both_answers_correct"] for v in metrics["hard_pairs"].values())
        if abs(paired - float(row["paired_success"])) > 1e-10:
            raise ValueError(f"{name}: paired success mismatch")
        steps = json.loads((folder / "training.json").read_text())
        if [r["step"] for r in steps] != list(range(1, 61)):
            raise ValueError(f"{name}: incomplete update history")
        for window, subset in [("first20", steps[:20]), ("last20", steps[40:])]:
            for field in ["tied", "wrong_tied", "solved_tied"]:
                recorded = metrics["train"][window][field] / metrics["train"][window]["groups"] * 100
                if abs(mean(r[field] for r in subset) - recorded) > 1e-10:
                    raise ValueError(f"{name}: {window} {field} mismatch")
        scores[(row["sampler"], row["arm"], int(row["seed"]))] = paired
    if len(scores) != 48:
        raise ValueError("Expected 48 distinct H100 runs")
    for arm in ["outcome", "wdo"]:
        delta = [scores["contrast", arm, s] - scores["ordinary", arm, s] for s in range(8)]
        print(f"{arm}, contrast minus ordinary: {mean(delta):+.4f} pp; p={sign_flip(delta):.5f}")
    for arm in ["wdo", "no_inv", "no_ev"]:
        delta = [scores["contrast", arm, s] - scores["contrast", "outcome", s] for s in range(8)]
        print(f"Contrast {arm} minus outcome: {mean(delta):+.4f} pp; p={sign_flip(delta):.5f}")
    example = json.loads((ROOT / "worked_example.json").read_text())
    for item in example["examples"].values():
        row, completion = item["input"], item["completion"]
        parsed = parse_output(completion["output"])
        peers = item["invariance_peer_decisions"]
        inv = -((int(parsed.decision == "switch") - mean(peers)) ** 2) if peers else 0
        terms = [
            format_reward(parsed),
            decision_reward(parsed, row["label"], row["gold_aliases"], row["initial_answer"]),
            evidence_reward(parsed, row["label"], row["gold_aliases"], row["evidence"]),
            inv,
        ]
        if any(abs(a - b) > 1e-10 for a, b in zip(terms, completion["rewards"].values(), strict=True)):
            raise ValueError("Worked example reward mismatch")
        total = sum(w * r for w, r in zip([0.1, 1, 0.5, 0.2], terms, strict=True))
        if abs(total - completion["total_reward"]) > 1e-10:
            raise ValueError("Worked example total mismatch")
    print("48 runs and worked-example rewards verified.")


if __name__ == "__main__":
    main()
