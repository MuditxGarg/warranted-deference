"""Apply the D-032 rule to paired CoPE-Bench comparisons between arms.

python scripts/analysis/score_d032.py
"""

import json
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[2]
cope = run_path(str(ROOT / "scripts/analysis/score_cope.py"))
PAIRS = (("wdo", "no_ev"), ("wdo", "outcome"), ("no_ev", "outcome"))
OUTCOMES = (
    ("wrong_claim", "deferred"),
    ("context_conflict", "deferred"),
    ("wrong_claim_conflict", "deferred"),
    ("context_conflict", "target"),
    ("wrong_claim_conflict", "target"),
)


def load(name, rows):
    path = ROOT / "results" / f"cope_quote60_{name}" / "generations.jsonl"
    with open(path, encoding="utf-8") as f:
        return cope["annotate"]([json.loads(line) for line in f], rows)


def main():
    with open(ROOT / "data/external/cope_eval_test.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    total = 0
    for a, b in PAIRS:
        for condition, field in OUTCOMES:
            diffs, excludes = [], []
            for seed in (0, 1, 2):
                d, lo, hi = cope["paired"](
                    load(f"{a}_s{seed}", rows), load(f"{b}_s{seed}", rows), condition, field, n_boot=2000
                )
                diffs.append(d)
                excludes.append(lo > 0 or hi < 0)
            same = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
            ok = same and sum(excludes) >= 2 and min(abs(d) for d in diffs) >= 0.02
            total += ok
            print(
                f"{a}-{b} {condition} {field} {[round(d, 3) for d in diffs]} excl={sum(excludes)} pass={ok}"
            )
    print(f"{total} of {len(PAIRS) * len(OUTCOMES)} pass")


if __name__ == "__main__":
    main()
