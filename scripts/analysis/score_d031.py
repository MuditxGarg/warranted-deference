"""Score the D-031 rule on paired comparison outputs.

python scripts/analysis/score_d031.py results/quote_reward60
python scripts/analysis/score_d031.py results/smollm2 d034

A difference counts only if its sign is the same at seeds 0, 1 and 2, the 95% interval excludes zero
at two or more seeds, and the smallest absolute difference is at least 0.02.
"""

import json
import sys
from pathlib import Path

PAIRS = (("wdo", "no_ev"), ("wdo", "outcome"), ("no_ev", "outcome"))
METRICS = ("ds", "udr", "war")


def passes(diffs, excludes, floor=0.02):
    same_sign = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
    return same_sign and sum(excludes) >= 2 and min(abs(d) for d in diffs) >= floor


def main(root, prefix="d031"):
    total = 0
    for split in ("hard", "test"):
        for a, b in PAIRS:
            for metric in METRICS:
                runs = [
                    json.load(open(Path(root) / f"{prefix}_{split}_{a}_vs_{b}_s{s}.json"))["metrics"][metric]
                    for s in (0, 1, 2)
                ]
                diffs = [r["diff"] for r in runs]
                excludes = [r["lo"] > 0 or r["hi"] < 0 for r in runs]
                ok = passes(diffs, excludes)
                total += ok
                print(f"{split} {a}-{b} {metric} {[round(d, 4) for d in diffs]} pass={ok}")
    print(f"{total} of 18 pass")


if __name__ == "__main__":
    main(*sys.argv[1:])
