"""Score D-048: contrast against ordinary sampling with outcome-only rewards on fresh seeds.

Usage: python scripts/score_d048.py RESULTS [--prefix d048] [--seeds 16 17 ...]
RESULTS holds <prefix>_<mode>_outcome_s<seed>_<split>/ folders with metrics.json and answer_metrics.json.
"""

import argparse
import json
import random
import sys
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).parent))

from score_d046 import SPLITS, load_run  # noqa: E402

MODES = ("ordinary", "contrast")
SEEDS = list(range(16, 48))


def signed_sums(values):
    sums = [0.0]
    for v in values:
        sums = [s + x for s in sums for x in (v, -v)]
    return sums


def sign_flip_p(diffs):
    """Exact two-sided p over all sign assignments, counted by joining two half enumerations."""
    observed = abs(sum(diffs)) - 1e-9
    half = len(diffs) // 2
    left, right = signed_sums(diffs[:half]), sorted(signed_sums(diffs[half:]))
    if observed <= 0:
        return 1.0
    extreme = sum(
        len(right) - bisect_left(right, observed - a) + bisect_right(right, -observed - a) for a in left
    )
    return extreme / 2 ** len(diffs)


def seed_interval(diffs, n_boot=10000):
    """95% percentile interval for the mean, resampling training seeds."""
    rng = random.Random(0)
    means = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(n_boot))
    return [round(means[int(n_boot * 0.025)], 2), round(means[int(n_boot * 0.975) - 1], 2)]


def compare(runs, seeds, get):
    diffs = [100 * (get(runs["contrast", s]) - get(runs["ordinary", s])) for s in seeds]
    return {
        "mean": round(mean(diffs), 2),
        "seed_sd": round(stdev(diffs), 2),
        "interval": seed_interval(diffs),
        "positive_seeds": sum(d > 0 for d in diffs),
        "p": sign_flip_p(diffs),
        "per_seed": dict(zip(seeds, [round(d, 2) for d in diffs], strict=True)),
    }


def score(runs, seeds):
    p1 = compare(runs, seeds, lambda r: r["paired_success"])
    ds = compare(runs, seeds, lambda r: r["test"]["ds"])
    malformed = max(r[split]["malformed"] for r in runs.values() for split in SPLITS)
    # Gates use unrounded means.
    gain = 100 * mean(
        runs["contrast", s]["paired_success"] - runs["ordinary", s]["paired_success"] for s in seeds
    )
    ds_change = 100 * mean(
        runs["contrast", s]["test"]["ds"] - runs["ordinary", s]["test"]["ds"] for s in seeds
    )
    result = {
        "P1": {**p1, "passes": gain >= 3 and p1["p"] < 0.05},
        "P2": {
            "test_ds_change": ds["mean"],
            "max_malformed": malformed,
            "passes": ds_change >= -2 and malformed < 0.01,
        },
        "arms": {
            mode: {
                "paired_success": round(100 * mean(runs[mode, s]["paired_success"] for s in seeds), 2),
                "paired_success_sd": round(100 * stdev(runs[mode, s]["paired_success"] for s in seeds), 2),
                **{
                    f"{split}_{m}": round(100 * mean(runs[mode, s][split][m] for s in seeds), 2)
                    for split in SPLITS
                    for m in ("ds", "udr", "war")
                },
            }
            for mode in MODES
        },
        "secondary": {
            "hard_ds": compare(runs, seeds, lambda r: r["hard"]["ds"]),
            "stress_ds": compare(runs, seeds, lambda r: r["stress"]["ds"]),
            **{
                c: compare(runs, seeds, lambda r, c=c: r["cells"][c])
                for c in runs["contrast", seeds[0]]["cells"]
            },
        },
    }
    result["confirmed"] = result["P1"]["passes"] and result["P2"]["passes"]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--prefix", default="d048")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = ap.parse_args()
    runs = {
        (mode, s): load_run(args.results, f"{args.prefix}_{mode}_outcome_s{s}")
        for s in args.seeds
        for mode in MODES
    }
    print(json.dumps(score(runs, args.seeds), indent=2))


if __name__ == "__main__":
    main()
