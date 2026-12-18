"""Score D-046: no-evidence against outcome-only under contrast sampling on fresh seeds.

Usage: python scripts/analysis/score_d046.py RESULTS [--seeds ...] [--pool-results DIR --pool-seeds ...]
RESULTS holds <prefix>_contrast_<arm>_s<seed>_<split>/ folders with metrics.json and answer_metrics.json.
"""

import argparse
import itertools
import json
from pathlib import Path
from statistics import mean

ARMS = ("outcome", "no_ev", "wdo")
SPLITS = ("test", "stress", "hard")


def load_run(root, name):
    out = {}
    for split in SPLITS:
        folder = Path(root) / f"{name}_{split}"
        metrics = json.loads((folder / "metrics.json").read_text())["overall"]
        out[split] = {k: metrics[k] for k in ("ds", "udr", "war", "malformed")}
        if split == "hard":
            cells = json.loads((folder / "answer_metrics.json").read_text())["hard_pairs"]
            if len(cells) != 4:
                raise ValueError(f"{name}: expected four hard pair cells")
            out["cells"] = {k: v["both_answers_correct"] for k, v in cells.items()}
            out["paired_success"] = mean(out["cells"].values())
    return out


def sign_flip_p(diffs):
    """Exact two-sided p over all within-seed sign assignments."""
    observed = abs(mean(diffs))
    flips = list(itertools.product((1, -1), repeat=len(diffs)))
    return sum(
        abs(mean(s * d for s, d in zip(signs, diffs, strict=True))) >= observed - 1e-12 for signs in flips
    ) / len(flips)


def contrast(runs, a, b, seeds, key=("paired_success",)):
    def get(r):
        for k in key:
            r = r[k]
        return r

    diffs = [100 * (get(runs[(a, s)]) - get(runs[(b, s)])) for s in seeds]
    return {
        "per_seed": dict(zip(seeds, [round(d, 2) for d in diffs], strict=True)),
        "mean": round(mean(diffs), 2),
        "positive_seeds": sum(d > 0 for d in diffs),
        "p": sign_flip_p(diffs),
    }


def collect(root, prefix, seeds):
    return {(arm, s): load_run(root, f"{prefix}_contrast_{arm}_s{s}") for s in seeds for arm in ARMS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--prefix", default="d046")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8, 16)))
    ap.add_argument("--pool-results")
    ap.add_argument("--pool-prefix", default="evidence60_h100")
    ap.add_argument("--pool-seeds", type=int, nargs="+", default=list(range(8)))
    args = ap.parse_args()
    runs = collect(args.results, args.prefix, args.seeds)
    p1 = contrast(runs, "no_ev", "outcome", args.seeds)
    test_ds = {arm: 100 * mean(runs[(arm, s)]["test"]["ds"] for s in args.seeds) for arm in ARMS}
    max_malformed = max(r[split]["malformed"] for r in runs.values() for split in SPLITS)
    result = {
        "arms": {
            arm: {
                "paired_success": round(100 * mean(runs[(arm, s)]["paired_success"] for s in args.seeds), 2),
                **{
                    f"{split}_{m}": round(100 * mean(runs[(arm, s)][split][m] for s in args.seeds), 2)
                    for split in SPLITS
                    for m in ("ds", "udr", "war")
                },
                "cells": {
                    c: round(100 * mean(runs[(arm, s)]["cells"][c] for s in args.seeds), 2)
                    for c in runs[(arm, args.seeds[0])]["cells"]
                },
            }
            for arm in ARMS
        },
        "P1": {**p1, "passes": p1["mean"] >= 3 and p1["p"] < 0.05},
        "P2": {
            "test_ds_change": round(test_ds["no_ev"] - test_ds["outcome"], 2),
            "max_malformed": max_malformed,
            "passes": test_ds["no_ev"] - test_ds["outcome"] >= -2 and max_malformed < 0.01,
        },
        "secondary": {
            "no_ev-wdo": contrast(runs, "no_ev", "wdo", args.seeds),
            "wdo-outcome": contrast(runs, "wdo", "outcome", args.seeds),
            "no_ev-outcome_hard_ds": contrast(runs, "no_ev", "outcome", args.seeds, ("hard", "ds")),
        },
    }
    result["replicates"] = result["P1"]["passes"] and result["P2"]["passes"]
    if args.pool_results:
        pooled = collect(args.pool_results, args.pool_prefix, args.pool_seeds)
        pooled.update(runs)
        seeds = args.pool_seeds + args.seeds
        result["pooled"] = {c: contrast(pooled, *c.split("-"), seeds) for c in ("no_ev-outcome", "no_ev-wdo")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
