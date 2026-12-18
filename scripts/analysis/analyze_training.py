"""Summarise per-step GRPO training logs (D-041).

python scripts/analysis/analyze_training.py LOG [LOG ...]
"""

from __future__ import annotations

import ast
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

WEIGHTS = {"format": 0.1, "decision": 1.0, "evidence": 0.5, "invariance": 0.2}
FIELDS = [
    "reward",
    "reward_std",
    "frac_reward_zero_std",
    "entropy",
    "grad_norm",
    "clip_ratio/region_mean",
    "completions/mean_length",
    "rewards/wdo_decision/mean",
    "rewards/wdo_evidence/mean",
    "rewards/wdo_invariance/mean",
]


def read_steps(path):
    """One dict of floats per logged update; tqdm output sharing a line is skipped."""
    steps = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"\{'loss'.*\}", line)
        if m:
            try:
                steps.append({k: float(v) for k, v in ast.literal_eval(m.group(0)).items()})
            except (ValueError, SyntaxError):
                continue
    return steps


def parse_name(path):
    m = re.match(r"(quote60|smol60)_(wdo|no_ev|outcome)_s(\d+c?)", Path(path).name)
    return (m.group(1), m.group(2), m.group(3)) if m else None


def window(steps, lo, hi):
    return {f: float(np.mean([s[f] for s in steps[lo:hi] if f in s] or [np.nan])) for f in FIELDS}


def term_shares(steps):
    sd = {t: np.mean([s.get(f"rewards/wdo_{t}/std", 0.0) for s in steps]) * w for t, w in WEIGHTS.items()}
    total = sum(sd.values())
    return {t: v / total for t, v in sd.items()}


def main(paths):
    runs = defaultdict(list)
    skipped = []
    for p in paths:
        key = parse_name(p)
        steps = read_steps(p)
        if key is None or len(steps) < 60:
            skipped.append((Path(p).name, len(steps)))
            continue
        runs[key[:2]].append((key[2], window(steps, 0, 10), window(steps, 50, 60), term_shares(steps)))
    print("skipped:", skipped)
    for (family, arm), items in sorted(runs.items()):
        print(f"\n{family} {arm}: {len(items)} runs")
        for f in FIELDS:
            a = np.array([i[1][f] for i in items])
            b = np.array([i[2][f] for i in items])
            print(
                f"  {f:30s} first10 {np.nanmean(a):8.4f} (sd {np.nanstd(a, ddof=1):.4f})"
                f"  last10 {np.nanmean(b):8.4f} (sd {np.nanstd(b, ddof=1):.4f})"
            )
        shares = {t: np.mean([i[3][t] for i in items]) for t in WEIGHTS}
        print("  weighted std share:", {t: round(float(v), 3) for t, v in shares.items()})


if __name__ == "__main__":
    main(sys.argv[1:])
