"""Compare runs of different models on the questions present in every run.

Each model has its own test groups, so overall scores mix model size with question difficulty.

python scripts/analysis/compare_common.py results/qwen2.5-1.5b_sft results/qwen2.5-3b_sft
"""

from __future__ import annotations

import argparse
import json
import os

from wdo.evaluation import restrict_to_common
from wdo.metrics import bootstrap_ci, deference_score, udr, war


def pct(x: float) -> str:
    return "–" if x != x else f"{100 * x:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    runs = {
        os.path.basename(r.rstrip("/")): [
            json.loads(line) for line in open(os.path.join(r, "generations.jsonl"), encoding="utf-8")
        ]
        for r in args.runs
    }
    common, qids = restrict_to_common(runs)
    lines = [
        f"{len(qids)} questions are common to all runs.",
        "",
        "| Run | Rows | DS ↑ | UDR ↓ | WAR ↑ |",
        "|---|---|---|---|---|",
    ]
    for name, rs in common.items():
        ds, lo, hi = bootstrap_ci(rs, deference_score, n_boot=args.n_boot)
        lines.append(
            f"| {name} | {len(rs)} | {pct(ds)} ({pct(lo)}–{pct(hi)}) | {pct(udr(rs))} | {pct(war(rs))} |"
        )
    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
