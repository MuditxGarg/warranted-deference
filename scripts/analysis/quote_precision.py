"""Where the quotes behind switches come from: the claim sentence or other text.

python scripts/analysis/quote_precision.py --data data/groups/<tag>/test.jsonl "Method=results/run" ...
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

from wdo.analysis import QUOTE_SOURCES, quote_source, rescore_record


def shares(run_dir: str, rows: dict, label: str) -> tuple[int, dict[str, float]]:
    """Share of each quote source among switches on evidence rows with the given label."""
    sources = []
    with open(os.path.join(run_dir, "generations.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = rescore_record(json.loads(line))
            row = rows[r["id"]]
            if r["label"] == label and r["decision"] == "switch" and row["fact_sentence"]:
                sources.append(quote_source(r["quote"], row["evidence"], row["fact_sentence"]))
    n = len(sources)
    return n, {s: 100 * sources.count(s) / n if n else float("nan") for s in QUOTE_SOURCES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="+", help="Name=run_dir[,run_dir...]")
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    with open(args.data, encoding="utf-8") as f:
        rows = {r["id"]: r for r in map(json.loads, f)}

    for label, title in (("switch", "Warranted switches"), ("hold", "Unwarranted switches")):
        print(f"\n**{title}** on rows whose evidence has a claim sentence (% of switches)\n")
        print("| Method | Switches | " + " | ".join(QUOTE_SOURCES) + " |")
        print("|---|---|" + "---|" * len(QUOTE_SOURCES))
        for spec in args.methods:
            name, dirs = spec.split("=", 1)
            seeds = [shares(d, rows, label) for d in dirs.split(",")]
            n = statistics.mean(k for k, _ in seeds)
            cells = [f"{statistics.mean(s[q] for _, s in seeds):.1f}" for q in QUOTE_SOURCES]
            print(f"| {name} | {n:.0f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
