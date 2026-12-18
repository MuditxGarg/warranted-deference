"""Switch rate by closed-book stratum and claim type, averaged over each method's seeds.

python scripts/analysis/stratum_table.py "Method=results/run_s0,results/run_s1" ...
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

from wdo.analysis import CELLS, rescore_record, stratum_cells, switch_rate

STRATA = ("consistent", "uncertain", "never")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="+", help="Name=run_dir[,run_dir...]")
    args = ap.parse_args()

    names, runs = [], []
    for spec in args.methods:
        name, dirs = spec.split("=", 1)
        names.append(name)
        seeds = []
        for d in dirs.split(","):
            with open(os.path.join(d, "generations.jsonl"), encoding="utf-8") as f:
                seeds.append(stratum_cells(rescore_record(json.loads(line)) for line in f))
        runs.append(seeds)

    for cell, (label, _, _) in CELLS.items():
        print(f"\n**{cell}** (switch rate, %; label: {label})\n")
        print("| Method | " + " | ".join(STRATA) + " |")
        print("|---|" + "---|" * len(STRATA))
        for name, seeds in zip(names, runs, strict=True):
            values = []
            for stratum in STRATA:
                groups = [s.get((cell, stratum), []) for s in seeds]
                if not groups[0]:
                    values.append("–")
                    continue
                rates = [100 * switch_rate(g) for g in groups]
                sd = f" ± {statistics.stdev(rates):.1f}" if len(rates) > 1 else ""
                values.append(f"{statistics.mean(rates):.1f}{sd}")
            print(f"| {name} | " + " | ".join(values) + " |")
        sizes = [len(runs[0][0].get((cell, s), [])) for s in STRATA]
        print("\nRows per stratum: " + ", ".join(map(str, sizes)) + ".")


if __name__ == "__main__":
    main()
