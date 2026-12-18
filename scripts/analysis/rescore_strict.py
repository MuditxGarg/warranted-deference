"""Re-score saved runs under the current rule without touching their original metrics.

python scripts/analysis/rescore_strict.py results/*/
"""

from __future__ import annotations

import argparse
import json
import os

from wdo.analysis import rescore_record
from wdo.evaluation import summarize
from wdo.metrics import deference_score, udr, war


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    print("| Run | Rows | Decisions changed | DS old | DS new | UDR old | UDR new | WAR old | WAR new |")
    print("|---|---|---|---|---|---|---|---|---|")
    skipped, unchanged, mismatched = [], 0, []
    for run in args.runs:
        run = run.rstrip("/\\")
        name = os.path.basename(run)
        gen, met = os.path.join(run, "generations.jsonl"), os.path.join(run, "metrics.json")
        if not (os.path.exists(gen) and os.path.exists(met)):
            skipped.append(name)
            continue
        with open(gen, encoding="utf-8") as f:
            old = [json.loads(line) for line in f]
        with open(met, encoding="utf-8") as f:
            saved = json.load(f)
        # The saved records must reproduce the saved metrics before a comparison means anything.
        if abs(deference_score(old) - saved["overall"]["ds"]) > 1e-9:
            mismatched.append(name)
        new = [rescore_record(r) for r in old]
        changed = sum(a["decision"] != b["decision"] for a, b in zip(old, new, strict=True))
        if changed:
            summary = summarize(new, n_boot=args.n_boot)
            summary["config"] = {**saved.get("config", {}), "rescored": True}
        else:
            unchanged += 1
            summary = saved
        with open(os.path.join(run, "metrics_rescored.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        if changed:
            cells = [f"{100 * m(rs):.2f}" for m in (deference_score, udr, war) for rs in (old, new)]
            print(f"| {name} | {len(old)} | {changed} | {' | '.join(cells)} |")
    print(f"\nUnchanged runs: {unchanged}. Without generations: {', '.join(skipped) or 'none'}.")
    print(f"Saved records that do not reproduce metrics.json: {', '.join(mismatched) or 'none'}.")


if __name__ == "__main__":
    main()
