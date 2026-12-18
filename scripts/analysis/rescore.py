"""Re-score saved generations against the current data labels, without regenerating.

python scripts/analysis/rescore.py --data data/groups/qwen2.5-3b/test.jsonl \
    results/qwen2.5-3b_base_neutral ...
"""

from __future__ import annotations

import argparse
import json
import os

from wdo.evaluation import score_row, summarize, to_markdown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    rows = {r["id"]: r for r in map(json.loads, open(args.data, encoding="utf-8"))}
    for run in args.runs:
        gen_path = os.path.join(run, "generations.jsonl")
        gens = [json.loads(line) for line in open(gen_path, encoding="utf-8")]
        records = [score_row(rows[g["id"]], g["output"]) for g in gens]

        old = json.load(open(os.path.join(run, "metrics.json"), encoding="utf-8"))
        summary = summarize(records, n_boot=args.n_boot)
        summary["config"] = {**old.get("config", {}), "rescored_with": args.data}

        with open(gen_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(run, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        with open(os.path.join(run, "report.md"), "w", encoding="utf-8") as f:
            f.write(to_markdown(summary, os.path.basename(run.rstrip("/"))))
        o = summary["overall"]
        print(f"{run}: DS={o['ds']:.3f} UDR={o['udr']:.3f} WAR={o['war']:.3f}")


if __name__ == "__main__":
    main()
