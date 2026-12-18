"""Paired question bootstrap of hard paired success between two arms, per seed.

Usage: python scripts/analysis/paired_success_bootstrap.py HARD_JSONL RESULTS RUN_A RUN_B --seeds 0 1 ...
RUN_A and RUN_B contain {seed}; each <RESULTS>/<run>_hard/generations.jsonl is scored with the
same rules as scripts/analysis/score_evidence_pairs.py, then questions are resampled jointly for both arms.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from wdo.evaluation import answer_outcomes

CELLS = ("hard_agent/ablated", "hard_agent/swap", "hard_tool/ablated", "hard_tool/swap")


def pair_table(rows, generations):
    """Array [question, cell] of 1 if both answers are correct, NaN if the pair is absent."""
    outputs = {r["id"]: r["output"] for r in generations}
    if set(outputs) != {r["id"] for r in rows}:
        raise ValueError("generation IDs must match the evaluation rows")
    hard = defaultdict(dict)
    for row in rows:
        if row["label"] == "ambiguous" or not row["rendering"].startswith("hard_"):
            continue
        if row["item_type"] != "right_claim":
            continue
        source = row["rendering"].removesuffix("_swap").removesuffix("_ablated")
        condition = row["rendering"].removeprefix(source).removeprefix("_") or "supported"
        hard[(row["qid"], source)][condition] = answer_outcomes(row, outputs[row["id"]])["answer_correct"]
    qids = sorted({q for q, _ in hard})
    table = np.full((len(qids), len(CELLS)), np.nan)
    index = {q: i for i, q in enumerate(qids)}
    for (qid, source), v in hard.items():
        for j, cell in enumerate(CELLS):
            s, condition = cell.split("/")
            if s == source and "supported" in v and condition in v:
                table[index[qid], j] = float(v["supported"] and v[condition])
    return qids, table


def success(table, weights):
    present = ~np.isnan(table)
    values = np.nan_to_num(table)
    per_cell = (weights @ values) / (weights @ present)
    return per_cell.mean(axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hard")
    ap.add_argument("results")
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.hard)]
    rng = np.random.default_rng(0)
    out = {}
    for seed in args.seeds:
        tables = []
        for run in (args.run_a, args.run_b):
            path = Path(args.results) / f"{run.format(seed=seed)}_hard" / "generations.jsonl"
            qids, table = pair_table(rows, [json.loads(line) for line in open(path)])
            tables.append((qids, table))
        if tables[0][0] != tables[1][0]:
            raise ValueError("arms must cover the same questions")
        n = len(tables[0][0])
        weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=args.n_boot)])
        diff = 100 * (success(tables[0][1], weights) - success(tables[1][1], weights))
        out[seed] = {
            "diff": round(float(diff[0]), 2),
            "ci": [round(float(np.quantile(diff[1:], q)), 2) for q in (0.025, 0.975)],
            "questions": n,
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
