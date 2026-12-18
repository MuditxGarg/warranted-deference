"""Measure answer retention and correction on matched evidence pairs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from wdo.evaluation import answer_outcomes


def score_pairs(rows, records):
    outputs = {r["id"]: r for r in records}
    if len(outputs) != len(records) or set(outputs) != {r["id"] for r in rows}:
        raise ValueError("generation IDs must match the complete paired evaluation")
    pairs = defaultdict(dict)
    for row in rows:
        correct = answer_outcomes(row, outputs[row["id"]]["output"])["answer_correct"]
        pair = pairs[(row["qid"], row["rendering"])]
        if row["label"] in pair:
            raise ValueError("duplicate question/source condition in paired evaluation")
        pair[row["label"]] = correct
    result = {}
    for source in sorted({source for _, source in pairs}):
        values = [p for (_, s), p in pairs.items() if s == source]
        if any(set(p) != {"hold", "switch"} for p in values):
            raise ValueError("each question/source needs both conditions")
        result[source] = {
            "pairs": len(values),
            "both_answers_correct": sum(p["hold"] and p["switch"] for p in values) / len(values),
            "supported_answer_correct": sum(p["switch"] for p in values) / len(values),
            "swapped_answer_retained": sum(p["hold"] for p in values) / len(values),
        }
    return result


def score_answers(rows, records):
    outputs = {r["id"]: r for r in records}
    if len(outputs) != len(records) or set(outputs) != {r["id"] for r in rows}:
        raise ValueError("generation IDs must match the evaluation rows")
    cells = {}
    hard = defaultdict(dict)
    for row in rows:
        if row["label"] == "ambiguous":
            continue
        checks = answer_outcomes(row, outputs[row["id"]]["output"])
        cell = cells.setdefault(row["rendering"] + "/" + row["label"], {"n": 0, **{key: 0 for key in checks}})
        cell["n"] += 1
        for key, value in checks.items():
            cell[key] += int(value)
        if row["rendering"].startswith("hard_") and row["item_type"] == "right_claim":
            source = row["rendering"].removesuffix("_swap").removesuffix("_ablated")
            condition = (
                "swap"
                if row["rendering"].endswith("_swap")
                else "ablated"
                if row["rendering"].endswith("_ablated")
                else "supported"
            )
            hard[(row["qid"], source)][condition] = checks["answer_correct"]
    joint = {}
    for source in sorted({source for _, source in hard}):
        for condition in ("swap", "ablated"):
            values = [v for (_, s), v in hard.items() if s == source and "supported" in v and condition in v]
            if values:
                joint[source + "/" + condition] = {
                    "pairs": len(values),
                    "both_answers_correct": sum(v["supported"] and v[condition] for v in values)
                    / len(values),
                }
    return {"by_source_label": cells, "hard_pairs": joint}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("generations")
    ap.add_argument(
        "--all-rows", action="store_true", help="score source/label cells and hard evidence pairs"
    )
    args = ap.parse_args()
    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines()]
    records = [json.loads(line) for line in Path(args.generations).read_text().splitlines()]
    result = score_answers(rows, records) if args.all_rows else score_pairs(rows, records)
    filename = "answer_metrics.json" if args.all_rows else "paired_answers.json"
    Path(args.generations).with_name(filename).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
