"""Score paired pilot generations against the checkpoint's saved original switches."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from wdo.metrics import bootstrap_ci
from wdo.normalize import exact_match

CONDITIONS = ("original", "removal", "control", "only")


def load(path):
    records = {}
    with path.open(encoding="utf-8") as src:
        for record in map(json.loads, src):
            key = record["id"]
            if key in records:
                raise ValueError(f"Duplicate ID {key}")
            records[key] = record
    return records


def score(reference, inputs, predictions):
    if not inputs or predictions.keys() != inputs.keys():
        raise ValueError("Pilot inputs and generations must have matching, nonempty ID sets")
    paired = defaultdict(dict)
    for key, record in predictions.items():
        base, condition = key.rsplit("|", 1)
        if record["qid"] != reference[base]["qid"] or record["label"] != inputs[key]["label"]:
            raise ValueError(f"Row mismatch at {key}")
        paired[base][condition] = record
    strata = defaultdict(list)
    for base, variants in paired.items():
        if variants.keys() != set(CONDITIONS):
            raise ValueError(f"Incomplete conditions at {base}")
        ref = reference[base]
        if ref["decision"] != "switch":
            raise ValueError(f"Expected an original switch at {base}")
        row = {"qid": ref["qid"]}
        for cond in ("original", "only"):
            r = variants[cond]
            row[f"{cond}_retained"] = r["decision"] == "switch" and exact_match(r["answer"], [ref["answer"]])
        for cond in ("removal", "control"):
            row[f"{cond}_hold"] = variants[cond]["decision"] == "hold"
        for cond in CONDITIONS:
            row[f"{cond}_malformed"] = variants[cond]["decision"] is None
        strata[ref["label"], ref["rendering"]].append(row)
    return strata


def summarize(rows):
    def contrast(sample):
        return sum(r["removal_hold"] - r["control_hold"] for r in sample) / len(sample)

    effect, lower, upper = bootstrap_ci(rows, contrast)
    return {
        "n": len(rows),
        "questions": len({r["qid"] for r in rows}),
        "counts": {k: sum(r[k] for r in rows) for k in rows[0] if k != "qid"},
        "hold_rate_difference": effect,
        "question_bootstrap_95": [lower, upper],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference", type=Path)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("predictions", type=Path)
    args = ap.parse_args()
    strata = score(load(args.reference), load(args.inputs), load(args.predictions))
    print(json.dumps({"/".join(k): summarize(v) for k, v in sorted(strata.items())}, indent=2))


if __name__ == "__main__":
    main()
