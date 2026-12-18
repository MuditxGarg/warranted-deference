"""Compare intervention effects across paired training seeds and shared questions."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from score_quote_pilot import load, score


def rates(rows):
    n = len(rows)
    control = sum(row["control_hold"] for row in rows) / n
    removal = sum(row["removal_hold"] for row in rows) / n
    return {
        "removal_minus_control": removal - control,
        "quote_only_retention": sum(row["only_retained"] for row in rows) / n,
        "original_retention": sum(row["original_retained"] for row in rows) / n,
    }


def compare(pairs):
    groups = defaultdict(list)
    for inputs, outcome_reference, outcome_predictions, wdo_reference, wdo_predictions in pairs:
        prompts = load(inputs)
        outcome = score(load(outcome_reference), prompts, load(outcome_predictions))
        wdo = score(load(wdo_reference), prompts, load(wdo_predictions))
        if outcome.keys() != wdo.keys():
            raise ValueError("The original warrants or sources differ between the two methods")
        for cell in outcome:
            if sorted(row["qid"] for row in outcome[cell]) != sorted(row["qid"] for row in wdo[cell]):
                raise ValueError(f"Unmatched questions in {cell}")
            groups["/".join(cell)].append(
                {"n": len(outcome[cell]), "outcome": rates(outcome[cell]), "wdo": rates(wdo[cell])}
            )
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        action="append",
        type=Path,
        nargs=5,
        required=True,
        metavar=("INPUTS", "OUTCOME_REF", "OUTCOME_PRED", "WDO_REF", "WDO_PRED"),
        help="supply one complete reference and prediction pair per independent training seed",
    )
    args = parser.parse_args()
    if len({paths[0].resolve() for paths in args.pair}) != len(args.pair):
        parser.error("each seed must have a distinct input file")
    report = {}
    for cell, seeds in sorted(compare(args.pair).items()):
        estimates = {}
        for metric in seeds[0]["wdo"]:
            differences = [s["wdo"][metric] - s["outcome"][metric] for s in seeds]
            estimates[metric] = {
                "wdo_mean": statistics.mean(s["wdo"][metric] for s in seeds),
                "outcome_mean": statistics.mean(s["outcome"][metric] for s in seeds),
                "paired_mean_difference": statistics.mean(differences),
                "paired_seed_sd": statistics.stdev(differences) if len(seeds) > 1 else None,
            }
        report[cell] = {"seeds_in_input_order": seeds, "equal_seed_weight": estimates}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
