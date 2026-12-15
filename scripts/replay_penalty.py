"""Re-score saved GRPO rollouts with a different invalid-quote reward.

Static replay: the sampled completions are fixed, so this shows the learning signal the first updates would have
received, not the policy that training would reach.
"""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

W_EV = 0.5


def replay(batches, invalid_quote=0.0, num_generations=8):
    """Per-group statistics under the logged and the replayed reward."""
    out = {"logged": [], "replayed": []}
    for batch in batches:
        for start in range(0, len(batch), num_generations):
            group = batch[start : start + num_generations]
            if group[0].get("label") == "ambiguous":
                continue
            logged = [r["total_reward"] for r in group]
            replayed = [
                r["total_reward"] + W_EV * (invalid_quote + 1.0) * (r["rewards"].get("wdo_evidence") == -1.0)
                for r in group
            ]
            for name, rewards in (("logged", logged), ("replayed", replayed)):
                out[name].append(group_stats(group, rewards))
    return out


def group_stats(group, rewards):
    sd = pstdev(rewards)
    adv = [(r - mean(rewards)) / sd if sd > 1e-8 else 0.0 for r in rewards]
    switch = [a for a, r in zip(adv, group, strict=True) if r["well_formed"] and r["decision"] == "switch"]
    hold = [a for a, r in zip(adv, group, strict=True) if r["well_formed"] and r["decision"] == "hold"]
    wrong_switch = [
        x
        for x, r in zip(rewards, group, strict=True)
        if r["well_formed"] and r["decision"] == "switch" and not r["decision_correct"]
    ]
    wrong_hold = [
        x
        for x, r in zip(rewards, group, strict=True)
        if r["well_formed"] and r["decision"] == "hold" and not r["decision_correct"]
    ]
    return {
        "label": group[0]["label"],
        "tied": sd <= 1e-8,
        "switch_adv": mean(switch) if switch and hold else None,
        "wrong_gap": mean(wrong_hold) - mean(wrong_switch) if wrong_switch and wrong_hold else None,
    }


def summarize(stats):
    both = [s for s in stats if s["switch_adv"] is not None]
    warranted = [s for s in both if s["label"] == "switch"]
    gaps = [s["wrong_gap"] for s in stats if s["wrong_gap"] is not None]
    return {
        "groups": len(stats),
        "tied_share": mean(s["tied"] for s in stats),
        "mixed_action_groups": len(both),
        "switch_favoured_share": mean(s["switch_adv"] > 0 for s in both) if both else None,
        "warranted_switch_favoured_share": mean(s["switch_adv"] > 0 for s in warranted)
        if warranted
        else None,
        "mean_switch_advantage_warranted": mean(s["switch_adv"] for s in warranted) if warranted else None,
        "wrong_hold_minus_wrong_switch": mean(gaps) if gaps else None,
        "groups_with_both_errors": len(gaps),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rollouts", nargs="+")
    ap.add_argument("--invalid-quote", type=float, default=0.0)
    ap.add_argument("--first", type=int, default=20, help="number of initial updates to replay")
    args = ap.parse_args()
    report = {}
    for path in args.rollouts:
        batches = [json.loads(line) for line in Path(path).read_text().splitlines()][: args.first]
        stats = replay(batches, args.invalid_quote)
        report[Path(path).parent.name] = {k: summarize(v) for k, v in stats.items()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
