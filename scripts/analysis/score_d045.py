"""Score D-045: invalid-quote reward 0 against -1 from the EXP-037 start.

Usage: python scripts/analysis/score_d045.py ROOT [CHECKPOINTS]
ROOT holds data/ and eval/ of the study; CHECKPOINTS holds the run folders with rollouts.jsonl.
"""

import json
import sys
from pathlib import Path

from analyze_rollout_groups import classify_groups
from sample_switch_rate import question_subset
from score_d037 import Split, diff_ci, load

PREFIX = "d045"
ARMS = ("wdo_q0", "wdo", "outcome")
SEEDS = (0, 1, 2)
COLLAPSE_WAR = 0.05


def p1_rule(diffs):
    """At least 0.02 at every seed, 95% interval above zero at two or more seeds."""
    return all(d >= 0.02 for d, _, _ in diffs) and sum(lo > 0 for _, lo, _ in diffs) >= 2


def tied_shares(path, penalised):
    """Tied-group shares; valid-quote share only where an invalid quote scores -1."""
    batches = load(path)
    out = {}
    for name, subset in (("updates_1_20", batches[:20]), ("updates_41_60", batches[40:60])):
        counts = classify_groups(subset)["all"]
        out[name] = sum(v for k, v in counts.items() if k.startswith("tied/")) / sum(counts.values())
    switches = [r for b in batches for r in b if r["well_formed"] and r["decision"] == "switch"]
    out["declared_switches"] = len(switches)
    out["valid_quote_share"] = (
        sum(r["rewards"].get("wdo_evidence", 0.0) != -1.0 for r in switches) / len(switches)
        if switches and penalised
        else None
    )
    return out


def main(root, checkpoints="checkpoints"):
    root, checkpoints = Path(root), Path(checkpoints)
    expected = question_subset(load(root / "data" / "hard.jsonl"), 400)
    data = Split(expected, n_boot=2000, seed=0)
    ids = {r["id"] for r in expected}
    auc, runs = {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            run = f"{PREFIX}_{arm}_s{seed}"
            samples = load(root / "eval" / run / "samples" / "hard.jsonl")
            if {r["id"] for r in samples} != ids or any(len(r["decisions"]) != 32 for r in samples):
                raise ValueError(f"sampled hard cohort is incomplete: {run}")
            auc[run] = data.aurocs(samples)
            metrics = {
                s: json.loads((root / "eval" / f"{run}_{s}" / "metrics.json").read_text())["overall"]
                for s in ("test", "hard")
            }
            runs[run] = {
                "hard_auroc": float(auc[run][0]),
                **{f"{s}_{m}": metrics[s][m] for s in metrics for m in ("ds", "udr", "war")},
                "collapsed": metrics["hard"]["war"] < COLLAPSE_WAR,
                "rollouts": tied_shares(checkpoints / run / "rollouts.jsonl", arm == "wdo"),
            }
    contrasts = {}
    for a, b in (("wdo_q0", "wdo"), ("wdo_q0", "outcome")):
        diffs = [
            tuple(float(v) for v in diff_ci(auc[f"{PREFIX}_{a}_s{s}"], auc[f"{PREFIX}_{b}_s{s}"]))
            for s in SEEDS
        ]
        contrasts[f"{a}-{b}"] = {"per_seed": diffs, "passes_p1_rule": p1_rule(diffs)}
    collapsed = {arm: sum(runs[f"{PREFIX}_{arm}_s{s}"]["collapsed"] for s in SEEDS) for arm in ARMS}
    if collapsed["wdo"] < 2:
        p2 = "not testable"
    else:
        p2 = "pass" if collapsed["wdo_q0"] == 0 else "fail"
    result = {
        "runs": runs,
        "contrasts": contrasts,
        "collapsed_seeds": collapsed,
        "P1": contrasts["wdo_q0-wdo"]["passes_p1_rule"],
        "P2": p2,
    }
    (root / "d045_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
