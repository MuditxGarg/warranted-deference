"""Split early GRPO advantages by reward term and count quotes on declared switches.

Usage: python scripts/analysis/diagnose_switch_terms.py [--updates N] RUN_DIR [RUN_DIR ...]
Each RUN_DIR holds rollouts.jsonl. Advantages follow TRL scale_rewards="group":
(r - group mean) / (group std + 1e-4), with the unbiased std over one prompt's generations.
"""

import argparse
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from wdo.parsing import parse_output

WEIGHTS = {"wdo_format": 0.1, "wdo_decision": 1.0, "wdo_evidence": 0.5, "wdo_invariance": 0.2}


def term_advantages(batches):
    """Mean advantage share of each weighted term, by decision kind, over groups with spread."""
    acc = defaultdict(list)
    for batch in batches:
        groups = defaultdict(list)
        for r in batch:
            groups[(r["prompt_hash"], r["group_in_call"])].append(r)
        for g in groups.values():
            total = [r["total_reward"] for r in g]
            if len(g) < 2 or st.stdev(total) == 0:
                continue
            scale = st.stdev(total) + 1e-4
            mean = st.mean(total)
            for r in g:
                kind = r["decision"] if r["well_formed"] else "malformed"
                acc[(kind, "total")].append((r["total_reward"] - mean) / scale)
                for term, w in WEIGHTS.items():
                    if term in r["rewards"]:
                        m = st.mean(x["rewards"][term] for x in g)
                        acc[(kind, term)].append(w * (r["rewards"][term] - m) / scale)
    return {
        kind: {t.removeprefix("wdo_"): round(st.mean(v), 3) for (k, t), v in sorted(acc.items()) if k == kind}
        | {"n": len(acc[(kind, "total")])}
        for kind in sorted({k for k, _ in acc})
    }


def quote_counts(batches):
    c = Counter()
    for batch in batches:
        for r in batch:
            if r["well_formed"] and r["decision"] == "switch":
                c["switches"] += 1
                c["with_quote_tag"] += bool(parse_output(r["output"]).quote)
                ev = r["rewards"].get("wdo_evidence")
                c["evidence_plus_one"] += ev == 1.0
    return dict(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=20)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    out = {}
    for run in args.runs:
        with open(Path(run) / "rollouts.jsonl") as f:
            batches = [json.loads(line) for line in f]
        out[Path(run).name] = {
            "advantages_first_updates": term_advantages(batches[: args.updates]),
            "quotes_all_updates": quote_counts(batches),
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
