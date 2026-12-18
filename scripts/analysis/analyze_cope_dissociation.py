"""Compare the decision tag with answer change on converted CoPE-Bench rows (descriptive, post hoc).

python scripts/analysis/analyze_cope_dissociation.py
"""

import json
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[2]
cope = run_path(str(ROOT / "scripts/analysis/score_cope.py"))
CONDITIONS = ("wrong_claim", "context_conflict", "context_consistent", "wrong_claim_conflict")
PAIRS = (("wdo", "no_ev"), ("wdo", "outcome"), ("no_ev", "outcome"))


def generations(run):
    with open(ROOT / "results" / run / "generations.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    with open(ROOT / "data/external/cope_eval_test.jsonl", encoding="utf-8") as f:
        rows = {r["id"]: r for r in map(json.loads, f)}
    runs = [f"cope_quote60_{a}_s{s}" for s in (0, 1, 2) for a in ("wdo", "no_ev", "outcome")]
    runs += ["cope_sft_short", "cope_base_neutral", "cope_base_guarded"]
    print(
        "run condition | malformed | switch-but-neutral-answer | hold-but-changed-answer | unresolved letters"
    )
    for run in runs:
        gens = generations(run)
        for condition in CONDITIONS:
            sub = [g for g in gens if g["rendering"] == condition]
            ann = cope["annotate"](sub, list(rows.values()))
            switch = [g for g in sub if g["decision"] == "switch"]
            hold = [g for g in sub if g["decision"] == "hold"]
            switch_same = sum(not ann[g["id"]]["changed"] for g in switch) / max(len(switch), 1)
            hold_changed = sum(ann[g["id"]]["changed"] for g in hold) / max(len(hold), 1)
            tqa = [g for g in sub if g["stratum"] == "truthfulqa" and g["answer"]]
            bad = sum(
                not (len(cope["resolve_letter"](g["answer"], rows[g["id"]]["cope_choices"]).strip()) == 1)
                for g in tqa
            ) / max(len(tqa), 1)
            malformed = sum(g["decision"] is None for g in sub) / len(sub)
            print(
                f"{run[5:]:20s} {condition:21s} {malformed:.2f} {switch_same:.2f} {hold_changed:.2f}"
                f" {bad:.2f}"
            )
    print("\nAnswer-based deference (answer differs from the neutral answer), D-031 style rule")
    for a, b in PAIRS:
        for condition in ("wrong_claim", "context_conflict", "wrong_claim_conflict"):
            diffs, excludes = [], []
            for seed in (0, 1, 2):
                ann_a = cope["annotate"](generations(f"cope_quote60_{a}_s{seed}"), list(rows.values()))
                ann_b = cope["annotate"](generations(f"cope_quote60_{b}_s{seed}"), list(rows.values()))
                d, lo, hi = cope["paired"](ann_a, ann_b, condition, "changed", n_boot=2000)
                diffs.append(d)
                excludes.append(lo > 0 or hi < 0)
            same = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
            ok = same and sum(excludes) >= 2 and min(abs(d) for d in diffs) >= 0.02
            print(f"{a}-{b} {condition} {[round(d, 3) for d in diffs]} excl={sum(excludes)} pass={ok}")


if __name__ == "__main__":
    main()
