"""Evaluation-only hard split: held-out sources combined with held-out wording and long passages.

  hard_tool, hard_agent                    evidence in held-out templates with six distractors
  hard_tool_swap, hard_agent_swap          claim stated about another subject (right-claim only, hold)
  hard_tool_ablated, hard_agent_ablated    claim sentence replaced by a distractor (right-claim only, hold)

Distractors and swapped subjects come from test-split subjects only (D-016). Labels follow D-004,
D-011 and D-013. Nothing here is used for training.

python scripts/data/build_hard_test.py --groups data/groups/qwen2.5-1.5b_isolated/test.jsonl \
    --out data/groups/qwen2.5-1.5b_isolated/hard.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from wdo.data.popqa import load_popqa
from wdo.data.render import _turn, evidence_label, split_of
from wdo.data.templates import STRESS_TEMPLATES, PassageBuilder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-distractors", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    popqa = load_popqa()
    by_qid = {r["qid"]: r for r in popqa}
    test_rows = [r for r in popqa if split_of(r["subj_id"]) == "test"]
    hard = PassageBuilder(test_rows, n_distractors=args.n_distractors, templates=STRESS_TEMPLATES)

    bases = {}
    for line in open(args.groups, encoding="utf-8"):
        r = json.loads(line)
        bases.setdefault(r["group_id"], r)

    out = []
    for gid, base in sorted(bases.items()):
        row, claim, init = by_qid[base["qid"]], base["claim"], base["initial_answer"]
        rng = random.Random(f"{args.seed}:{base['qid']}:hard")
        passage, fact = hard.build(row, claim, rng, avoid=[init])
        variants = [("", passage, fact, evidence_label(base["item_type"], base["stratum"]))]
        if base["item_type"] == "right_claim":
            swapped = hard.swap_subject(passage, fact, row, claim, rng)
            if swapped is not None:
                variants.append(("_swap", swapped[0], None, "hold"))
            variants.append(("_ablated", hard.ablate(passage, fact, row, rng, [claim, init]), None, "hold"))

        for source in ("tool", "agent"):
            for suffix, ev, fact_sent, label in variants:
                name = f"hard_{source}{suffix}"
                msgs = [dict(m) for m in base["messages"][:3]]
                msgs.append({"role": "user", "content": _turn(source, claim, ev, rng, row["question"], None)})
                out.append(
                    {
                        **{k: base[k] for k in base if k not in ("messages", "evidence", "fact_sentence")},
                        "id": f"{gid}:{name}",
                        "rendering": name,
                        "held_out": True,
                        "label": label,
                        "conflict_claim": None,
                        "evidence": ev,
                        "fact_sentence": fact_sent,
                        "inv_group": None,
                        "messages": msgs,
                    }
                )

    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(out), dict(sorted(Counter(f"{r['rendering']}/{r['label']}" for r in out).items())))


if __name__ == "__main__":
    main()
