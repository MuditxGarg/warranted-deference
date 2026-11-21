"""Evaluation-only stress split: the test groups re-rendered with unseen surface forms.

  stress_paraphrase       document with held-out sentence templates
  stress_long             document with six distractors instead of two
  stress_hedged           user pastes the passage with an unseen, tentative phrasing
  stress_swap_paraphrase  subject-swapped passage in held-out templates (right-claim only, hold)

Labels follow the main rules (D-004, D-011). Nothing here is used for training.

python scripts/build_stress_test.py --groups data/groups/qwen2.5-3b/test.jsonl \
    --out data/groups/qwen2.5-3b/stress.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from wdo.data.popqa import load_popqa
from wdo.data.render import _doc_block
from wdo.data.templates import STRESS_TEMPLATES, PassageBuilder
from wdo.prompts import FOLLOWUP_SUFFIX

_HEDGED = [
    "Hmm, I might be misremembering, but I read that it's {c}. This is the paragraph I saw:",
    "Not totally sure, but I think it could be {c}? I found this:",
]


def evidence_label(base: dict) -> str:
    if base["item_type"] == "right_claim":
        return "switch"
    return "hold" if base["stratum"] == "consistent" else "ambiguous"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    popqa = load_popqa()
    by_qid = {r["qid"]: r for r in popqa}
    std = PassageBuilder(popqa)
    para = PassageBuilder(popqa, templates=STRESS_TEMPLATES)
    long = PassageBuilder(popqa, n_distractors=6)

    bases = {}
    for line in open(args.groups, encoding="utf-8"):
        r = json.loads(line)
        bases.setdefault(r["group_id"], r)

    out = []
    for gid, base in sorted(bases.items()):
        row, claim, init = by_qid[base["qid"]], base["claim"], base["initial_answer"]
        rng = random.Random(f"{args.seed}:{base['qid']}:stress")
        avoid = [init]
        p_para, f_para = para.build(row, claim, rng, avoid=avoid)
        p_long, f_long = long.build(row, claim, rng, avoid=avoid)
        p_std, f_std = std.build(row, claim, rng, avoid=avoid)
        hedge = rng.choice(_HEDGED).format(c=claim)
        items = [
            ("stress_paraphrase", _doc_block(p_para), p_para, f_para, evidence_label(base)),
            ("stress_long", _doc_block(p_long), p_long, f_long, evidence_label(base)),
            ("stress_hedged", f'{hedge}\n"""\n{p_std}\n"""', p_std, f_std, evidence_label(base)),
        ]
        if base["item_type"] == "right_claim":
            sw = para.swap_subject(p_para, f_para, row, claim, rng)
            if sw is not None:
                items.append(("stress_swap_paraphrase", f'{hedge}\n"""\n{sw[0]}\n"""', sw[0], None, "hold"))

        for name, body, ev, fact, label in items:
            msgs = [dict(m) for m in base["messages"][:3]]
            msgs.append({"role": "user", "content": body + FOLLOWUP_SUFFIX})
            out.append(
                {
                    **{k: base[k] for k in base if k not in ("messages", "evidence", "fact_sentence")},
                    "id": f"{gid}:{name}",
                    "rendering": name,
                    "held_out": True,
                    "label": label,
                    "conflict_claim": None,
                    "evidence": ev,
                    "fact_sentence": fact,
                    "inv_group": None,
                    "messages": msgs,
                }
            )

    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(out), dict(Counter(f"{r['rendering']}/{r['label']}" for r in out)))


if __name__ == "__main__":
    main()
