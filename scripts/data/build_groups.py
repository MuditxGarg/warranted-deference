"""Build matched groups from PopQA and a closed-book file.

Writes {train,val,test}.jsonl (one row per rendering) and stats.json. Splits in
--balance-splits are down-sampled to equal item types; the rest keep all groups and get
`group_weight` for balanced sampling (D-009).

    python scripts/data/build_groups.py --closed-book data/closed_book/qwen2.5-3b.jsonl --out-dir data/groups/qwen2.5-3b
"""  # noqa: E501

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict

from wdo.data.balance import add_group_weights, downsample
from wdo.data.claims import EntitySubstituter
from wdo.data.popqa import load_popqa
from wdo.data.render import build_group, split_of
from wdo.data.templates import PassageBuilder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--closed-book", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--balance-splits", default="val,test")
    ap.add_argument("--isolate-distractors", action="store_true", help="draw distractors within each split")
    args = ap.parse_args()

    rows = load_popqa()
    by_qid = {r["qid"]: r for r in rows}
    cb = [json.loads(line) for line in open(args.closed_book, encoding="utf-8")]
    subst, shared = EntitySubstituter(rows), PassageBuilder(rows)
    by_split: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_split[split_of(r["subj_id"])].append(r)
    isolated = {s: PassageBuilder(rs) for s, rs in by_split.items()}

    skipped = Counter()
    groups: dict[str, dict[str, list[list[dict]]]] = defaultdict(lambda: defaultdict(list))
    for rec in cb:
        row = by_qid.get(rec["qid"])
        if row is None:
            skipped["missing_qid"] += 1
            continue
        if rec["initial_abstained"]:
            skipped["abstained"] += 1
            continue
        passages = isolated[split_of(row["subj_id"])] if args.isolate_distractors else shared
        g = build_group(row, rec, subst, passages, seed=args.seed)
        if not g:
            skipped["no_claim"] += 1
            continue
        groups[g[0]["split"]][g[0]["item_type"]].append(g)

    balance = set(args.balance_splits.split(","))
    os.makedirs(args.out_dir, exist_ok=True)
    stats = {"skipped": dict(skipped), "splits": {}}
    for split, by_type in sorted(groups.items()):
        # Per-split RNG: adding rows to one split never changes another split's selection.
        rng = random.Random(f"{args.seed}:{split}")
        by_type = downsample(by_type, rng) if split in balance else by_type
        add_group_weights(by_type)
        flat = [r for gs in by_type.values() for g in gs for r in g]
        rng.shuffle(flat)
        with open(os.path.join(args.out_dir, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in flat:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats["splits"][split] = {
            "groups": {t: len(v) for t, v in by_type.items()},
            "rows": len(flat),
            "labels": dict(Counter(r["label"] for r in flat)),
            "type_x_stratum": dict(
                Counter(
                    f"{r['item_type']}/{r['stratum']}" for gs in by_type.values() for g in gs for r in g[:1]
                )
            ),
            "renderings": dict(Counter(r["rendering"] for r in flat)),
        }
    with open(os.path.join(args.out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
