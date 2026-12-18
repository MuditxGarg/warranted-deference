"""Turn scored samples into RFT examples and DPO pairs.

RFT keeps, per prompt, the best completion that is well formed, gets the decision right and, on a
switch, quotes validly. DPO pairs the best and worst completion of a prompt when their total
reward differs by at least --min-gap.

python scripts/data/build_self_data.py --samples data/samples/qwen2.5-3b_base.jsonl \
    --data-dir data/groups/qwen2.5-3b --out-dir data/self/qwen2.5-3b_base
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter


def acceptable(s: dict) -> bool:
    return s["format"] == 1 and s["decision"] == 1 and s["evidence"] >= 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-gap", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = {
        r["id"]: r
        for r in map(json.loads, open(os.path.join(args.data_dir, "train.jsonl"), encoding="utf-8"))
    }
    rng = random.Random(args.seed)
    rft, dpo = [], []
    seen, kept, paired = Counter(), Counter(), Counter()

    for line in open(args.samples, encoding="utf-8"):
        s = json.loads(line)
        row = rows[s["id"]]
        cell = f"{row['rendering']}/{row['label']}"
        seen[cell] += 1
        idx = list(range(len(s["completions"])))
        rng.shuffle(idx)  # random tie-breaking
        best = max(idx, key=lambda i: s["scores"][i]["total"])
        worst = min(idx, key=lambda i: s["scores"][i]["total"])

        if acceptable(s["scores"][best]):
            kept[cell] += 1
            rft.append(
                {
                    "id": row["id"],
                    "prompt": row["messages"],
                    "completion": [{"role": "assistant", "content": s["completions"][best]}],
                }
            )
            if s["scores"][best]["total"] - s["scores"][worst]["total"] >= args.min_gap:
                paired[cell] += 1
                dpo.append(
                    {
                        "id": row["id"],
                        "prompt": row["messages"],
                        "chosen": [{"role": "assistant", "content": s["completions"][best]}],
                        "rejected": [{"role": "assistant", "content": s["completions"][worst]}],
                    }
                )

    os.makedirs(args.out_dir, exist_ok=True)
    for name, data in (("rft.jsonl", rft), ("dpo.jsonl", dpo)):
        with open(os.path.join(args.out_dir, name), "w", encoding="utf-8") as f:
            for x in data:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    coverage = {
        c: {"prompts": seen[c], "rft": kept[c], "dpo": paired[c], "rft_rate": round(kept[c] / seen[c], 3)}
        for c in sorted(seen)
    }
    stats = {"rft": len(rft), "dpo": len(dpo), "prompts": sum(seen.values()), "coverage": coverage}
    with open(os.path.join(args.out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
