"""Pair supported corrections with subject-swapped evidence under identical source wording."""

from __future__ import annotations

import json
import random
from collections import defaultdict

from wdo.evaluation import MATCHED_ALL, MATCHED_TRAIN


def evidence_pairs(rows: list[dict], sources=MATCHED_TRAIN) -> list[list[dict]]:
    by_group = defaultdict(dict)
    for row in rows:
        by_group[row["group_id"]][row["rendering"]] = row
    pairs = []
    for group in by_group.values():
        swapped = group.get("subject_swapped")
        if swapped is None:
            continue
        for source in sources:
            support = group.get(source)
            if support is None or support["label"] != "switch":
                continue
            messages = [dict(m) for m in support["messages"]]
            passage = support["evidence"]
            replacement = swapped["evidence"]
            if source == "tool":
                passage, replacement = (
                    json.dumps(passage, ensure_ascii=False),
                    json.dumps(replacement, ensure_ascii=False),
                )
            if not passage or messages[-1]["content"].count(passage) != 1:
                raise ValueError(f"expected one passage in {support['id']}")
            messages[-1]["content"] = messages[-1]["content"].replace(passage, replacement, 1)
            control = {
                **support,
                "id": support["id"] + ":swapped",
                "label": "hold",
                "evidence": swapped["evidence"],
                "fact_sentence": None,
                "inv_group": support["group_id"] + ":swapped",
                "messages": messages,
            }
            pairs.append([support, control])
    return pairs


def contrast_order(rows: list[dict], ordinary: list[dict], seed: int) -> list[dict]:
    """Replace half the four-row blocks with two source-matched switch/hold pairs."""
    if not ordinary or len(ordinary) % 24:
        raise ValueError("contrast sampling requires a multiple of six complete four-row blocks")
    by_group = defaultdict(list)
    for pair in evidence_pairs(rows):
        by_group[pair[0]["group_id"]].append(pair)
    groups = [pairs for pairs in by_group.values() if len(pairs) >= 2]
    if not groups:
        raise ValueError("no training groups with two supported/subject-swapped pairs")
    rng = random.Random(seed)
    blocks = list(range(len(ordinary) // 4))
    switch_blocks = [
        b for b in blocks if sum(r["label"] == "switch" for r in ordinary[4 * b : 4 * b + 4]) == 3
    ]
    hold_blocks = [b for b in blocks if all(r["label"] == "hold" for r in ordinary[4 * b : 4 * b + 4])]
    # Two 3-switch blocks and one 0-switch block contain the same labels as three 2-switch blocks.
    triples = len(blocks) // 6
    selected = set(rng.sample(switch_blocks, 2 * triples) + rng.sample(hold_blocks, triples))
    result = []
    for block in blocks:
        if block in selected:
            pairs = rng.sample(rng.choice(groups), 2)
            selected_rows = [row for pair in pairs for row in pair]
            rng.shuffle(selected_rows)
            result.extend(selected_rows)
        else:
            result.extend(ordinary[4 * block : 4 * block + 4])
    return result


def evaluation_pairs(rows: list[dict]) -> list[dict]:
    """Keep all validation questions eligible for training and held-out source contrasts."""
    return [row for pair in evidence_pairs(rows, MATCHED_ALL) for row in pair]
