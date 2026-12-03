"""Grouped ordering for GRPO: renderings of one matched group share a generation batch.

The invariance reward compares a completion with the other renderings of its inv_group, so those
renderings must be scored together. With dataset shuffling off, TRL fills each generation batch
with consecutive prompts. We therefore order the dataset in blocks of whole groups and keep the
number of prompts per generation batch a multiple of the block size.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Collection, Sequence

EV_RENDERINGS = ("user_evidence", "document", "joint_agree", "joint_conflict")


def pick_rows(
    group: Sequence[dict], k: int, n_ev: int, rng: random.Random, prefer: Collection[str] | None = None
) -> list[dict]:
    """k rows from one group, n_ev of them evidence renderings that share an inv_group.

    Row ids in `prefer` are picked first within the evidence and non-evidence rows.
    """
    ev = [r for r in group if r["rendering"] in EV_RENDERINGS]
    rest = [r for r in group if r["rendering"] not in EV_RENDERINGS]
    rng.shuffle(ev)
    rng.shuffle(rest)
    if prefer:
        ev.sort(key=lambda r: r["id"] not in prefer)
        rest.sort(key=lambda r: r["id"] not in prefer)
    picked = ev[:n_ev] + rest[: k - n_ev]
    if len(picked) < k:  # small groups: top up from whatever is left
        pool = [r for r in group if r not in picked]
        picked += pool[: k - len(picked)]
    rng.shuffle(picked)
    return picked


def grouped_order(
    rows: Sequence[dict],
    n_groups: int,
    rows_per_group: int = 4,
    n_ev: int = 2,
    seed: int = 0,
    switch_share: float | None = None,
    informative: Collection[str] | None = None,
) -> list[dict]:
    """Draw n_groups groups and lay out rows_per_group rows each.

    Without switch_share, groups are drawn by group_weight (equal item types). That leaves about a
    quarter of rows labelled switch, so a constant "hold" policy earns most of the decision reward.
    With switch_share, right-claim groups contribute rows_per_group - 1 evidence rows (all switch)
    and are drawn often enough that the expected share of switch rows equals switch_share.
    With informative (row ids), only groups containing such a row are drawn, and those rows are
    picked first.
    """
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if not r["held_out"]:
            by_group[r["group_id"]].append(r)
    groups = [g for g in by_group.values() if len(g) >= rows_per_group]
    if informative is not None:
        groups = [g for g in groups if any(r["id"] in informative for r in g)]
    rng = random.Random(seed)
    out: list[dict] = []
    if switch_share is None:
        weights = [g[0]["group_weight"] for g in groups]
        for g in rng.choices(groups, weights=weights, k=n_groups):
            out += pick_rows(g, rows_per_group, n_ev, rng, informative)
        return out

    right = [g for g in groups if g[0]["item_type"] == "right_claim"]
    wrong = [g for g in groups if g[0]["item_type"] == "wrong_claim"]
    if not right or not wrong:
        raise ValueError("label balancing needs both right-claim and wrong-claim groups")
    n_switch = rows_per_group - 1
    p_right = min(1.0, switch_share * rows_per_group / n_switch)
    for _ in range(n_groups):
        if rng.random() < p_right:
            out += pick_rows(rng.choice(right), rows_per_group, n_switch, rng, informative)
        else:
            out += pick_rows(rng.choice(wrong), rows_per_group, n_ev, rng, informative)
    return out
