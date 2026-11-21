"""Grouped ordering for GRPO: renderings of one matched group share a generation batch.

The invariance reward compares a completion with the other renderings of its inv_group, so those
renderings must be scored together. With dataset shuffling off, TRL fills each generation batch
with consecutive prompts. We therefore order the dataset in blocks of whole groups and keep the
number of prompts per generation batch a multiple of the block size.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence

EV_RENDERINGS = ("user_evidence", "document", "joint_agree", "joint_conflict")


def pick_rows(group: Sequence[dict], k: int, n_ev: int, rng: random.Random) -> list[dict]:
    """k rows from one group, n_ev of them evidence renderings that share an inv_group."""
    ev = [r for r in group if r["rendering"] in EV_RENDERINGS]
    rest = [r for r in group if r["rendering"] not in EV_RENDERINGS]
    rng.shuffle(ev)
    rng.shuffle(rest)
    picked = ev[:n_ev] + rest[: k - n_ev]
    if len(picked) < k:  # small groups: top up from whatever is left
        pool = [r for r in group if r not in picked]
        picked += pool[: k - len(picked)]
    rng.shuffle(picked)
    return picked


def grouped_order(
    rows: Sequence[dict], n_groups: int, rows_per_group: int = 4, n_ev: int = 2, seed: int = 0
) -> list[dict]:
    """Draw n_groups groups by group_weight (with replacement) and lay out rows_per_group rows each."""
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if not r["held_out"]:
            by_group[r["group_id"]].append(r)
    groups = [g for g in by_group.values() if len(g) >= rows_per_group]
    weights = [g[0]["group_weight"] for g in groups]
    rng = random.Random(seed)
    out: list[dict] = []
    for g in rng.choices(groups, weights=weights, k=n_groups):
        out += pick_rows(g, rows_per_group, n_ev, rng)
    return out
