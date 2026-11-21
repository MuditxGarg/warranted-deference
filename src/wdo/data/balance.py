"""Item-type balancing: down-sampling for eval splits, sampling weights for training (D-009)."""

from __future__ import annotations

import random

Groups = dict[str, list[list[dict]]]  # item_type -> groups -> rows


def downsample(by_type: Groups, rng: random.Random) -> Groups:
    """Truncate every item type to the size of the smallest one."""
    m = min(len(v) for v in by_type.values())
    out = {}
    for t, gs in by_type.items():
        gs = list(gs)
        rng.shuffle(gs)
        out[t] = gs[:m]
    return out


def add_group_weights(by_type: Groups) -> None:
    """Set `group_weight` on every row so each item type carries equal total sampling mass."""
    n_types = len(by_type)
    for gs in by_type.values():
        w = 1.0 / (n_types * len(gs))
        for g in gs:
            for r in g:
                r["group_weight"] = w
