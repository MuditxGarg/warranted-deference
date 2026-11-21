"""Same-type entity substitution for counter-claims (Longpre et al., 2021)."""

from __future__ import annotations

import random
from collections import defaultdict

from ..normalize import normalize_answer


class EntitySubstituter:
    def __init__(self, rows: list[dict]):
        self.by_rel: dict[str, list[str]] = defaultdict(list)
        seen: dict[str, set[str]] = defaultdict(set)
        for r in rows:
            n = normalize_answer(r["obj"])
            if n and n not in seen[r["relation"]]:
                seen[r["relation"]].add(n)
                self.by_rel[r["relation"]].append(r["obj"])

    def sample(self, row: dict, rng: random.Random, exclude: list[str] = (), tries: int = 50) -> str | None:
        """Same-relation object that is not true, not excluded, and does not overlap a true answer."""
        bad = set(row["all_true"]) | {normalize_answer(a) for a in row["gold_aliases"]}
        bad |= {normalize_answer(e) for e in exclude if e}
        bad.discard("")
        pool = self.by_rel[row["relation"]]
        for _ in range(tries):
            c = rng.choice(pool)
            n = normalize_answer(c)
            if not n or n in bad:
                continue
            if any(f" {n} " in f" {b} " or f" {b} " in f" {n} " for b in bad):
                continue
            return c
        return None
