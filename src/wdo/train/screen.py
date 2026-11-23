"""Find training rows where a policy's sampled completions earn different rewards.

GRPO's advantage is zero on a prompt whose completions all earn the same reward, so these rows are
the ones that can change the policy.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence


def has_reward_variance(totals: Sequence[float], tol: float = 1e-9) -> bool:
    return len(totals) > 1 and max(totals) - min(totals) > tol


def group_of(row_id: str) -> str:
    """Group id of a row id such as `popqa:123:document`."""
    return row_id.rsplit(":", 1)[0]


def screen_rows(samples: Iterable[dict]) -> dict:
    """Informative row ids and counts, from `sample_policy.py` records."""
    n_rows = 0
    rows: list[str] = []
    by_rendering: Counter[str] = Counter()
    for s in samples:
        n_rows += 1
        if has_reward_variance([c["total"] for c in s["scores"]]):
            rows.append(s["id"])
            by_rendering[s["id"].rsplit(":", 1)[1]] += 1
    return {
        "screened_rows": n_rows,
        "informative_rows": len(rows),
        "informative_groups": len({group_of(r) for r in rows}),
        "by_rendering": dict(sorted(by_rendering.items())),
        "row_ids": sorted(rows),
    }
