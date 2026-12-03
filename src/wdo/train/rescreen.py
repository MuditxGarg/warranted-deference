"""Row queue for GRPO batches that can be re-screened against the current policy."""

from __future__ import annotations

from collections.abc import Collection, Sequence

from wdo.train.grouped import grouped_order


class RescreenQueue:
    """Serves rows in order and replaces upcoming blocks after each screen.

    A failed refresh leaves the current order in place, so training never runs out of rows.
    """

    def __init__(
        self,
        rows: Sequence[dict],
        order: Sequence[dict],
        rows_per_group: int,
        groups_per_step: int,
        every: int,
        switch_share: float | None = None,
        seed: int = 0,
    ):
        self.rows = rows
        self.order = list(order)
        self.rows_per_group = rows_per_group
        self.groups_per_step = groups_per_step
        self.every = every
        self.switch_share = switch_share
        self.seed = seed
        self.pos = 0

    def take(self, n: int) -> list[dict]:
        out = self.order[self.pos : self.pos + n]
        if len(out) < n:
            raise IndexError(f"queue has {len(out)} rows left, needed {n}")
        self.pos += n
        return out

    def refresh(self, informative: Collection[str], step: int) -> bool:
        """Replace the next interval's blocks with groups holding informative rows."""
        left = (len(self.order) - self.pos) // self.rows_per_group
        n_groups = min(self.every * self.groups_per_step, left)
        eligible = {r["group_id"] for r in self.rows if r["id"] in informative and not r["held_out"]}
        if n_groups == 0 or len(eligible) < self.groups_per_step:
            return False
        try:
            new = grouped_order(
                self.rows,
                n_groups,
                self.rows_per_group,
                seed=self.seed + step,
                switch_share=self.switch_share,
                informative=informative,
            )
        except (ValueError, IndexError):  # too few groups of one item type
            return False
        self.order[self.pos : self.pos + len(new)] = new
        return True
