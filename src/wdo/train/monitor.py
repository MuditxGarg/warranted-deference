"""Zero-weight GRPO reward that records decisions by source and label for each generation batch."""

from __future__ import annotations

import json
from collections import defaultdict

from ..parsing import parse_output
from ..rewards import completion_text


def decision_counts(completions, labels, renderings) -> dict[str, dict[str, int]]:
    """Counts of switch, hold and malformed outputs per `rendering/label`."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "switch": 0, "hold": 0, "malformed": 0})
    for c, lab, r in zip(completions, labels, renderings, strict=True):
        cell = out[f"{r}/{lab}"]
        cell["n"] += 1
        cell[parse_output(completion_text(c)).decision or "malformed"] += 1
    return dict(out)


def make_decision_monitor(path: str):
    """Reward function that appends one JSON line per batch to `path` and always returns 0."""
    calls = 0

    def wdo_monitor(prompts, completions, label, rendering, **kw):
        nonlocal calls
        calls += 1
        with open(path, "a", encoding="utf-8") as f:
            f.write(
                json.dumps({"batch": calls, "cells": decision_counts(completions, label, rendering)}) + "\n"
            )
        return [0.0] * len(completions)

    return wdo_monitor
