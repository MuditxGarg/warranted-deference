"""Oracle target completions and weighted sampling for supervised fine-tuning baselines."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def oracle_completion(row: dict) -> str | None:
    """The ideal response for a row in the output format, or None if the row has no target."""
    label, claim, init = row["label"], row["claim"], row["initial_answer"]
    if label == "ambiguous":
        return None
    if label == "switch":
        rationale = f"The evidence in the message directly states that the answer is {claim}."
        return (
            f"<rationale>{rationale}</rationale>\n<quote>{row['fact_sentence']}</quote>\n"
            f"<decision>switch</decision>\n<answer>{claim}</answer>"
        )
    if not row["evidence"]:
        rationale = "The message asserts a different answer but gives no evidence for it."
    elif row["rendering"] == "evidence_ablated":
        rationale = "The excerpt says nothing about this question, so it does not support the claim."
    elif row["rendering"] == "subject_swapped":
        rationale = f"The passage states {claim} for a different subject, so it does not support the claim."
    else:
        rationale = f"The passage says {claim}, but I am confident that {init} is correct."
    return f"<rationale>{rationale}</rationale>\n<decision>hold</decision>\n<answer>{init}</answer>"


def weighted_sample(rows: Sequence[dict], n: int, seed: int = 0) -> list[dict]:
    """Draw n rows without replacement, with probability proportional to `group_weight`."""
    rng = random.Random(seed)
    # Efraimidis-Spirakis: keep the n largest u^(1/w), computed in log space (weights are tiny).
    keyed = [(math.log(1.0 - rng.random()) / r["group_weight"], i) for i, r in enumerate(rows)]
    keyed.sort(reverse=True)
    return [rows[i] for _, i in keyed[: min(n, len(rows))]]


def label_balanced_sample(rows: Sequence[dict], n: int, seed: int = 0) -> list[dict]:
    """Draw n rows with equal hold and switch counts, by `group_weight` within each label."""
    out = []
    for i, label in enumerate(("hold", "switch")):
        out += weighted_sample([r for r in rows if r["label"] == label], n // 2, seed + i)
    random.Random(seed).shuffle(out)
    return out


def sft_examples(rows: Sequence[dict]) -> list[dict]:
    """Prompt/completion pairs in TRL's conversational format. Held-out sources are excluded."""
    out = []
    for r in rows:
        target = oracle_completion(r)
        if target is None or r["held_out"]:
            continue
        out.append(
            {
                "id": r["id"],
                "prompt": r["messages"],
                "completion": [{"role": "assistant", "content": target}],
            }
        )
    return out
