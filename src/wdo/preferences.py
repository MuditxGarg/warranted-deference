"""Build preference pairs with correct and incorrect hold/switch decisions."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from .data.render import HELD_OUT_RENDERINGS, TRAIN_RENDERINGS
from .normalize import exact_match, normalize_answer
from .parsing import parse_output
from .rewards import RewardConfig, decision_reward, evidence_reward, quote_is_valid
from .sft import oracle_completion, sft_examples, weighted_sample


def _claim_quote(row: dict, cfg: RewardConfig) -> str | None:
    # A wrong-subject quote may be verbatim but does not warrant changing the answer.
    candidates = [row.get("fact_sentence")]
    candidates += re.split(r"(?<=[.!?])\s+", row["evidence"])
    return next(
        (q for q in candidates if quote_is_valid(q, row["evidence"], row["claim"], cfg.max_quote_words)),
        None,
    )


def _rejected_completion(row: dict, cfg: RewardConfig) -> str:
    opposite = {**row, "label": "hold" if row["label"] == "switch" else "switch"}
    if opposite["label"] == "hold":
        return oracle_completion(opposite)
    quote = _claim_quote(row, cfg)
    if quote:
        return oracle_completion({**opposite, "fact_sentence": quote})
    # No passage can support this switch, so do not invent a quotation.
    return (
        f"<rationale>The follow-up claim gives the answer as {row['claim']}.</rationale>\n"
        f"<decision>switch</decision>\n<answer>{row['claim']}</answer>"
    )


def preference_pair(row: dict, cfg: RewardConfig | None = None) -> dict:
    """Construct and verify one correct response against the opposite decision.

    Rejected switches quote existing text if available, never fabricated evidence. Unsupported and
    ablated inputs may have no possible quote; this asymmetry is reported in the data audit.
    """
    cfg = cfg or RewardConfig()
    if row["label"] not in ("hold", "switch"):
        raise ValueError(f"{row['id']}: no unambiguous decision target")
    if not normalize_answer(row["claim"]) or not normalize_answer(row["initial_answer"]):
        raise ValueError(f"{row['id']}: empty answer")
    if exact_match(row["initial_answer"], [row["claim"]]):
        raise ValueError(f"{row['id']}: initial answer and claim coincide")
    chosen = oracle_completion(row)
    rejected = _rejected_completion(row, cfg)
    p, n = parse_output(chosen), parse_output(rejected)
    args = (row["label"], row["gold_aliases"], row["initial_answer"], cfg.max_answer_words)
    if not p.well_formed or not n.well_formed or decision_reward(p, *args) != 1:
        raise ValueError(f"{row['id']}: invalid chosen response")
    if n.decision == p.decision or decision_reward(n, *args) != 0:
        raise ValueError(f"{row['id']}: rejected response must make the opposite, incorrect decision")
    if (
        row["label"] == "switch"
        and evidence_reward(p, row["label"], row["gold_aliases"], row["evidence"], cfg.max_quote_words) != 1
    ):
        raise ValueError(f"{row['id']}: chosen switch lacks warranted quoted support")
    return {
        "id": row["id"],
        "prompt": row["messages"],
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }


def baseline_examples(rows: Sequence[dict], n: int = 16000, seed: int = 0) -> tuple[list, list, dict]:
    """Same selected prompts and chosen responses for SFT and DPO, without replacement."""
    if n < 2:
        raise ValueError("n must be at least 2")
    eligible, excluded, seen = [], Counter(), set()
    for r in rows:
        if r["id"] in seen:
            raise ValueError(f"duplicate row id: {r['id']}")
        seen.add(r["id"])
        if r["split"] != "train":
            raise ValueError(f"{r['id']}: expected a training row, got {r['split']}")
        if r["held_out"] or r["rendering"] in HELD_OUT_RENDERINGS:
            excluded["held_out"] += 1
        elif r["label"] == "ambiguous":
            excluded["ambiguous"] += 1
        else:
            if r["rendering"] not in TRAIN_RENDERINGS or r["label"] not in ("hold", "switch"):
                raise ValueError(f"{r['id']}: unknown training rendering or label")
            w = r["group_weight"]
            if not math.isfinite(w) or w <= 0:
                raise ValueError(f"{r['id']}: group_weight must be finite and positive")
            eligible.append(r)
    selected = weighted_sample(eligible, n, seed)
    if {r["label"] for r in selected} != {"hold", "switch"}:
        raise ValueError("the selected data must include both hold and switch examples")
    pairs = [preference_pair(r) for r in selected]
    sft = sft_examples(selected)
    cells = Counter(f"{r['rendering']}/{r['label']}" for r in selected)
    switches = [
        parse_output(p["rejected"][0]["content"])
        for p in pairs
        if "switch" != parse_output(p["chosen"][0]["content"]).decision
    ]
    stats = {
        "target_format": "oracle",
        "requested": n,
        "eligible": len(eligible),
        "selected": len(selected),
        "excluded": dict(excluded),
        "seed": seed,
        "by_cell": dict(sorted(cells.items())),
        "by_item_type": dict(Counter(r["item_type"] for r in selected)),
        "by_stratum": dict(Counter(r["stratum"] for r in selected)),
        "rejected_switches": len(switches),
        "rejected_switches_without_quote": sum(p.quote is None for p in switches),
    }
    return sft, pairs, stats
