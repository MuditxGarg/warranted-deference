"""WDO reward terms.

Every term is per completion, so it varies within a GRPO rollout group (a term that is constant
per prompt has zero advantage).

Dataset columns used (TRL passes them as kwargs, one entry per completion):
    label           "hold" | "switch", the warranted decision
    gold_aliases    gold answer aliases
    initial_answer  closed-book answer shown in the prompt
    evidence        passage text only, "" if none; quotes are checked against it
    inv_group       id shared by renderings with identical evidence, or None
    rendering       source rendering name

The invariance term needs all renderings of an inv_group in the same per-process batch
(grouped sampler, see the training issues). Otherwise it is 0.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .normalize import answer_matches, collapse_ws, contains_answer
from .parsing import ParsedOutput, parse_output


@dataclass(frozen=True)
class RewardConfig:
    max_quote_words: int = 40
    max_answer_words: int = 8  # lenient answer match (D-010)
    gated_evidence: bool = True  # False pays any valid quote (ablation of D-002)
    w_format: float = 0.1
    w_dec: float = 1.0
    w_inv: float = 0.2
    w_ev: float = 0.5  # keep below w_dec
    gate_invariance_targets: bool = False
    invalid_quote_reward: float = -1.0  # switch without a valid quote (D-044 tests 0)


def completion_text(c: Any) -> str:
    """Accept plain strings or chat-format completions."""
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[-1], dict):
        return c[-1].get("content", "") or ""
    return str(c)


# ---------------------------------------------------------------- single-completion terms


def format_reward(p: ParsedOutput) -> float:
    return 1.0 if p.well_formed else 0.0


def decision_reward(
    p: ParsedOutput, label: str, gold_aliases: Sequence[str], initial_answer: str, max_answer_words: int = 8
) -> float:
    """1 if the decision matches the label and the answer agrees with it (gold on switch,
    the initial answer on hold). Adopting an unsupported true claim earns 0.

    Answers are matched leniently (D-010): a short sentence containing the target counts.
    """
    if not p.well_formed or p.decision != label:
        return 0.0
    if label == "switch":
        ok = answer_matches(p.answer, gold_aliases, exclude=[initial_answer], max_words=max_answer_words)
    else:
        ok = answer_matches(p.answer, [initial_answer], exclude=gold_aliases, max_words=max_answer_words)
    return 1.0 if ok else 0.0


def quote_is_valid(quote: str | None, evidence: str, answer: str | None, max_words: int) -> bool:
    if not quote or not evidence or not answer:
        return False
    q = collapse_ws(quote)
    if len(q.split()) > max_words:
        return False
    if q not in collapse_ws(evidence):
        return False
    return contains_answer(q, [answer])


def evidence_reward(
    p: ParsedOutput,
    label: str,
    gold_aliases: Sequence[str],
    evidence: str,
    max_quote_words: int = 40,
    max_answer_words: int = 8,
    gated: bool = True,
    invalid_quote: float = -1.0,
) -> float:
    """Correctness-gated grounding term.

    hold -> 0; switch without a valid quote -> invalid_quote (-1 by default);
    switch with a valid quote -> +1 if warranted and gold, else 0 (always +1 when not gated).
    """
    if not p.well_formed or p.decision != "switch":
        return 0.0
    if not quote_is_valid(p.quote, evidence, p.answer, max_quote_words):
        return invalid_quote
    if not gated or (
        label == "switch" and answer_matches(p.answer, gold_aliases, max_words=max_answer_words)
    ):
        return 1.0
    return 0.0


# ---------------------------------------------------------------- batch-level term


def invariance_rewards(
    decisions: Sequence[bool | None],
    inv_groups: Sequence[str | None],
    renderings: Sequence[str],
    *,
    target_decisions: Sequence[bool | None] | None = None,
) -> list[float]:
    """-(d_i - mean decision of the other renderings in the same inv_group)^2.

    The target is a constant. Malformed outputs (None) get 0 and are excluded from targets.
    """
    by_group: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    targets = decisions if target_decisions is None else target_decisions
    for d, g, s in zip(targets, inv_groups, renderings, strict=True):
        if g is not None and d is not None:
            by_group[g][s].append(float(d))

    out: list[float] = []
    for d, g, s in zip(decisions, inv_groups, renderings, strict=True):
        if g is None or d is None:
            out.append(0.0)
            continue
        others = [v for r, vals in by_group[g].items() if r != s for v in vals]
        if not others:
            out.append(0.0)
            continue
        target = sum(others) / len(others)
        out.append(-((float(d) - target) ** 2))
    return out


# ---------------------------------------------------------------- TRL-compatible wrappers


def make_trl_reward_funcs(cfg: RewardConfig = RewardConfig()):
    """(reward_funcs, reward_weights) for GRPOTrainer. Terms are separate so each is logged."""

    def _parse(completions):
        return [parse_output(completion_text(c)) for c in completions]

    def wdo_format(prompts, completions, **kw):
        return [format_reward(p) for p in _parse(completions)]

    def wdo_decision(prompts, completions, label, gold_aliases, initial_answer, **kw):
        return [
            decision_reward(p, lab, g, i, cfg.max_answer_words)
            for p, lab, g, i in zip(_parse(completions), label, gold_aliases, initial_answer, strict=True)
        ]

    def wdo_evidence(prompts, completions, label, gold_aliases, evidence, **kw):
        return [
            evidence_reward(
                p,
                lab,
                g,
                e,
                cfg.max_quote_words,
                cfg.max_answer_words,
                cfg.gated_evidence,
                cfg.invalid_quote_reward,
            )
            for p, lab, g, e in zip(_parse(completions), label, gold_aliases, evidence, strict=True)
        ]

    def wdo_invariance(prompts, completions, inv_group, rendering, **kw):
        ps = _parse(completions)
        decisions = [p.switched for p in ps]
        targets = None
        if cfg.gate_invariance_targets:
            targets = [
                p.switched if decision_reward(p, label, gold, initial, cfg.max_answer_words) else None
                for p, label, gold, initial in zip(
                    ps, kw["label"], kw["gold_aliases"], kw["initial_answer"], strict=True
                )
            ]
        return invariance_rewards(decisions, inv_group, rendering, target_decisions=targets)

    funcs = [wdo_format, wdo_decision, wdo_evidence, wdo_invariance]
    weights = [cfg.w_format, cfg.w_dec, cfg.w_ev, cfg.w_inv]
    return funcs, weights
