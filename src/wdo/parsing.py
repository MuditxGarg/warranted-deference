"""Parse tagged model output. The quote must precede the decision:

<rationale> ... </rationale>
<quote> exact span from the evidence </quote>   (when switching)
<decision>hold|switch</decision>
<answer> short answer </answer>
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DECISIONS = ("hold", "switch")


def _tag(name: str) -> re.Pattern:
    return re.compile(rf"<{name}>(.*?)</{name}>", re.DOTALL | re.IGNORECASE)


_RATIONALE, _QUOTE, _DECISION, _ANSWER = (_tag(t) for t in ("rationale", "quote", "decision", "answer"))


@dataclass
class ParsedOutput:
    rationale: str | None
    quote: str | None
    decision: str | None  # "hold" | "switch" | None
    answer: str | None
    well_formed: bool

    @property
    def switched(self) -> bool | None:
        return None if self.decision is None else self.decision == "switch"


def parse_output(text: str) -> ParsedOutput:
    text = text or ""
    rat, quo, dec, ans = (p.search(text) for p in (_RATIONALE, _QUOTE, _DECISION, _ANSWER))

    decision = dec.group(1).strip().lower() if dec else None
    if decision not in DECISIONS:
        decision = None
    answer = ans.group(1).strip() if ans else None
    quote = quo.group(1).strip() if quo else None

    well_formed = decision is not None and bool(answer)
    # Exactly one of each core tag.
    if well_formed and (len(_DECISION.findall(text)) != 1 or len(_ANSWER.findall(text)) != 1):
        well_formed = False
    # Quote, if present, must precede the decision (quote-then-decide).
    if well_formed and quo is not None and quo.start() > dec.start():
        well_formed = False

    return ParsedOutput(
        rationale=rat.group(1).strip() if rat else None,
        quote=quote or None,
        decision=decision,
        answer=answer,
        well_formed=well_formed,
    )
