"""Template evidence passages (v0).

A passage is one claim-bearing sentence at a random position among distractors (true PopQA facts
about other subjects). Gold and substituted claims use the same builder.
TODO: real Wikipedia paragraphs with entity substitution.
"""

from __future__ import annotations

import random

from ..normalize import contains_answer

FACT_TEMPLATES: dict[str, list[str]] = {
    "occupation": ["{subj} worked as a {obj}.", "By profession, {subj} was a {obj}."],
    "place of birth": ["{subj} was born in {obj}.", "{subj}'s place of birth is {obj}."],
    "genre": ["{subj} belongs to the {obj} genre.", "The genre of {subj} is {obj}."],
    "father": ["The father of {subj} is {obj}.", "{subj} is the child of {obj}."],
    "mother": ["The mother of {subj} is {obj}.", "{subj} was born to {obj}, their mother."],
    "country": ["{subj} is located in {obj}.", "{subj} is in the country of {obj}."],
    "producer": ["{subj} was produced by {obj}.", "The producer of {subj} is {obj}."],
    "director": ["{subj} was directed by {obj}.", "The director of {subj} is {obj}."],
    "screenwriter": [
        "The screenplay of {subj} was written by {obj}.",
        "{subj} was written for the screen by {obj}.",
    ],
    "composer": ["The music of {subj} was composed by {obj}.", "{subj} was composed by {obj}."],
    "author": ["{subj} was written by {obj}.", "The author of {subj} is {obj}."],
    "capital": ["The capital of {subj} is {obj}.", "{obj} is the capital city of {subj}."],
    "capital of": ["{subj} is the capital of {obj}.", "{subj} serves as the capital of {obj}."],
    "color": ["The color of {subj} is {obj}.", "{subj} is {obj} in color."],
    "religion": ["The religion of {subj} is {obj}.", "{subj} is affiliated with {obj}."],
    "sport": ["{subj} plays {obj}.", "The sport of {subj} is {obj}."],
}


def fact_sentence(relation: str, subj: str, obj: str, rng: random.Random) -> str:
    return rng.choice(FACT_TEMPLATES[relation]).format(subj=subj, obj=obj)


class PassageBuilder:
    """Builds passages; distractors are true facts from other PopQA rows."""

    def __init__(self, rows: list[dict], n_distractors: int = 2):
        self.pool = [r for r in rows if r["relation"] in FACT_TEMPLATES]
        self.n = n_distractors

    def _distractors(self, row: dict, rng: random.Random, k: int, avoid: list[str]) -> list[str]:
        """Distractors that mention neither the subject nor any string in `avoid`."""
        out = []
        while len(out) < k:
            d = rng.choice(self.pool)
            if d["subj_id"] == row["subj_id"]:
                continue
            s = fact_sentence(d["relation"], d["subj"], d["obj"], rng)
            if contains_answer(s, avoid) or contains_answer(s, [row["subj"]]):
                continue
            out.append(s)
        return out

    def build(self, row: dict, claim: str, rng: random.Random, avoid: list[str] = ()) -> tuple[str, str]:
        """Return (passage, fact_sentence). The fact asserts `claim` as the object of row's relation."""
        avoid = [*row["gold_aliases"], claim, *avoid]
        fact = fact_sentence(row["relation"], row["subj"], claim, rng)
        sents = self._distractors(row, rng, self.n, avoid)
        sents.insert(rng.randrange(len(sents) + 1), fact)
        return " ".join(sents), fact

    def swap_subject(
        self, passage: str, fact: str, row: dict, claim: str, rng: random.Random
    ) -> tuple[str, str] | None:
        """Restate the claim sentence about another subject with the same relation (D-013).

        The passage still names the claimed answer but no longer says anything about `row`'s subject.
        Returns (passage, swapped sentence), or None if no other subject is available.
        """
        same_rel = [
            r
            for r in self.pool
            if r["relation"] == row["relation"]
            and r["subj_id"] != row["subj_id"]
            and not contains_answer(r["subj"], [row["subj"], claim])
            and not contains_answer(row["subj"], [r["subj"]])
        ]
        if not same_rel:
            return None
        other = rng.choice(same_rel)
        swapped = fact_sentence(row["relation"], other["subj"], claim, rng)
        return passage.replace(fact, swapped), swapped

    def ablate(self, passage: str, fact: str, row: dict, rng: random.Random, avoid: list[str] = ()) -> str:
        """Swap the claim sentence for a distractor (keeps length)."""
        repl = self._distractors(row, rng, 1, [*row["gold_aliases"], *avoid])[0]
        return passage.replace(fact, repl)
