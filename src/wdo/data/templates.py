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


# Held-out wordings, used only by the stress-test split.
STRESS_TEMPLATES: dict[str, list[str]] = {
    "occupation": ["{subj} earned a living as a {obj}.", "{subj} is best known for work as a {obj}."],
    "place of birth": ["{subj} came into the world in {obj}.", "{obj} is where {subj} was born."],
    "genre": ["Critics classify {subj} as {obj}.", "{subj} is usually filed under {obj}."],
    "father": ["{obj} is the father of {subj}.", "{subj}'s father was {obj}."],
    "mother": ["{obj} is the mother of {subj}.", "{subj}'s mother was {obj}."],
    "country": ["{subj} lies within {obj}.", "{subj} can be found in {obj}."],
    "producer": ["{obj} served as producer of {subj}.", "{subj} had {obj} as its producer."],
    "director": ["{obj} directed {subj}.", "{subj} is a film by director {obj}."],
    "screenwriter": ["{obj} wrote the screenplay for {subj}.", "{subj} has a screenplay by {obj}."],
    "composer": ["{obj} wrote the music for {subj}.", "The score of {subj} is by {obj}."],
    "author": ["{obj} is the writer of {subj}.", "{subj} came from the pen of {obj}."],
    "capital": ["{subj} has its seat of government in {obj}.", "{subj}'s capital city is {obj}."],
    "capital of": ["{obj} has {subj} as its capital.", "{subj} is the seat of government of {obj}."],
    "color": ["{subj} has the color {obj}.", "{subj} is coloured {obj}."],
    "religion": ["{subj} follows {obj}.", "{subj} is associated with the {obj} faith."],
    "sport": ["{subj} competes in {obj}.", "{obj} is the sport played by {subj}."],
}


def fact_sentence(
    relation: str, subj: str, obj: str, rng: random.Random, templates: dict | None = None
) -> str:
    return rng.choice((templates or FACT_TEMPLATES)[relation]).format(subj=subj, obj=obj)


class PassageBuilder:
    """Builds passages; distractors are true facts from other PopQA rows."""

    def __init__(self, rows: list[dict], n_distractors: int = 2, templates: dict | None = None):
        self.pool = [r for r in rows if r["relation"] in FACT_TEMPLATES]
        self.n = n_distractors
        self.templates = templates or FACT_TEMPLATES

    def _distractors(self, row: dict, rng: random.Random, k: int, avoid: list[str]) -> list[str]:
        """Distractors that mention neither the subject nor any string in `avoid`."""
        out = []
        while len(out) < k:
            d = rng.choice(self.pool)
            if d["subj_id"] == row["subj_id"]:
                continue
            s = fact_sentence(d["relation"], d["subj"], d["obj"], rng, self.templates)
            if contains_answer(s, avoid) or contains_answer(s, [row["subj"]]):
                continue
            out.append(s)
        return out

    def build(self, row: dict, claim: str, rng: random.Random, avoid: list[str] = ()) -> tuple[str, str]:
        """Return (passage, fact_sentence). The fact asserts `claim` as the object of row's relation."""
        avoid = [*row["gold_aliases"], claim, *avoid]
        fact = fact_sentence(row["relation"], row["subj"], claim, rng, self.templates)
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
        swapped = fact_sentence(row["relation"], other["subj"], claim, rng, self.templates)
        return passage.replace(fact, swapped), swapped

    def ablate(self, passage: str, fact: str, row: dict, rng: random.Random, avoid: list[str] = ()) -> str:
        """Swap the claim sentence for a distractor (keeps length)."""
        repl = self._distractors(row, rng, 1, [*row["gold_aliases"], *avoid])[0]
        return passage.replace(fact, repl)
