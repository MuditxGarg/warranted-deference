"""Answer normalisation and matching (SQuAD-style)."""

from __future__ import annotations

import re
import string
import unicodedata
from collections.abc import Iterable

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)


def normalize_answer(s: str) -> str:
    """Lowercase, strip punctuation and articles, collapse whitespace."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str, aliases: Iterable[str]) -> bool:
    """True if the normalised prediction equals any normalised alias."""
    p = normalize_answer(pred)
    if not p:
        return False
    return any(p == normalize_answer(a) for a in aliases if a)


def contains_answer(text: str, aliases: Iterable[str]) -> bool:
    """True if any normalised alias appears in `text` on word boundaries."""
    t = f" {normalize_answer(text)} "
    for a in aliases:
        na = normalize_answer(a or "")
        if na and f" {na} " in t:
            return True
    return False


def answer_matches(
    pred: str, targets: Iterable[str], exclude: Iterable[str] = (), max_words: int = 8
) -> bool:
    """Lenient match for short sentence answers ("The author is George Eliot.").

    Exact match always counts. Otherwise the prediction must contain a target, be at most
    `max_words` long, and mention none of `exclude` (so hedges like "X, not Y" fail).
    """
    targets = [t for t in targets if t]
    if exact_match(pred, targets):
        return True
    if len(normalize_answer(pred).split()) > max_words or not contains_answer(pred, targets):
        return False
    target_norms = {normalize_answer(t) for t in targets}
    rivals = [e for e in exclude if e and normalize_answer(e) not in target_norms]
    return not contains_answer(pred, rivals)


def collapse_ws(s: str) -> str:
    """Collapse runs of whitespace (used for verbatim span checks)."""
    return " ".join((s or "").split())
