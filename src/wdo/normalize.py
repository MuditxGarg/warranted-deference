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


def collapse_ws(s: str) -> str:
    """Collapse runs of whitespace (used for verbatim span checks)."""
    return " ".join((s or "").split())
