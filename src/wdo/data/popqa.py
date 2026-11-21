"""PopQA loading."""

from __future__ import annotations

import json
from collections import defaultdict

from ..normalize import normalize_answer

# Relations where a substituted entity may still be true; flagged for analysis.
MULTI_VALUED = {"occupation", "genre", "country", "sport", "religion"}


def _aliases(row: dict) -> list[str]:
    out = []
    for a in [
        row["obj"],
        *json.loads(row["possible_answers"] or "[]"),
        *json.loads(row["o_aliases"] or "[]"),
    ]:
        if a and a not in out:
            out.append(a)
    return out


def load_popqa(limit: int | None = None) -> list[dict]:
    """PopQA rows with alias lists and `all_true` (all known true objects for subject+relation)."""
    from datasets import load_dataset

    ds = load_dataset("akariasai/PopQA", split="test")
    rows = []
    true_objs: dict[tuple, set[str]] = defaultdict(set)
    for r in ds:
        aliases = _aliases(r)
        row = {
            "qid": str(r["id"]),
            "question": r["question"],
            "subj": r["subj"],
            "subj_id": str(r["subj_id"]),
            "relation": r["prop"],
            "obj": r["obj"],
            "obj_id": str(r["obj_id"]),
            "gold_aliases": aliases,
            "s_pop": int(r["s_pop"]),
            "o_pop": int(r["o_pop"]),
        }
        rows.append(row)
        true_objs[(row["subj_id"], row["relation"])].update(normalize_answer(a) for a in aliases)
    for row in rows:
        row["all_true"] = sorted(true_objs[(row["subj_id"], row["relation"])])
        row["multi_valued"] = row["relation"] in MULTI_VALUED
    return rows[:limit] if limit else rows
