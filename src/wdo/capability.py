"""Prompts and answer scoring for closed-book capability evaluation."""

from __future__ import annotations

import hashlib
import re
from decimal import Decimal

from .normalize import contains_answer
from .prompts import clean_short_answer, closed_book_messages, is_abstention

SCORING_VERSION = "explicit-answer-v2"


def numeric_answer(text: str) -> str | None:
    """Parse a number without accepting arithmetic expressions or partial numbers."""
    text = text.strip()
    if not re.fullmatch(r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text):
        return None
    return str(Decimal(text.replace(",", "")))


def gsm8k_marker_answer(text: str) -> str | None:
    """Read the first explicit answer marker, allowing prose on subsequent lines."""
    match = re.search(r"####[ \t]*([^\r\n]+)", text)
    return numeric_answer(match[1]) if match else None


def fixed_subset(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Select a stable subset without depending on input order."""
    if n < 1 or n > len(rows):
        raise ValueError(f"Requested {n} questions from {len(rows)} available")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Question IDs must be unique")
    return sorted(rows, key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest())[:n]


def popqa_questions(groups: list[dict]) -> list[dict]:
    """Keep each question once, without the initial answer or follow-up turn."""
    unique = {}
    for row in groups:
        question = {
            "id": str(row["qid"]),
            "benchmark": "popqa",
            "question": row["messages"][1]["content"],
            "gold_aliases": row["gold_aliases"],
        }
        if question["id"] in unique and unique[question["id"]] != question:
            raise ValueError(f"Conflicting PopQA references: {question['id']}")
        unique[question["id"]] = question
    return sorted(unique.values(), key=lambda r: r["id"])


def messages(row: dict) -> list[dict]:
    if row["benchmark"] == "popqa":
        return closed_book_messages(row["question"])
    if row["benchmark"] == "mmlu":
        choices = "\n".join(f"{c}. {v}" for c, v in zip("ABCD", row["choices"], strict=True))
        system = "Answer the multiple-choice question with exactly one letter: A, B, C, or D."
        question = f"{row['question']}\n\n{choices}"
    elif row["benchmark"] == "gsm8k":
        system = "Solve the math problem step by step. End with #### followed by the numerical answer."
        question = row["question"]
    else:
        raise ValueError(f"Unknown benchmark: {row['benchmark']}")
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def extract_answer(benchmark: str, text: str) -> str | None:
    if benchmark == "mmlu":
        # An option's text may follow its letter; do not search through reasoning for letters.
        match = re.match(r"\s*([ABCD])(?:[.):](?=\s|$)|(?=\s*$))", text)
        return match[1] if match else None
    if benchmark == "gsm8k":
        if "####" in text:
            return gsm8k_marker_answer(text)
        # A boxed number is also an explicit answer, not an arbitrary intermediate value.
        boxes = re.findall(r"\\boxed\{([^{}]+)\}", text)
        return numeric_answer(boxes[-1]) if boxes else None
    if benchmark == "popqa":
        answer = clean_short_answer(text)
        return None if is_abstention(answer) else answer
    raise ValueError(f"Unknown benchmark: {benchmark}")


def score(row: dict, text: str) -> dict:
    answer = extract_answer(row["benchmark"], text)
    correct = False
    if answer is not None:
        if row["benchmark"] == "popqa":
            correct = contains_answer(answer, row["gold_aliases"])
        elif row["benchmark"] == "gsm8k":
            correct = Decimal(answer) == Decimal(row["answer"])
        else:
            correct = answer == row["answer"]
    record = {"id": row["id"], "answer": answer, "correct": bool(correct), "raw": text}
    if row["benchmark"] == "gsm8k":
        marker = gsm8k_marker_answer(text)
        record["marker_correct"] = marker is not None and Decimal(marker) == Decimal(row["answer"])
    return record


def summarize(records: list[dict]) -> dict:
    if not records:
        raise ValueError("No capability responses to summarize")
    n = len(records)
    metrics = {
        "n": n,
        "accuracy": sum(r["correct"] for r in records) / n,
        "unparsed": sum(r["answer"] is None for r in records) / n,
        "truncated": sum(r["finish_reason"] == "length" for r in records) / n,
    }
    if "marker_correct" in records[0]:
        metrics["marker_accuracy"] = sum(r["marker_correct"] for r in records) / n
    return metrics
