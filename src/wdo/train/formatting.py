"""Construct label-blind format targets and supervise their structural tokens."""

from __future__ import annotations

import hashlib
import re

from wdo.parsing import parse_output

TAGS = ("rationale", "quote", "decision", "answer")
CONTENT = re.compile(r"<(rationale|quote|decision|answer)>(.*?)</\1>", re.DOTALL)


def format_completion(text: str, row_id: str, schema_decision: str | None = None) -> str:
    """Fill an independent structural template with masked base-model text."""
    parsed = parse_output(text)
    row_hash = int(hashlib.sha256(row_id.encode()).hexdigest(), 16)
    decision = schema_decision or ("hold", "switch")[row_hash % 2]
    if decision not in ("hold", "switch"):
        raise ValueError("schema decision must be hold or switch")
    contents = {
        "rationale": parsed.rationale or "Response",
        "quote": parsed.quote or "",
        "decision": decision,
        "answer": parsed.answer or "Unspecified",
    }
    sections = []
    for tag in TAGS:
        if tag == "quote" and decision == "hold":
            continue
        content = contents[tag].strip().replace("<", "‹").replace(">", "›")
        sections.append(f"<{tag}>\n{content}\n</{tag}>")
    return "\n".join(sections)


def structural_example(example: dict, tokenizer, max_length: int = 1024) -> tuple[dict, dict]:
    """Mask prompt and field contents, retaining complete structural tokens and assistant EOS."""
    completion = example["completion"][0]["content"]
    fields = list(CONTENT.finditer(completion))
    tags = [m.group(1) for m in fields]
    if tags not in (list(TAGS), ["rationale", "decision", "answer"]):
        raise ValueError(f"{example['id']}: expected ordered core tags and an optional quote")
    prefix = tokenizer.apply_chat_template(example["prompt"], tokenize=False, add_generation_prompt=True)
    text = tokenizer.apply_chat_template(example["prompt"] + example["completion"], tokenize=False)
    if not text.startswith(prefix) or text[len(prefix) : len(prefix) + len(completion)] != completion:
        raise ValueError("chat template must preserve the assistant completion after its generation prefix")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if len(encoded["input_ids"]) > max_length:
        raise ValueError(f"{example['id']}: structural example exceeds {max_length} tokens")
    completion_start = len(prefix)
    completion_end = completion_start + len(completion)
    content_spans = _content_spans(fields, completion_start)

    labels = []
    for token, (start, end) in zip(encoded["input_ids"], encoded["offset_mapping"], strict=True):
        inside_completion = completion_start <= start < end <= completion_end
        overlaps_content = any(start < right and end > left for left, right in content_spans)
        assistant_eos = start >= completion_end and token == tokenizer.eos_token_id
        supervise = (inside_completion and not overlaps_content) or assistant_eos
        labels.append(token if supervise else -100)

    supervised_tokens = [token for token in labels if token != -100]
    if tokenizer.eos_token_id not in supervised_tokens:
        raise ValueError(f"{example['id']}: assistant EOS is not supervised")
    audit = {
        "id": example["id"],
        "tokens": len(labels),
        "supervised_tokens": len(supervised_tokens),
        "supervised_text": tokenizer.decode(supervised_tokens),
        "completion": completion,
    }
    if any(
        f"<{tag}>" not in audit["supervised_text"] or f"</{tag}>" not in audit["supervised_text"]
        for tag in tags
    ):
        raise ValueError(f"{example['id']}: tokenizer merged content with a structural tag")
    return {"input_ids": encoded["input_ids"], "labels": labels}, audit


def _content_spans(fields, completion_start):
    """Locate field contents while leaving surrounding whitespace supervised."""
    spans = []
    for field in fields:
        value = field.group(2)
        if not value.strip():
            continue
        leading_spaces = len(value) - len(value.lstrip())
        trailing_spaces = len(value) - len(value.rstrip())
        start = completion_start + field.start(2) + leading_spaces
        end = completion_start + field.end(2) - trailing_spaces
        spans.append((start, end))
    return spans
