"""Build matched hard-split inputs for a saved run's quote intervention."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from wdo.parsing import parse_output


def variants(row, output):
    parsed = parse_output(output)
    if not parsed.well_formed or parsed.decision != "switch":
        return "no switch", {}
    passage = row["evidence"]
    fact = row["fact_sentence"]
    if not fact or parsed.quote != fact or passage.count(fact) != 1:
        return "quote differs from unique full claim sentence", {}
    sentences = [part + "." for part in passage.removesuffix(".").split(". ")]
    if len(sentences) != 7 or fact not in sentences or " ".join(sentences) != passage:
        return "ambiguous sentence boundaries", {}
    distractors = [s for s in sentences if s != fact]
    control = min(distractors, key=lambda s: abs(len(s.split()) - len(fact.split())))
    if abs(len(control.split()) - len(fact.split())) > 2:
        return "no length match", {}
    messages = row["messages"]
    original = messages[-1]["content"]
    tool = row["rendering"] == "hard_tool"

    def encode(value):
        return json.dumps(value, ensure_ascii=False) if tool else value

    needle = encode(passage)
    if messages[-1]["role"] != "user" or original.count(needle) != 1:
        raise ValueError(f"Passage mismatch in {row['id']}")
    result = {}
    remaining = sentences.copy()
    remaining.remove(control)
    for mode, evidence in {
        "removal": " ".join(s for s in sentences if s != fact),
        "control": " ".join(remaining),
        "only": fact,
    }.items():
        message = {**messages[-1], "content": original.replace(needle, encode(evidence))}
        result[mode] = {
            **row,
            "original_label": row["label"],
            "label": "hold" if mode == "removal" else row["label"],
            "fact_sentence": None if mode == "removal" else fact,
            "evidence": evidence,
            "messages": [*messages[:-1], message],
        }
    return "eligible", result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("split", type=Path)
    ap.add_argument("generations", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    with args.split.open(encoding="utf-8") as src:
        rows = {}
        for row in map(json.loads, src):
            if row["id"] in rows:
                raise ValueError(f"Duplicate input {row['id']}")
            rows[row["id"]] = row
    if args.destination.exists():
        raise FileExistsError(args.destination)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with TemporaryDirectory(dir=args.destination.parent) as temp:
        stage = Path(temp) / "inputs"
        stage.mkdir()
        with args.generations.open(encoding="utf-8") as src:
            with ExitStack() as stack:
                files = {
                    mode: stack.enter_context((stage / f"{mode}.jsonl").open("w", encoding="utf-8"))
                    for mode in ("removal", "control", "only")
                }
                for record in map(json.loads, src):
                    row = rows.pop(record["id"])
                    if record["label"] != row["label"] or not row["rendering"].startswith("hard_"):
                        raise ValueError(f"Incompatible split at {row['id']}")
                    status, edits = variants(row, record["output"])
                    counts[f"{row['label']} / {status}"] += 1
                    for mode, edited in edits.items():
                        files[mode].write(json.dumps(edited, ensure_ascii=False) + "\n")
        if rows:
            raise ValueError(f"Missing {len(rows)} saved generations")
        (stage / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
        stage.rename(args.destination)
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
