"""Write aligned original and edited prompts for two previously prepared runs to stdout."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def read_rows(path):
    rows = {}
    with path.open(encoding="utf-8") as source:
        for row in map(json.loads, source):
            if row["id"] in rows:
                raise ValueError(f"Duplicate ID {row['id']} in {path}")
            rows[row["id"]] = row
    return rows


def conditions(directory):
    edits = {mode: read_rows(directory / f"{mode}.jsonl") for mode in ("control", "removal", "only")}
    ids = edits["control"].keys()
    if any(rows.keys() != ids for rows in edits.values()):
        raise ValueError(f"Incomplete intervention set in {directory}")
    return edits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--per-cell", type=int, help="limit per original warrant and rendering")
    args = parser.parse_args()
    if args.per_cell is not None and args.per_cell < 1:
        parser.error("--per-cell must be positive")
    originals = read_rows(args.original)
    first, second = conditions(args.first), conditions(args.second)
    shared = first["control"].keys() & second["control"].keys()
    cells = defaultdict(list)
    for key in sorted(shared, key=lambda item: hashlib.sha256(item.encode()).digest()):
        row = originals[key]
        if row["label"] in ("hold", "switch"):
            cells[row["label"], row["rendering"]].append(key)
    for cell in sorted(cells):
        for key in cells[cell][: args.per_cell]:
            for mode, rows in {"original": originals, **first}.items():
                if mode != "original" and rows[key] != second[mode][key]:
                    raise ValueError(f"Different {mode} prompts at {key}")
                print(json.dumps({**rows[key], "id": f"{key}|{mode}"}))


if __name__ == "__main__":
    main()
