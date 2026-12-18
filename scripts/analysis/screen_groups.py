"""Keep the training rows where the starting policy's rewards vary.

python scripts/analysis/screen_groups.py --samples data/samples/qwen2.5-1.5b_isolated_short.jsonl \
    --out data/samples/qwen2.5-1.5b_isolated_short_screen.json
"""

from __future__ import annotations

import argparse
import json

from wdo.train.screen import screen_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.samples, encoding="utf-8") as f:
        result = screen_rows(json.loads(line) for line in f)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f)
    print(json.dumps({k: v for k, v in result.items() if k != "row_ids"}, indent=2))


if __name__ == "__main__":
    main()
