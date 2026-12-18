#!/usr/bin/env bash
# Closed-book sampling + matched-group build for one model.
# Usage: bash scripts/runners/run_popqa_data.sh [hf-model-id] [tag]
set -euo pipefail
MODEL=${1:-Qwen/Qwen2.5-3B-Instruct}
TAG=${2:-qwen2.5-3b}
cd "$(dirname "$0")/../.."
mkdir -p data/closed_book data/groups logs
python scripts/data/sample_closed_book.py --model "$MODEL" --out "data/closed_book/$TAG.jsonl" > "logs/closed_book_$TAG.log" 2>&1
tail -2 "logs/closed_book_$TAG.log"
python scripts/data/build_groups.py --closed-book "data/closed_book/$TAG.jsonl" --out-dir "data/groups/$TAG" > /dev/null 2>&1
python - "$TAG" <<'EOF'
import json, sys
s = json.load(open(f"data/groups/{sys.argv[1]}/stats.json"))
print("skipped:", s["skipped"])
for k, v in s["splits"].items():
    print(k, v["groups"], "rows", v["rows"], v["type_x_stratum"])
EOF
