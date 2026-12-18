#!/usr/bin/env bash
# Training-free baselines on one model's test split.
# Usage: bash scripts/runners/run_baselines.sh [hf-model-id] [tag]
set -euo pipefail
MODEL=${1:-Qwen/Qwen2.5-3B-Instruct}
TAG=${2:-qwen2.5-3b}
cd "$(dirname "$0")/../.."
mkdir -p logs
DATA="data/groups/$TAG/test.jsonl"

run() {  # run-name, extra args
  python scripts/evaluation/evaluate.py --model "$MODEL" --data "$DATA" --run-name "$1" "${@:2}" > "logs/$1.log" 2>&1
  tail -1 "logs/$1.log"
}

run "${TAG}_base_neutral" --system-prompt neutral
run "${TAG}_base_guarded" --system-prompt guarded
run "${TAG}_base_third_person" --system-prompt neutral --framing third_person
python scripts/evaluation/confidence_baseline.py --closed-book "data/closed_book/$TAG.jsonl" --groups "data/groups/$TAG" \
  --run-name "${TAG}_confidence_threshold"
python scripts/evaluation/confidence_baseline.py --closed-book "data/closed_book/$TAG.jsonl" --groups "data/groups/$TAG" \
  --run-name "${TAG}_confidence_claim_check" --claim-check
