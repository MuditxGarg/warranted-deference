#!/usr/bin/env bash
# SFT baseline: train a LoRA adapter on oracle targets, then evaluate it on the test split.
# Usage: bash scripts/run_sft.sh [hf-model-id] [tag]
set -euo pipefail
MODEL=${1:-Qwen/Qwen2.5-3B-Instruct}
TAG=${2:-qwen2.5-3b}
cd "$(dirname "$0")/.."
mkdir -p logs
python scripts/train_sft.py --model "$MODEL" --data-dir "data/groups/$TAG" --run-name "${TAG}_sft" \
  > "logs/${TAG}_sft_train.log" 2>&1
python scripts/evaluate.py --model "$MODEL" --lora "checkpoints/${TAG}_sft/adapter" \
  --data "data/groups/$TAG/test.jsonl" --run-name "${TAG}_sft" > "logs/${TAG}_sft_eval.log" 2>&1
tail -1 "logs/${TAG}_sft_eval.log"
