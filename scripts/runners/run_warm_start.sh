#!/usr/bin/env bash
# Warm-start GRPO: outcome-only and WDO, from a short SFT and from the full SFT adapter.
# Usage: bash scripts/runners/run_warm_start.sh [hf-model-id] [tag] [steps]
set -euo pipefail
MODEL=${1:-Qwen/Qwen2.5-1.5B-Instruct}
TAG=${2:-qwen2.5-1.5b}
STEPS=${3:-90}
cd "$(dirname "$0")/../.."
mkdir -p logs

python scripts/training/train_sft.py --model "$MODEL" --data-dir "data/groups/$TAG" --run-name "${TAG}_sft_short" \
  --n-train 1600 --balance-labels > "logs/${TAG}_sft_short_train.log" 2>&1

for START in sft_short sft; do
  for REWARDS in outcome wdo; do
    bash scripts/runners/run_grpo.sh "$MODEL" "$TAG" "$REWARDS" "$STEPS" "from_$START" \
      --init-adapter "checkpoints/${TAG}_$START/adapter"
  done
done
