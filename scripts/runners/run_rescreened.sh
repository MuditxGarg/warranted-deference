#!/usr/bin/env bash
# GRPO with re-screening during training (D-019): outcome-only and WDO over three seeds.
# Usage: bash scripts/runners/run_rescreened.sh [hf-model-id] [tag] [steps] [every] [pool]
set -uo pipefail
MODEL=${1:-Qwen/Qwen2.5-1.5B-Instruct}
TAG=${2:-qwen2.5-1.5b_isolated}
STEPS=${3:-180}
EVERY=${4:-30}
POOL=${5:-2000}
START="checkpoints/${TAG}_sft_short/adapter"
SCREEN="data/samples/${TAG}_short_screen.json"
cd "$(dirname "$0")/../.."
mkdir -p logs

for SEED in 0 1 2; do
  for REWARDS in outcome wdo; do
    RUN="${TAG}_rescreened${STEPS}_${REWARDS}_s${SEED}"
    python scripts/training/train_grpo.py --model "$MODEL" --data-dir "data/groups/$TAG" --run-name "$RUN" \
      --rewards "$REWARDS" --steps "$STEPS" --seed "$SEED" --init-adapter "$START" --screen "$SCREEN" \
      --rescreen-every "$EVERY" --rescreen-pool "$POOL" \
      > "logs/${RUN}_train.log" 2>&1 || { echo "FAILED train $RUN"; continue; }
    python scripts/evaluation/evaluate.py --model "$MODEL" --lora "checkpoints/$RUN/adapter" \
      --data "data/groups/$TAG/test.jsonl" --run-name "$RUN" > "logs/${RUN}_eval.log" 2>&1 \
      || echo "FAILED eval $RUN"
  done
done
echo finished
