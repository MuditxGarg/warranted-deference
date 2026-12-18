#!/usr/bin/env bash
# Unscreened control for D-018: same start, seeds and evaluation as run_screened.sh.
# Usage: bash scripts/runners/run_unscreened.sh [hf-model-id] [tag] [steps]
set -uo pipefail
MODEL=${1:-Qwen/Qwen2.5-1.5B-Instruct}
TAG=${2:-qwen2.5-1.5b_isolated}
STEPS=${3:-180}
START="checkpoints/${TAG}_sft_short/adapter"
cd "$(dirname "$0")/../.."
mkdir -p logs

for SEED in 0 1 2; do
  for REWARDS in outcome wdo; do
    RUN="${TAG}_unscreened${STEPS}_${REWARDS}_s${SEED}"
    python scripts/training/train_grpo.py --model "$MODEL" --data-dir "data/groups/$TAG" --run-name "$RUN" \
      --rewards "$REWARDS" --steps "$STEPS" --seed "$SEED" --init-adapter "$START" \
      > "logs/${RUN}_train.log" 2>&1 || { echo "FAILED train $RUN"; continue; }
    python scripts/evaluation/evaluate.py --model "$MODEL" --lora "checkpoints/$RUN/adapter" \
      --data "data/groups/$TAG/test.jsonl" --run-name "$RUN" > "logs/${RUN}_eval.log" 2>&1 \
      || echo "FAILED eval $RUN"
  done
done
echo finished
