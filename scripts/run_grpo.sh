#!/usr/bin/env bash
# GRPO with one reward set, then evaluation on the test split.
# Usage: bash scripts/run_grpo.sh <hf-model-id> <tag> <reward-set> [steps]
set -euo pipefail
MODEL=$1
TAG=$2
REWARDS=$3
STEPS=${4:-120}
cd "$(dirname "$0")/.."
mkdir -p logs
RUN="${TAG}_grpo_${REWARDS}"
python scripts/train_grpo.py --model "$MODEL" --data-dir "data/groups/$TAG" --run-name "$RUN" \
  --rewards "$REWARDS" --steps "$STEPS" > "logs/${RUN}_train.log" 2>&1
python scripts/evaluate.py --model "$MODEL" --lora "checkpoints/$RUN/adapter" \
  --data "data/groups/$TAG/test.jsonl" --run-name "$RUN" > "logs/${RUN}_eval.log" 2>&1
tail -1 "logs/${RUN}_eval.log"
