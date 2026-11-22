#!/usr/bin/env bash
# GRPO with one reward set, then evaluation on the test split.
# Usage: bash scripts/run_grpo.sh <hf-model-id> <tag> <reward-set> [steps] [run-suffix] [train args...]
set -euo pipefail
MODEL=$1
TAG=$2
REWARDS=$3
STEPS=${4:-120}
cd "$(dirname "$0")/.."
mkdir -p logs
SUFFIX=${5:-}
RUN="${TAG}_grpo_${REWARDS}${SUFFIX:+_$SUFFIX}"
python scripts/train_grpo.py --model "$MODEL" --data-dir "data/groups/$TAG" --run-name "$RUN" \
  --rewards "$REWARDS" --steps "$STEPS" "${@:6}" > "logs/${RUN}_train.log" 2>&1
python scripts/evaluate.py --model "$MODEL" --lora "checkpoints/$RUN/adapter" \
  --data "data/groups/$TAG/test.jsonl" --run-name "$RUN" > "logs/${RUN}_eval.log" 2>&1
tail -1 "logs/${RUN}_eval.log"
