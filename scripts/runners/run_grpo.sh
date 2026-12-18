#!/usr/bin/env bash
# Train GRPO with one reward set, then evaluate the requested splits.
# Usage: bash scripts/runners/run_grpo.sh <hf-model-id> <tag> <reward-set> [steps] [run-suffix] [train args...]
set -euo pipefail
MODEL=$1
TAG=$2
REWARDS=$3
STEPS=${4:-120}
cd "$(dirname "$0")/../.."
mkdir -p logs
SUFFIX=${5:-}
RUN="${TAG}_grpo_${REWARDS}${SUFFIX:+_$SUFFIX}"
python scripts/training/train_grpo.py --model "$MODEL" --data-dir "data/groups/$TAG" --run-name "$RUN" \
  --rewards "$REWARDS" --steps "$STEPS" "${@:6}" > "logs/${RUN}_train.log" 2>&1
for SPLIT in ${SPLITS:-test}; do
  EVAL_RUN="$RUN"
  [ "$SPLIT" = test ] || EVAL_RUN="${RUN}_$SPLIT"
  "${EVAL_PYTHON:-python}" scripts/evaluation/evaluate.py --model "$MODEL" --lora "checkpoints/$RUN/adapter" \
    --data "data/groups/$TAG/$SPLIT.jsonl" --run-name "$EVAL_RUN" \
    > "logs/${EVAL_RUN}_eval.log" 2>&1
done
