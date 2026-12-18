#!/usr/bin/env bash
# Screened GRPO (D-018): outcome-only and WDO over three seeds, at each step count.
# Usage: [SEEDS="0 1 2"] bash scripts/runners/run_screened.sh [hf-model-id] [tag] [latest-start-HHMM|none] [steps...]
set -uo pipefail
MODEL=${1:-Qwen/Qwen2.5-1.5B-Instruct}
TAG=${2:-qwen2.5-1.5b_isolated}
LATEST=${3:-0700}
shift $(($# < 3 ? $# : 3))
STEP_COUNTS=("$@")
[ ${#STEP_COUNTS[@]} -gt 0 ] || STEP_COUNTS=(90 180)
START=${INIT_ADAPTER:-checkpoints/${TAG}_sft_short/adapter}
SCREEN=${SCREEN_FILE:-data/samples/${TAG}_short_screen.json}
cd "$(dirname "$0")/../.."
for INPUT in "$START/adapter_config.json" "$START/adapter_model.safetensors" "$SCREEN" \
  "data/groups/$TAG/train.jsonl" "data/groups/$TAG/test.jsonl"; do
  [ -s "$INPUT" ] || { echo "missing input: $INPUT" >&2; exit 1; }
done
EVAL_ARGS=()
[ -z "${EVAL_BATCH_SIZE:-}" ] || EVAL_ARGS=(--batch-size "$EVAL_BATCH_SIZE")
mkdir -p logs

# Runs cross midnight, so only the early-morning window counts as past the limit.
past_limit() {
  [ "$LATEST" = none ] && return 1
  local now
  now=$(date +%H%M)
  [ "$((10#$now))" -ge "$((10#$LATEST))" ] && [ "$((10#$now))" -lt 1200 ]
}

for STEPS in "${STEP_COUNTS[@]}"; do
  for SEED in ${SEEDS:-0 1 2}; do
    for REWARDS in outcome wdo; do
      if past_limit; then
        echo "stopped before ${REWARDS} s${SEED} at ${STEPS} steps: time limit"
        exit 0
      fi
      RUN="${TAG}_screened${STEPS}_${REWARDS}_s${SEED}"
      python scripts/training/train_grpo.py --model "$MODEL" --data-dir "data/groups/$TAG" --run-name "$RUN" \
        --rewards "$REWARDS" --steps "$STEPS" --seed "$SEED" --init-adapter "$START" --screen "$SCREEN" \
        > "logs/${RUN}_train.log" 2>&1 || { echo "FAILED train $RUN"; continue; }
      python scripts/evaluation/evaluate.py --model "$MODEL" --lora "checkpoints/$RUN/adapter" \
        --data "data/groups/$TAG/test.jsonl" --run-name "$RUN" "${EVAL_ARGS[@]}" > "logs/${RUN}_eval.log" 2>&1 \
        || echo "FAILED eval $RUN"
    done
  done
done
echo finished
