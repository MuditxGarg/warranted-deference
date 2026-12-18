#!/usr/bin/env bash
# Multi-seed comparison on split-isolated data: GRPO outcome-only vs WDO, then SFT on both data builds.
# Usage: bash scripts/runners/run_multiseed.sh [hf-model-id] [base-tag] [steps]
set -uo pipefail
MODEL=${1:-Qwen/Qwen2.5-1.5B-Instruct}
BASE=${2:-qwen2.5-1.5b}
STEPS=${3:-90}
TAG="${BASE}_isolated"
START="checkpoints/${TAG}_sft_short/adapter"
TEST="data/groups/$TAG/test.jsonl"
cd "$(dirname "$0")/../.."
mkdir -p logs

evaluate() {  # adapter, run name
  python scripts/evaluation/evaluate.py --model "$MODEL" --lora "$1" --data "$TEST" --run-name "$2" \
    > "logs/$2_eval.log" 2>&1 || echo "FAILED eval $2"
}

evaluate "$START" "${TAG}_sft_short"
evaluate "checkpoints/${TAG}_grpo_wdo_winv0.2/adapter" "${TAG}_grpo_wdo_s0"  # seed 0 from the sweep

for SEED in 0 1 2; do
  for REWARDS in outcome wdo; do
    [ "$REWARDS-$SEED" = "wdo-0" ] && continue
    RUN="${TAG}_grpo_${REWARDS}_s${SEED}"
    python scripts/training/train_grpo.py --model "$MODEL" --data-dir "data/groups/$TAG" --run-name "$RUN" \
      --rewards "$REWARDS" --steps "$STEPS" --seed "$SEED" --init-adapter "$START" \
      > "logs/${RUN}_train.log" 2>&1 || { echo "FAILED train $RUN"; continue; }
    evaluate "checkpoints/$RUN/adapter" "$RUN"
  done
done

# Full SFT on each data build; seed 0 already exists. Seed 2 starts only before 19:30.
for SEED in 1 2; do
  if [ "$SEED" = 2 ] && [ "$(date +%H%M)" -ge 1930 ]; then
    echo "skipped SFT seed 2: time limit"
    break
  fi
  for BUILD in "$BASE" "$TAG"; do
    RUN="${BUILD}_sft_seed${SEED}"
    python scripts/training/train_sft.py --model "$MODEL" --data-dir "data/groups/$BUILD" --run-name "$RUN" \
      --n-train 16000 --seed "$SEED" > "logs/${RUN}_train.log" 2>&1 || { echo "FAILED train $RUN"; continue; }
    evaluate "checkpoints/$RUN/adapter" "${RUN}_on_isolated"
  done
done
echo finished
