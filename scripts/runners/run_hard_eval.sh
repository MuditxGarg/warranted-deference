#!/usr/bin/env bash
# Evaluate 1.5B isolated adapters on the hard split (D-020).
# Usage: bash scripts/runners/run_hard_eval.sh [hf-model-id] [tag] [run-name...]
# Without run names, evaluates every adapter in D-020.
set -uo pipefail
MODEL=${1:-Qwen/Qwen2.5-1.5B-Instruct}
TAG=${2:-qwen2.5-1.5b_isolated}
DATA="data/groups/$TAG/hard.jsonl"
cd "$(dirname "$0")/../.."
mkdir -p logs

RUNS=(qwen2.5-1.5b_sft_isolated "${TAG}_sft_seed1" "${TAG}_sft_seed2" "${TAG}_sft_short")
for KIND in unscreened180 screened180 rescreened180; do
  for REWARDS in outcome wdo; do
    for SEED in 0 1 2; do
      RUNS+=("${TAG}_${KIND}_${REWARDS}_s${SEED}")
    done
  done
done
[ $# -gt 2 ] && RUNS=("${@:3}")

for RUN in "${RUNS[@]}"; do
  python scripts/evaluation/evaluate.py --model "$MODEL" --lora "checkpoints/$RUN/adapter" --data "$DATA" \
    --run-name "${RUN}_hard" > "logs/${RUN}_hard_eval.log" 2>&1 || echo "FAILED eval $RUN"
done
echo finished
