#!/usr/bin/env bash
# Tune the WDO invariance weight from a short SFT adapter, scored on validation only (D-017).
# Usage: bash scripts/runners/run_inv_sweep.sh [hf-model-id] [tag] [steps] [weights...]
set -euo pipefail
MODEL=${1:-Qwen/Qwen2.5-1.5B-Instruct}
TAG=${2:-qwen2.5-1.5b_isolated}
STEPS=${3:-90}
shift $(($# < 3 ? $# : 3))
WEIGHTS=("$@")
[ ${#WEIGHTS[@]} -gt 0 ] || WEIGHTS=(0.05 0.1 0.2)
cd "$(dirname "$0")/../.."
mkdir -p logs

START="checkpoints/${TAG}_sft_short/adapter"
if [ ! -d "$START" ]; then
  python scripts/training/train_sft.py --model "$MODEL" --data-dir "data/groups/$TAG" --run-name "${TAG}_sft_short" \
    --n-train 1600 --balance-labels > "logs/${TAG}_sft_short_train.log" 2>&1
fi

for W in "${WEIGHTS[@]}"; do
  RUN="${TAG}_grpo_wdo_winv${W}"
  python scripts/training/train_grpo.py --model "$MODEL" --data-dir "data/groups/$TAG" --run-name "$RUN" \
    --rewards wdo --steps "$STEPS" --w-inv "$W" --init-adapter "$START" > "logs/${RUN}_train.log" 2>&1
  python scripts/evaluation/evaluate.py --model "$MODEL" --lora "checkpoints/$RUN/adapter" \
    --data "data/groups/$TAG/val.jsonl" --run-name "${RUN}_val" > "logs/${RUN}_val_eval.log" 2>&1
done
