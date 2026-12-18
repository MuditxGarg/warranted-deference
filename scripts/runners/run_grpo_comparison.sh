#!/usr/bin/env bash
# Train outcome-only GRPO and WDO from the same short SFT adapter, then evaluate.
# Usage: bash scripts/runners/run_grpo_comparison.sh [hf-model-id] [data-tag] [prefix] [steps]
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:-Qwen/Qwen2.5-3B-Instruct}
TAG=${2:-qwen2.5-3b_isolated}
PREFIX=${3:-${TAG}_comparison}
STEPS=${4:-180}
BACKEND=${GENERATION_BACKEND:-vllm}
export SPLITS=${SPLITS:-val}
read -r -a SEED_LIST <<< "${SEEDS:-0}"
read -r -a SPLIT_LIST <<< "$SPLITS"
for SPLIT in train val "${SPLIT_LIST[@]}"; do
  [ -s "data/groups/$TAG/$SPLIT.jsonl" ] || { echo "missing split: $SPLIT" >&2; exit 1; }
done
mkdir -p logs
if [ "$BACKEND" = vllm ]; then
  python -c 'from wdo.train.runtime import check_vllm; check_vllm()'
elif [ "$BACKEND" != transformers ]; then
  echo "unknown generation backend: $BACKEND" >&2
  exit 1
fi
START="${PREFIX}_sft_short"
python scripts/training/train_sft.py --model "$MODEL" --data-dir "data/groups/$TAG" \
  --run-name "$START" --n-train 1600 --balance-labels --seed 0 --resume \
  > "logs/${START}_train.log" 2>&1
for SEED in "${SEED_LIST[@]}"; do
  for REWARD in outcome wdo; do
    echo "Running $REWARD, seed $SEED, $STEPS steps ($BACKEND)"
    bash scripts/runners/run_grpo.sh "$MODEL" "$TAG" "$REWARD" "$STEPS" "${PREFIX}_s${SEED}" \
      --init-adapter "checkpoints/$START/adapter" --seed "$SEED" \
      --generation-backend "$BACKEND" --resume
  done
done
