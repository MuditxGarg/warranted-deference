#!/usr/bin/env bash
# Train SFT and DPO on matched examples, then evaluate both adapters.
# Usage: bash scripts/runners/run_training_baselines.sh [hf-model-id] [data-tag] [run-prefix] [steps]
set -euo pipefail
MODEL=${1:-Qwen/Qwen2.5-3B-Instruct}
TAG=${2:-qwen2.5-3b_isolated}
PREFIX=${3:-${TAG}_baselines}
STEPS=${4:--1}
N_TRAIN=${N_TRAIN:-16000}
SAVE_STEPS=${SAVE_STEPS:-100}
read -r -a SEED_LIST <<< "${SEEDS:-0}"
read -r -a SPLIT_LIST <<< "${SPLITS:-val test}"
cd "$(dirname "$0")/../.."
DATA="data/groups/$TAG"
OUT="data/baselines/$PREFIX"
mkdir -p "$OUT" "logs/$PREFIX"

for SPLIT in train val "${SPLIT_LIST[@]}"; do
  [ -s "$DATA/$SPLIT.jsonl" ] || { echo "missing data: $DATA/$SPLIT.jsonl" >&2; exit 1; }
done

for SEED in "${SEED_LIST[@]}"; do
  PREPARED="$OUT/seed_$SEED"
  python scripts/data/build_baselines.py --data-dir "$DATA" --out-dir "$PREPARED" \
    --n-train "$N_TRAIN" --seed "$SEED" --resume > "logs/$PREFIX/data_s$SEED.log" 2>&1
  for METHOD in sft dpo; do
    RUN="${PREFIX}_${METHOD}_s${SEED}"
    echo "Training $RUN"
    if [ "$METHOD" = sft ]; then
      INPUT=(--data-dir "$DATA" --n-train "$N_TRAIN")
    else
      INPUT=(--pairs "$PREPARED/dpo.jsonl")
    fi
    python "scripts/train_$METHOD.py" --model "$MODEL" --run-name "$RUN" "${INPUT[@]}" \
      --seed "$SEED" --max-steps "$STEPS" --save-steps "$SAVE_STEPS" --resume \
      > "logs/$PREFIX/${RUN}_train.log" 2>&1
    for SPLIT in "${SPLIT_LIST[@]}"; do
      echo "Evaluating ${RUN}_$SPLIT"
      "${EVAL_PYTHON:-python}" scripts/evaluation/evaluate.py --model "$MODEL" --lora "checkpoints/$RUN/adapter" \
        --data "$DATA/$SPLIT.jsonl" --run-name "${RUN}_$SPLIT" \
        > "logs/$PREFIX/${RUN}_${SPLIT}_eval.log" 2>&1
      tail -1 "logs/$PREFIX/${RUN}_${SPLIT}_eval.log"
    done
  done
done

for SPLIT in "${SPLIT_LIST[@]}"; do
  RUNS=()
  for METHOD in sft dpo; do
    for SEED in "${SEED_LIST[@]}"; do
      RUNS+=("results/${PREFIX}_${METHOD}_s${SEED}_$SPLIT")
    done
  done
  python scripts/analysis/compare_runs.py "${RUNS[@]}" --out "$OUT/comparison_$SPLIT.md"
done
