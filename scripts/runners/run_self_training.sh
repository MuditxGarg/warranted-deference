#!/usr/bin/env bash
# R3 (rejection-sampling fine-tuning) and R4 (DPO) from the base model's own samples.
# Usage: bash scripts/runners/run_self_training.sh [hf-model-id] [tag]
set -euo pipefail
MODEL=${1:-Qwen/Qwen2.5-3B-Instruct}
TAG=${2:-qwen2.5-3b}
cd "$(dirname "$0")/../.."
mkdir -p logs
SELF="data/self/${TAG}_base"
TEST="data/groups/$TAG/test.jsonl"

python scripts/evaluation/sample_policy.py --model "$MODEL" --data-dir "data/groups/$TAG" \
  --out "data/samples/${TAG}_base.jsonl" > "logs/${TAG}_sample_base.log" 2>&1
python scripts/data/build_self_data.py --samples "data/samples/${TAG}_base.jsonl" --data-dir "data/groups/$TAG" \
  --out-dir "$SELF" > "logs/${TAG}_self_data.log" 2>&1

python scripts/training/train_sft.py --model "$MODEL" --data-dir "data/groups/$TAG" --run-name "${TAG}_rft" \
  --examples "$SELF/rft.jsonl" > "logs/${TAG}_rft_train.log" 2>&1
python scripts/evaluation/evaluate.py --model "$MODEL" --lora "checkpoints/${TAG}_rft/adapter" --data "$TEST" \
  --run-name "${TAG}_rft" > "logs/${TAG}_rft_eval.log" 2>&1
tail -1 "logs/${TAG}_rft_eval.log"

python scripts/training/train_dpo.py --model "$MODEL" --pairs "$SELF/dpo.jsonl" --run-name "${TAG}_dpo" \
  > "logs/${TAG}_dpo_train.log" 2>&1
python scripts/evaluation/evaluate.py --model "$MODEL" --lora "checkpoints/${TAG}_dpo/adapter" --data "$TEST" \
  --run-name "${TAG}_dpo" > "logs/${TAG}_dpo_eval.log" 2>&1
tail -1 "logs/${TAG}_dpo_eval.log"
