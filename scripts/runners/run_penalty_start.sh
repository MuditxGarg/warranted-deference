#!/usr/bin/env bash
# D-045: GRPO arms from the fixed EXP-037 format-only start.
# Usage: bash scripts/runners/run_penalty_start.sh PREFIX START_ADAPTER_DIR
# Builds the D-043 data, checks it and the start against configs/d045_start.sha256, then trains and scores.
set -euo pipefail
cd "$(dirname "$0")/../.."
PREFIX=${1:?prefix}
START_SRC=${2:?start adapter directory}
ROOT="tmp/format_start/$PREFIX"
DATA="$ROOT/data"
MODEL=Qwen/Qwen2.5-1.5B-Instruct
REVISION=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
CONFIG=configs/format_start_1.5b.json
ARMS=${ARMS:-wdo_q0 wdo outcome}
export PYTHONUNBUFFERED=1

[ -s "$DATA/train.jsonl" ] || bash scripts/runners/run_format_start.sh prepare "$PREFIX"
mkdir -p "$ROOT/start"
cp -n "$START_SRC"/* "$ROOT/start/"
(cd "$ROOT" && sha256sum -c --quiet "$OLDPWD/configs/d045_start.sha256")
START="$ROOT/start"
mkdir -p "$ROOT/logs" "$ROOT/done"
exec 9> "$ROOT/run.lock"
flock -n 9 || { echo "another process is using this study prefix" >&2; exit 1; }
python scripts/analysis/check_format_start.py --root "$ROOT" --revision "$REVISION"

stage() {
  local name=$1 files=$2
  shift 2
  local artifacts
  IFS='|' read -r -a artifacts <<< "$files"
  if ! python scripts/analysis/check_format_start.py --stage "$ROOT/done/$name"; then
    echo "Running $name"
    "$@" > "$ROOT/logs/$name.log" 2>&1
    python scripts/analysis/check_format_start.py --stage "$ROOT/done/$name" --artifacts "${artifacts[@]}" --command "$@"
  fi
}

evaluate() {
  local run=$1 split=$2
  local dest="$ROOT/eval/${run}_$split"
  stage "${run}_${split}_eval" "$dest/generations.jsonl|$dest/metrics.json|$dest/report.md" \
    python scripts/evaluation/evaluate.py --model "$MODEL" --revision "$REVISION" \
    --lora "checkpoints/$run/adapter" --data "$DATA/$split.jsonl" \
    --run-name "${run}_$split" --output-root "$ROOT/eval" --batch-size 128
}

for seed in 0 1 2; do
  for arm in $ARMS; do
    run="${PREFIX}_${arm}_s$seed"
    echo "Training $run"
    python scripts/training/train_grpo.py --config "$CONFIG" --data-dir "$DATA" --run-name "$run" \
      --init-adapter "$START" --seed "$seed" --rewards "$arm" \
      --log-rollouts --resume >> "$ROOT/logs/${run}_train.log" 2>&1
    for split in val test hard; do
      evaluate "$run" "$split"
      stage "${run}_${split}_answers" "$ROOT/eval/${run}_$split/answer_metrics.json" \
        python scripts/analysis/score_evidence_pairs.py "$DATA/$split.jsonl" \
        "$ROOT/eval/${run}_$split/generations.jsonl" --all-rows
    done
    stage "${run}_samples" "$ROOT/eval/$run/samples/hard.jsonl" \
      python scripts/analysis/sample_switch_rate.py --model "$MODEL" --revision "$REVISION" \
      --lora "checkpoints/$run/adapter" --data "$DATA/hard.jsonl" --questions 400 --k 32 \
      --batch-size 128 --save-outputs --out-dir "$ROOT/eval/$run/samples"
  done
done
echo "Study complete: $ROOT"
