#!/usr/bin/env bash
# Prepare, verify and run the controlled format-only SFT pilot.
# Usage: bash scripts/runners/run_format_start.sh prepare|smoke|run [prefix]
set -euo pipefail
cd "$(dirname "$0")/../.."
PHASE=${1:?use prepare, smoke or run}
PREFIX=${2:-format60}
ROOT="tmp/format_start/$PREFIX"
DATA="$ROOT/data"
MODEL=Qwen/Qwen2.5-1.5B-Instruct
REVISION=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
SOURCE="$ROOT/groups"
CONFIG=configs/format_start_1.5b.json
# GRPO starts and reward arms; D-044 uses STARTS=format ARMS="wdo_q0 wdo outcome".
STARTS=${STARTS:-oracle format}
ARMS=${ARMS:-outcome wdo}
# SFT attempts; D-044 adds a 300-update attempt after a failed 200-update recovery.
SFT_ATTEMPTS=${SFT_ATTEMPTS:-100 200}
mkdir -p "$ROOT/logs" "$ROOT/done"
exec 9> "$ROOT/run.lock"
flock -n 9 || { echo "another process is using this study prefix" >&2; exit 1; }
export PYTHONUNBUFFERED=1

if [ "$PHASE" = prepare ]; then
  python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(sys.argv[1], revision=sys.argv[2])' "$MODEL" "$REVISION"
  if [ ! -s data/closed_book/qwen2.5-1.5b.jsonl ]; then
    tar -xzf data/archives/qwen2.5-1.5b.tar.gz -C data closed_book/qwen2.5-1.5b.jsonl
  fi
  python scripts/data/build_groups.py --closed-book data/closed_book/qwen2.5-1.5b.jsonl \
    --out-dir "$SOURCE" --isolate-distractors
  python scripts/data/build_hard_test.py --groups "$SOURCE/test.jsonl" --out "$SOURCE/hard.jsonl"
  python scripts/data/build_warm_start_data.py --data-dir "$SOURCE" --out-dir "$DATA"
  exit 0
fi
if [ "$PHASE" != smoke ] && [ "$PHASE" != run ]; then
  echo "use prepare, smoke or run" >&2
  exit 1
fi
python scripts/analysis/check_format_start.py --root "$ROOT" --revision "$REVISION"
if [ "$PHASE" = run ] && [ ! -f "$ROOT/done/gpu_verified" ]; then
  echo "run the smoke phase before the full study" >&2
  exit 1
fi

stage() {
  local name=$1 files=$2
  shift 2
  local artifacts
  IFS='|' read -r -a artifacts <<< "$files"
  local command="$ROOT/done/$name.command"
  printf '%s\n' "$@" > "$ROOT/current.command"
  if [ -f "$command" ] && ! cmp -s "$command" "$ROOT/current.command"; then
    echo "changed command for $name; use a new prefix" >&2
    exit 1
  fi
  cp "$ROOT/current.command" "$command"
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

# Base generations supply filler content only. No output is selected for correctness.
for split in sft_rows val; do
  dest="$ROOT/eval/base_$split"
  stage "base_$split" "$dest/generations.jsonl|$dest/metrics.json|$dest/report.md" \
    python scripts/evaluation/evaluate.py --model "$MODEL" --revision "$REVISION" \
    --data "$DATA/$split.jsonl" --run-name "base_$split" --output-root "$ROOT/eval" --batch-size 128
done
stage build_targets "$DATA/format_train.jsonl|$DATA/format_val.jsonl|$DATA/mask_preview.json|$DATA/format_sources.json" \
  python scripts/data/build_warm_start_data.py --data-dir "$SOURCE" --out-dir "$DATA" \
  --base-train "$ROOT/eval/base_sft_rows/generations.jsonl" --base-val "$ROOT/eval/base_val/generations.jsonl"

train_start() {
  local start=$1 steps=$2 run=$3
  local extra=()
  if [ "$start" = format ]; then
    extra=(--structural-loss --eval-examples "$DATA/format_val.jsonl")
  fi
  # Trainers validate completed adapters and resume checkpoints on every invocation.
  python scripts/training/train_sft.py --model "$MODEL" --revision "$REVISION" --data-dir "$DATA" \
    --examples "$DATA/${start}_train.jsonl" "${extra[@]}" --run-name "$run" \
    --n-train 1600 --balance-labels --max-steps "$steps" --seed 0 --save-steps 20 --resume \
    >> "$ROOT/logs/${run}_train.log" 2>&1
}

if [ "$PHASE" = smoke ]; then
  for start in oracle format; do
    run="${PREFIX}_smoke_${start}_sft"
    train_start "$start" 2 "$run"
    python scripts/analysis/check_format_start.py --verify-run "checkpoints/$run"
  done
  run="${PREFIX}_smoke_grpo"
  python scripts/training/train_grpo.py --config "$CONFIG" --data-dir "$DATA" --run-name "$run" \
    --init-adapter "checkpoints/${PREFIX}_smoke_format_sft/adapter" --steps 2 --rewards wdo \
    --log-rollouts --resume >> "$ROOT/logs/${run}_train.log" 2>&1
  python scripts/analysis/check_format_start.py --verify-run "checkpoints/$run" \
    --init-adapter "checkpoints/${PREFIX}_smoke_format_sft/adapter"
  evaluate "$run" probe
  stage smoke_samples "$ROOT/smoke_samples/probe.jsonl" \
    python scripts/analysis/sample_switch_rate.py --model "$MODEL" --revision "$REVISION" \
    --lora "checkpoints/$run/adapter" --data "$DATA/probe.jsonl" --questions 4 --k 8 \
    --max-tokens 192 --batch-size 128 --save-outputs --out-dir "$ROOT/smoke_samples"
  stage smoke_entropy "$ROOT/smoke_samples/entropy.json" \
    python scripts/analysis/measure_probe_entropy.py --model "$MODEL" --revision "$REVISION" \
    --lora "checkpoints/$run/adapter" --samples "$ROOT/smoke_samples/probe.jsonl"
  touch "$ROOT/done/gpu_verified"
  exit 0
fi

# A longer attempt always trains both starts from the base with a fresh shared schedule.
extend=()
[ "$SFT_ATTEMPTS" = "100 200" ] || extend=(--extend)
for steps in $SFT_ATTEMPTS; do
  for start in oracle format; do
    run="${PREFIX}_${start}_sft$steps"
    train_start "$start" "$steps" "$run"
    evaluate "$run" val
  done
  python scripts/analysis/check_format_start.py --select-starts --root "$ROOT" --prefix "$PREFIX" --sft-steps "$steps" \
    "${extend[@]}"
  status=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$ROOT/warm_start_selection.json")
  if [ "$status" = selected ]; then
    break
  fi
  if [ "$status" = format_failed ] && [ "$steps" = 200 ] && [ "$SFT_ATTEMPTS" = "100 200 300" ]; then
    continue
  fi
  if [ "$status" = format_failed ]; then
    echo "Both 100- and 200-update attempts are saved; format-only validation remains below 95%."
    echo "GRPO has not started. Review $ROOT/warm_start_selection.json."
    exit 0
  fi
done

warm_start() {
  python -c 'import json,sys; print(json.load(open(sys.argv[1]))["warm_starts"][sys.argv[2]])' \
    "$ROOT/warm_start_selection.json" "$1"
}

for start in oracle format; do
  warm=$(warm_start "$start")
  for split in val test hard; do evaluate "$warm" "$split"; done
  stage "${warm}_probe" "$ROOT/probes/$start/probe.jsonl" \
    python scripts/analysis/sample_switch_rate.py --model "$MODEL" --revision "$REVISION" \
    --lora "checkpoints/$warm/adapter" --data "$DATA/probe.jsonl" --questions 128 --k 8 \
    --max-tokens 192 --batch-size 128 --save-outputs --out-dir "$ROOT/probes/$start"
  stage "${warm}_entropy" "$ROOT/probes/$start/entropy.json" \
    python scripts/analysis/measure_probe_entropy.py --model "$MODEL" --revision "$REVISION" \
    --lora "checkpoints/$warm/adapter" --samples "$ROOT/probes/$start/probe.jsonl"
done

for seed in 0 1 2; do
  for start in $STARTS; do
    for arm in $ARMS; do
      run="${PREFIX}_${start}_${arm}_s$seed"
      echo "Training $run"
      python scripts/training/train_grpo.py --config "$CONFIG" --data-dir "$DATA" --run-name "$run" \
        --init-adapter "checkpoints/$(warm_start "$start")/adapter" --seed "$seed" --rewards "$arm" \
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
done
if [ "$STARTS" = "oracle format" ] && [ "$ARMS" = "outcome wdo" ]; then
  python scripts/analysis/score_format_start.py --root "$ROOT" --prefix "$PREFIX" > "$ROOT/summary.log"
fi
echo "Study complete: $ROOT/summary.json"
