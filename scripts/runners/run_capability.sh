#!/usr/bin/env bash
# Evaluate a base model and adapters listed in a two-column TSV (name, adapter path).
# Usage: bash scripts/runners/run_capability.sh MODEL CHECKPOINTS PREFIX [DATA]
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?Provide the base-model ID}
CHECKPOINTS=${2:?Provide a checkpoint TSV}
PREFIX=${3:?Provide a unique result prefix}
DATA=${4:-tmp/capability/data}
OUTPUT=${OUTPUT:-tmp/capability/results}
PYTHON=${EVAL_PYTHON:-python}
LOGS="tmp/capability/logs/$PREFIX"
mkdir -p "$LOGS"

RUNS=()
ADAPTERS=()
while IFS=$'\t' read -r NAME ADAPTER; do
  [[ -z "$NAME" || "$NAME" = \#* ]] && continue
  [[ -n "$ADAPTER" && " ${RUNS[*]:-} " != *" $NAME "* ]] || {
    echo "Missing adapter or duplicate run name: $NAME" >&2; exit 1;
  }
  if [ "$ADAPTER" != none ]; then
    [ -s "$ADAPTER/adapter_config.json" ] && compgen -G "$ADAPTER/*.safetensors" > /dev/null || {
      echo "Missing adapter: $ADAPTER" >&2; exit 1;
    }
  fi
  RUNS+=("$NAME")
  ADAPTERS+=("$ADAPTER")
done < "$CHECKPOINTS"
[ "${ADAPTERS[0]:-}" = none ] || { echo "List the base model first, with adapter none" >&2; exit 1; }
for BENCHMARK in mmlu gsm8k popqa; do
  [ -s "$DATA/$BENCHMARK.jsonl" ] || { echo "Missing $DATA/$BENCHMARK.jsonl" >&2; exit 1; }
done

RESULTS=()
for INDEX in "${!RUNS[@]}"; do
  RUN="${PREFIX}_${RUNS[$INDEX]}"
  ARGS=(--model "$MODEL" --data-dir "$DATA" --output-dir "$OUTPUT" --run-name "$RUN")
  [ "${ADAPTERS[$INDEX]}" = none ] || ARGS+=(--lora "${ADAPTERS[$INDEX]}")
  echo "Evaluating $RUN"
  "$PYTHON" scripts/evaluation/evaluate_capability.py "${ARGS[@]}" > "$LOGS/$RUN.log" 2>&1
  RESULTS+=("$OUTPUT/$RUN")
done
"$PYTHON" scripts/analysis/compare_capability.py "${RESULTS[@]}" --out "$OUTPUT/${PREFIX}_comparison.md"
