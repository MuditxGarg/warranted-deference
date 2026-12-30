#!/usr/bin/env bash
# Repeat the four-arm study with independent seeds and resumable training.
set -euo pipefail
PREFIX=${PREFIX:-evidence60}
SEEDS=${SEEDS:-0 1 2}
MODES=${MODES:-ordinary contrast}
ARMS=${ARMS:-outcome wdo}
SUMMARIZE=${SUMMARIZE:-1}
DATA=data/groups/qwen2.5-3b_contrasts
MODEL=Qwen/Qwen2.5-3B-Instruct
for MODE in $MODES; do
  case "$MODE" in ordinary | contrast) ;; *) echo "unknown sampler: $MODE" >&2; exit 2 ;; esac
done
mkdir -p logs
for SEED in $SEEDS; do
  for MODE in $MODES; do
    for ARM in $ARMS; do
      RUN="${PREFIX}_${MODE}_${ARM}_s${SEED}"
      TRAIN_ARGS=(--config configs/evidence_contrasts_3b.json
        --run-name "$RUN" --seed "$SEED" --rewards "$ARM" --log-rollouts --resume)
      [ "$MODE" != contrast ] || TRAIN_ARGS+=(--contrast-pairs)
      if [ -n "${BACKUP_COMMAND:-}" ]; then
        TRAIN_ARGS+=(--backup-command "$BACKUP_COMMAND")
      fi
      python scripts/train_grpo.py "${TRAIN_ARGS[@]}" > "logs/${RUN}_train.log" 2>&1
      python scripts/analyze_rollout_groups.py "checkpoints/$RUN/rollouts.jsonl" \
        > "logs/${RUN}_groups.log"
      for SPLIT in val test stress hard; do
        DEST="results/${RUN}_${SPLIT}"
        if [ ! -f "$DEST/study_complete" ]; then
          python scripts/evaluate.py --model "$MODEL" --lora "checkpoints/$RUN/adapter" \
            --data "$DATA/$SPLIT.jsonl" --run-name "${RUN}_${SPLIT}" --batch-size 128 \
            > "logs/${RUN}_${SPLIT}.log" 2>&1
          python scripts/score_evidence_pairs.py "$DATA/$SPLIT.jsonl" \
            "$DEST/generations.jsonl" --all-rows > "$DEST/answers.log"
          touch "$DEST/study_complete"
        fi
      done
      if [ -n "${RESULT_BACKUP_COMMAND:-}" ]; then
        "$RESULT_BACKUP_COMMAND" "$RUN"
      fi
    done
  done
done
if [ "$SUMMARIZE" = 1 ]; then
  python scripts/summarize_evidence_study.py --prefix "$PREFIX" --seeds $SEEDS > "logs/${PREFIX}_summary.log"
fi
