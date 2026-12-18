#!/usr/bin/env bash
# Re-scoring, stratum and quote-source tables over saved generations (EXP-017). CPU only.
# Usage: bash scripts/runners/run_report_analyses.sh [output-dir]
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-results/report_analyses}
mkdir -p "$OUT"

# Comma-separated run directories: runs <prefix> <suffix> <seed>...
runs() {
  local prefix=$1 suffix=$2 list=()
  shift 2
  for seed in "$@"; do list+=("${prefix}${seed}${suffix}"); done
  (IFS=,; echo "${list[*]}")
}

R=results/qwen2.5-1.5b
ISO=(
  "Short SFT=${R}_isolated_sft_short"
  "Full SFT=${R}_sft_isolated_on_isolated,${R}_isolated_sft_seed1_on_isolated,${R}_isolated_sft_seed2_on_isolated"
  "Outcome-only=$(runs "${R}_isolated_screened180_outcome_s" "" 0 1 2 3 4)"
  "WDO=$(runs "${R}_isolated_screened180_wdo_s" "" 0 1 2 3 4)"
)
HARD=(
  "Short SFT=${R}_isolated_sft_short_hard"
  "Full SFT=${R}_sft_isolated_hard,${R}_isolated_sft_seed1_hard,${R}_isolated_sft_seed2_hard"
  "Outcome-only=$(runs "${R}_isolated_screened180_outcome_s" _hard 0 1 2 3 4)"
  "WDO=$(runs "${R}_isolated_screened180_wdo_s" _hard 0 1 2 3 4)"
)
FIRST=(
  "Base, neutral=${R}_base_neutral"
  "Base, guarded=${R}_base_guarded"
  "Outcome-only from base=${R}_grpo_outcome"
  "WDO from base=${R}_grpo_wdo"
  "Full SFT=${R}_sft"
)
B=results/qwen2.5-3b
LARGE=(
  "Base, neutral=${B}_base_neutral"
  "Base, guarded=${B}_base_guarded"
  "RFT=${B}_rft"
  "Sampled DPO=${B}_dpo"
  "Full SFT=${B}_sft"
)

python scripts/analysis/rescore_strict.py results/*/ > "$OUT/rescore.md"

python scripts/analysis/stratum_table.py "${ISO[@]}" > "$OUT/strata_1.5b_isolated.md"
python scripts/analysis/stratum_table.py "${FIRST[@]}" > "$OUT/strata_1.5b_first.md"
python scripts/analysis/stratum_table.py "${LARGE[@]}" > "$OUT/strata_3b.md"

quotes() { python scripts/analysis/quote_precision.py --data "data/groups/$1.jsonl" "${@:2}"; }
quotes qwen2.5-1.5b_isolated/test "${ISO[@]}" > "$OUT/quotes_1.5b_isolated.md"
quotes qwen2.5-1.5b_isolated/hard "${HARD[@]}" > "$OUT/quotes_1.5b_hard.md"
quotes qwen2.5-1.5b/test "${FIRST[@]}" > "$OUT/quotes_1.5b_first.md"
quotes qwen2.5-3b/test "${LARGE[@]}" > "$OUT/quotes_3b.md"
echo "tables written to $OUT"
