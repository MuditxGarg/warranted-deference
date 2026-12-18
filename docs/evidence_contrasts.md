# Evidence contrast sampling for GRPO

Emphasize existing supported corrections and subject-swapped controls during GRPO training by
sampling them in pairs under identical source wording. The four-arm study compares ordinary/contrast
sampling with outcome-only/WDO rewards.

## Data

Use model-specific, split-isolated groups and the matching short-SFT adapter. Both sampling modes
exclude ambiguous training rows. Contrast sampling replaces half the four-row blocks with
supported/swapped pairs through two training sources. Total hold/switch counts match within seed.
The supported and swapped passages have separate invariance groups. Tool and agent sources are
reserved for evaluation.

Build model-specific inputs with `bash scripts/runners/run_popqa_data.sh <model> <tag>`, or
unpack separately obtained historical archives as described in `data/README.md`. Use the existing
`build_groups.py --isolate-distractors`, `build_stress_test.py` and `build_hard_test.py` scripts
to prepare any missing splits. The starting adapter must be available at the configuration's
`init_adapter` path.

```bash
python scripts/data/build_evidence_contrasts.py --data-dir data/groups/qwen2.5-3b_isolated \
  --out-dir data/groups/qwen2.5-3b_contrasts
```

## Train

```bash
python scripts/training/train_grpo.py --config configs/evidence_contrasts_3b.json \
  --run-name evidence60_contrast_wdo_s1 --seed 1 --rewards wdo --contrast-pairs --log-rollouts
```

Run seeds 0–2 for each combination. Omit `--contrast-pairs` for ordinary sampling and select
`--rewards outcome` for outcome-only. The resolved settings, row order and adapters are saved
under `checkpoints/<run>/`. Detailed logging saves completions and reward components without
changing the objective. 

## Evaluate

Reuse the original test/stress/hard files. The builder saves
the original validation rows and fixed `paired_val.jsonl` in the generated directory.

```bash
python scripts/evaluation/evaluate.py --model Qwen/Qwen2.5-3B-Instruct \
  --lora checkpoints/evidence60_contrast_wdo_s1/adapter \
  --data data/groups/qwen2.5-3b_isolated/hard.jsonl \
  --run-name evidence60_contrast_wdo_s1_hard --batch-size 128
python scripts/analysis/score_evidence_pairs.py data/groups/qwen2.5-3b_isolated/hard.jsonl \
  results/evidence60_contrast_wdo_s1_hard/generations.jsonl --all-rows
```

Repeat evaluation and answer scoring for `test`, `stress` and `hard` for all twelve adapters.
Use `--all-rows` for original splits; omit it for paired-validation inputs. Reports save
answer retention, correction and hard paired success alongside the existing decision metrics.

## Analyse

```bash
python scripts/analysis/analyze_rollout_groups.py checkpoints/evidence60_contrast_wdo_s1/rollouts.jsonl
python scripts/analysis/summarize_evidence_study.py --results-dir results
```

Use `bash scripts/runners/run_evidence_study.sh` to run all four arms. Set `SEEDS="0 1 2 3 4 5 6 7"`
and a fresh `PREFIX` for an eight-seed replication. The runner evaluates every adapter on
validation/test/stress/hard and resumes saved trainer checkpoints. Keep code and frozen inputs
unchanged when resuming. Optional backup commands run after saved checkpoints and completed runs.

The study summary defaults to the twelve `evidence60_<mode>_<reward>_s<seed>_<split>` directories.
For another model, provide its groups, matching starting adapter and model ID. The supplied
configuration describes the 3B study. Pass `--prefix` and `--seeds` to summarize another replication.

## Outputs

- `data/groups/<tag>/`: filtered training rows, paired validation inputs and data audit.
- `checkpoints/<run>/`: adapter, resolved settings, sampled row IDs and optional rollout records.
- `results/<run>_<split>/`: generations, harness metrics and answer metrics.
- `results/evidence_study.json`: per-run scores and paired-seed sampling effects.

Results for [#33](https://github.com/MuditxGarg/warranted-deference/issues/33) are recorded in
[EXP-036](experiments/EXP-036_evidence_contrasts.md) and its
[eight-seed extension](experiments/EXP-036-1_evidence_contrasts.md).

## Reward ablations

Reuse the same configuration and starting adapter to isolate the evidence and invariance terms:

```bash
PREFIX=evidence60_h100 SEEDS="0 1 2 3 4 5 6 7" \
  MODES=contrast ARMS="no_inv no_ev" SUMMARIZE=0 \
  bash scripts/runners/run_evidence_study.sh
```

`MODES` and `ARMS` select existing sampler/reward presets. `SUMMARIZE=0` skips the
ordinary/contrast summary, which requires both samplers. Per-run evaluation and rollout
diagnostics are still saved. Pair the new runs with the original H100 controls by seed.
Results are recorded in [EXP-040](experiments/EXP-040_contrast_reward_ablations.md).

## Completed extensions

[EXP-036-1](experiments/EXP-036-1_evidence_contrasts.md) repeats the four-arm sampling comparison
with eight fresh H100 seeds. [EXP-040](experiments/EXP-040_contrast_reward_ablations.md) adds
`no_inv` and `no_ev` using the same runner and frozen inputs. Select those presets with
`MODES=contrast ARMS="no_inv no_ev"`; preserve the matched control outputs for comparison.
[EXP-041](experiments/EXP-041_no_ev_replication.md) evaluates fresh A100 seeds, and
[EXP-042](experiments/EXP-042_a100_seed6_check.md) checks one original seed on A100.
Report each hardware/seed study separately. Per-run configurations and saved rollouts support
behavioral and wrong-tie analysis; the experiment reports record the observed results.
