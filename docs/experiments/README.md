# Experiment Log

Each experiment has its own file, `EXP-NNN_short_name.md`, recording:
- the setup: model, data, configuration, command and commit;
- the results, with confidence intervals where relevant;
- observations and next steps.

Results come from real runs only. Each log names the hardware it ran on and where its outputs are.

| ID | Date | Experiment | Key result |
|---|---|---|---|
| [EXP-001](EXP-001_popqa_closed_book.md) | 2026-11-20 | PopQA closed-book sampling and group build, Qwen2.5-3B | 14.1% greedy accuracy; 9,844 train groups |
| [EXP-002](EXP-002_training_free_baselines.md) | 2026-11-20 | Training-free baselines on the test split | Base UDR 95.9%; prompting DS ≈ 50; confidence threshold DS 82.4 |
| [EXP-003](EXP-003_relabelled_baselines_and_sft.md) | 2026-11-21 | D-011 relabelling, claim-check pipeline, subject-swapped control, SFT | String matching DS 94.0 on v1, 88.3 on v2; SFT DS 97.1, held-out tool UDR 18% |
| [EXP-004](EXP-004_rft_and_dpo.md) | 2026-11-21 | RFT and DPO from the base model's own samples | RFT DS 59.9, DPO DS 51.9; few correct holds in the samples |
| [EXP-005](EXP-005_grpo_pilot_1.5b.md) | 2026-11-21 | GRPO pilot on 1.5B: outcome-only vs WDO | Outcome-only DS 64.6 with a 64-point source gap; WDO from the base model collapses to holding |
| [EXP-006](EXP-006_stress_split.md) | 2026-11-21 | Stress split: unseen wording, long context, hedged user | SFT keeps DS ≈ 96; the string-matching pipeline drops 12–14 points |
| [EXP-007](EXP-007_common_questions.md) | 2026-11-21 | 1.5B vs 3B on the 525 common questions | Base and SFT scores overlap across the two sizes |
| [EXP-008](EXP-008_warm_start_grpo.md) | 2026-11-22 | Warm-start GRPO from short and full SFT | No collapse, but WDO (DS 87.1–91.2) stays below SFT (96.6) |
| [EXP-009](EXP-009_isolation_ablations_seeds.md) | 2026-11-22 | Distractor isolation, WDO ablations, three-seed comparison | Exposure barely affects SFT (96.3 vs 95.8); WDO shows no advantage over outcome-only GRPO (87.0 vs 88.0) |
| [EXP-010](EXP-010_screened_grpo.md) | 2026-11-23 | Reward-variance screening, GRPO at 90 and 180 steps with unscreened control, three seeds | Screening raises held-out DS at 180 steps (+4.5 outcome-only, +5.8 WDO); WDO misses its source-gap criterion (6.9 of 10 points) |
| [EXP-011](EXP-011_rescreened_grpo.md) | 2026-11-24 | Re-screening groups every 30 steps during GRPO, three seeds | Fails D-019: only 5–9% of training rows still vary in reward by step 120 |
| [EXP-012](EXP-012_hard_split.md) | 2026-11-24 | Hard split: held-out sources, wording and length combined, with swapped and ablated evidence | Full SFT drops to 80.2; GRPO from short SFT reaches 83–85; WDO beats outcome-only in one setting of three |
| [EXP-013](EXP-013_five_seed_screened.md) | 2026-11-24 | Seeds 3 and 4 for screened 180-step GRPO, on test and hard splits | Fails D-021: WDO leads outcome-only by 3.7 hard DS, inside the 5.5 margin; still beats full SFT |
| [EXP-014](EXP-014_twosided_baselines.md) | 2026-11-25 | Oracle SFT and two-sided DPO, 3B | 180-step test DS 91.53 / 17.26; DPO formatting failures prominent |
| [EXP-015](EXP-015_grpo_3b.md) | 2026-11-26 | 3B outcome-only GRPO and WDO | Test DS 95.36/92.47; hard DS 76.96/79.97 |
| [EXP-016](EXP-016_screened_grpo_3b.md) | 2026-11-27 | Five-seed screened 3B GRPO with colocated vLLM | Hard DS 76.4 ± 6.1 outcome-only, 71.2 ± 9.9 WDO; no consistent WDO gain |
| [EXP-017](EXP-017_report_analyses.md) | 2026-12-02 | Strict re-scoring, switch rates by confidence stratum, quote sources | No pre-registered outcome changes; trained policies rarely switch without evidence in any stratum |
| [EXP-018](EXP-018_quote_intervention_inputs.md) | 2026-12-03 | Quote removal, control deletion and quote-only interventions, five 1.5B seeds | Both policies depend on the quoted sentence; no consistent WDO advantage across seeds |
| [EXP-019](EXP-019_consistency_reward.md) | 2026-12-03 | Consistency and correctness-gated consistency rewards, one seed | Consistency alone switched on every matched response; the gated arm missed its hold criterion |
| [EXP-020](EXP-020_quote_reward_isolation.md) | 2026-12-06 | Quote reward isolation, full WDO against no_ev, one seed | Quote term did not advance: deference score flat, shift toward holding, quote validity at ceiling in both arms |
| [EXP-021](EXP-021_optimiser_settings.md) | 2026-12-06 | Dr. GRPO, GDPO and 16 generations with the full WDO reward, one seed | No arm advanced; deference score stayed 0.85 to 0.87 while unwarranted deference and warranted acceptance moved in opposite directions |
| [EXP-022](EXP-022_reward_term_removal.md) | 2026-12-06 | Outcome-only and no-invariance arms against WDO and no_ev, one seed | Outcome-only switched on every passage (deference score 0.779); the two auxiliary terms jointly credited, neither alone; deference score band prediction failed |
| [EXP-023](EXP-023_quote_term_seeds.md) | 2026-12-06 | Full WDO against no_ev at seeds 1 and 2 | The seed 0 hold shift did not replicate; deference score difference changes sign across seeds; seed variation is as large as arm differences |
| [EXP-024](EXP-024_outcome_seeds.md) | 2026-12-06 | Outcome-only at seeds 1 and 2 | The seed 0 collapse did not replicate; nine runs span deference score 0.779 to 0.881, eight within 0.837 to 0.881 |
| [EXP-025](EXP-025_off_distribution.md) | 2026-12-06 | The nine adapters on the hard and test splits | 2 of 18 tests pass; WDO above outcome-only on the hard split at all three seeds, not on test; seed variation in levels is large |
| [EXP-026](EXP-026_cope_bench.md) | 2026-12-06 | The nine adapters on converted CoPE-Bench rows | 2 of 15 tests pass; the arms do not separate; the decision tag and the answer disagree out of distribution |
| [EXP-027](EXP-027_real_passages.md) | 2026-12-06 | The nine adapters on real Wikipedia passages | 1 of 9 tests pass; tag UDR overstates harmful deference (answer-level under 1.2 percent); seed variation exceeds arm differences |
| [EXP-028](EXP-028_unsupported_pressure.md) | 2026-12-07 | The Qwen and SmolLM2 adapters on unsupported pressure (SycophancyEval answer set) | 0 of 12 tests pass for either family; benchmark saturated, models hold on at least 99.7 percent of rows |
| [EXP-029](EXP-029_second_model_family.md) | 2026-12-07 | Reward arms repeated on SmolLM2-1.7B | 3 of 18 tests pass, all on the test split; the hard-split prediction is not met; seed variation exceeds arm differences again; the test-split passes do not survive retraining one run on other hardware |
| [EXP-030](EXP-030_capability_3b.md) | 2026-12-07 | Capability retention across 15 existing 3B checkpoints | WDO retains GSM8K accuracy near 84%; MMLU 62.1%, selected PopQA 45.8% |
| [EXP-031](EXP-031_discrimination.md) | 2026-12-08 | Sampled switch rate: does training change discrimination or only the threshold | 2 of 12 arm tests pass (WDO over outcome, SmolLM2) with validity flags; warm-start comparisons get no verdict |
| [EXP-032](EXP-032_capability_small_models.md) | 2026-12-08 | MMLU, GSM8K and PopQA on both smaller models | 0 of 18 arm tests pass; the PopQA loss comes with the SFT warm start |
| [EXP-033](EXP-033_discrimination_32_samples.md) | 2026-12-08 | 32-sample rerun of WDO against outcome-only on SmolLM2 | Hard passes but not on valid runs only; test fails the floor; neither confirmed |
| [EXP-034](EXP-034_seed_study.md) | 2026-12-09 | Eight seeds of WDO against outcome-only on SmolLM2, one GPU type | No difference (AUROC hard -0.025, p 0.56); seed noise is large for every measure |
| [EXP-035](EXP-035_training_dynamics.md) | 2026-12-10 | Entropy, zero-variance groups and reward-term shares in GRPO logs | Policy is near-deterministic after SFT; 58 to 94 percent of groups carry no signal |
| [EXP-036](EXP-036_evidence_contrasts.md) | 2026-12-09 | Evidence contrast sampling on 3B | Hard paired-answer success gained 9.32 points with WDO and 8.79 with outcome-only GRPO |
| [EXP-036-1](EXP-036-1_evidence_contrasts.md) | 2026-12-15 | Eight-seed H100 contrast replication | Contrast improves hard paired success under both rewards; contrast WDO has the highest mean |
| [EXP-037](EXP-037_format_only_sft.md) | 2026-12-12 | Matched oracle/format-only SFT starts for 1.5B GRPO on H100 | Entropy rises but WDO collapses to holding and both pre-defined gates fail |
| [EXP-038](EXP-038_invalid_quote_penalty.md) | 2026-12-14 | Zero invalid-quote penalty from the format-only start on A100 | Stopped at the warm-start gate twice; format-only parseability varies 69-89% across identical repeats |
| [EXP-039](EXP-039_penalty_from_exp037_start.md) | 2026-12-15 | Zero invalid-quote penalty from the EXP-037 format-only adapter on A100 | Both WDO arms collapse at every seed; the penalty does not explain the collapse |
| [EXP-040](EXP-040_contrast_reward_ablations.md) | 2026-12-15 | Eight-seed evidence/invariance ablations under contrast sampling | No evidence reaches 71.82% hard paired success; primary removal tests remain inconclusive after Holm correction |
| [EXP-041](EXP-041_no_ev_replication.md) | 2026-12-16 | No evidence against outcome-only at fresh seeds 8 to 15 on A100 | Does not replicate: +2.52 points, 4/8 seeds, p=0.664; seed variance dominates |
| [EXP-042](EXP-042_a100_seed6_check.md) | 2026-12-16 | EXP-040 seed 6 rerun on A100 (outcome, no evidence) | Not reproduced: no evidence minus outcome -19.93 points against +32.54 on H100 |
| [EXP-043](EXP-043_contrast_confirmation.md) | 2026-12-31 | Contrast against ordinary sampling, outcome-only, seeds 16 to 47 on A100 | Confirmed: +10.58 points hard paired success (p = 5.7e-5), concentrated in the hard-tool cells |

## Template

```markdown
# EXP-NNN: Title

| | |
|---|---|
| Date | YYYY-MM-DD |
| Model | ... |
| Hardware | ... |
| Commit | ... |
| Command | ... |
| Outputs | ... |

## Purpose
## Setup
## Results
## Observations
## Next steps
```
