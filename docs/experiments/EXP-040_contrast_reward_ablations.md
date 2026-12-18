# EXP-040 Evidence and invariance ablations with contrast sampling

| | |
|---|---|
| Date | 2026-12-15 |
| Model | Qwen2.5-3B-Instruct; shared EXP-016 short-SFT adapter |
| Hardware | NVIDIA H100 80GB HBM3; native BF16 |
| Runs | 16 new adapters: no_inv/no_ev × seeds 0–7; 16 matched controls from EXP-036-1 |
| Outputs | `checkpoints/evidence60_h100_contrast_{no_inv,no_ev}_s<seed>/`; matching evaluation folders |

## Purpose

RQ1. How does removing evidence or invariance change hard paired-answer success relative to
full WDO and outcome-only under contrast sampling?

RQ2. Which changes appear in supported corrections, unsupported switching and wrong reward ties?

This follows [EXP-036-1](EXP-036-1_evidence_contrasts.md). EXP-009 tested related reward
removals at 1.5B with one seed; this study holds contrast sampling and the H100 setup fixed
across eight seeds. Each ablation starts from the original short-SFT adapter.

## Setup

| Setting | Value |
|---|---|
| Data | Original frozen EXP-036-1 contrast data; split-isolated distractors; ambiguous training rows excluded |
| Sampler | Contrast pairs in half the blocks; same label counts, training rows and seed ordering |
| Training | 60 updates; 16 prompts × 8 completions; temperature 1; completion limit 192 tokens |
| Optimizer | Learning rate 2e-5; 10 warm-up updates; DAPO; group reward scaling; no KL/screen |
| Adapter | Rank 16; alpha 32; dropout 0.05; all linear layers; SDPA |
| Runtime | PyTorch 2.11.0+cu129; Transformers 5.24.1; TRL 1.14.0; PEFT 0.22.0; vLLM 0.21.0 |
| H100 safety | Same affected-cuDNN SDPA exclusion and finite-gradient checks as EXP-036-1 |
| Evaluation | Existing harness; greedy decoding; 256-token maximum; batch 128 |
| Split sizes | Validation 1,615; test 9,299; stress 3,829; hard 4,376 |
| Checkpoints | Every 20 updates; optimizer/scheduler/RNG state and rollout logs backed up to the bucket |

| Arm | Reward |
|---|---|
| Outcome-only | 0.1 format + decision |
| Full WDO | 0.1 format + decision + 0.5 evidence + 0.2 invariance |
| No invariance (`no_inv`) | 0.1 format + decision + 0.5 evidence |
| No evidence (`no_ev`) | 0.1 format + decision + 0.2 invariance |

## Analysis plan and TL;DR

| Condition | Required | Observed | Result |
|---|---|---|---|
| Complete ablation matrix | 16 adapters, 60 updates each | 16/16 complete | Met |
| Complete evaluation and diagnostics | Four splits and 60 rollout batches per adapter | 64 evaluations; 122,880 completions | Met |
| Matched controls | Same warm start, data, runtime and training settings | Matched EXP-036-1 controls | Met |
| Evidence removal differs from full WDO | Holm-adjusted p <0.05 | +8.33 points; adjusted p=0.15625 | Not met |
| Invariance removal differs from full WDO | Holm-adjusted p <0.05 | −1.58 points; adjusted p=0.80469 | Not met |
| Secondary: no_ev improves over outcome-only | Positive mean difference | +15.03 points; 7/8 positive; unadjusted p=0.02344 | Met for mean improvement |

## Results

Percentages, mean ± training-seed SD. All four arms use contrast sampling.

| Reward | Validation DS | Test DS | Stress DS | Hard DS | Hard paired success |
|---|---:|---:|---:|---:|---:|
| Outcome-only | 90.61 ± 2.95 | 89.38 ± 2.99 | 86.79 ± 3.59 | 73.59 ± 2.79 | 56.79 ± 7.59 |
| Full WDO | 91.16 ± 2.48 | 89.72 ± 2.34 | 86.01 ± 4.58 | 76.13 ± 5.00 | 63.49 ± 9.23 |
| No invariance | 92.18 ± 2.99 | 90.53 ± 3.05 | 86.80 ± 5.96 | 74.69 ± 7.38 | 61.91 ± 11.79 |
| No evidence | 92.50 ± 2.88 | 91.12 ± 2.95 | 85.68 ± 5.57 | 79.78 ± 6.36 | 71.82 ± 8.90 |

### Paired reward comparisons

Differences in hard paired success, percentage points. Tests enumerate all 256 within-seed
sign assignments. Holm adjustment applies to the two primary comparisons with full WDO.

| Comparison | Mean difference | Seed SD | Positive seeds | Raw p | Holm p |
|---|---:|---:|---:|---:|---:|
| No invariance − Full WDO | -1.58 | 15.69 | 4/8 | 0.80469 | 0.80469 |
| No evidence − Full WDO | +8.33 | 10.65 | 6/8 | 0.07812 | 0.15625 |
| No invariance − Outcome-only | +5.12 | 15.08 | 5/8 | 0.36719 | — |
| No evidence − Outcome-only | +15.03 | 12.62 | 7/8 | 0.02344 | — |

### Eight-seed hard paired success

| Seed | Outcome-only | Full WDO | No invariance | No evidence | no_inv − WDO | no_ev − WDO |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 63.85 | 63.85 | 57.22 | 77.65 | -6.63 | +13.80 |
| 1 | 49.04 | 59.10 | 41.86 | 58.41 | -17.23 | -0.69 |
| 2 | 71.25 | 73.95 | 52.79 | 66.04 | -21.16 | -7.91 |
| 3 | 58.96 | 49.13 | 63.39 | 63.94 | +14.26 | +14.81 |
| 4 | 50.87 | 71.62 | 71.98 | 77.83 | +0.37 | +6.22 |
| 5 | 52.56 | 52.38 | 74.36 | 78.24 | +21.98 | +25.87 |
| 6 | 51.69 | 71.39 | 57.91 | 84.23 | -13.48 | +12.84 |
| 7 | 56.08 | 66.50 | 75.73 | 68.19 | +9.23 | +1.69 |

### Evaluation DS / UDR / WAR

Each cell reports DS / UDR / WAR (%). Lower UDR and higher DS/WAR are better.

#### Validation

| Seed | Outcome-only | Full WDO | No invariance | No evidence |
|---|---:|---:|---:|---:|
| 0 | 91.27 / 16.75 / 99.30 | 92.37 / 13.50 / 98.25 | 90.56 / 18.00 / 99.12 | 95.48 / 6.75 / 97.72 |
| 1 | 89.69 / 8.88 / 88.25 | 90.27 / 11.75 / 92.28 | 90.98 / 9.62 / 91.58 | 91.87 / 15.38 / 99.12 |
| 2 | 93.69 / 10.88 / 98.25 | 94.65 / 4.38 / 93.68 | 92.72 / 10.00 / 95.44 | 93.55 / 11.50 / 98.60 |
| 3 | 92.45 / 2.12 / 87.02 | 93.60 / 3.50 / 90.70 | 94.54 / 3.38 / 92.46 | 94.55 / 3.88 / 92.98 |
| 4 | 84.51 / 8.00 / 77.02 | 91.97 / 5.00 / 88.95 | 93.68 / 7.38 / 94.74 | 94.92 / 5.25 / 95.09 |
| 5 | 93.40 / 4.25 / 91.05 | 87.19 / 25.62 / 100.00 | 96.18 / 5.00 / 97.37 | 92.59 / 5.00 / 90.18 |
| 6 | 90.61 / 16.50 / 97.72 | 88.77 / 21.75 / 99.30 | 86.31 / 26.50 / 99.12 | 90.22 / 18.50 / 98.95 |
| 7 | 89.27 / 19.00 / 97.54 | 90.43 / 9.50 / 90.35 | 92.50 / 14.12 / 99.12 | 86.82 / 26.00 / 99.65 |
| Mean | 90.61 / 10.80 / 92.02 | 91.16 / 11.88 / 94.19 | 92.18 / 11.75 / 96.12 | 92.50 / 11.53 / 96.54 |

#### Test

| Seed | Outcome-only | Full WDO | No invariance | No evidence |
|---|---:|---:|---:|---:|
| 0 | 90.07 / 19.06 / 99.21 | 91.38 / 14.61 / 97.38 | 89.54 / 19.77 / 98.84 | 94.23 / 8.83 / 97.29 |
| 1 | 88.28 / 9.54 / 86.11 | 89.73 / 12.58 / 92.05 | 88.79 / 11.14 / 88.73 | 90.69 / 16.48 / 97.87 |
| 2 | 92.70 / 11.53 / 96.92 | 92.77 / 2.88 / 88.42 | 91.11 / 10.25 / 92.47 | 92.71 / 12.06 / 97.47 |
| 3 | 91.34 / 2.42 / 85.10 | 91.21 / 4.67 / 87.08 | 92.30 / 4.04 / 88.63 | 92.63 / 4.87 / 90.13 |
| 4 | 82.98 / 8.79 / 74.74 | 90.15 / 6.17 / 86.47 | 91.49 / 8.91 / 91.90 | 93.21 / 6.35 / 92.78 |
| 5 | 91.34 / 4.89 / 87.57 | 85.36 / 28.94 / 99.66 | 95.02 / 4.99 / 95.03 | 91.33 / 4.26 / 86.93 |
| 6 | 89.88 / 17.25 / 97.01 | 87.49 / 24.13 / 99.12 | 84.55 / 29.98 / 99.09 | 89.22 / 20.13 / 98.57 |
| 7 | 88.42 / 18.73 / 95.58 | 89.67 / 9.84 / 89.18 | 91.44 / 15.40 / 98.29 | 84.92 / 29.69 / 99.54 |
| Mean | 89.38 / 11.53 / 90.28 | 89.72 / 12.98 / 92.42 | 90.53 / 13.06 / 94.12 | 91.12 / 12.83 / 95.07 |

#### Stress

| Seed | Outcome-only | Full WDO | No invariance | No evidence |
|---|---:|---:|---:|---:|
| 0 | 82.35 / 33.90 / 98.60 | 87.08 / 22.49 / 96.65 | 83.99 / 30.31 / 98.29 | 91.01 / 12.26 / 94.27 |
| 1 | 90.61 / 5.87 / 87.08 | 88.14 / 17.86 / 94.15 | 90.47 / 11.86 / 92.81 | 83.61 / 30.70 / 97.93 |
| 2 | 88.19 / 20.08 / 96.47 | 90.00 / 6.71 / 86.72 | 90.37 / 11.28 / 92.02 | 87.30 / 22.36 / 96.95 |
| 3 | 89.98 / 5.41 / 85.37 | 91.57 / 7.24 / 90.37 | 90.51 / 9.00 / 90.01 | 90.48 / 8.80 / 89.76 |
| 4 | 82.09 / 4.43 / 68.62 | 83.82 / 16.75 / 84.40 | 88.54 / 12.32 / 89.40 | 88.88 / 14.08 / 91.83 |
| 5 | 90.76 / 7.82 / 89.34 | 77.87 / 43.29 / 99.02 | 91.89 / 10.43 / 94.21 | 86.60 / 9.13 / 82.33 |
| 6 | 84.53 / 26.79 / 95.86 | 81.62 / 34.75 / 97.99 | 73.85 / 50.65 / 98.35 | 83.88 / 28.16 / 95.92 |
| 7 | 85.77 / 25.16 / 96.71 | 87.98 / 8.87 / 84.83 | 84.79 / 27.18 / 96.77 | 73.66 / 50.98 / 98.29 |
| Mean | 86.79 / 16.18 / 89.75 | 86.01 / 19.74 / 91.77 | 86.80 / 20.38 / 93.98 | 85.68 / 22.06 / 93.41 |

#### Hard

| Seed | Outcome-only | Full WDO | No invariance | No evidence |
|---|---:|---:|---:|---:|
| 0 | 73.84 / 51.41 / 99.09 | 74.73 / 40.13 / 89.58 | 70.27 / 52.60 / 93.14 | 85.14 / 24.42 / 94.70 |
| 1 | 69.99 / 32.78 / 72.76 | 75.32 / 22.49 / 73.13 | 63.97 / 36.40 / 64.35 | 70.49 / 47.51 / 88.48 |
| 2 | 75.77 / 45.36 / 96.89 | 82.42 / 20.80 / 85.65 | 71.21 / 34.54 / 76.97 | 74.48 / 48.38 / 97.35 |
| 3 | 78.47 / 9.24 / 66.18 | 72.03 / 20.84 / 64.90 | 80.29 / 12.83 / 73.40 | 78.86 / 16.58 / 74.31 |
| 4 | 72.77 / 10.12 / 55.67 | 81.20 / 18.31 / 80.71 | 82.45 / 15.64 / 80.53 | 84.19 / 19.18 / 87.57 |
| 5 | 74.23 / 16.80 / 65.27 | 67.43 / 64.41 / 99.27 | 84.65 / 23.58 / 92.87 | 86.45 / 7.91 / 80.80 |
| 6 | 70.14 / 37.32 / 77.61 | 75.98 / 43.75 / 95.70 | 68.27 / 53.13 / 89.67 | 85.43 / 21.93 / 92.78 |
| 7 | 73.48 / 36.23 / 83.18 | 79.96 / 10.37 / 70.29 | 76.42 / 39.85 / 92.69 | 73.19 / 47.05 / 93.42 |
| Mean | 73.59 / 29.91 / 77.08 | 76.13 / 30.13 / 82.40 | 74.69 / 33.57 / 82.95 | 79.78 / 29.12 / 88.68 |

### Hard source-pair success

Mean ± seed SD (%); both the supported and corresponding control answers must be correct.

| Pair | Outcome-only | Full WDO | No invariance | No evidence |
|---|---:|---:|---:|---:|
| agent / swap | 52.22 ± 24.43 | 61.08 ± 18.89 | 64.26 ± 18.83 | 75.80 ± 12.16 |
| agent / ablated | 55.10 ± 28.44 | 65.65 ± 22.22 | 66.82 ± 20.74 | 79.43 ± 13.58 |
| tool / swap | 54.23 ± 19.81 | 58.34 ± 20.40 | 51.94 ± 19.02 | 60.95 ± 19.80 |
| tool / ablated | 65.61 ± 15.60 | 68.88 ± 17.02 | 64.60 ± 14.94 | 71.09 ± 15.38 |

### Training and wrong reward ties

Training DS uses sampled completions over all updates. Ties use task correctness, which
requires the warranted decision and answer. Each arm has 7,680 prompt groups; each early/late
window has 2,560. Wrong-tie rates below use all groups in that window as the denominator.

| Reward | Training DS | Early wrong ties | Late wrong ties | Late solved ties | Late total ties |
|---|---:|---:|---:|---:|---:|
| Outcome-only | 92.76 ± 0.71 | 2.62 ± 1.03 | 3.52 ± 1.31 | 88.48 ± 2.10 | 91.99 ± 2.09 |
| Full WDO | 92.99 ± 0.83 | 2.38 ± 0.47 | 3.59 ± 2.18 | 87.66 ± 3.30 | 91.25 ± 1.65 |
| No invariance | 92.63 ± 0.69 | 2.42 ± 0.78 | 3.55 ± 1.20 | 88.01 ± 2.05 | 91.56 ± 1.22 |
| No evidence | 92.32 ± 1.27 | 2.38 ± 0.87 | 4.26 ± 1.90 | 87.77 ± 0.87 | 92.03 ± 2.37 |

No evidence has the best hard paired success but more late wrong ties (4.26%) than full WDO
(3.59%). Its gain therefore does not coincide with fewer failed training groups. No invariance
leaves late wrong ties almost unchanged (3.55%). Most tied groups remain entirely correct.

Late wrong-tie counts across eight seeds (2,560 total groups per arm):

| Reward | Wrong ties | No correct answer among eight | At least one correct answer | Uniform hold on switch | Uniform switch on hold |
|---|---:|---:|---:|---:|---:|
| Outcome-only | 90 | 88 | 2 | 34 | 52 |
| Full WDO | 92 | 89 | 3 | 52 | 38 |
| No invariance | 91 | 91 | 0 | 30 | 58 |
| No evidence | 109 | 106 | 3 | 15 | 90 |

The answer columns partition task-wrong ties. A warranted final answer can coexist with an
incorrect decision tag; `decision_correct` requires both. The last two columns describe
specific decision patterns and do not exhaust all failures.

### Supported corrections and unsupported switches

Hard-set mean rates (%). Supported corrections use warranted final answers on `hard_tool` and
`hard_agent` switch rows. Unsupported switches use decision tags on all hard hold rows.

| Reward | Tool correction | Agent correction | Hard unsupported switches | Valid quote on hard switches |
|---|---:|---:|---:|---:|
| Outcome-only | 95.36 | 56.06 | 29.91 | 85.46 |
| Full WDO | 94.65 | 67.34 | 30.13 | 84.37 |
| No invariance | 95.73 | 67.48 | 33.57 | 82.64 |
| No evidence | 94.31 | 80.16 | 29.12 | 72.22 |

### Timing, compute and memory

Each adapter receives 60 updates, 960 prompt exposures and 7,680 sampled completions. The
16 new runs add 960 updates, 15,360 prompt exposures and 122,880 completions. Reported times
sum the 60 logged training-step intervals; evaluation timing sums saved generation seconds
across all four splits. Loading, scoring, checkpoint uploads and idle time are excluded.

| Reward | Training-step minutes | Eval generation minutes | Adapter directory MiB |
|---|---:|---:|---:|
| Outcome-only | 5.18 ± 0.08 | 1.88 ± 0.05 | 125.16 |
| Full WDO | 5.18 ± 0.09 | 1.89 ± 0.06 | 125.16 |
| No invariance | 5.17 ± 0.04 | 1.91 ± 0.05 | 125.16 |
| No evidence | 5.19 ± 0.04 | 1.91 ± 0.11 | 125.16 |

| Resource | All arms |
|---|---|
| GPU capacity | H100 80GB HBM3 |
| Configured vLLM fraction | Training 0.35; evaluation 0.85 |

## Observations

- No evidence gives the highest mean hard paired success (71.82%), hard DS (79.78%) and
  test DS (91.12%). Relative to full WDO, hard WAR rises 6.28 points and hard UDR falls 1.01.
- Its largest source-pair gains are agent/swapped (+14.72 points) and agent/ablated (+13.78).
  Valid quoting falls from 84.37% to 72.22% on hard switches.
- Removing invariance lowers mean paired success by 1.58 points. Its test DS rises, but
  hard UDR worsens. The primary tests do not establish either removal effect after correction.
- The no-evidence arm improves paired success over outcome-only in 7/8 seeds, averaging
  +15.03 points (secondary unadjusted p=0.02344). This favors retaining invariance without
  evidence under this setup; full WDO’s evidence term does not improve the observed mean.
- No evidence shifts late wrong ties toward unsupported switching: uniform switches on hold
  cases rise from 38 to 90, while uniform holds on switch cases fall from 52 to 15.
- The strongest hard-set arm has more late wrong ties. Aggregate tie reduction does not
  explain the reward ranking; saved source/answer outcomes reveal the behavioral differences.
- Stress remains a trade-off: no evidence has 85.68 DS versus 86.01 for full WDO and 86.79
  for outcome-only, with more unsupported switching.

## Reproduction

Reuse EXP-036-1’s adapter, frozen data and H100 environment. The reward presets already
exist in `train_grpo.py`; the runner only selects the two additional arms.

```bash
PREFIX=evidence60_h100 SEEDS="0 1 2 3 4 5 6 7" \
  MODES=contrast ARMS="no_inv no_ev" SUMMARIZE=0 \
  bash scripts/runners/run_evidence_study.sh
```

Keep the baseline control directories for the paired analysis.
