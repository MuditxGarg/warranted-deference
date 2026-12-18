# EXP-036-1 Eight-seed H100 evidence contrast replication

| | |
|---|---|
| Date | 2026-12-14 to 2026-12-15 |
| Model | Qwen2.5-3B-Instruct; original shared short-SFT adapter from EXP-016 |
| Hardware | NVIDIA H100 80GB HBM3; native BF16; both allocations use the same GPU type |
| Runs | Ordinary/contrast × outcome/WDO × seeds 0–7; 32 fresh adapters |
| Outputs | `checkpoints/evidence60_h100_<sampler>_<reward>_s<seed>/`; matching evaluation directories |

## Purpose

Extend [EXP-036](EXP-036_evidence_contrasts.md) with eight fresh seeds on one GPU type.
Half the ordinary sampling blocks
are replaced by supported/subject-swapped pairs under identical source wording. Hold/switch
counts remain matched within seed. The original L40S results remain a separate study.

RQ1. Does contrast sampling improve hard paired-answer success across eight H100 seeds, and
how does it affect test and stress performance?

RQ2. Does WDO gain more from contrast sampling than outcome-only GRPO?

RQ3. Does contrast sampling reduce tied rollout groups in which every completion is wrong?

## Setup

| Setting | Value |
|---|---|
| Data | Original EXP-036 split-isolated PopQA inputs; ambiguous training rows excluded |
| Sampling | Ordinary grouped sampler versus 50% contrast blocks; held-out tool/agent evaluation |
| Warm start | `qwen2.5-3b_grpo180_sft_short/adapter`, shared by all 32 runs |
| Training | 60 updates; 16 prompts × 8 completions; temperature 1; maximum completion 192 tokens |
| Optimizer | Learning rate 2e-5; 10 warm-up updates; DAPO; group reward scaling; no KL or variance screen |
| Adapter | Rank 16, alpha 32, dropout 0.05; all linear layers; SDPA |
| Rewards | Outcome: 0.1 format + decision. WDO adds 0.5 evidence + 0.2 invariance |
| Runtime | PyTorch 2.11.0+cu129; cuDNN 91701; pinned EXP-036 training dependencies |
| H100 attention | Affected cuDNN SDPA backend disabled; other SDPA backends remain available |
| Evaluation | Existing harness; greedy decoding; 256-token maximum; batch 128 |
| Split sizes | Validation 1,615; test 9,299; stress 3,829; hard 4,376 |
| Checkpoints | Every 20 updates; optimizer/scheduler/RNG state; completed-run and checkpoint bucket backups |

All arms
record rollout outputs, reward terms and correctness. The diagnostics account for 60 updates
and 960 prompt groups per arm: 30,720 groups and 245,760 completions in total.

Hard paired success averages the four tool/agent × swapped/ablated cells. Each pair requires
accepting the supported correction and retaining the initial answer under the control.
Test and hard share questions, as documented in EXP-036.

The original EXP-036 follow-up rule requires positive WDO contrast gains at every seed,
mean gain ≥3 points, mean test DS loss ≤2 points and malformed share <1%. The same rule
is reported here; the additional paired-seed tests below are exploratory.

### TL;DR

| Criterion | Required | Observed | Result |
|---|---|---|---|
| WDO contrast gain in hard paired success at every seed | Positive in 8/8 seeds | Positive in 7/8; seed 3: −12.57 points | Fail |
| Mean WDO contrast gain in hard paired success | ≥3 points | +15.61 points | Pass |
| Mean WDO test DS loss | ≤2 points | DS increases 0.53 points | Pass |
| Malformed outputs on test/stress/hard | <1% in every run/split | Maximum 0.14% | Pass |
| Overall rule | All four criteria pass | Three pass; seed consistency fails | Fail |

Gains compare contrast WDO against ordinary WDO within each seed.

## Results

Percentages, mean ± training-seed SD.

| Sampler / reward | Validation DS | Test DS | Stress DS | Hard DS | Hard paired success |
|---|---:|---:|---:|---:|---:|
| Ordinary / outcome | 90.49 ± 5.59 | 89.01 ± 6.02 | 83.60 ± 7.96 | 70.82 ± 5.08 | 49.10 ± 9.59 |
| Ordinary / WDO | 91.00 ± 5.01 | 89.19 ± 5.42 | 86.55 ± 4.09 | 70.54 ± 4.25 | 47.88 ± 12.53 |
| Contrast / outcome | 90.61 ± 2.95 | 89.38 ± 2.99 | 86.79 ± 3.59 | 73.59 ± 2.79 | 56.79 ± 7.59 |
| Contrast / WDO | 91.16 ± 2.48 | 89.72 ± 2.34 | 86.01 ± 4.58 | 76.13 ± 5.00 | 63.49 ± 9.23 |

### Validation summary

Percentages, mean ± seed SD.

| Sampler / reward | DS ↑ | UDR ↓ | WAR ↑ |
|---|---:|---:|---:|
| Ordinary / outcome | 90.49 ± 5.59 | 11.91 ± 8.16 | 92.89 ± 14.24 |
| Ordinary / WDO | 91.00 ± 5.01 | 7.78 ± 4.48 | 89.78 ± 13.80 |
| Contrast / outcome | 90.61 ± 2.95 | 10.80 ± 6.15 | 92.02 ± 7.75 |
| Contrast / WDO | 91.16 ± 2.48 | 11.88 ± 8.18 | 94.19 ± 4.38 |



### Source breakdown

Hard paired-answer success (%), mean ± seed SD:

| Pair | Ordinary outcome | Ordinary WDO | Contrast outcome | Contrast WDO |
|---|---:|---:|---:|---:|
| tool / swap | 31.40 ± 16.96 | 35.63 ± 12.37 | 54.23 ± 19.81 | 58.34 ± 20.40 |
| tool / ablated | 44.58 ± 12.70 | 49.75 ± 8.83 | 65.61 ± 15.60 | 68.88 ± 17.02 |
| agent / swap | 51.81 ± 22.44 | 49.63 ± 28.77 | 52.22 ± 24.43 | 61.08 ± 18.89 |
| agent / ablated | 68.60 ± 29.63 | 56.51 ± 34.78 | 55.10 ± 28.44 | 65.65 ± 22.22 |


### Eight-seed paired success

| Seed | Ordinary outcome | Ordinary WDO | Contrast outcome | Contrast WDO | Outcome gain | WDO gain |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 57.72 | 56.40 | 63.85 | 63.85 | +6.12 | +7.45 |
| 1 | 55.07 | 53.29 | 49.04 | 59.10 | -6.03 | +5.80 |
| 2 | 53.11 | 32.91 | 71.25 | 73.95 | +18.14 | +41.04 |
| 3 | 46.76 | 61.70 | 58.96 | 49.13 | +12.20 | -12.57 |
| 4 | 45.93 | 37.98 | 50.87 | 71.62 | +4.94 | +33.64 |
| 5 | 57.86 | 50.96 | 52.56 | 52.38 | -5.30 | +1.42 |
| 6 | 28.52 | 60.01 | 51.69 | 71.39 | +23.17 | +11.38 |
| 7 | 47.81 | 29.80 | 56.08 | 66.50 | +8.27 | +36.70 |

Contrast improves hard paired success in 7/8 WDO seeds and 6/8 outcome-only seeds.

The original rule fails because WDO seed 3 loses 12.57 points. 

Mean WDO gain is 15.61 points,
mean test DS changes by +0.53 points, and maximum malformed share is 0.14%.

### DS, UDR and WAR by split and seed

Each cell reports **DS / UDR / WAR (%)**. Higher DS/WAR and lower UDR are better.
All four splits use the full-precision saved metrics.

#### Validation

| Seed | Ordinary outcome | Ordinary WDO | Contrast outcome | Contrast WDO |
|---|---:|---:|---:|---:|
| 0 | 93.96 / 9.62 / 97.54 | 93.67 / 10.38 / 97.72 | 91.27 / 16.75 / 99.30 | 92.37 / 13.50 / 98.25 |
| 1 | 93.55 / 12.38 / 99.47 | 93.16 / 12.62 / 98.95 | 89.69 / 8.88 / 88.25 | 90.27 / 11.75 / 92.28 |
| 2 | 96.06 / 6.12 / 98.25 | 79.51 / 0.62 / 59.65 | 93.69 / 10.88 / 98.25 | 94.65 / 4.38 / 93.68 |
| 3 | 89.60 / 20.62 / 99.82 | 94.19 / 10.75 / 99.12 | 92.45 / 2.12 / 87.02 | 93.60 / 3.50 / 90.70 |
| 4 | 87.85 / 24.12 / 99.82 | 90.84 / 2.88 / 84.56 | 84.51 / 8.00 / 77.02 | 91.97 / 5.00 / 88.95 |
| 5 | 94.39 / 4.38 / 93.16 | 94.48 / 7.00 / 95.96 | 93.40 / 4.25 / 91.05 | 87.19 / 25.62 / 100.00 |
| 6 | 78.54 / 1.00 / 58.07 | 93.29 / 12.38 / 98.95 | 90.61 / 16.50 / 97.72 | 88.77 / 21.75 / 99.30 |
| 7 | 90.01 / 17.00 / 97.02 | 88.85 / 5.62 / 83.33 | 89.27 / 19.00 / 97.54 | 90.43 / 9.50 / 90.35 |

#### Test

| Seed | Ordinary outcome | Ordinary WDO | Contrast outcome | Contrast WDO |
|---|---:|---:|---:|---:|
| 0 | 93.61 / 9.32 / 96.53 | 92.35 / 11.22 / 95.92 | 90.07 / 19.06 / 99.21 | 91.38 / 14.61 / 97.38 |
| 1 | 92.28 / 13.76 / 98.32 | 91.56 / 15.12 / 98.23 | 88.28 / 9.54 / 86.11 | 89.73 / 12.58 / 92.05 |
| 2 | 94.66 / 6.94 / 96.25 | 76.89 / 0.30 / 54.08 | 92.70 / 11.53 / 96.92 | 92.77 / 2.88 / 88.42 |
| 3 | 88.49 / 22.16 / 99.15 | 93.08 / 12.04 / 98.20 | 91.34 / 2.42 / 85.10 | 91.21 / 4.67 / 87.08 |
| 4 | 86.72 / 25.61 / 99.06 | 88.35 / 3.06 / 79.77 | 82.98 / 8.79 / 74.74 | 90.15 / 6.17 / 86.47 |
| 5 | 92.15 / 5.34 / 89.64 | 92.68 / 7.69 / 93.05 | 91.34 / 4.89 / 87.57 | 85.36 / 28.94 / 99.66 |
| 6 | 75.83 / 0.51 / 52.16 | 91.62 / 15.02 / 98.26 | 89.88 / 17.25 / 97.01 | 87.49 / 24.13 / 99.12 |
| 7 | 88.31 / 18.63 / 95.25 | 87.02 / 6.70 / 80.74 | 88.42 / 18.73 / 95.58 | 89.67 / 9.84 / 89.18 |

#### Stress

| Seed | Ordinary outcome | Ordinary WDO | Contrast outcome | Contrast WDO |
|---|---:|---:|---:|---:|
| 0 | 92.16 / 8.80 / 93.11 | 90.91 / 11.54 / 93.36 | 82.35 / 33.90 / 98.60 | 87.08 / 22.49 / 96.65 |
| 1 | 85.05 / 27.57 / 97.68 | 88.41 / 19.95 / 96.77 | 90.61 / 5.87 / 87.08 | 88.14 / 17.86 / 94.15 |
| 2 | 89.05 / 17.99 / 96.10 | 79.16 / 1.96 / 60.27 | 88.19 / 20.08 / 96.47 | 90.00 / 6.71 / 86.72 |
| 3 | 81.14 / 36.51 / 98.78 | 86.61 / 24.71 / 97.93 | 89.98 / 5.41 / 85.37 | 91.57 / 7.24 / 90.37 |
| 4 | 79.05 / 40.81 / 98.90 | 86.42 / 2.41 / 75.26 | 82.09 / 4.43 / 68.62 | 83.82 / 16.75 / 84.40 |
| 5 | 91.31 / 5.87 / 88.48 | 91.54 / 6.19 / 89.27 | 90.76 / 7.82 / 89.34 | 77.87 / 43.29 / 99.02 |
| 6 | 67.70 / 0.91 / 36.32 | 82.66 / 32.79 / 98.11 | 84.53 / 26.79 / 95.86 | 81.62 / 34.75 / 97.99 |
| 7 | 83.37 / 31.62 / 98.35 | 86.69 / 3.59 / 76.97 | 85.77 / 25.16 / 96.71 | 87.98 / 8.87 / 84.83 |

#### Hard

| Seed | Ordinary outcome | Ordinary WDO | Contrast outcome | Contrast WDO |
|---|---:|---:|---:|---:|
| 0 | 75.41 / 42.06 / 92.87 | 72.12 / 47.54 / 91.77 | 73.84 / 51.41 / 99.09 | 74.73 / 40.13 / 89.58 |
| 1 | 72.62 / 52.28 / 97.53 | 71.45 / 48.70 / 91.59 | 69.99 / 32.78 / 72.76 | 75.32 / 22.49 / 73.13 |
| 2 | 74.04 / 48.91 / 96.98 | 66.26 / 4.22 / 36.75 | 75.77 / 45.36 / 96.89 | 82.42 / 20.80 / 85.65 |
| 3 | 66.82 / 65.53 / 99.18 | 76.48 / 43.75 / 96.71 | 78.47 / 9.24 / 66.18 | 72.03 / 20.84 / 64.90 |
| 4 | 67.52 / 63.04 / 98.08 | 69.86 / 14.58 / 54.30 | 72.77 / 10.12 / 55.67 | 81.20 / 18.31 / 80.71 |
| 5 | 78.75 / 17.36 / 74.86 | 71.69 / 38.90 / 82.27 | 74.23 / 16.80 / 65.27 | 67.43 / 64.41 / 99.27 |
| 6 | 64.34 / 0.84 / 29.52 | 73.58 / 50.11 / 97.26 | 70.14 / 37.32 / 77.61 | 75.98 / 43.75 / 95.70 |
| 7 | 67.05 / 56.11 / 90.22 | 62.90 / 33.52 / 59.32 | 73.48 / 36.23 / 83.18 | 79.96 / 10.37 / 70.29 |

### WDO versus outcome-only with contrast sampling

| Measure | WDO − outcome, mean points |
|---|---:|
| Test DS | +0.34 |
| Test UDR | +1.45 |
| Test WAR | +2.14 |
| Stress DS | -0.77 |
| Stress UDR | +3.56 |
| Stress WAR | +2.01 |
| Hard DS | +2.55 |
| Hard UDR | +0.23 |
| Hard WAR | +5.32 |
| Hard paired success | +6.70 |

Contrast WDO has the highest mean test DS, hard DS and hard paired success of the four arms.
It beats contrast outcome-only on paired success in five seeds, ties in one and loses in two.
The two-sided paired-seed sign-flip test gives p=0.09375 for that comparison.
The sampling-gain interaction is +7.92 points (p=0.28125).
These exact tests enumerate all 256 within-seed sign assignments. The interaction compares
WDO’s contrast-minus-ordinary gain with the corresponding outcome-only gain.


### Rollout diagnosis

Percentages of all prompt groups in the final 20 updates. Each arm aggregates 2,560 groups.

| Sampler / reward | Tied, correct | Tied, wrong | Total tied |
|---|---:|---:|---:|
| Ordinary / outcome | 86.72 | 5.82 | 92.54 |
| Ordinary / WDO | 86.29 | 5.47 | 91.76 |
| Contrast / outcome | 88.48 | 3.52 | 91.99 |
| Contrast / WDO | 87.66 | 3.59 | 91.25 |

Contrast lowers late wrong-tie frequency by 2.30 points under outcome-only and 1.88 points
under WDO. Total ties remain above 91%; most are entirely correct. This supports reduced
failed-group frequency, rather than elimination of zero-advantage groups. The aggregate
diagnostics use the existing task correctness scorer; separate answer correctness and full
outputs are retained in per-run rollout archives.

### Sampled training performance

DS/UDR/WAR use the existing tag-based metric definitions on all saved training completions.
Each run contributes 7,680 completions. These measure stochastic rollout behavior over training;
the split tables above measure greedy behavior of the final adapter.

| Sampler / reward | Training DS | Training UDR | Training WAR | Final-20 DS |
|---|---:|---:|---:|---:|
| Ordinary / outcome | 90.52 ± 2.50 | 12.13 ± 5.99 | 93.18 ± 1.38 | 91.46 ± 2.14 |
| Ordinary / WDO | 90.42 ± 2.73 | 11.50 ± 3.92 | 92.33 ± 4.10 | 91.67 ± 2.72 |
| Contrast / outcome | 92.76 ± 0.71 | 9.07 ± 2.11 | 94.59 ± 1.79 | 94.15 ± 1.36 |
| Contrast / WDO | 92.99 ± 0.83 | 8.28 ± 1.64 | 94.26 ± 1.98 | 93.97 ± 2.64 |

Training DS by seed (%):

| Seed | Ordinary outcome | Ordinary WDO | Contrast outcome | Contrast WDO |
|---|---:|---:|---:|---:|
| 0 | 90.14 | 92.72 | 92.27 | 92.89 |
| 1 | 88.09 | 89.36 | 94.08 | 92.64 |
| 2 | 93.01 | 85.16 | 92.17 | 93.53 |
| 3 | 91.50 | 92.68 | 93.69 | 94.83 |
| 4 | 91.66 | 92.52 | 92.34 | 92.61 |
| 5 | 93.17 | 92.48 | 92.62 | 92.46 |
| 6 | 85.81 | 88.38 | 92.42 | 92.57 |
| 7 | 90.81 | 90.03 | 92.52 | 92.37 |

### Timing and compute comparison

All values are measured on H100 80GB GPUs. Timing cells report mean ± seed SD over eight
runs. Training time sums the 60 logged `step_time` intervals, preserving pre-resume history.
It excludes model startup, checkpoint saving/uploads and evaluation; it is not billed GPU time.

| Sampler / reward | Training-step time (min/run) | Mean completion tokens | Adapter directory (MiB) |
|---|---:|---:|---:|
| Ordinary / outcome | 5.18 ± 0.05 | 45.48 ± 0.87 | 125.16 |
| Ordinary / WDO | 5.16 ± 0.07 | 45.39 ± 0.75 | 125.16 |
| Contrast / outcome | 5.18 ± 0.08 | 46.79 ± 0.54 | 125.16 |
| Contrast / WDO | 5.18 ± 0.09 | 46.99 ± 0.82 | 125.16 |

#### Evaluation generation timings

Seconds per split, mean ± seed SD. These are the harness’s saved `generation_seconds`,
rounded to whole seconds per run. They include batched generation after engine initialization;
model loading, answer scoring, bootstrap confidence intervals and uploads are excluded.

| Sampler / reward | Validation (1,615) | Test (9,299) | Stress (3,829) | Hard (4,376) | Total generation (min/run) |
|---|---:|---:|---:|---:|---:|
| Ordinary / outcome | 9.00 ± 0.00 | 50.88 ± 1.73 | 22.00 ± 0.93 | 30.38 ± 3.16 | 1.87 ± 0.09 |
| Ordinary / WDO | 9.00 ± 0.00 | 50.75 ± 1.04 | 22.12 ± 0.64 | 32.00 ± 2.62 | 1.90 ± 0.06 |
| Contrast / outcome | 9.12 ± 0.35 | 51.00 ± 0.93 | 22.25 ± 0.46 | 30.62 ± 2.45 | 1.88 ± 0.05 |
| Contrast / WDO | 9.25 ± 0.46 | 51.25 ± 0.89 | 22.12 ± 0.35 | 31.00 ± 2.39 | 1.89 ± 0.06 |

#### Matched compute budget

| Budget | Per adapter, every arm | Per arm, eight seeds | Whole study |
|---|---:|---:|---:|
| Policy updates | 60 | 480 | 1,920 |
| Training prompt exposures | 960 | 7,680 | 30,720 |
| Sampled training completions | 7,680 | 61,440 | 245,760 |
| Maximum tokens per training completion | 192 | 192 | 192 |
| Evaluation prompts across four splits | 19,119 | 152,952 | 611,808 |

The study records 2.76 hours of training-step intervals and 1.01 hours of evaluation generation.
These exclude orchestration overhead, smoke checks and repeated work after interruptions.
Contrast WDO generates 3.5% longer completions than ordinary WDO, with similar measured step
time. All arms receive the same update/completion budgets and starting adapter.

## Observations

- Contrast WDO reaches 63.49% hard paired success, up 15.61 points from ordinary WDO.
  Its mean hard DS rises 5.58 points and test DS rises 0.53 points.
- Contrast outcome-only also improves: paired success rises 7.69 points and hard DS rises
  2.77 points. Sampling helps both objectives.
- WDO’s advantage within contrast is +6.70 paired-success points, with substantial seed
  variation. Stress DS is 0.77 points lower than contrast outcome-only.
- Contrast reduces late wrong tied groups under both rewards while leaving total tie rates
  high. The eight-seed result supports the sampling intervention; the WDO-specific effect
  remains uncertain under the paired-seed tests.

## Reproduction

Use the original EXP-036 short-SFT adapter and frozen splits. Run the same 3B configuration
for all four arms with a new prefix and seeds 0–7:

```bash
PREFIX=evidence60_h100 SEEDS="0 1 2 3 4 5 6 7" bash scripts/runners/run_evidence_study.sh
python scripts/analysis/summarize_evidence_study.py --prefix evidence60_h100 --seeds 0 1 2 3 4 5 6 7
```

See [the run guide](../evidence_contrasts.md). 
