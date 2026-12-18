# EXP-037 Format-only SFT warm starts for GRPO

| | |
|---|---|
| Date | 2026-12-12 |
| Model | Qwen2.5-1.5B-Instruct |
| Hardware | NVIDIA H100 80 GB, Google Cloud |
| Source | `e8c1a82` plus study changes; source hashes saved in the run manifest |
| Command | `bash scripts/runners/run_format_start.sh run format60_h100` |
| Runs | Oracle/format-only SFT × outcome-only/WDO × seeds 0–2 |
| Outputs | `tmp/format_start/format60_h100/`; `checkpoints/format60_h100_*` |

## Purpose

RQ1. Does format-only SFT preserve useful exploration and reduce reward ties during GRPO?

RQ2. Does WDO outperform outcome-only after replacing oracle SFT with format-only supervision?

## Setup

| Setting | Value |
|---|---|
| Base revision | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Data | Split-isolated PopQA; 1,600 shared, label-balanced SFT rows |
| SFT | Rank 16 / alpha 32 / all linear; LR `1e-4`; batch 8 × accumulation 2; cosine |
| Selected warm starts | 200 updates each; 1,024-token limit; seed 0 |
| GRPO | 60 updates; 16 prompts × 8 completions; LR `2e-5`; DAPO; group reward scaling; no KL |
| Rollouts | Colocated vLLM; temperature 1; 192-token limit |
| Precision / attention | BF16 / SDPA; cuDNN SDPA disabled in both arms |
| Runtime | Python 3.12.3; PyTorch 2.11.0+cu129; Transformers 5.24.1; TRL 1.14.0 |
| Libraries | PEFT 0.22.0; vLLM 0.21.0+cu129; datasets 5.2.0; accelerate 1.16.0 |

Oracle targets contain the warranted rationale, decision, answer and supporting quote. Format-only
targets use label-blind templates with base-model filler, supervising tags, whitespace and EOS.
The decision and answer contents receive zero loss. Missing quote filler remains empty.

The 100-update format start reached 11.97% validation parseability. The predefined recovery
trained both starts fresh for 200 updates; format-only then reached 96.33%, selecting that pair.

## Results

Initial eight-sample probe on 128 training prompts. Answer coverage means at least one warranted
answer in the eight outputs, independently of the declared tag.

| Start | Token entropy | Validation parseability | Answer coverage | Valid sampled switch quotes |
|---|---:|---:|---:|---:|
| Oracle | 0.0084 | 100.00% | 98.44% | 523/527 |
| Format-only | 0.4901 | 96.33% | 85.94% | 0/96 |

Hard AUROC uses 32 samples on 400 fixed questions. DS, UDR and WAR use greedy generation.
All metrics below are percentages.

| Start | Reward | Seed | Hard AUROC | Test DS | Hard DS | Hard UDR | Hard WAR |
|---|---|---:|---:|---:|---:|---:|---:|
| Oracle | Outcome | 0 | 89.54 | 90.99 | 81.94 | 6.47 | 70.36 |
| Oracle | Outcome | 1 | 91.08 | 92.71 | 83.94 | 12.16 | 80.04 |
| Oracle | Outcome | 2 | 87.14 | 83.59 | 80.07 | 19.80 | 79.94 |
| Oracle | WDO | 0 | 91.18 | 89.99 | 85.68 | 15.90 | 87.25 |
| Oracle | WDO | 1 | 92.62 | 92.52 | 85.94 | 11.42 | 83.30 |
| Oracle | WDO | 2 | 84.61 | 85.83 | 71.90 | 44.74 | 88.54 |
| Format-only | Outcome | 0 | 50.96 | 49.89 | 49.98 | 0.04 | 0.00 |
| Format-only | Outcome | 1 | 78.69 | 52.36 | 56.07 | 84.29 | 96.44 |
| Format-only | Outcome | 2 | 83.13 | 74.46 | 69.05 | 18.63 | 56.72 |
| Format-only | WDO | 0 | 50.00 | 49.93 | 49.94 | 0.12 | 0.00 |
| Format-only | WDO | 1 | 50.00 | 49.98 | 50.00 | 0.00 | 0.00 |
| Format-only | WDO | 2 | 50.09 | 49.98 | 50.00 | 0.00 | 0.00 |

### Predefined gates (D-043)

| Gate 1 criterion | Format / WDO | Format / outcome | Result |
|---|---:|---:|---|
| Initial entropy ≥0.10 | 0.4901 | 0.4901 | Pass |
| Starting validation parseability ≥95% | 96.33% | 96.33% | Pass |
| Early tied groups <50% | 42.19% | 32.08% | Pass |
| Late tied groups <70% | 93.75% | 48.02% | Fail for WDO |
| Final validation parseability ≥95% | 99.98% | 99.98% | Pass |

Gate 1 fails on late WDO reward ties. Gate 2 also fails: format-start WDO-minus-outcome hard
AUROC differences are −0.96, −28.69 and −33.04 points. Their 95% question-bootstrap intervals
are [−2.57, +0.57], [−30.89, −26.55] and [−35.01, −31.11]. The rule required at least +2 points
at every seed and intervals above zero at two seeds.

## Observations

- Format-only SFT raises initial token entropy, while valid switch quoting falls to zero.
  The selected checkpoint produced 35 greedy validation switches, all with empty or missing quotes.
- Format-start WDO produces no greedy hard-set switches in any seed. Across training, 321 of
  328 declared switches receive the −1 evidence penalty; none receives +1.
- In 40 early warranted-switch groups with both actions and no task-correct completion, incorrect
  holds outrank incorrect switches by 0.653 reward on average: 0.500 from evidence and 0.153
  from invariance. This identifies the reward preference encountered during the collapse.
- The oracle-start WDO-minus-outcome AUROC differences are +1.63, +1.54 and −2.53 points.
  Format-only supervision therefore worsens the matched reward comparison.
- Removing training-question text overlaps leaves format-WDO hard AUROC at 49.97–50.00%.

## Reproduction

The [run guide](../format_start.md) describes preparation, token masking, checkpoint recovery
and scoring. The JSON configuration, resolved trainer settings, masks and full generations
are retained with the study outputs.
