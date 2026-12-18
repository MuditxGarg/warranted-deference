# EXP-030: Capability retention on 3B

| | |
|---|---|
| Date | 2026-12-07 |
| Model | Qwen2.5-3B-Instruct, rank-16 LoRA |
| Hardware | NVIDIA L40S, Insomnia; 58 minutes 3 seconds |
| Source | Working tree based on `c7ed8b9`; generation and scoring hashes retained |
| Command | `bash scripts/runners/run_capability.sh Qwen/Qwen2.5-3B-Instruct configs/capability_3b.tsv qwen3b` |
| Outputs | `tmp/capability/`; original scores and CPU-rescored responses retained separately |

## Purpose

Test whether deference training preserves ordinary QA accuracy. Compare the EXP-016 reward arms
with their base model, shared short-SFT start and existing SFT/DPO baselines.

## Setup

All 15 checkpoints receive identical questions: 1,000 MMLU, 1,000 GSM8K and 1,094 distinct questions
from the isolated PopQA test set, without conflict turns. The external subsets use seed-0 hash
selection and pinned revisions. Greedy decoding uses BF16, batches of 64, and maximum lengths
of 16/1,024/24 tokens. Runtime: vLLM 0.21.0+cu129, PyTorch 2.11.0+cu129, Transformers 5.24.1,
PEFT 0.22.0. Commands and reuse conditions are in [capability.md](../capability.md).

The corrected scorer accepts explicit answer letters/numbers, including trailing option text and
boxed-only mathematical answers. All 46,410 saved responses were rescored identically on CPU;
original scores remain available. This correction was made after inference. GSM8K marker-only
accuracy is reported separately to show sensitivity to answer format.

## Results

Corrected accuracy (%). GRPO values are five-seed means ± sample SD; other checkpoints have one seed.

| Method | MMLU | GSM8K | PopQA | GSM8K marker-only |
|---|---:|---:|---:|---:|
| Base | 63.9 | 84.1 | 49.7 | 82.8 |
| Full SFT | 61.0 | 83.1 | 44.4 | 83.0 |
| Short SFT start | 63.1 | 83.6 | 45.9 | 76.3 |
| SFT, 180 updates | 62.4 | 84.5 | 46.7 | 77.0 |
| DPO, 180 updates | 64.0 | 83.5 | 49.0 | 82.3 |
| Outcome-only | 62.7 ± 0.8 | 83.6 ± 0.5 | 45.7 ± 0.5 | 73.7 ± 6.7 |
| WDO | 62.1 ± 1.3 | 84.1 ± 0.6 | 45.8 ± 0.3 | 72.0 ± 6.5 |

Paired WDO-minus-outcome changes (percentage points), seeds 0–4:

| Benchmark | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---:|---:|---:|---:|---:|
| MMLU | −1.4 | −0.6 | −0.4 | +0.6 | −1.1 |
| GSM8K | 0.0 | 0.0 | +0.4 | +2.2 | −0.2 |
| PopQA | −0.1 | −0.2 | +1.2 | +0.1 | −0.5 |

Mean unparsed / length-truncated shares (%):

| Method | MMLU | GSM8K | PopQA |
|---|---:|---:|---:|
| Base | 0.7 / 0.9 | 0.4 / 0.0 | 0.2 / 0.0 |
| Outcome-only | 3.1 / 3.4 | 0.8 / 0.2 | 3.7 / <0.1 |
| WDO | 4.9 / 5.2 | 0.7 / 0.3 | 3.6 / 0.1 |

## Observations

1. GSM8K accuracy remains near 84% for base, short SFT and both GRPO arms. The low marker-only
   scores reflect frequent boxed answers, rather than a comparable loss of arithmetic accuracy.
2. MMLU drops from 63.9% for base to 62.7% for outcome-only and 62.1% for WDO. WDO also has more
   unparsed and truncated responses, so this is not a pure measure of lost knowledge.
3. Both GRPO arms stay near short SFT on PopQA, about four points below base. WDO-minus-outcome
   differences change sign across seeds on all three benchmarks.

## Limitations

These are zero-shot subset evaluations. PopQA covers the selected matched-test questions, not the
full benchmark. GRPO seeds share a warm start and screen; direct baselines have one seed.
Question-bootstrap intervals in the generated report do not measure training-seed uncertainty.
