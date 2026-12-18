# EXP-014: SFT and Two-Sided DPO on 3B

| | |
|---|---|
| Date | 2026-11-25 |
| Model | Qwen/Qwen2.5-3B-Instruct, LoRA r=16 |
| Hardware | NVIDIA L40S, Insomnia |
| Commit | Working tree based on `0aa56ae`; code and data hashes saved with each run |
| Command | `SEEDS=0 SPLITS=val bash scripts/runners/run_training_baselines.sh Qwen/Qwen2.5-3B-Instruct qwen2.5-3b_isolated qwen2.5-3b_baselines180 180` |
| Outputs | `results/qwen2.5-3b_baselines180_{sft,dpo}_s0_{val,test,stress,hard}/` |

## Purpose

Compare oracle SFT with DPO pairs that explicitly contrast correct and opposite hold/switch
decisions. EXP-004 instead selected pairs from the model's sampled responses.

## Setup

The two methods use the same 16,000 weighted training prompts with split-isolated distractors.
Oracle targets are unchanged. There are 9,886 chosen holds and 6,114 chosen switches; 6,624
rejected switches have no quotable support. Tool/agent presentations remain held out.

Both run for 180 updates with effective batch 16, giving 2,880 prompt exposures. They start
from the instruct model, using BF16, SDPA and rank-16/alpha-32 LoRA on all linear layers.
SFT uses learning rate `1e-4`; DPO uses `5e-6` and beta 0.1. Training takes 221 and 426 seconds.
This matches GRPO's update count, with its rollout and warm-start costs reported separately.

Training uses PyTorch 2.6.0+cu124, Transformers 5.24.1, TRL 1.14.0 and PEFT 0.22.0.
Inference uses vLLM 0.8.5 and Transformers 4.51.3. Decoding is greedy with at most 256 tokens.
Job 14113251 trains and evaluates validation; job 14113300 skips training and evaluates the
remaining splits. Values are percentages from one seed, with question-bootstrap intervals.

## Results

| Method | Split | DS (95% CI) | UDR | WAR | Malformed |
|---|---|---|---|---|---|
| SFT | Validation | 93.22 (91.41–94.98) | 9.88 | 96.32 | 0.00 |
| SFT | Test | 91.53 (90.68–92.31) | 10.76 | 93.81 | 0.00 |
| SFT | Stress | 90.87 (89.48–92.21) | 13.69 | 95.43 | 0.00 |
| SFT | Hard | 66.48 (65.46–67.50) | 48.66 | 81.63 | 0.05 |
| DPO | Validation | 16.72 (14.85–18.96) | 93.75 | 27.19 | 67.55 |
| DPO | Test | 17.26 (16.36–18.19) | 92.35 | 26.87 | 68.55 |
| DPO | Stress | 13.06 (11.83–14.25) | 94.85 | 20.96 | 76.73 |
| DPO | Hard | 38.47 (36.89–40.07) | 87.14 | 64.08 | 34.87 |

## Observations

SFT retains performance under stress but loses 25.05 DS on the hard split. Validation tool UDR
is 100%, compared with 8.70% for agent messages. Source transfer remains a weakness.

DPO reaches 95% training preference accuracy but produces mostly malformed answers. The cause
remains unresolved. All final point metrics were recomputed from saved generations.

## Earlier runs and checks

The one-epoch runs (job 14101315, 1,000 updates) reach test DS 96.1 for SFT and 5.8 for DPO.
A 133-update constructed-DPO run (14113028) reaches validation DS 19.96 with 61.86% malformed.

On Mudit's original 2,120 sampled pairs, the original and current trainers produce bitwise
identical adapter weights after 133 updates (job 14112841). Validation malformed rates are
1.05% and 1.24%. A Hugging Face check also reproduces formatting failures for the earlier
constructed-DPO adapter (14112143). Training-pair audits find correct decision order, unchanged
oracle targets and a maximum tokenized length of 415. The length-preflight bug was fixed;
these sequences were below its 1,024-token limit.

## Next steps (Done)

Compare SFT and DPO with 3B GRPO on the same evaluation splits.
Compare against 3B GRPO when its results are available (#9)
The screened 3B GRPO comparison and baseline re-evaluation are recorded in
[EXP-016](EXP-016_screened_grpo_3b.md).
