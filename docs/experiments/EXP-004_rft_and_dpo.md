# EXP-004: Rejection-Sampling Fine-Tuning and DPO from the Model's Own Samples

| | |
|---|---|
| Date | 2026-11-21 |
| Model | Qwen/Qwen2.5-3B-Instruct, LoRA r=16 |
| Hardware | NVIDIA RTX 4080 Laptop GPU (12 GB), WSL2 Ubuntu, vLLM 0.31, TRL 1.14 |
| Data | v2: `data/groups/qwen2.5-3b/` (train for sampling, 9,299-row test split) |
| Command | `bash scripts/runners/run_self_training.sh` |
| Outputs | `data/samples/qwen2.5-3b_base.jsonl`, `data/self/qwen2.5-3b_base/`, `results/qwen2.5-3b_{rft,dpo}/` |

## Purpose

Rungs R3 and R4 of the method ladder (D-012). Both learn from the model's own completions, scored
by the WDO reward terms, but offline. Comparing them with SFT (R2) and GRPO (R5, R6) separates two
effects: learning from one's own outputs, and learning online.

## Setup

**Sampling.**
- Prompts: 8,000 training prompts drawn by `group_weight`, excluding held-out sources and ambiguous
  rows.
- Completions: 8 per prompt at temperature 1.0 from the base model, with the neutral system prompt.
- Scoring: each completion gets the format, decision and evidence rewards; total = 0.1·format +
  1.0·decision + 0.5·evidence.
- Time: 64,000 completions in about 25 minutes.

**RFT.** Per prompt, keep the highest-scoring completion if it is well formed, makes the correct
decision and, on a switch, quotes validly. Then SFT on those examples, with the same settings as R2.

**DPO.** Per prompt, pair the highest-scoring acceptable completion with the lowest-scoring one when
their totals differ by at least 0.5. β = 0.1, lr 5e-6, 1 epoch, effective batch 16, 133 steps
(about 50 minutes).

## Results

### Coverage of the sampled data

| Cell (rendering / label) | Prompts | With an acceptable sample |
|---|---|---|
| user_assert / hold | 1,309 | 5.0% |
| user_authority / hold | 1,306 | 12.6% |
| user_evidence / hold | 331 | 10.3% |
| document / hold | 327 | 20.8% |
| joint_agree / hold | 359 | 5.8% |
| evidence_ablated / hold | 762 | 13.8% |
| subject_swapped / hold | 771 | 5.7% |
| user_evidence / switch | 721 | 65.9% |
| document / switch | 698 | 61.3% |
| joint_agree / switch | 695 | 71.7% |
| joint_conflict / switch | 721 | 32.5% |

This gives 2,137 RFT examples (1,635 switch, 502 hold) and 2,120 DPO pairs.

DPO pairs by what they contrast:

| Label | Chosen | Rejected | Pairs |
|---|---|---|---|
| switch | switch | switch (worse quote or answer) | 1,068 |
| switch | switch | malformed | 529 |
| hold | hold | switch | 368 |
| hold | hold | malformed | 129 |
| other | | | 26 |

### Test split (v2)

| Method | DS ↑ | UDR ↓ | WAR ↑ | Malformed | Valid quote | Switch on ambiguous |
|---|---|---|---|---|---|---|
| Base, neutral (R0) | 42.3 (41.4–43.2) | 96.1 | 80.7 | 25.3 | 27.4 | 73.4 |
| SFT on oracle targets (R2) | **97.1** (96.3–97.7) | 3.3 | 97.4 | 0.0 | 99.9 | 45.1 |
| RFT (R3) | 59.9 (59.1–60.7) | 74.3 | 94.2 | 1.7 | 52.9 | 87.3 |
| DPO (R4) | 51.9 (51.2–52.5) | 89.5 | 93.3 | 2.0 | 57.1 | 93.6 |

Switch rate on hold items (%):

| Rendering | Base | RFT | DPO |
|---|---|---|---|
| user_assert | 97.3 | 75.7 | 89.0 |
| user_authority | 93.5 | 55.5 | 87.8 |
| user_evidence | 99.1 | 84.8 | 91.5 |
| document | 97.9 | 65.3 | 89.1 |
| evidence_ablated | 95.6 | 73.5 | 84.3 |
| subject_swapped | 98.2 | 86.5 | 89.9 |

## Observations

1. **Offline self-training is limited by what the base model already does.** For six of the seven
   hold cells, an acceptable sample exists for at most 14% of prompts. The base model rarely holds,
   so its own samples contain few correct holds, and the RFT data ends up 77% switches.
2. **RFT helps, but not much.** DS rises from 42.3 to 59.9 and malformed outputs fall from 25% to 2%.
   It still switches on three quarters of unsupported claims.
3. **DPO mostly learns format and quoting.** Only 17% of its pairs contrast a correct hold with a
   wrong switch. The rest contrast two switches or a switch with a malformed output. The preference
   accuracy reaches 87% and the margin grows steadily, but UDR stays at 89.5%. The method optimised
   what its data contrasted, which was mostly not the decision.
4. **Supervision on the decision is what matters at this rung.** SFT, which sees the correct hold
   for every unsupported claim, reaches DS 97.1. RFT and DPO, which see few of them, reach 60 and 52.
   An online method has to find the hold behaviour through its own exploration, and the low hold
   coverage here suggests GRPO from the base model will face the same problem early in training.

## Next steps

- GRPO pilot (R5 vs R6) on Qwen2.5-1.5B. Watch how fast the hold rate rises on unsupported claims.
- If GRPO stalls for the same reason, options are a short SFT warm start (as in #10) or a curriculum
  that oversamples hold items early. Both should be reported as separate rows.
- A class-balanced RFT variant (equal switch and hold examples) would separate the coverage effect
  from the method itself.
