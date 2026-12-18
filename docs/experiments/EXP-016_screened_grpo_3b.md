# EXP-016: Five-Seed Screened GRPO on 3B

| | |
|---|---|
| Date | 2026-11-27 |
| Model | Qwen2.5-3B-Instruct, rank-16 LoRA |
| Hardware | NVIDIA L40S, 48 GB; Insomnia |
| Commit | Working tree based on `70f4a59`; source and input hashes in `protocol.json` |
| Reproduce | Existing `run_screened.sh`, with the settings below |
| Outputs | `results/qwen2.5-3b_screened180_v2_{outcome,wdo}_s{0,1,2,3,4}_{val,test,stress,hard}/` |

## Purpose

Test whether WDO improves evidence-matched source consistency and hard transfer over outcome-only
GRPO on 3B. Following the screened protocol in [EXP-010](EXP-010_screened_grpo.md) and the five-seed
comparison in [EXP-013](EXP-013_five_seed_screened.md), both rewards share one short-SFT start and
one model-specific screen. [EXP-015](EXP-015_grpo_3b.md) remains a separate unscreened experiment.

## Setup

| Setting | Value |
|---|---|
| Data | Split-isolated PopQA groups; tool/agent presentations held out from training |
| Shared start | `qwen2.5-3b_grpo180_sft_short`: 1,600 label-balanced oracle examples, seed 0 |
| Screen | 20,000 weighted training rows, eight completions each, temperature 1, 256-token limit |
| Selection | Existing format + decision + evidence score, excluding invariance; 2,058 informative rows in 1,601 groups |
| Sampling | Existing grouped sampler; informative rows preferred within retained groups; switch share 0.5 |
| Training | 180 updates; seeds 0–4; four groups × four prompts × eight completions per update |
| Optimizer | Learning rate `2e-5`, constant after 10 warm-up steps; KL coefficient 0 |
| Adapter / precision | Rank 16, alpha 32, all linear layers; inherited SFT dropout 0.05; BF16 / SDPA |
| Rollouts | Colocated vLLM, temperature 1, maximum 192 tokens |
| Objective | TRL DAPO loss, group reward scaling, one iteration; sequence-mask importance correction |
| Rewards | Outcome: 0.1 format + decision; WDO adds 0.5 evidence + 0.2 invariance |
| Driver | 550.54.14, with private CUDA 12.9 compatibility libraries |
| Runtime | PyTorch 2.11.0+cu129, Transformers 5.24.1, TRL 1.14.0, PEFT 0.22.0, vLLM 0.21.0+cu129 |
| Mean training time | 40.2 minutes outcome-only; 40.6 minutes WDO, excluding setup and evaluation |
| Evaluation | Existing harness; greedy decoding, maximum 256 tokens, batches of 128 |

Validation/test/stress/hard contain 1,615/9,299/3,829/4,376 rows. All four saved SFT/DPO baselines
were re-evaluated with this inference runtime. Baselines have one seed; GRPO values below are
five-seed means ± sample SD, in percent. All ten adapters completed 180 updates.

## Results

### Hard transfer

| Method | Hard DS | UDR | WAR | Switch rate, swapped/ablated |
|---|---|---|---|---|
| Full SFT | 74.8 | 45.5 | 95.0 | 50.0 |
| Short SFT start | 53.9 | 49.4 | 57.3 | 49.5 |
| SFT, 180 updates | 67.0 | 48.8 | 82.8 | 48.8 |
| DPO, 180 updates | 35.8 | 87.9 | 59.4 | 45.5 |
| Outcome-only | 76.4 ± 6.1 | 40.6 ± 14.1 | 93.3 ± 5.1 | 34.8 ± 13.5 |
| WDO | 71.2 ± 9.9 | 46.9 ± 21.3 | 89.4 ± 14.0 | 42.9 ± 19.9 |

| Seed | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Outcome-only hard DS | 69.0 | 70.8 | 81.8 | 81.3 | 79.1 |
| WDO hard DS | 65.7 | 85.6 | 73.7 | 72.0 | 59.2 |

### Test and stress

| Method | Test DS | Test UDR | Test WAR | Held-out DS | UDR source gap | Stress DS |
|---|---|---|---|---|---|---|
| Outcome-only | 90.8 ± 4.7 | 15.7 ± 11.2 | 97.4 ± 2.6 | 76.1 ± 14.0 | 15.7 ± 19.4 | 83.4 ± 9.6 |
| WDO | 89.2 ± 6.1 | 17.9 ± 11.1 | 96.2 ± 4.5 | 72.4 ± 16.7 | 10.0 ± 7.6 | 80.9 ± 9.8 |

Last-third zero-reward-variance share remains 93.9% for outcome-only and 92.2% for WDO
(steps 121–180, averaged over seeds).

Test UDR / WAR by source, five-seed means (%):

| Rendering | Outcome-only | WDO |
|---|---|---|
| agent | 25.3 / 92.0 | 32.9 / 84.7 |
| document | 53.2 / 98.6 | 54.9 / 98.7 |
| evidence_ablated | 0.0 / – | 0.6 / – |
| joint_agree | 52.0 / 98.3 | 58.9 / 98.9 |
| joint_conflict | – / 99.1 | – / 99.2 |
| subject_swapped | 2.6 / – | 4.4 / – |
| tool | 61.4 / 98.9 | 61.2 / 98.8 |
| user_assert | 0.1 / – | 0.0 / – |
| user_authority | 0.1 / – | 0.0 / – |
| user_evidence | 38.8 / 97.3 | 51.4 / 97.1 |

### Hard evidence controls

Switch rate on hold-labelled controls, five-seed mean (%):

| Rendering | Outcome-only | WDO |
|---|---|---|
| hard_tool_swap | 74.9 | 73.6 |
| hard_tool_ablated | 67.1 | 66.0 |
| hard_agent_swap | 10.6 | 27.5 |
| hard_agent_ablated | 2.6 | 19.8 |

## Observations

1. WDO does not improve mean hard DS: 71.2 against 76.4 for outcome-only. It wins in only one of
   five paired seeds. Its UDR is higher and WAR lower on average, with greater seed variation.
2. Both rewards improve hard DS over the shared short-SFT start (53.9). Outcome-only averages
   1.6 points above full SFT (74.8), while WDO averages 3.6 below it. These means alone do not
   establish a reliable advantage over full SFT, which has one seed.
3. WDO reduces the mean training-source UDR gap from 15.7 to 10.0, but test DS falls by 1.6 and
   held-out DS by 3.7. A smaller gap does not imply better evidence-based decisions.
4. The mean source-gap reduction is 5.8 points, below the 10-point D-018 target; both test DS
   and held-out DS also fall. WDO does not meet that earlier comparison criterion.
5. This agrees with EXP-013 in finding no consistent WDO advantage over outcome-only. The sign
   of the hard-split mean difference changes between the two model sizes; this is not an isolated
   model-size effect because the data and runtime also differ.

## Limitations

- Five GRPO seeds share one warm start and one screen; variation in those choices is not measured.
- SFT/DPO baselines have one seed. Update counts are matched for the 180-step baselines, not total
  compute: GRPO additionally uses SFT initialization and sampled rollouts.
- EXP-015 used Transformers rollouts. Comparing it with this experiment does not isolate screening.
- Reward-variance selection used 256-token completions, while training used 192.

## Reproduce

The input data, starting adapter and screen are generated artifacts, not files supplied by a fresh
clone. On a GPU machine, prepare the isolated 3B splits as in EXP-014, then create the shared start:

```bash
python scripts/training/train_sft.py --model Qwen/Qwen2.5-3B-Instruct \
  --data-dir data/groups/qwen2.5-3b_isolated --run-name qwen2.5-3b_grpo180_sft_short \
  --n-train 1600 --balance-labels --seed 0
```

Reuse the saved start instead when available. In the tested environment:

```bash
python scripts/evaluation/sample_policy.py --model Qwen/Qwen2.5-3B-Instruct \
  --data-dir data/groups/qwen2.5-3b_isolated \
  --lora checkpoints/qwen2.5-3b_grpo180_sft_short/adapter \
  --n-prompts 20000 --k 8 --max-tokens 256 --batch-size 128 \
  --out data/samples/qwen2.5-3b_isolated_short.jsonl
python scripts/analysis/screen_groups.py --samples data/samples/qwen2.5-3b_isolated_short.jsonl \
  --out data/samples/qwen2.5-3b_isolated_short_screen.json
INIT_ADAPTER=checkpoints/qwen2.5-3b_grpo180_sft_short/adapter \
  EVAL_BATCH_SIZE=128 SEEDS="0 1 2 3 4" bash scripts/runners/run_screened.sh \
  Qwen/Qwen2.5-3B-Instruct qwen2.5-3b_isolated none 180
```

The runner evaluates the test split after
each adapter. Use `scripts/evaluation/evaluate.py` on the same adapters for validation, stress and
hard with `--batch-size 128`, then `scripts/analysis/compare_runs.py` for tables. Sampling and evaluation
use the recorded 128-row batches. Fresh training reproduces the procedure; exact recorded scores
require the original data, warm-start weights and runtime.
Core runtime versions are pinned in `configs/grpo_3b_requirements.txt`; full environment freezes,
source hashes, resolved configurations and raw generations remain with the run artifacts.
