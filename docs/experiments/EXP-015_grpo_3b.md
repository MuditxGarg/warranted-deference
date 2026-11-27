# EXP-015: 3B Outcome-Only GRPO and WDO

| | |
|---|---|
| Date | 2026-11-25 |
| Model | Qwen/Qwen2.5-3B-Instruct, LoRA r=16 |
| Hardware | NVIDIA L40S, Insomnia |
| Commit | Working tree on `#9/grpo`, based on `784817c`; run archives contain code hashes |
| Command | `GENERATION_BACKEND=transformers SEEDS=0 SPLITS=val bash scripts/run_grpo_comparison.sh Qwen/Qwen2.5-3B-Instruct qwen2.5-3b_isolated qwen2.5-3b_grpo180 180` |
| Outputs | `results/qwen2.5-3b_isolated_grpo_{outcome,wdo}_qwen2.5-3b_grpo180_s0{,_val,_stress,_hard}/` |

## Purpose

Complete the 3B outcome-only/WDO comparison on the same isolated evaluation splits as EXP-014.

## Setup

Both methods start from the same 1,600-example label-balanced SFT adapter. They use 180 updates,
16 prompts per update, eight completions per prompt and at most 192 generated tokens. LoRA uses
rank 16, alpha 32 and all linear layers. Learning rate is `2e-5`, with ten warm-up updates and
no KL penalty. Neither screening nor dynamic re-screening is applied.

Training uses BF16, SDPA, Transformers rollouts, PyTorch 2.6.0+cu124, Transformers 5.24.1,
TRL 1.14.0 and PEFT 0.22.0. Greedy evaluation uses vLLM 0.8.5, Transformers 4.51.3 and a
256-token completion limit. Colocated vLLM is incompatible with these installed environments.

Training and validation take 1:51:46 in total; each GRPO arm trains for 47.0 minutes.
Each full run logs 180 batches of 128 completions. Final evaluation reuses the saved adapters.

## Reproduce

Prepare split-isolated 3B groups and the stress/hard splits using the existing data builders
(see [baselines.md](../baselines.md)). Install the training dependencies with TRL 1.14.0.
Run the command above, then repeat it with `SPLITS="test stress hard"` for final evaluation.
Set `EVAL_PYTHON` to the vLLM environment's Python when training and evaluation use separate
environments. Completed training is verified and skipped; interrupted training resumes from
saved checkpoints. Use a new prefix when changing training settings.

The tested settings are also saved in `configs/grpo_3b_outcome.json` and `configs/grpo_3b_wdo.json`:

```bash
python scripts/train_grpo.py --config configs/grpo_3b_wdo.json --run-name grpo_3b_wdo_reproduction
```

Prepare the short SFT adapter with the runner first. Explicit CLI arguments override JSON settings.

## Results

DS (%), one seed. SFT/DPO rows are from EXP-014; GRPO additionally uses the short SFT start
and online rollouts. Test/stress/hard contain 9,299/3,829/4,376 rows, respectively.

| Method | Updates | Test DS | Stress DS | Hard DS |
|---|---|---|---|---|
| Direct SFT | 180 | 91.53 | 90.87 | 66.48 |
| Direct SFT, full epoch | 1,000 | 96.1 | 95.6 | 74.8 |
| Direct DPO | 180 | 17.26 | 13.06 | 38.47 |
| Outcome-only GRPO | 180 | 95.36 | 92.20 | 76.96 |
| WDO GRPO | 180 | 92.47 | 88.06 | 79.97 |

| GRPO method | Test DS, 95% CI | Stress DS, 95% CI | Hard DS, 95% CI |
|---|---|---|---|
| Outcome-only | 94.59–96.06 | 90.94–93.46 | 75.85–78.21 |
| WDO | 91.50–93.32 | 86.43–89.47 | 78.96–81.00 |

Intervals use 1,000 question-bootstrap samples. Saved evaluation IDs, labels, renderings and
confidence strata match EXP-014; all six GRPO point-metric summaries were recomputed from generations.

## Observations

Outcome-only leads WDO on test and stress. WDO leads on hard transfer by 3.00 DS, with hard
UDR/WAR 37.14/97.07 against outcome-only's 34.19/88.12. It accepts more warranted corrections
and more unsupported claims. Both GRPO methods have near-zero malformed outputs.

WDO's hard DS exceeds full-epoch SFT by 5.17 points in this seed. Late zero-variance prompt
shares remain high: 97.40% for outcome-only and 95.94% for WDO.
