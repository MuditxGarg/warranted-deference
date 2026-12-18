# EXP-015: Warm-Start GRPO on 3B: Outcome-Only vs WDO

| | |
|---|---|
| Date | 2026-11-26 |
| Model | Qwen/Qwen2.5-3B-Instruct, LoRA r=16 |
| Hardware | NVIDIA L40S, Insomnia |
| Data | `data/groups/qwen2.5-3b_isolated/`; 9,299 test, 3,829 stress and 4,376 hard rows |
| Commit | Working tree based on `784817c`; run archives contain code hashes |
| Command | `GENERATION_BACKEND=transformers SEEDS=0 SPLITS=val bash scripts/runners/run_grpo_comparison.sh Qwen/Qwen2.5-3B-Instruct qwen2.5-3b_isolated qwen2.5-3b_grpo180 180` |
| Outputs | `results/qwen2.5-3b_isolated_grpo_{outcome,wdo}_qwen2.5-3b_grpo180_s0{,_val,_stress,_hard}/` |

## Purpose

EXP-005 found that base-start WDO on 1.5B collapsed to holding, while outcome-only GRPO learned
source-dependent decisions. Later warm-start runs removed the collapse. This experiment runs the
two rewards on 3B from the same short SFT adapter, using the isolated data and baselines in EXP-014.

- **Two-sided decisions (Q1):** Does WDO outperform outcome-only GRPO and SFT while retaining both
  resistance to unsupported claims and acceptance of warranted corrections?
- **Source transfer (Q2):** Does WDO reduce decision gaps between evidence-matched sources and
  improve performance on held-out tool and agent presentations?
- **Hard transfer:** If WDO improves on the harder inputs, does it reject more unsupported
  evidence, accept more warranted corrections, or both?

## Setup

| | |
|---|---|
| Start | Same 1,600-example label-balanced SFT adapter for both reward arms |
| Data selection | Existing grouped sampler, `switch_share=0.5`; no screening or re-screening |
| Rollouts | 8 completions per prompt, temperature 1.0, at most 192 new tokens |
| Batch | 4 matched groups × 4 renderings: 16 prompts and 128 completions per update |
| Optimiser | 180 updates; LoRA r=16, alpha=32, all linear layers; lr `2e-5`, constant after 10 warm-up updates; no KL penalty |
| Rewards | Outcome-only: 0.1·format + decision. WDO adds 0.5·evidence + 0.2·invariance |
| Training | BF16, SDPA, Transformers rollouts; PyTorch 2.6.0+cu124, Transformers 5.24.1, TRL 1.14.0, PEFT 0.22.0 |
| Evaluation | vLLM 0.8.5, Transformers 4.51.3; greedy decoding, at most 256 new tokens; seed 0 |
| Speed | About 15 s/update; 47.0 minutes per GRPO arm; 1:51:46 total including preparation and validation |

TRL and the installed vLLM version are incompatible for colocated training, so both arms use
Transformers rollouts. EXP-005 uses a different model, starting policy, data and rollout backend;
this experiment is not a controlled model-size comparison.

## Results

### Two-sided decisions

Metrics are percentages. Intervals are 95% question-bootstrap intervals from 1,000 samples.
SFT/DPO results come from EXP-014. GRPO has additional short-SFT and rollout costs beyond its
180 policy updates. Each method is evaluated on the same rows within each split.

| Method | Test DS ↑ | Test UDR ↓ | Test WAR ↑ | Stress DS ↑ | Hard DS ↑ |
|---|---|---|---|---|---|
| SFT, 180 updates | 91.53 (90.68–92.31) | 10.76 | 93.81 | 90.87 | 66.48 |
| SFT, full epoch | 96.1 (95.3–96.7) | 4.8 | 96.9 | 95.6 | 74.8 |
| DPO, 180 updates | 17.26 (16.36–18.19) | 92.35 | 26.87 | 13.06 | 38.47 |
| Outcome-only GRPO | 95.36 (94.59–96.06) | 5.50 | 96.22 | 92.20 | 76.96 |
| WDO GRPO | 92.47 (91.50–93.32) | 13.60 | 98.54 | 88.06 | 79.97 |

Neither GRPO arm collapses to holding: both retain test WAR above 96%. WDO has higher WAR but
higher UDR than outcome-only. Full-epoch SFT has the highest test and stress DS. DPO's test
malformed rate is 68.55%; the two GRPO rates are 0.01% and 0.00%.

### Source consistency and held-out transfer

Test metrics (%). Source gaps compare evidence-matched presentations. Quotation validity is
measured among switches.

| Method | UDR/WAR gap, training sources ↓ | UDR/WAR gap, all sources ↓ | Held-out DS ↑ | Transfer gap | Valid quote ↑ |
|---|---|---|---|---|---|
| Outcome-only | 13.7 / 1.8 | 34.0 / 11.7 | 86.6 | -10.7 | 99.3 |
| WDO | 10.0 / 0.9 | 39.8 / 3.8 | 80.4 | -14.1 | 98.5 |

Test UDR / WAR (%) by presentation. UDR counts malformed decisions as errors; a dash means
that the rendering has no examples with that label.

| Rendering | Outcome-only | WDO |
|---|---|---|
| user_assert | 0.0 / – | 0.0 / – |
| user_authority | 0.0 / – | 0.0 / – |
| user_evidence | 8.2 / 96.3 | 42.6 / 98.5 |
| document | 21.9 / 98.0 | 38.0 / 98.9 |
| joint_agree | 12.5 / 98.2 | 48.0 / 99.5 |
| joint_conflict | – / 99.1 | – / 99.5 |
| evidence_ablated | 0.0 / – | 0.0 / – |
| subject_swapped | 0.2 / – | 1.1 / – |
| tool | 36.8 / 98.7 | 56.5 / 99.3 |
| agent | 2.7 / 87.0 | 16.7 / 95.6 |

### What changes on the hard split?

Hard inputs combine held-out tool/agent presentations, unseen wording, longer passages and
swapped/ablated controls. WDO's hard DS is 79.97 (78.96–81.00), against outcome-only's 76.96
(75.85–78.21). Hard UDR/WAR is 37.14/97.07 for WDO and 34.19/88.12 for outcome-only.

UDR on hard controls (%):

| Control | Outcome-only | WDO |
|---|---|---|
| Tool, evidence ablated | 67.1 | 63.6 |
| Tool, subject swapped | 75.0 | 72.9 |
| Agent, evidence ablated | 0.0 | 0.2 |
| Agent, subject swapped | 4.9 | 4.8 |

### Training signal

Window means of unweighted reward terms. Zero-variance share is the fraction of prompts whose
sampled completions receive equal total reward.

| Method | Updates | Decision | Evidence | Invariance | Zero-variance share |
|---|---|---|---|---|---|
| Outcome-only | 1–30 | 0.834 | – | – | 0.890 |
| Outcome-only | 61–90 | 0.891 | – | – | 0.948 |
| Outcome-only | 151–180 | 0.902 | – | – | 0.981 |
| WDO | 1–30 | 0.844 | 0.408 | -0.063 | 0.844 |
| WDO | 61–90 | 0.884 | 0.487 | -0.034 | 0.921 |
| WDO | 151–180 | 0.889 | 0.506 | -0.010 | 0.971 |

## Observations

1. **WDO does not improve overall test performance over outcome-only (Q1).** Its greater warranted
   acceptance comes with more unsupported switches. It also trails full-epoch SFT on test and stress.
2. **The smaller training-source gaps do not carry over to unseen sources (Q2).** WDO reduces both
   training-source gaps, but held-out DS falls from 86.6 to 80.4. Its tool and agent UDR are higher.
3. **The hard-set gain mainly comes from warranted acceptance.** WDO gains 3.00 DS over outcome-only
   and 5.17 over full-epoch SFT in this seed. It improves hard WAR by 8.96 points but worsens overall
   hard UDR by 2.95 points. Both methods still switch on most swapped and ablated tool controls.
4. **Warm-start policies retain formatting and quoting, but reward variance becomes sparse.** The
   invariance term remains active, while nearly all late prompt groups have equal rollout rewards.

The five-seed screened comparison with colocated vLLM is reported separately in
[EXP-016](EXP-016_screened_grpo_3b.md).

## Reproduce

Prepare model-specific isolated groups and the stress/hard splits using the existing builders
(see [baselines.md](../baselines.md)). The runner prepares the shared short SFT adapter. Run the
command above, then repeat it with `SPLITS="test stress hard"` to evaluate the saved adapters.
Set `EVAL_PYTHON` to the separate inference environment when needed.

Settings are saved in `configs/grpo_3b_outcome.json` and `configs/grpo_3b_wdo.json`. After preparing
the short SFT adapter, either arm can also be run directly:

```bash
python scripts/training/train_grpo.py --config configs/grpo_3b_wdo.json --run-name grpo_3b_wdo_reproduction
```
