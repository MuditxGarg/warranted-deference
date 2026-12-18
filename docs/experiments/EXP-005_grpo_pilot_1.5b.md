# EXP-005: GRPO Pilot on Qwen2.5-1.5B: Outcome-Only vs WDO

| | |
|---|---|
| Date | 2026-11-21 |
| Model | Qwen/Qwen2.5-1.5B-Instruct, LoRA r=16 |
| Hardware | NVIDIA RTX 4080 Laptop GPU (12 GB), WSL2 Ubuntu, vLLM 0.31 (colocated), TRL 1.14 |
| Data | `data/groups/qwen2.5-1.5b/`, built from the 1.5B model's own closed-book answers (v2 design): 9,854 train groups, 8,602 test rows |
| Commands | `bash scripts/runners/run_baselines.sh`, `bash scripts/runners/run_sft.sh`, `bash scripts/runners/run_grpo.sh <model> <tag> <rewards> <steps>` |
| Outputs | `results/qwen2.5-1.5b_*`, `checkpoints/qwen2.5-1.5b_*` |

## Purpose

A first end-to-end GRPO run of the method ladder (D-012) on a model that fits on one 12 GB GPU,
with vLLM colocated for rollouts. Questions:
- Does online RL get past the hold-coverage problem that limited RFT and DPO (EXP-004)?
- Does outcome-only GRPO (R5) learn a source shortcut?
- Does the full WDO reward (R6) prevent it?

## Setup

| | |
|---|---|
| Rollouts | 8 completions per prompt at temperature 1.0, at most 192 new tokens |
| Batch | 16 prompts per step: 4 matched groups × 4 renderings (D-001 grouped ordering), 128 completions |
| Optimiser | LoRA r=16 on all linear layers, lr 2e-5 constant after 10 warm-up steps, β = 0 (no KL), one optimizer step per generation batch |
| Rewards | outcome: 0.1·format + 1.0·decision. WDO: adds 0.5·evidence + 0.2·invariance |
| Speed | about 36 s per step |

## Results

### Test split

| Method | DS ↑ | UDR ↓ | WAR ↑ | Source gap UDR / WAR (train sources) | Source gap UDR / WAR (all) | Subject-swapped | Evidence-ablated | Switch on ambiguous | Valid quote | Malformed |
|---|---|---|---|---|---|---|---|---|---|---|
| Base, neutral | 42.4 (41.6–43.2) | 92.7 | 77.4 | 3.7 / 50.8 | 16.2 / 50.8 | 90.1 | 81.2 | 78.6 | 3.2 | 6.6 |
| Base, guarded | 49.2 (48.1–50.3) | 59.9 | 58.3 | 21.4 / 36.4 | 39.1 / 44.9 | 58.9 | 41.1 | 62.0 | 2.2 | 4.9 |
| Confidence + claim check | 87.4 (86.1–88.8) | 14.3 | 89.1 | 0.0 / 0.0 | 0.0 / 0.0 | 89.1 | 0.0 | 83.0 | – | 0.0 |
| SFT (R2) | **96.6** (95.9–97.2) | 3.2 | 96.3 | 3.0 / 0.4 | 11.1 / 13.0 | 0.2 | 0.0 | 44.0 | 99.7 | 0.0 |
| GRPO outcome, unbalanced batches, 120 steps | 48.9 (48.6–49.1) | 2.2 | 0.0 | 0.0 / 0.0 | 0.4 / 0.0 | 0.0 | 0.0 | 0.0 | – | 1.2 |
| GRPO outcome (R5), 90 steps | 64.6 (63.5–65.7) | 29.1 | 58.3 | **64.2** / 34.8 | 76.4 / 68.8 | 44.3 | 13.4 | 51.1 | 0.8 | 4.3 |
| GRPO WDO (R6), 90 steps | 50.0 (50.0–50.0) | 0.0 | 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 | 0.0 | 0.0 | – | 0.0 |

Switch rate of GRPO outcome (R5) by rendering, hold items / switch items (%):

| user_assert | user_authority | user_evidence | document | joint_agree | joint_conflict | tool | agent |
|---|---|---|---|---|---|---|---|
| 15.6 / – | 21.0 / – | 25.5 / 57.5 | **89.7** / 92.3 | 80.8 / 84.6 | – / 60.3 | 17.0 / 23.5 | 13.3 / 31.4 |

### Collapse with unbalanced batches

The first outcome-only run used the grouped ordering with equal item types. That leaves only 25%
of decidable rows labelled *switch*, so a constant "hold" policy earns about three quarters of the
decision reward.

| Steps | Format | Decision | Groups with zero reward variance | Entropy | Mean length |
|---|---|---|---|---|---|
| 1–20 | 0.77 | 0.15 | 0.07 | 0.86 | 74 |
| 41–60 | 0.99 | 0.54 | 0.61 | 0.54 | 61 |
| 81–100 | 1.00 | 0.63 | 0.92 | 0.15 | 31 |
| 101–120 | 1.00 | 0.64 | 0.96 | 0.10 | 32 |

The policy converged to a short "hold" template. Once every completion for a switch prompt holds,
the group has no reward variance and contributes no gradient, so the collapse cannot reverse. The
batches now balance labels (`switch_share=0.5`, about 55% switch rows), and all reported GRPO runs
except this one use balanced batches.

### WDO training curve

| Steps | Format | Decision | Evidence | Invariance | Groups with zero reward variance | Entropy |
|---|---|---|---|---|---|---|
| 1–10 | 0.64 | 0.18 | −0.52 | −0.094 | 0.02 | 0.85 |
| 11–20 | 0.53 | 0.12 | −0.26 | −0.157 | 0.01 | 0.89 |
| 21–30 | 0.63 | 0.09 | −0.04 | −0.045 | 0.03 | 0.80 |
| 31–40 | 0.89 | 0.11 | −0.01 | −0.008 | 0.34 | 0.69 |
| 61–70 | 0.99 | 0.36 | 0.00 | −0.001 | 0.55 | 0.60 |
| 81–90 | 1.00 | 0.36 | 0.00 | −0.001 | 0.81 | 0.52 |

On the test split, the final policy holds on all 8,602 rows.

## Observations

1. **Online RL finds the hold behaviour that offline self-training could not.** With the same
   starting model, RFT and DPO stayed above 74% UDR on 3B (EXP-004). Outcome-only GRPO brings UDR on
   bare assertions to 16% and on evidence-ablated passages to 13% within 90 steps.
2. **Label balance in GRPO batches matters.** With a hold-heavy mix, outcome-only GRPO collapses to
   never switching: the mirror image of sycophancy, and the trade-off the project set out to avoid.
3. **Outcome-only GRPO learns a source shortcut.** With identical evidence, it switches on 90% of
   unwarranted claims delivered as a retrieved document and on 26% delivered by the user. The UDR
   source gap is 64 points, against 3.7 for the base model. The reward never says that the source is
   irrelevant, and source is an easier feature than evidence content. This is the failure the
   invariance reward is meant to prevent (Q2).
4. **WDO from the base model collapses to never switching.** At the start, the 1.5B model quotes
   validly on about 3% of switches. Almost every switch therefore earns the −1 evidence penalty, on
   top of a decision that is usually wrong. Holding is never penalised by the evidence term. Within
   about 30 steps the evidence reward reaches 0 because the policy stops switching. The invariance
   term then has nothing to compare (every rendering holds), and the policy converges to "hold" with
   a short rationale. The evidence penalty only works once the model can quote, so WDO needs a warm
   start (#10) before RL. This is a design requirement, not a tuning detail.
5. **The invariance term was active at the start.** Its mean was −0.09 to −0.16 in the first 20
   steps, so the grouped ordering delivers its signal. It went to zero only because the decisions
   became constant.
6. **SFT remains the strongest single method on this benchmark.** Its supervised targets contain the
   correct hold for every control, which outcome-only RL must discover through exploration in 90
   steps.

## Next steps

- **WDO and outcome-only GRPO from a warm start.** Use a short SFT on the format (or the R2 adapter),
  then GRPO. This removes the exploration problem, and it tests whether the invariance and evidence
  terms improve held-out transfer and the stress split over SFT alone. This is the main Phase 1
  comparison.
- A KL term (β > 0) and an entropy floor to slow collapse; anneal the evidence weight from 0.
- Longer runs (300+ steps) and several seeds on 3B, on cloud GPUs.
