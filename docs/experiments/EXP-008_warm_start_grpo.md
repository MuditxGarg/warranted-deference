# EXP-008: Warm-Start GRPO

| | |
|---|---|
| Date | 2026-11-22 |
| Model | Qwen2.5-1.5B-Instruct, LoRA |
| Hardware | RTX 4080 Laptop, 12 GB |
| Commit | `16a0636` |
| Command | `bash scripts/runners/run_warm_start.sh` |
| Outputs | `results/qwen2.5-1.5b_grpo_{outcome,wdo}_from_{sft_short,sft}`, `results/qwen2.5-1.5b_sft_short` |

## Purpose

Test the warm start in [D-015](../decisions.md#d-015-warm-start-before-wdo): does WDO avoid the
collapse seen in [EXP-005](EXP-005_grpo_pilot_1.5b.md), and does it improve on SFT?

## Setup

- Starting points: short SFT (1,600 label-balanced rows) and the full SFT adapter.
- GRPO: 90 steps, one seed, label-balanced batches, 8 completions per prompt, no KL term.
- Evaluation: the 1.5B test split, with question-clustered 95% intervals on DS.

## Results

| Run | DS ↑ | UDR ↓ | WAR ↑ | UDR source gap ↓ | Held-out DS ↑ |
|---|---|---|---|---|---|
| Short SFT (start) | 88.5 (87.7–89.2) | 10.5 | 87.5 | 26.6 | 71.1 |
| Short SFT → outcome | 88.2 (87.3–89.0) | 15.1 | 91.5 | 65.3 | 73.3 |
| Short SFT → WDO | 87.1 (85.8–88.2) | 4.6 | 78.7 | 1.8 | 75.3 |
| Full SFT (start) | 96.6 (95.9–97.2) | 3.2 | 96.3 | 3.0 | 92.1 |
| Full SFT → outcome | 96.7 (96.0–97.3) | 5.2 | 98.6 | 4.4 | 93.1 |
| Full SFT → WDO | 91.2 (90.1–92.3) | 0.4 | 82.9 | 1.1 | 83.4 |

Share of prompts with identical reward across all completions, averaged over the last 10 steps:

| Run | Zero-variance prompts |
|---|---|
| Short SFT → outcome | 94% |
| Short SFT → WDO | 84% |
| Full SFT → outcome | 97% |
| Full SFT → WDO | 95% |

## D-015 criteria

| Criterion | Short SFT → WDO | Full SFT → WDO |
|---|---|---|
| No collapse | Pass | Pass |
| Source gap clearly below outcome-only | Pass (1.8 vs 65.3) | Not clear (1.1 vs 4.4) |
| Beats full SFT on held-out sources, keeps overall DS | Fail (75.3 vs 92.1) | Fail (83.4 vs 92.1) |

**WDO does not pass D-015.** Full SFT remains the best method on overall and held-out DS.

## Observations

1. The warm start removes the collapse. Valid quotes on switches are at least 99% for both WDO runs.
2. From the short SFT, WDO keeps the source gap at 1.8 points while outcome-only widens it to 65.3.
   This did not replicate over three seeds on isolated data
   ([EXP-009](EXP-009_isolation_ablations_seeds.md)).
3. WDO makes the model more conservative. It lowers UDR but costs more WAR: from the full SFT, UDR
   falls 2.8 points and WAR falls 13.4.
4. Outcome-only GRPO leaves the full SFT model essentially unchanged, within the interval on DS.
5. Most prompts give GRPO no learning signal, because the sampled completions all earn the same reward.

## Limitations

One seed and 90 steps. The runs do not identify which WDO term causes the loss of WAR.

## Next steps

Run the `no_inv`, `no_ev` and `ungated` ablations from the short SFT to locate the WAR loss, then
adjust that term and repeat over at least 3 seeds.
