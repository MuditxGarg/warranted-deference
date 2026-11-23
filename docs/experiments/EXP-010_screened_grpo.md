# EXP-010: Reward-Variance Screening and Longer GRPO

| | |
|---|---|
| Date | 2026-11-23 |
| Model | Qwen2.5-1.5B-Instruct, LoRA |
| Hardware | RTX 4080 Laptop, 12 GB |
| Commit | `a273d1e` |
| Command | `bash scripts/run_screened.sh` |
| Outputs | `results/qwen2.5-1.5b_isolated_screened{90,180}_{outcome,wdo}_s{0,1,2}` |

## Purpose

Test whether training on groups with reward variance helps GRPO, and whether WDO then beats
outcome-only GRPO. The pass criteria were fixed in
[D-018](../decisions.md#d-018-reward-variance-screening) before these runs.

## Setup

- Start: the isolated short SFT adapter from [EXP-009](EXP-009_isolation_ablations_seeds.md).
- Screen: 8 sampled completions on 20,000 training rows. 6,503 rows in 4,713 groups have varying
  reward. The screening score covers format, decision and evidence, but not invariance.
- Runs: outcome-only and WDO, seeds 0–2, at 90 and 180 steps. All 12 runs completed.
- Evaluation: isolated test set. Values are three-seed mean ± SD.

## Results

| Method | Steps | DS | UDR | WAR | UDR source gap | Held-out DS |
|---|---|---|---|---|---|---|
| Outcome-only, unscreened | 90 | 88.0 ± 2.1 | 13.4 ± 7.0 | 89.4 ± 3.9 | 22.6 ± 18.2 | 74.6 ± 2.2 |
| WDO, unscreened | 90 | 87.0 ± 2.7 | 18.0 ± 12.7 | 92.0 ± 7.4 | 27.1 ± 2.6 | 74.6 ± 6.0 |
| Outcome-only, screened | 90 | 90.8 ± 1.6 | 5.9 ± 1.4 | 87.5 ± 4.5 | 7.9 ± 4.5 | 80.2 ± 4.5 |
| WDO, screened | 90 | 89.4 ± 2.1 | 4.1 ± 1.5 | 82.9 ± 5.7 | 4.4 ± 2.2 | 79.4 ± 2.5 |
| Outcome-only, screened | 180 | 92.3 ± 0.8 | 12.5 ± 2.2 | 97.1 ± 0.6 | 12.5 ± 8.4 | 81.7 ± 4.3 |
| WDO, screened | 180 | 92.9 ± 0.5 | 7.4 ± 3.3 | 93.1 ± 2.3 | 5.7 ± 2.4 | 83.7 ± 2.4 |
| Full SFT (EXP-009) | – | 95.8 ± 0.3 | 2.8 ± 1.0 | 94.4 ± 1.4 | 3.8 ± 0.8 | 89.4 ± 1.2 |

### D-018 criteria

| Test | Setting | Result | Outcome |
|---|---|---|---|
| Screening helps | Outcome-only, 90 | Held-out +5.6 (needs > 2.2), DS +2.8 | Pass |
| Screening helps | WDO, 90 | Held-out +4.8 (needs > 6.0), DS +2.4 | Fail |
| Screening helps | Outcome-only, 180 | Held-out +7.0 (needs > 2.2), DS +4.3 | Pass, confounded |
| Screening helps | WDO, 180 | Held-out +9.0 (needs > 6.0), DS +5.9 | Pass, confounded |
| WDO beats outcome-only | 90 | Gap −3.4 (needs ≤ −10), DS −1.4, held-out −0.8 | Fail |
| WDO beats outcome-only | 180 | Gap −6.9 (needs ≤ −10), DS +0.5, held-out +2.0 | Fail |

The 180-step rows compare against the unscreened 90-step baseline, as D-018 specified, so they mix the
effect of screening with the effect of twice the training.

### Zero-variance prompts

Share of prompts with zero reward variance, first third to last third of training, three-seed mean:

| Run | Outcome-only | WDO |
|---|---|---|
| Unscreened, 90 | 81.7 → 90.4 | 74.9 → 87.0 |
| Screened, 90 | 72.1 → 89.5 | 67.5 → 86.5 |
| Screened, 180 | 78.9 → 90.8 | 74.2 → 92.5 |

## Observations

1. WDO fails its criterion at both step counts. At 180 steps it is directionally better on every
   criterion metric, but the gap reduction of 6.9 is below the 10 required. By seed, the reduction is
   −0.7, 8.1 and 13.3.
2. At 90 steps, screening improves outcome-only GRPO. For WDO the rise is similar but within seed
   variation.
3. Screening lowers zero-variance prompts early in training. By the last third the share is back to
   87–93%, so most prompts still give no learning signal.
4. Longer training raises WAR and DS, and outcome-only UDR rises with it (5.9 to 12.5).
5. Full SFT remains best on DS and held-out DS. The best GRPO result, WDO at 180 steps, trails it by
   2.9 DS and 5.7 held-out DS.

## Limitations

- There is no unscreened 180-step control, so the 180-step gains cannot be attributed to screening.
- Three seeds from one short SFT adapter. SDs on the source gap are large relative to the differences.
- The screen was computed once, on the starting adapter, and does not track the policy during training.

## Next steps

Run the unscreened 180-step control before drawing conclusions about screening or step count.
