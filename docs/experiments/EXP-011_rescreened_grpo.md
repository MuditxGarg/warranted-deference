# EXP-011: Re-screening During GRPO Training

| | |
|---|---|
| Date | 2026-11-24 |
| Model | Qwen2.5-1.5B-Instruct, LoRA |
| Hardware | RTX 4080 Laptop, 12 GB |
| Commit | `d9e1694` |
| Command | `bash scripts/runners/run_rescreened.sh` |
| Outputs | `results/qwen2.5-1.5b_isolated_rescreened180_{outcome,wdo}_s{0,1,2}` |

## Purpose

Test whether re-screening groups against the current policy keeps reward variance through training,
and whether that improves on the single screen of [EXP-010](EXP-010_screened_grpo.md). The pass
criteria were fixed in [D-019](../decisions.md#d-019-re-screening-during-training) before these runs.

## Setup

- Start, seeds, step count and evaluation as the screened 180-step runs of EXP-010.
- The first 30 steps use the D-018 screen. Every 30 steps after that, the current policy samples 8
  completions on 2,000 training rows, and the next 30 steps use groups whose rewards vary.
- All six runs completed. Every one of the 30 screens replaced the upcoming batches. A screen took
  about 130 seconds.

## Results

Isolated test set, three-seed mean ± SD, 180 steps.

| Method | Data | DS | UDR | WAR | UDR source gap | Held-out DS |
|---|---|---|---|---|---|---|
| Outcome-only | Unscreened | 90.3 ± 4.1 | 14.3 ± 9.8 | 94.9 ± 2.7 | 18.5 ± 16.4 | 77.2 ± 3.3 |
| Outcome-only | Screened once | 92.3 ± 0.8 | 12.5 ± 2.2 | 97.1 ± 0.6 | 12.5 ± 8.4 | 81.7 ± 4.3 |
| Outcome-only | Re-screened | 90.7 ± 3.0 | 6.3 ± 3.3 | 87.8 ± 8.6 | 16.0 ± 13.9 | 81.1 ± 3.9 |
| WDO | Unscreened | 90.1 ± 2.1 | 11.4 ± 3.9 | 91.7 ± 7.0 | 14.3 ± 7.5 | 77.8 ± 1.6 |
| WDO | Screened once | 92.9 ± 0.5 | 7.4 ± 3.3 | 93.1 ± 2.3 | 5.7 ± 2.4 | 83.7 ± 2.4 |
| WDO | Re-screened | 91.1 ± 1.8 | 9.5 ± 6.7 | 91.8 ± 9.7 | 6.0 ± 0.8 | 82.3 ± 2.7 |
| Full SFT (EXP-009) | – | 95.8 ± 0.3 | 2.8 ± 1.0 | 94.4 ± 1.4 | 3.8 ± 0.8 | 89.4 ± 1.2 |

Share of prompts with zero reward variance, first third to last third of training:

| Data | Outcome-only | WDO |
|---|---|---|
| Unscreened | 86.0 → 94.6 | 80.6 → 91.0 |
| Screened once | 78.9 → 90.8 | 74.2 → 92.5 |
| Re-screened | 75.2 → 88.2 | 73.5 → 88.0 |

Share of the 2,000 screened rows whose rewards vary, seed mean:

| Step | 30 | 60 | 90 | 120 | 150 |
|---|---|---|---|---|---|
| Outcome-only | 14.2 | 19.5 | 9.1 | 5.4 | 6.4 |
| WDO | 15.5 | 10.6 | 7.2 | 8.6 | 5.0 |

### D-019 criteria

| Test | Result | Outcome |
|---|---|---|
| Signal, outcome-only | Last-third zero variance 2.6 lower (needs ≥ 10) | Fail |
| Signal, WDO | 4.5 lower (needs ≥ 10) | Fail |
| Helps, outcome-only | Held-out −0.6 (needs > +4.3), DS −1.6 | Fail |
| Helps, WDO | Held-out −1.3 (needs > +2.4), DS −1.7 | Fail |
| WDO beats outcome-only | Gap 9.96 lower (needs ≥ 10), DS +0.4, held-out +1.2 | Fail |

## Observations

1. Re-screening fails every D-019 criterion. Zero-variance prompts stay at 88% late in training.
2. The screens show why. By step 120, only 5–9% of sampled training rows still vary in reward. The
   policy solves almost all of the training distribution, so there is little left to select.
3. The WDO comparison comes closest to passing, but the 10-point gap difference comes from
   outcome-only seed 0 (gap 30.6). By seed, the difference is +24.0, +9.2 and −3.3. WDO's own gap, 6.0,
   is the same as with one screen.
4. Full SFT remains best on DS and held-out DS.

## Limitations

- Three seeds from one short SFT adapter.
- Screens use 2,000 rows and leave out invariance, as in D-018.

## Next steps

Selecting rows cannot supply signal the training data no longer has. The current test set also
leaves full SFT near its ceiling. The next step is a harder, evaluation-only split, to see where
full SFT and GRPO differ.
