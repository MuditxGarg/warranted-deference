# EXP-013: Five-Seed Screened GRPO

| | |
|---|---|
| Date | 2026-11-24 |
| Model | Qwen2.5-1.5B-Instruct, LoRA from `qwen2.5-1.5b_isolated_sft_short` |
| Hardware | RTX 4080 Laptop, 12 GB; about 56 minutes per run |
| Commit | `4ae42ed` |
| Command | `SEEDS="3 4" bash scripts/runners/run_screened.sh Qwen/Qwen2.5-1.5B-Instruct qwen2.5-1.5b_isolated 0900 180`, then `bash scripts/runners/run_hard_eval.sh` on the four new adapters |
| Outputs | `results/qwen2.5-1.5b_isolated_screened180_{outcome,wdo}_s{3,4}{,_hard}/` |

## Purpose

On three seeds, screened WDO beat screened outcome-only on the hard split by 0.3 DS above the margin
([EXP-012](EXP-012_hard_split.md)). This run adds seeds 3 and 4 to test whether that holds. The
criteria were fixed in [D-021](../decisions.md#d-021-five-seed-screened-grpo) before training.

## Setup

Same as the screened 180-step runs in [EXP-010](EXP-010_screened_grpo.md): D-018 screen, short SFT
start, 180 steps, seeds 3 and 4 for both rewards. Each adapter was evaluated on the isolated test set
and the hard split. Values are five-seed means ± SD; full SFT has three seeds.

## Results

### Hard split

| Method | Hard DS | UDR | WAR | Switch rate, swapped and ablated |
|---|---|---|---|---|
| Full SFT (3 seeds) | 80.2 ± 2.1 | 16.2 ± 12.2 | 76.6 ± 7.9 | 18.7 ± 14.3 |
| Outcome-only, screened | 80.3 ± 5.5 | 25.7 ± 15.4 | 86.4 ± 7.4 | 25.2 ± 19.0 |
| WDO, screened | 84.0 ± 3.3 | 18.0 ± 8.8 | 86.1 ± 2.8 | 16.7 ± 9.5 |

| Seed | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Outcome-only hard DS | 73.6 | 75.4 | 86.0 | 84.1 | 82.8 |
| WDO hard DS | 85.7 | 85.4 | 84.8 | 86.1 | 78.2 |
| Outcome-only swap/ablated switch | 52.5 | 35.1 | 13.9 | 4.2 | 20.0 |
| WDO swap/ablated switch | 14.2 | 14.3 | 15.1 | 7.1 | 32.7 |

Switch rate by rendering (%), five-seed mean:

| Method | Tool, swap | Tool, ablated | Agent, swap | Agent, ablated | WAR tool | WAR agent |
|---|---|---|---|---|---|---|
| Outcome-only, screened | 36.0 | 30.0 | 33.1 | 1.6 | 88.0 | 84.7 |
| WDO, screened | 26.8 | 18.7 | 21.1 | 0.2 | 91.9 | 80.3 |

### Isolated test set

| Method | DS | UDR source gap | Held-out DS | Last-third zero-variance share |
|---|---|---|---|---|
| Outcome-only, screened | 92.4 ± 0.6 | 10.3 ± 7.1 | 81.1 ± 3.1 | 90.9% |
| WDO, screened | 92.5 ± 0.6 | 8.6 ± 6.4 | 81.7 ± 3.2 | 92.1% |

### D-021 criteria

| Test | Result | Outcome |
|---|---|---|
| WDO beats outcome-only, hard split | DS +3.7 (needs > 5.5), swap/ablated switch −8.5 | Fail |
| WDO beats full SFT, hard split | DS +3.9 (needs > 3.3) | Pass |
| D-018 test-set comparison | Gap reduction 1.6 (needs ≥ 10), DS +0.1, held-out DS +0.6 | Fail |

## Observations

1. The three-seed WDO advantage over outcome-only does not survive two more seeds. Outcome-only
   seeds 3 and 4 score 84.1 and 82.8, close to WDO, and WDO seed 4 drops to 78.2. The mean gap falls
   from 7.0 to 3.7 DS, below the 5.5 margin.
2. The direction still favours WDO: higher mean hard DS, a lower switch rate on swapped and ablated
   evidence in every rendering, and lower variance. None of these differences is outside seed
   variation.
3. WDO still beats full SFT on the hard split, by 0.6 DS above the margin. Outcome-only does not
   (+0.2). As in EXP-012, the comparison also mixes training method with the amount of supervised
   data.
4. On the test set the two rewards are indistinguishable at five seeds: DS 92.4 against 92.5, and a
   source-gap difference of 1.6 points against the 10 required.
5. WDO seed 4 is the one seed where WDO switches on most swapped tool passages (57.5%), so the WDO
   terms do not reliably prevent this failure.

## Limitations

- Five seeds of a reward comparison whose seed SD is 3–6 DS. Detecting a 3–4 point difference
  reliably would need more seeds or a lower-variance setup.
- Full SFT has three seeds against five for GRPO.

## Next steps

Under the pre-registered criteria, WDO does not beat outcome-only GRPO in this setup. Options are a
GRPO run started from full SFT, which tests whether the GRPO transfer gain stacks on a stronger start,
and evaluation on natural passages instead of templated ones (requires a dataset download).
