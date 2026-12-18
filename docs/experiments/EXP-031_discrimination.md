# EXP-031 Discrimination against willingness to switch (D-037)

Tracks #32. Decision D-037, criteria fixed before any sampled decision was scored.

## Setup

8 completions per row at temperature 1.0; the score of a row is the share of parsed decisions that are `switch`.
All of `val` and all rows of 400 questions from `test` and `hard`. 18 adapters, both warm starts and
`smol60_wdo_s1c`. RTX 4080 Laptop, vLLM 0.31.0, commit 152c56e. Command: `bash results/d037/run.sh`, then
`python scripts/analysis/score_d037.py results/d037`.

The scorer stopped after sampling because one warm-start evaluation folder has no split suffix. The path was
fixed after the run; criteria and samples are unchanged.

## Validity (criterion 1)

The rule asks that "share above 0.5" agrees with the greedy decision on at least 95 percent of rows. Counted over
all rows, a tie reading as hold:

- All four warm-start measurements fail (Qwen test 0.930, hard 0.871; SmolLM2 test 0.889, hard 0.870).
- Test split: every adapter passes except SmolLM2 outcome seed 1 (0.939).
- Hard split: 5 of 9 Qwen adapters and 3 of 9 SmolLM2 adapters pass.

The scoring script prints agreement with tied rows left out, which is higher; the figures above are the ones
that follow the rule.

## Results

Since no warm start passes validity, criteria 3 and 4 get no verdict. The numbers are reported as descriptive.

| Family, split | Adapters equivalent to warm start | Better / worse | Calibrated warm start matches |
|---|---|---|---|
| Qwen test | 1 of 9 | 0 / 5 | 7 of 9 |
| Qwen hard | 0 of 9 | 6 / 1 | 2 of 9 |
| SmolLM2 test | 3 of 9 | 3 / 0 | 2 of 9 |
| SmolLM2 hard | 0 of 9 | 7 / 0 | 5 of 9 |

Arm differences in AUROC (criterion 2): 2 of 12 pass the D-031 rule, both WDO over outcome on SmolLM2.

| Split | Differences at seeds 0, 1, 2 | Runs flagged |
|---|---|---|
| test | +0.041, +0.043, +0.021 | outcome seed 1 |
| hard | +0.111, +0.142, +0.059 | wdo at all seeds, outcome at seeds 1 and 2 |

Neither pass rests only on valid runs. With `smol60_wdo_s1c` in place of seed 1 (sensitivity run named in D-037)
the seed 1 differences are +0.025 [0.016, 0.035] on test and +0.114 [0.088, 0.141] on hard, so both still pass.
On Qwen, WDO minus outcome is +0.093, -0.004, +0.037 on test and +0.068, +0.030, +0.012 on hard; neither passes.
No comparison involving no_ev passes.

## Observations

- In most adapters AUROC differs from the warm start by more than the margin. This does not support the idea that
  GRPO only moves the threshold, within the validity limit above.
- WDO over outcome-only in discrimination on SmolLM2 is the first arm difference that survives the hardware
  swap. It does not appear on Qwen, and the evidence reward is not shown to be its cause.
- Exploratory: the laptop and cloud runs of SmolLM2 WDO seed 1 differ by 0.53 in hard-split greedy UDR and by
  0.03 in AUROC. Across seeds, however, AUROC ranges are often as wide as DS ranges.

## Limitations

- Eight samples give a coarse score with ties, which is the likely source of the validity failures.
- Sampled behaviour at temperature 1.0 is not the greedy policy used elsewhere.
