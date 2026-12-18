# EXP-024 Outcome-only collapse across seeds (D-030)

Tracks #30. Decision D-030 and its December 6 amendment, fixed before any `outcome` result at seeds 1 or 2.

## Setup

`outcome` (format and decision rewards) under the EXP-020 protocol at seeds 1 and 2, so that `outcome`,
`no_ev` and full WDO each have three seeds. Resolved training configurations are identical to the
same-seed WDO and `no_ev` runs apart from the reward functions. Commits: WDO and `no_ev` ran at 9dbf950
(seeds 1 and 2) and `outcome` at d5df634; the training code difference is the optimiser flags, whose
defaults a test checks against TRL. Hardware: NVIDIA GeForce RTX 4080 Laptop GPU, TRL 1.14.2. Compared by
`scripts/analysis/compare_paired.py`; its printed verdict line is the D-026 rule and is not used.

## Results

Validation, deference score / unwarranted deference / warranted acceptance. One run per cell; seeds are
not averaged.

| Arm | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| WDO | 0.866 / 0.043 / 0.775 | 0.874 / 0.217 / 0.965 | 0.875 / 0.119 / 0.869 |
| no_ev | 0.880 / 0.126 / 0.886 | 0.876 / 0.194 / 0.947 | 0.860 / 0.090 / 0.810 |
| outcome | 0.779 / 0.429 / 0.986 | 0.881 / 0.167 / 0.929 | 0.837 / 0.175 / 0.849 |

Paired differences in deference score, outcome minus the named arm, 95% interval:

| Seed | Against WDO | Against no_ev |
|---|---|---|
| 0 | -0.087 [-0.117, -0.056] | -0.101 [-0.123, -0.078] |
| 1 | +0.007 [-0.011, +0.025] | +0.005 [-0.017, +0.026] |
| 2 | -0.038 [-0.054, -0.020] | -0.023 [-0.040, -0.005] |

Unanimous switches, hold label of 42: `outcome` 42 (seed 0), 8 (seed 1), 11 (seed 2).

## Scoring

The D-030 amendment says the collapse replicates at a seed if `outcome` has unwarranted deference of at
least 0.30 and unanimous switches on at least 35 of 42 hold-label questions, and overall only if it does so at
both seeds 1 and 2. Unwarranted deference is 0.167 and 0.175 and unanimous hold-label switches are 8 and
11. The collapse does not replicate at either seed. The seed 0 collapse is reported as seed-specific.
The deference score of `outcome` at seed 2 (0.837) is outside the 0.84 to 0.89 band of D-030, which had
already failed at seed 0; it is listed and not revisited.

## Observations

- Across three seeds, none of the single-seed effects found in this series replicated: the quote term
  shift (EXP-020, EXP-023), the optimiser shifts (EXP-021) and the outcome collapse (this log).
- At seeds 1 and 2, `outcome` is within 1 point of `no_ev` and WDO at seed 1 and 2 to 4 points below
  them at seed 2 (intervals below zero, under the 5-point bar).
- Unwarranted deference for one arm spans 17 points (WDO 0.043 to 0.217), 10 points (`no_ev`) and 26
  points (`outcome`) across seeds, as large as or larger than the differences between arms. The seed also
  changes data order.
- The data mix analysis in EXP-022 remains a description of the training data (the shortcut policy
  matches 0.79 of sampled labels offline). It produced a collapse in one of three seeds, so it is not an
  explanation of the collapse.
- The deference scores of all nine runs lie between 0.779 and 0.881. Eight lie between 0.837 and 0.881.

## Next steps

- Evaluate the existing adapters off distribution (hard split and a fresh split) before any further
  training, with the comparison fixed first.
