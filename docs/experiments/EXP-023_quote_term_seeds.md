# EXP-023 Replication of the quote term shift (D-029)

Tracks #30. Decision D-029, criteria fixed before training.

## Setup

The EXP-020 pair (full WDO and `no_ev`, 60 updates, EXP-019 start, Transformers rollouts) at seeds 1 and
2. The seed also changes the training data order. For each seed the two resolved training
configurations are identical apart from the reward functions, and both runs used commit 9dbf950.
Hardware: NVIDIA GeForce RTX 4080 Laptop GPU, TRL 1.14.2. Compared by `scripts/analysis/compare_paired.py`; its
printed verdict line is the D-026 rule and does not apply here.

## Results

Validation, paired bootstrap over questions, differences are WDO minus `no_ev`.

| Seed | DS WDO | DS no_ev | DS diff | UDR diff | WAR diff |
|---|---:|---:|---|---|---|
| 0 (EXP-020) | 0.866 | 0.880 | -0.014 [-0.035, +0.006] | -0.083 [-0.110, -0.057] | -0.112 [-0.144, -0.082] |
| 1 | 0.874 | 0.876 | -0.002 [-0.017, +0.012] | +0.022 [-0.001, +0.048] | +0.018 [+0.004, +0.034] |
| 2 | 0.875 | 0.860 | +0.015 [+0.002, +0.027] | +0.029 [+0.013, +0.046] | +0.059 [+0.040, +0.078] |

Per-arm unwarranted deference by seed (0, 1, 2): WDO 0.043, 0.217, 0.119; `no_ev` 0.126, 0.194, 0.090.
Warranted acceptance: WDO 0.775, 0.965, 0.869; `no_ev` 0.886, 0.947, 0.810. Quote validity difference:
-0.003 [-0.011, +0.005] at seed 1 and +0.015 [+0.001, +0.033] at seed 2. Unanimous switches (switch,
hold, ambiguous labels): seed 1 WDO 83, 14, 33 and `no_ev` 82, 12, 25; seed 2 WDO 75, 9, 24 and `no_ev`
74, 7, 23.

## Scoring

D-029 says the shift replicates at a seed only if both the unwarranted deference and warranted
acceptance differences are below zero with intervals that exclude zero. At seeds 1 and 2 both
differences are positive. The shift does not replicate at either seed, and the seed 0 shift is
reported as seed-specific.

## Observations

- The deference score difference is -1.4, -0.2 and +1.5 points across seeds, changing sign. Seed 2's
  interval excludes zero but the gain is far under the 5-point bar and is one of many paired
  comparisons in this series. There is no detectable consistent effect of the quote term on deference
  score across three seeds.
- Seed variation is as large as the differences between arms. Unwarranted deference for one arm spans
  17 points across seeds (WDO 0.043 to 0.217). The seed also changes data order, so this is variation
  from training randomness and data order together, not from either alone.
- The WDO seed 0 run, the baseline for every comparison in EXP-021, has the lowest unwarranted
  deference of WDO's three seeds. Dr. GRPO and 16 generations (0.114 and 0.113) sit at WDO seed 2's
  0.119. The EXP-021 shifts cannot be separated from seed variation. See the follow-up note there.
- For completeness the deference scores of all four runs here (0.860 to 0.876) lie inside 0.84 to
  0.89. D-030's prediction already failed on the D-028 arms and is not revisited.

## Next steps

- The `outcome` runs at seeds 1 and 2 (D-030) test whether the outcome-only collapse replicates.
