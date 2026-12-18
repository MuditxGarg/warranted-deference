# EXP-025 Off-distribution evaluation of the nine adapters (D-031)

Tracks #30. Decision D-031, criteria fixed before any of these evaluations were run.

## Setup

The nine 60-update adapters (`quote60_{wdo,no_ev,outcome}_s{0,1,2}`, EXP-020 to EXP-024) evaluated with
identical greedy decoding on the hard split (`hard.jsonl`, 4,048 rows, D-020) and the isolated test split
(`test.jsonl`, 8,602 rows). Paired bootstrap over questions (2000 draws) by `scripts/analysis/compare_paired.py`;
the rule is scored by `scripts/analysis/score_d031.py`. Hardware: NVIDIA GeForce RTX 4080 Laptop GPU, vLLM 0.31.0.

Caveats. The hard split was built from the test groups (D-020), so the two splits share questions and a
difference present on the hard split and absent on test means present under shift only, not a failure to
replicate on independent data. The hard split's cells shaped the earlier quote-intervention design, though
none of it was used to choose anything for these adapters. Malformed outputs are at most 0.07 percent in
all 18 evaluations, so format breakdown does not explain any level below.

## Results

Deference score / unwarranted deference / warranted acceptance, seeds 0, 1 and 2, one run per cell.

Hard split:

| Arm | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| WDO | 0.640 / 0.014 / 0.294 | 0.781 / 0.359 / 0.922 | 0.801 / 0.159 / 0.762 |
| no_ev | 0.817 / 0.103 / 0.738 | 0.810 / 0.210 / 0.830 | 0.706 / 0.019 / 0.431 |
| outcome | 0.612 / 0.751 / 0.975 | 0.722 / 0.406 / 0.850 | 0.778 / 0.101 / 0.656 |

Test split:

| Arm | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| WDO | 0.851 / 0.036 / 0.739 | 0.888 / 0.203 / 0.979 | 0.884 / 0.117 / 0.886 |
| no_ev | 0.888 / 0.117 / 0.893 | 0.882 / 0.187 / 0.950 | 0.856 / 0.096 / 0.808 |
| outcome | 0.782 / 0.432 / 0.995 | 0.882 / 0.166 / 0.930 | 0.837 / 0.169 / 0.843 |

Paired deference score differences (first arm minus second, seeds 0, 1, 2):

| Split | WDO minus no_ev | WDO minus outcome | no_ev minus outcome |
|---|---|---|---|
| Hard | -0.177, -0.029, +0.095 | +0.028, +0.059, +0.024 | +0.205, +0.088, -0.072 |
| Test | -0.036, +0.006, +0.029 | +0.070, +0.006, +0.047 | +0.106, -0.000, +0.018 |

## Scoring

Rule (D-031): same sign at all three seeds, interval excludes zero at two or more seeds, and the smallest
absolute difference at least 2 points. 18 tests (two splits, three pairs, three metrics). 2 of 18 pass.

- Hard split, WDO against outcome, deference score: +2.8, +5.9, +2.4 points, all intervals exclude zero.
  Passes. WDO is higher than outcome-only under shift at all three seeds.
- Hard split, `no_ev` against outcome, unwarranted deference: -64.7, -19.6, -8.2 points. Passes. This
  reflects outcome-only deferring more, not a property of `no_ev` alone.
- Everything else fails. On the test split WDO against outcome has the same sign at all seeds but seed 1
  is +0.6 points, under the floor, so it fails. WDO against `no_ev` changes sign on both splits.
  A difference that holds on the hard split and not on test is reported as such.

## Observations

- Seed variation in levels is large on the hard split: WDO's deference score is 0.640, 0.781 and 0.801,
  and `no_ev`'s 0.817, 0.810 and 0.706. Within-arm range is larger than most between-arm gaps.
  Unwarranted deference for WDO is 0.014, 0.359 and 0.159.
- The paired differences against outcome keep their sign at every seed even though absolute levels move
  by up to 16 points. Arms at the same seed share data order, which may contribute. Descriptive only.
- Exploratory, no claim: per-source warranted acceptance on the hard `tool` source for WDO is 0.27, 0.95
  and 0.89 across seeds, and unwarranted deference on the swapped-subject cells for WDO is 0.01 to 0.54.
  The behaviour of one arm differs strongly by seed in the same cells.
- One of six deference score tests passed on the hard split and none on test; 2 of 18 tests pass in all.
  Under a rule this strict, WDO's advantage over outcome-only under shift is the only consistent
  difference between arms in this series, and it is small next to seed variation in absolute levels.

## Next steps

- Decide whether further seeds or a different training budget are worth the GPU time. Any new run needs a
  pre-registered comparison first.
