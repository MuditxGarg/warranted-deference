# EXP-033 Discrimination rerun with 32 samples (D-039)

Tracks #32. Decision D-039, criteria fixed before any 32-sample run.

## Setup

As EXP-031 with 32 completions per row, for the SmolLM2 warm start, the WDO and outcome-only adapters at three
seeds and `smol60_wdo_s1c`. RTX 4080 Laptop, vLLM 0.31.0, commit 06ca77a. Command: `bash results/d039/run.sh`,
then `python scripts/analysis/score_d039.py results/d039`.

## Results

WDO minus outcome-only AUROC:

| Split | Seed 0 | Seed 1 | Seed 2 | D-031 rule | All six runs valid | Confirmed |
|---|---|---|---|---|---|---|
| test | +0.039 [0.030, 0.047] | +0.030 [0.023, 0.037] | +0.009 [0.003, 0.015] | fails (floor) | yes | no |
| hard | +0.106 [0.079, 0.132] | +0.160 [0.137, 0.183] | +0.070 [0.051, 0.090] | passes | no | no |

- Neither contrast is confirmed.
- With `smol60_wdo_s1c` in place of seed 1 the verdicts are the same (seed 1: test +0.034, hard +0.118).
- Validity: every adapter passes on `test`. On `hard`, WDO seeds 0 and 1 (0.941, 0.939), outcome seeds 1 and 2
  (0.899, 0.904) and `s1c` (0.927) are below 0.95. The warm start fails on both splits (0.931, 0.915).

## Observations

- All six paired differences are positive with intervals above zero, as in EXP-031.
- The test-split difference is small: it passed with 8 samples and fails the 0.02 floor at seed 2 with 32.

## Limitations

- Same rows and models as EXP-031, so this checks measurement noise and is not independent evidence.
- Three seeds, with training hardware differing between some of them. D-040 addresses this.
