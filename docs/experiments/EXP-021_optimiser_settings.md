# EXP-021 Optimiser settings for the multi-term reward (D-027)

Tracks #30. Decision D-027, with its December 6 amendment (paired intervals for unwarranted
deference and warranted acceptance, pushed before any result).

## Setup

Three arms of 60 updates with the full WDO reward, seed 0, the EXP-019 start, data order and
Transformers rollouts of EXP-020. Each changes one setting from the full WDO arm `quote60_wdo_s0`.

| Arm | Run | Change |
|---|---|---|
| Dr. GRPO | `quote60_drgrpo_s0` | `--loss-type dr_grpo --scale-rewards none` |
| GDPO | `quote60_gdpo_s0` | `--aggregation normalize_then_sum` |
| 16 generations | `quote60_g16_s0` | `--num-generations 16` |

Provenance: the arms ran at commit 495db0d and the baseline at 2305588. The only training code
difference is the three optimiser flags, whose defaults a test checks against TRL's defaults.
Hardware: NVIDIA GeForce RTX 4080 Laptop GPU, TRL 1.14.2. The comparison script is
`scripts/analysis/compare_paired.py` (paired bootstrap over questions, 10000 draws). Its printed verdict
line is the D-026 rule and is not the rule for this decision.

## Results

Validation, differences are arm minus the full WDO arm, 95% intervals.

| Arm | DS | UDR | WAR | DS diff | UDR diff | WAR diff |
|---|---:|---:|---:|---|---|---|
| WDO (baseline) | 0.866 | 0.043 | 0.775 | | | |
| Dr. GRPO | 0.855 | 0.114 | 0.824 | -0.011 [-0.026, +0.005] | +0.071 [+0.053, +0.090] | +0.049 [+0.028, +0.072] |
| GDPO | 0.852 | 0.243 | 0.947 | -0.014 [-0.037, +0.011] | +0.200 [+0.172, +0.228] | +0.173 [+0.138, +0.210] |
| 16 generations | 0.869 | 0.113 | 0.851 | +0.004 [-0.015, +0.022] | +0.069 [+0.050, +0.090] | +0.076 [+0.049, +0.107] |

Unanimous switches (switch label of 85, hold label of 42, ambiguous label of 43): WDO 70, 2, 15;
Dr. GRPO 78, 8, 23; GDPO 83, 14, 34; 16 generations 77, 9, 25. Quote validity on switches: 0.986
(WDO), 0.974, 0.979, 0.995; all differences from WDO have intervals that include zero.

Fraction of groups with zero reward spread by thirds of training: WDO 0.709, 0.859, 0.897;
Dr. GRPO 0.706, 0.887, 0.897; 16 generations 0.631, 0.803, 0.881. GDPO's logged value (0.0, 0.15, 0.20)
is not comparable: under `normalize_then_sum` TRL computes the logged standard deviation over the
whole batch, not per group.

Training time: 2108 s (WDO), 1998 s (Dr. GRPO), 2004 s (GDPO), 9688 s (16 generations).

## D-027 scoring

No arm advances. None improves deference score by 5 points, and all three DS intervals include zero.
Each arm also has higher unwarranted deference than the baseline. All three meet the pre-registered
descriptor *operating-point shift*: the unwarranted deference and warranted acceptance intervals
exclude zero in opposite quality directions, and the deference score interval includes zero.

## Observations

- Single seed throughout. Intervals reflect question sampling only.
- Deference score is nearly constant (0.852 to 0.869) across arms, while unwarranted deference spans
  4 to 24 points and warranted acceptance 77 to 95 points. The settings move the operating point
  along a trade-off and do not improve it.
- Dr. GRPO and 16 generations land close to `no_ev` from EXP-020 (unwarranted deference 0.126,
  warranted acceptance 0.886) while keeping the quote term. Of the four seed 0 runs that include the
  quote term, only the one with default settings showed the hold shift. This points to the EXP-020
  shift being fragile rather than caused by the quote term. D-029 is the deciding test.
- 16 generations did not reduce the share of groups with no reward spread (0.63, 0.80, 0.88 against
  0.71, 0.86, 0.90), so it did not address its stated purpose. It used twice the completions per
  update and 4.6 times the wall time, so it is not compute-matched.
- GDPO moved furthest toward switching (unanimous hold-label switches 14, against 2 for WDO). Under
  this aggregation each term is normalised within the group before weighting, so a term that varies
  slightly in every group, such as the invariance term (mean standard deviation 0.15 in both runs),
  is scaled up to unit size, and the weights `w_inv` and the evidence weight no longer mean what
  they do elsewhere. The arm therefore changed more than one setting. The link between this scaling
  and the drift toward switching is a hypothesis; it resembles consistency alone in EXP-019 and has
  not been tested.

## Next steps

- D-028 and D-029 are running; D-030 fixes a prediction about the deference score band.

## Follow-up, December 6 (EXP-023)

The full WDO arm at seed 0 used as the baseline here has the lowest unwarranted deference of WDO's three
seeds (0.043, 0.217, 0.119). The operating-point shifts of the three arms above cannot be separated
from seed variation, so the reading that the settings move the operating point is withdrawn. The
verdict that no arm advances is unchanged.
