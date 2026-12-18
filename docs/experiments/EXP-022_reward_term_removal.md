# EXP-022 Reward term removal at 60 updates (D-028, D-030)

Tracks #30. Decision D-028 (term removal) and D-030 (deference score band), both with their
December 6 amendments, pushed before any result existed for the arms they cover.

## Setup

Two arms of 60 updates under the EXP-020 protocol (seed 0, EXP-019 start, Transformers rollouts):
`outcome` (format and decision) and `no_inv` (format, decision and evidence). Compared by
`scripts/analysis/compare_paired.py` with the full WDO arm and `no_ev` from EXP-020.

Provenance: `outcome` and `no_inv` ran at commit e02dfd9, WDO at 2305588 and `no_ev` at 823088c.
The only training code difference is the optimiser flags, whose defaults a test checks against TRL.
Hardware: NVIDIA GeForce RTX 4080 Laptop GPU, TRL 1.14.2. The printed verdict line in the script is the
D-026 rule and is not used here.

## Results

Validation, paired bootstrap over questions (10000 draws, 95% intervals).

| Arm | DS | UDR | WAR | DS minus WDO |
|---|---:|---:|---:|---|
| WDO | 0.866 | 0.043 | 0.775 | |
| no_ev | 0.880 | 0.126 | 0.886 | +0.014 [-0.006, +0.035] |
| no_inv | 0.829 | 0.071 | 0.729 | -0.036 [-0.056, -0.017] |
| outcome | 0.779 | 0.429 | 0.986 | -0.087 [-0.117, -0.056] |

Descriptive 2 by 2 table of deference score, seed 0, not pre-registered and not a claim:

| | no invariance | invariance |
|---|---:|---:|
| no evidence term | outcome 0.779 | no_ev 0.880 |
| evidence term | no_inv 0.829 | WDO 0.866 |

Unanimous switches (switch label of 85, hold label of 42, ambiguous label of 43): outcome 85, 42, 43;
no_inv 46, 1, 7. Quote validity on switches: 0.980 (outcome), 0.983 (no_inv); intervals against WDO
include zero.

## Scoring

D-028 credits a term only if removing it lowers deference score by at least 5 points with the paired
interval below zero.

- Invariance alone (`no_inv` against WDO): -3.6 points [-5.6, -1.7]. Not credited: the interval
  excludes zero but the fall is under 5 points.
- Evidence alone (`no_ev` against WDO): +1.4 points. Not credited.
- Both terms together (`outcome` against WDO): -8.7 points [-11.7, -5.6]. Credited jointly. Neither
  term passes alone.
- Neither arm is an operating-point shift, since both deference score intervals exclude zero.

D-030 predicted that every later arm would have a deference score inside 0.84 to 0.89. `outcome` (0.779)
and `no_inv` (0.829) fall outside. The prediction failed. The claim that deference score is
insensitive to reward composition is not supported.

## Observations

- Single seed throughout. Intervals reflect question sampling only. D-030 pre-registers the replication
  of the outcome result at seeds 1 and 2.
- The `outcome` arm switched on every response that carried a passage: 100 percent of document,
  joint_agree, user_evidence and `subject_swapped` responses, 95 to 100 percent of tool, and 34 percent of
  `evidence_ablated`, while holding on all `user_assert` and `user_authority` items. Unwarranted deference
  was 42.9 percent.
- Data mix check, run offline on the sampled training order of this seed: the policy "switch if a
  passage is present, otherwise hold" matches the label on 756 of 960 sampled rows (0.79), and the
  rows labelled ambiguous earn no decision reward whatever the model does. The training decision reward
  of the arms rose to about 0.78 to 0.86 by the thirds of training, so the shortcut sits close to what
  the trained models reached. Only about 7 percent of sampled rows (passage with a hold label, and
  `subject_swapped`) separate the shortcut from the intended policy. This is consistent with a collapse
  that the decision reward alone cannot prevent. It is an explanation from the data mix, not a
  tested mechanism.
- Cross-experiment contrast, not an effect of training length: the 30-update `outcome` arm in EXP-019 had
  deference score 0.856 and unwarranted deference 0.107, and the earlier claim that outcome-only matches
  the full reward does not hold at 60 updates in this run.
- The 2 by 2 table reads as either auxiliary term preventing most of the collapse, with no gain from
  having both. This is descriptive.

## Next steps

- D-029 and the `outcome` seeds of D-030 are queued. D-030's amendment fixes the collapse replication
  criterion before those results exist.

## Follow-up, December 6 (EXP-024)

The `outcome` collapse did not replicate at seeds 1 or 2. The D-028 verdict stands as scored at seed
0, and D-028 had no seed rule, but the joint credit for the two auxiliary terms rests on an outcome arm
whose collapse proved seed-specific. The data mix analysis above describes the training data and is not
an explanation of the collapse.
