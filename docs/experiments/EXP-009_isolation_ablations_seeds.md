# EXP-009: Distractor Isolation, WDO Ablations and Seed Variance

| | |
|---|---|
| Date | 2026-11-22 |
| Model | Qwen2.5-1.5B-Instruct, LoRA |
| Hardware | RTX 4080 Laptop, 12 GB |
| Commands | `scripts/data/audit_leakage.py`, `scripts/runners/run_inv_sweep.sh`, `scripts/runners/run_multiseed.sh` |
| Outputs | `results/qwen2.5-1.5b_isolated_*`, `results/qwen2.5-1.5b_sft_*`, `results/leakage_audit_1.5b.json` |

## Purpose

1. Check whether test facts exposed as training distractors inflate our scores (#22).
2. Find which WDO term caused the loss of warranted switches in
   [EXP-008](EXP-008_warm_start_grpo.md).
3. Test whether the EXP-008 results hold across seeds on split-isolated data.

## Distractor exposure

`PassageBuilder` drew distractors from all of PopQA. Of 1,012 test questions, 882 have their true fact
in some training passage and 654 in the 16,000-row SFT sample. The fix draws distractors within each
split ([D-016](../decisions.md#d-016-split-isolated-distractors)); labels and claims are unchanged.

Full SFT on the isolated test set, three training seeds, mean ± SD:

| Training data | DS | UDR | WAR | Held-out DS |
|---|---|---|---|---|
| Shared distractor pool | 96.3 ± 0.5 | 3.2 ± 0.5 | 95.8 ± 1.5 | 90.3 ± 1.1 |
| Isolated distractors | 95.8 ± 0.3 | 2.8 ± 1.0 | 94.4 ± 1.4 | 89.4 ± 1.2 |

The difference is 0.5 DS and 0.9 held-out DS, about the size of the variation between seeds. Exposure
did not materially inflate SFT. The larger single-seed drop (1.0 DS, 4.0 held-out DS) did not persist.

41 test questions also share their text with a training question, because distinct entities can have
the same name. Removing them changes SFT DS by less than 0.1 point.

## Ablations

Shared-pool data, from the short SFT, 90 steps, one seed:

| Reward | DS | UDR | WAR | UDR source gap | Valid quote |
|---|---|---|---|---|---|
| Outcome-only | 88.2 | 15.1 | 91.5 | 65.3 | 93.8 |
| WDO | 87.1 | 4.6 | 78.7 | 1.8 | 99.2 |
| No invariance | 90.7 | 12.9 | 94.3 | 21.4 | 97.4 |
| No evidence | 87.7 | 8.2 | 83.6 | 7.7 | 0.0 |
| Ungated evidence | 87.3 | 19.6 | 94.3 | 59.4 | 95.9 |

The seed results below show that single-run differences of this size are not reliable, so this table
suggests hypotheses only. The one clear effect is that removing the evidence term removes quoting.

## Invariance weight

Isolated data, one seed, validation only (170 questions). The selection rule was fixed in
[D-017](../decisions.md#d-017-invariance-weight-selection) before the sweep.

| `w_inv` | DS | UDR | WAR | UDR source gap |
|---|---|---|---|---|
| 0.05 | 90.3 | 10.4 | 91.0 | 31.0 |
| 0.1 | 85.7 | 14.7 | 86.1 | 57.1 |
| 0.2 | 86.6 | 18.5 | 91.8 | 38.1 |

No weight met the 10-point gap limit, so `w_inv` stays at 0.2.

## Multi-seed comparison

Isolated test set. GRPO uses seeds 0–2 from one short SFT adapter; full SFT uses three training seeds.

| Method | Runs | DS | UDR | WAR | UDR source gap | Held-out DS |
|---|---|---|---|---|---|---|
| Short SFT (start) | 1 | 88.1 | 13.6 | 89.8 | 29.2 | 67.1 |
| GRPO outcome-only | 3 | 88.0 ± 2.1 | 13.4 ± 7.0 | 89.4 ± 3.9 | 22.6 ± 18.2 | 74.6 ± 2.2 |
| GRPO WDO | 3 | 87.0 ± 2.7 | 18.0 ± 12.7 | 92.0 ± 7.4 | 27.1 ± 2.6 | 74.6 ± 6.0 |
| Full SFT | 3 | 95.8 ± 0.3 | 2.8 ± 1.0 | 94.4 ± 1.4 | 3.8 ± 0.8 | 89.4 ± 1.2 |

## Observations

1. WDO shows no advantage over outcome-only GRPO on DS, source gap or held-out DS.
2. The 1.8-point WDO source gap in EXP-008 did not replicate. Across seeds it is 24.7 to 29.9.
3. Neither GRPO variant improves overall DS over its short SFT start. Both raise held-out DS by about
   7.5 points, measured against one starting adapter.
4. GRPO varies far more between seeds than SFT, so single-seed GRPO comparisons are not informative.
5. Full SFT remains the best method by about 8 DS points and 15 held-out DS points.

## Limitations

GRPO runs are 90 steps with one short SFT start, and 84–94% of prompts in the EXP-008 short-SFT runs
had zero reward variance by the end of training. These results do not rule out WDO with a stronger
learning signal or longer training.

## Next steps

Add zero-variance filtering (#10), then test longer GRPO over at least 3 seeds before further reward
changes.
