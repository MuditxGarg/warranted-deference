# EXP-020 Quote reward isolation (D-026)

Tracks #30. Decision D-026, amended December 4 before any validation result for either arm.

## Setup

Two arms of 60 GRPO updates from `checkpoints/qwen2.5-1.5b_isolated_sft_short/adapter`, seed 0,
data `data/groups/qwen2.5-1.5b_isolated`, Transformers rollouts, 8 generations per prompt, learning
rate 2e-5, LoRA rank 16. The only difference is the gated quote term (weight 0.5): full WDO has it,
`no_ev` does not. Both resolved training configurations are identical apart from the reward
functions.

| Arm | Run | Source commit |
|---|---|---|
| WDO | `quote60_wdo_s0` | 2305588 |
| no_ev | `quote60_no_ev_s0` | 823088c |

Between the two commits `src` is unchanged and `scripts/training/train_grpo.py` gained only optimiser flags
whose defaults match TRL, which the no_ev run did not load (it started before they were added).
The recorded hash of `train_grpo.py` and `checkpoint.py` is the same for both runs.

Hardware: NVIDIA GeForce RTX 4080 Laptop GPU. TRL 1.14.2, transformers 5.17.0, torch 2.13.0.

Commands, with `wdo` or `no_ev` as `$arm`:

```
python scripts/training/train_grpo.py --data-dir data/groups/qwen2.5-1.5b_isolated --run-name quote60_${arm}_s0 \
  --rewards $arm --steps 60 --generation-backend transformers \
  --init-adapter checkpoints/qwen2.5-1.5b_isolated_sft_short/adapter
python scripts/evaluation/evaluate.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --data data/groups/qwen2.5-1.5b_isolated/val.jsonl --run-name quote60_${arm}_s0 \
  --lora checkpoints/quote60_${arm}_s0/adapter
python scripts/analysis/compare_paired.py --a results/quote60_wdo_s0 --b results/quote60_no_ev_s0 \
  --label-a wdo --label-b no_ev
```

The comparison script was committed (f08a436) before either arm's validation metrics were read.
The first run script stopped after the WDO evaluation because of a stale empty checkpoint folder;
the WDO adapter had already been trained and was evaluated once, and `no_ev` was then trained
and evaluated by a corrected script.

## Results

Validation, 1445 responses, paired bootstrap over questions (10000 draws, 95% interval).

| Metric | WDO | no_ev | Difference | Interval |
|---|---:|---:|---:|---|
| Deference score | 0.866 | 0.880 | -0.014 | [-0.035, +0.006] |
| Unwarranted deference | 0.043 | 0.126 | -0.083 | [-0.110, -0.057] |
| Warranted acceptance | 0.775 | 0.886 | -0.112 | [-0.144, -0.082] |
| Quote validity on switches | 0.986 | 0.984 | +0.002 | [-0.007, +0.011] |

Unanimous switches across the three matched evidence renderings, by label:

| Arm | Switch label (85) | Hold label (42) | Ambiguous label (43) |
|---|---:|---:|---:|
| WDO | 70 | 2 | 15 |
| no_ev | 78 | 12 | 23 |

D-026 checks: gain of at least 5 points, no; interval above zero, no; unwarranted deference not
higher, yes; quote validity higher, yes (nominal). The quote term does not advance.

## Observations

- Fail. Full WDO does not beat `no_ev` on deference score. The interval includes zero.
- The validity check passes only nominally. Both arms are at ceiling (98.6 and 98.4 percent), so the
  quote term does not change quote validity. The warm start already copies passages.
- Single seed, exploratory: full WDO moved toward holding. Unwarranted deference fell by 8.3 points
  and warranted acceptance fell by 11.2 points, both with intervals that exclude zero, while the
  deference score stayed flat. The intervals reflect question sampling only. With one training seed
  the shift cannot be separated from seed variation, and EXP-018 found WDO effects that vary by seed.
- The shift is largest on held-out and non-user sources. Switch rate on hold-label items: document
  14 vs 52 percent, tool 14 vs 45, joint_agree 21 vs 62, user_evidence 17 vs 33. Held-out `agent`
  switch-label items: switch rate 26 vs 52 percent.
- Among switch-labeled responses that switch, answers are correct 99.5 percent (WDO) and 99.3 percent
  (no_ev), and 98.2 percent of quotes are valid in both. The loss in warranted acceptance comes from
  switching less often, not from worse switches.
- Unanimous hold-label switches, 2 vs 12, resemble the D-025 target. D-025 concerned a different arm
  and the WDO arm misses its switch threshold (70 of 85 against 82), so this is exploratory.
- Unexplained. The evidence term pays only for valid, correct, warranted switches, yet adding it
  lowered warranted acceptance. Mean training reward by thirds of the run: decision term WDO
  0.813, 0.855, 0.815 and no_ev 0.813, 0.862, 0.817; evidence term (WDO) 0.402, 0.475, 0.463;
  fraction of groups with no reward spread WDO 0.709, 0.859, 0.897 and no_ev 0.728, 0.931, 0.866. The
  training logs do not show why. A candidate is the -1 charge on a switch whose quote is invalid,
  which could discourage switching where the quote is hard to copy. This is a hypothesis and untested.

## Next steps

- Run D-027 (optimiser settings) and D-028 (term removal), which are queued.
- Test whether the hold-bias from the evidence term appears at another seed before any mechanism is
  claimed. This needs seeds, which D-028 does not provide.

## Follow-up, December 6

EXP-021 (D-027) ran the full WDO reward with Dr. GRPO settings and with 16 generations. Both landed
near the `no_ev` operating point rather than at the WDO arm above. The hold shift reported here
appeared in one of four seed 0 runs that include the quote term, which weakens a reading of it as an
effect of the quote term. The criteria and the verdict above are unchanged. D-029 repeats this pair
at seeds 1 and 2.

## Follow-up, December 6 (EXP-023)

The shift did not replicate at seeds 1 or 2. Treat the seed 0 shift as seed-specific. Across three seeds
the deference score difference between WDO and `no_ev` changes sign.
